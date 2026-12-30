#!/usr/bin/env python3
"""
kd_train.py — GEE-to-SDP Knowledge Distillation Training Script.

Teacher : Frozen GEE-trained VGE-2 encoder (best_weights_epoch_508.pt)
Student : Trainable copy of the same encoder, adapted to SDP satellite data

Training objective:
    For each SDP batch, minimise the cosine distance between
    student and teacher 128-d embeddings.

    loss = mean(1 - cosine_similarity(student_emb, teacher_emb))

Run:
    python kd_train.py --config configs/kd_sdp.yaml
    python kd_train.py --config configs/kd_sdp.yaml --resume

Outputs (in configs.paths.run_dir):
    checkpoints/epoch_NNN.pt   — periodic student snapshots
    checkpoints/best.pt        — lowest-loss checkpoint
    checkpoints/last.pt        — always the latest checkpoint
    train_log.jsonl            — per-epoch JSON records
"""

# =============================================================================
# SECTION 1: IMPORTS
# =============================================================================
print("\n" + "="*70)
print("SECTION 1: IMPORTING LIBRARIES")
print("="*70)

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

try:
    import numpy as np
    print("  [OK] numpy")
except ImportError:
    raise ImportError("[ERROR] numpy not found. Run: pip install numpy")

try:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    print(f"  [OK] torch {torch.__version__}")
except ImportError:
    raise ImportError("[ERROR] torch not found. Run: pip install torch")

try:
    import yaml
    print("  [OK] pyyaml")
except ImportError:
    raise ImportError("[ERROR] pyyaml not found. Run: pip install pyyaml")

from vge.model        import Backbone
from vge.ssl_heads    import (Projector, CurveHead,
                               barlow_twins, curve_loss, mae_loss)
from teacher_model    import TeacherModel
from student_model    import StudentModel
from kd_loss          import KDLoss, embedding_stats
from data.paired_store import PairedPixelDataset, paired_collate_fn, scan_matched_stems
from data.two_view     import make_two_view_batch

try:
    from data.zarr_store import ZarrPairedDataset, ensure_zarr_store, _ZARR_OK
    print(f"  [OK] zarr_store (ZarrPairedDataset)  zarr={'available' if _ZARR_OK else 'NOT installed — pip install zarr numcodecs'}")
except ImportError:
    _ZARR_OK            = False
    ZarrPairedDataset   = None
    ensure_zarr_store   = None

print("  [OK] local modules (vge, ssl_heads, teacher_model, student_model, kd_loss, data)")
print("SECTION 1: ✓ All imports successful\n")


# =============================================================================
# HELPER: evaluate_encoder
# =============================================================================
def evaluate_encoder(model, dataloader, device, max_pixels=5000, use_gee=False):
    """
    Pass up to max_pixels through model, collect 128-d embeddings,
    use Dynamic World majority class as a proxy label, and return
    four diagnostic metrics:

        eff_rank   effective rank of the embedding matrix
                   = exp(entropy of singular-value distribution), max = 128
                   higher  → more dimensions being used (less collapse)

        bacc       balanced accuracy of a 5-NN classifier on an 80/20 split
                   higher  → embeddings cluster well by land-cover class
                   (requires scikit-learn; None if not installed)

        eta2       fraction of embedding variance explained by DW class label
                   higher  → land cover is a stronger predictor of position
                   (requires scikit-learn; None if not installed)

        mean_norm  mean L2 norm of the embeddings
                   watch for collapse toward 0

    Args:
        use_gee    If True, feed GEE-preprocessed data (gee_x/gee_dw/gee_months/gee_band_mask)
                   instead of SDP data. Use True when evaluating the teacher, which was trained
                   on GEE data and produces better embeddings on GEE inputs.

    Sets model to eval() for the duration.
    Caller must restore train() if needed (e.g. student.encoder.train()).
    """
    model.eval()
    all_emb, all_lbl = [], []
    n_collected = 0

    with torch.no_grad():
        for batch in dataloader:
            if n_collected >= max_pixels:
                break
            if use_gee:
                x         = batch["gee_x"].to(device)
                dw        = batch["gee_dw"].to(device)
                months    = batch["gee_months"].to(device)
                band_mask = batch["gee_band_mask"].to(device)
            else:
                x         = batch["x"].to(device)
                dw        = batch["dw"].to(device)
                months    = batch["months"].to(device)
                band_mask = batch["band_mask"].to(device)
            latlon    = batch["latlon"].to(device)

            emb = model(x, dw, latlon, months, band_mask)   # (B, 128)
            all_emb.append(emb.cpu().numpy())

            # DW majority class per pixel (class 9 = missing sentinel).
            # SDP shards always have dw=9 (Dynamic World is GEE-only).
            # Use gee_dw for labels when available; fall back to sdp dw.
            _dw_lbl = batch.get("gee_dw", batch["dw"])
            dw_np = _dw_lbl.cpu().numpy()   # (B, T)
            for row in dw_np:
                valid = row[row < 9]
                all_lbl.append(int(np.bincount(valid).argmax()) if len(valid) else -1)

            n_collected += emb.shape[0]

    embs = np.concatenate(all_emb, axis=0)[:max_pixels]
    lbls = np.array(all_lbl[:max_pixels])

    # Drop pixels that had no valid DW observation
    ok   = lbls >= 0
    embs, lbls = embs[ok], lbls[ok]
    n    = len(embs)

    out = {"n_pixels": int(n)}
    out["mean_norm"] = round(float(np.linalg.norm(embs, axis=1).mean()), 4)

    # Effective rank (Roy & Vetterli 2007)
    _, sv, _ = np.linalg.svd(embs - embs.mean(axis=0, keepdims=True), full_matrices=False)
    sv_pos   = sv[sv > 0]
    p        = sv_pos / sv_pos.sum()
    out["eff_rank"] = round(float(np.exp(-np.sum(p * np.log(p + 1e-10)))), 2)

    uniq = np.unique(lbls)
    if len(uniq) >= 2 and n >= 20:
        try:
            from sklearn.neighbors import KNeighborsClassifier
            from sklearn.metrics import balanced_accuracy_score

            # Balanced accuracy — 5-NN on 80/20 random split
            rng     = np.random.default_rng(42)
            idx     = rng.permutation(n)
            split   = max(10, int(0.8 * n))
            X_tr, y_tr = embs[idx[:split]], lbls[idx[:split]]
            X_te, y_te = embs[idx[split:]], lbls[idx[split:]]
            knn = KNeighborsClassifier(n_neighbors=min(5, len(X_tr)))
            knn.fit(X_tr, y_tr)
            out["bacc"] = round(float(balanced_accuracy_score(y_te, knn.predict(X_te))), 4)

            # η² (eta-squared): between-class SS / total SS in embedding space
            grand_mean = embs.mean(axis=0)
            ss_between = sum(
                float((lbls == c).sum()) *
                float(np.sum((embs[lbls == c].mean(axis=0) - grand_mean) ** 2))
                for c in uniq
            )
            ss_total = float(np.sum((embs - grand_mean) ** 2))
            out["eta2"] = round(ss_between / (ss_total + 1e-10), 4)

        except ImportError:
            out["bacc"] = None
            out["eta2"] = None
    else:
        out["bacc"] = None
        out["eta2"] = None

    return out


@torch.no_grad()
def evaluate_frozen_probe(
    student, train_loader, val_loader, device,
    n_train=6000, n_val=3000,
    teacher_base_eff_rank=None,
    min_eff_rank_ratio=0.70,
    seed=0,
):
    """
    Rajesh-style linear-probe evaluation (see train_ssl.py evaluate_frozen).

    Collects up to n_train / n_val SDP embeddings from the train / val loaders,
    then computes three groups of metrics:

      1. LogisticRegression probe (DW majority class as label):
           train_bacc, val_bacc, overfit_gap = train_bacc − val_bacc
      2. Effective rank + η² on both splits
      3. Ridge NDVI regression:   val_r2_ndvi   (band 16, mean over valid timesteps)

    Model-selection score (computed here as old formula, overridden in main loop):
        score (probe internal) = val_bacc + val_r2_ndvi − health_pen   ← old formula
        score (logged/saved)   = val_cos + val_r2_ndvi − max(0, overfit_gap−0.15)×0.5
        The main loop overwrites probe["score"] with the new formula after calling this.
    Health check:   val_eff_rank < 0.70 × teacher_base_eff_rank  → penalty = 1.0

    Sets student to eval() and restores student.backbone.train() on return.
    """
    try:
        from sklearn.linear_model import LogisticRegression, Ridge
        from sklearn.metrics import balanced_accuracy_score
    except ImportError:
        return {"val_bacc": float("nan"), "train_bacc": float("nan"),
                "overfit_gap": float("nan"), "val_eff_rank": 0.0,
                "train_eff_rank": 0.0, "val_eta2": float("nan"),
                "train_eta2": float("nan"), "val_r2_ndvi": float("nan"),
                "health_ok": True, "health_pen": 0.0, "score": 0.0}

    NDVI_IDX = 16   # band 16 is NDVI (matches agri_embed/constants.py)

    def _collect(loader, max_px):
        """Collect embeddings, DW majority label, and mean NDVI per pixel."""
        embs, dw_lbls, ndvi_vals = [], [], []
        n_so_far = 0
        for batch in loader:
            if n_so_far >= max_px:
                break
            x         = batch["x"].to(device)          # (B, T, 17)
            dw        = batch["dw"].to(device)
            latlon    = batch["latlon"].to(device)
            months    = batch["months"].to(device)
            band_mask = batch["band_mask"].to(device)
            emb = student(x, dw, latlon, months, band_mask)   # (B, 128)
            embs.append(emb.cpu().numpy())

            # DW majority class — prefer gee_dw (richer labels than SDP dw=9)
            _dw_np = batch.get("gee_dw", batch["dw"]).cpu().numpy()   # (B, T)
            for row in _dw_np:
                valid = row[row < 9]
                dw_lbls.append(int(np.bincount(valid).argmax()) if len(valid) else -1)

            # Mean NDVI over valid (unmasked) timesteps — band index 16
            x_np  = batch["x"].cpu().numpy()           # (B, T, 17)
            bm_np = batch["band_mask"].cpu().numpy()   # (B, T, 17)  float32: 1=missing, 0=valid
            for b in range(x_np.shape[0]):
                ndvi_col = x_np[b, :, NDVI_IDX]
                mask_col = bm_np[b, :, NDVI_IDX]
                valid_v  = ndvi_col[mask_col < 0.5]   # 1=missing → invert to select valid
                ndvi_vals.append(float(np.mean(valid_v)) if len(valid_v) else float("nan"))

            n_so_far += emb.shape[0]

        E   = np.concatenate(embs, axis=0)[:max_px]
        dwa = np.array(dw_lbls[:max_px])
        nda = np.array(ndvi_vals[:max_px])
        return E, dwa, nda

    student.eval()
    E_tr, dw_tr, ndvi_tr = _collect(train_loader, n_train)
    E_va, dw_va, ndvi_va = _collect(val_loader,   n_val)
    student.backbone.train()   # restore after collect

    out = {}

    # 1. Effective rank
    def _eff_rank(E):
        _, sv, _ = np.linalg.svd(E - E.mean(axis=0, keepdims=True), full_matrices=False)
        sv_pos = sv[sv > 0]; p = sv_pos / sv_pos.sum()
        return float(np.exp(-np.sum(p * np.log(p + 1e-10))))

    out["train_eff_rank"] = round(_eff_rank(E_tr), 2)
    out["val_eff_rank"]   = round(_eff_rank(E_va), 2)

    # 2. η² (between-class SS / total SS in embedding space)
    def _eta2(E, lbls):
        ok = lbls >= 0; E_, y_ = E[ok], lbls[ok]
        uniq = np.unique(y_)
        if len(uniq) < 2: return float("nan")
        grand = E_.mean(axis=0)
        ss_b = sum(float((y_ == c).sum()) *
                   float(np.sum((E_[y_ == c].mean(axis=0) - grand) ** 2)) for c in uniq)
        ss_t = float(np.sum((E_ - grand) ** 2))
        return float(ss_b / (ss_t + 1e-10))

    out["train_eta2"] = round(_eta2(E_tr, dw_tr), 4)
    out["val_eta2"]   = round(_eta2(E_va, dw_va), 4)

    # 3. LogisticRegression probe
    ok_tr = dw_tr >= 0; ok_va = dw_va >= 0
    out["train_bacc"] = float("nan")
    out["val_bacc"]   = float("nan")
    out["overfit_gap"] = float("nan")
    if ok_tr.sum() >= 50 and ok_va.sum() >= 20 and len(np.unique(dw_tr[ok_tr])) >= 2:
        try:
            clf = LogisticRegression(max_iter=500, class_weight="balanced",
                                     random_state=seed, n_jobs=1)
            clf.fit(E_tr[ok_tr], dw_tr[ok_tr])
            out["train_bacc"]  = round(float(balanced_accuracy_score(
                                    dw_tr[ok_tr], clf.predict(E_tr[ok_tr]))), 4)
            out["val_bacc"]    = round(float(balanced_accuracy_score(
                                    dw_va[ok_va], clf.predict(E_va[ok_va]))), 4)
            out["overfit_gap"] = round(out["train_bacc"] - out["val_bacc"], 4)
        except Exception:
            pass

    # 4. Ridge NDVI regression (val_r2_ndvi replaces Rajesh's r2_crop)
    out["val_r2_ndvi"] = float("nan")
    fin_tr = ok_tr & np.isfinite(ndvi_tr)
    fin_va = ok_va & np.isfinite(ndvi_va)
    if fin_tr.sum() >= 20 and fin_va.sum() >= 10:
        try:
            ridge = Ridge(alpha=1.0, random_state=seed)
            ridge.fit(E_tr[fin_tr], ndvi_tr[fin_tr])
            out["val_r2_ndvi"] = round(float(ridge.score(E_va[fin_va], ndvi_va[fin_va])), 4)
        except Exception:
            pass

    # 5. Health check and model-selection score
    _t_rank = teacher_base_eff_rank if (teacher_base_eff_rank and teacher_base_eff_rank > 0) else 1.0
    out["health_ok"]  = out["val_eff_rank"] >= min_eff_rank_ratio * _t_rank
    out["health_pen"] = 0.0 if out["health_ok"] else 1.0

    _vb  = out["val_bacc"]   if np.isfinite(out["val_bacc"])    else 0.0
    _vr2 = out["val_r2_ndvi"] if np.isfinite(out["val_r2_ndvi"]) else 0.0
    out["score"] = round(_vb + _vr2 - out["health_pen"], 4)

    return out


@torch.no_grad()
def compute_val_cos_sim(student, teacher, val_loader, device, max_batches=30):
    """
    Compute mean cosine similarity between student(SDP) and teacher(GEE)
    embeddings on validation data — the primary early-stopping signal.

    Fast path (no gradient, no linear probe): runs in ~2–5 seconds.
    Called every epoch so the early-stopping counter always has fresh data.

    Returns:
        float — mean cosine similarity in [−1, 1], target → 1.0
    """
    student.eval()
    teacher.eval()
    sims = []
    for i, batch in enumerate(val_loader):
        if i >= max_batches:
            break
        t_emb = teacher(
            batch["gee_x"].to(device),
            batch["gee_dw"].to(device),
            batch["latlon"].to(device),
            batch["gee_months"].to(device),
            batch["gee_band_mask"].to(device),
        )
        s_emb = student(
            batch["x"].to(device),
            batch["dw"].to(device),
            batch["latlon"].to(device),
            batch["months"].to(device),
            batch["band_mask"].to(device),
        )
        sims.append(F.cosine_similarity(s_emb, t_emb, dim=-1).mean().item())
    student.backbone.train()
    return float(np.mean(sims)) if sims else 0.0


# =============================================================================
# SECTION 2: ARGUMENT PARSING
# =============================================================================
print("="*70)
print("SECTION 2: PARSING ARGUMENTS")
print("="*70)

ap = argparse.ArgumentParser(
    description="GEE→SDP Knowledge Distillation Training",
    formatter_class=argparse.RawDescriptionHelpFormatter,
    epilog="""
Examples:
  python kd_train.py --config configs/kd_sdp.yaml
  python kd_train.py --config configs/kd_sdp.yaml --resume
  python kd_train.py --config configs/kd_sdp.yaml --max-shards 5  # quick smoke test
    """
)
ap.add_argument("--config",     default="configs/kd_sdp.yaml", help="Path to YAML config file")
ap.add_argument("--resume",     action="store_true", help="Resume from last.pt checkpoint")
ap.add_argument("--max-shards", type=int, default=None,
                help="Limit number of NPZ shard pairs loaded (overrides training.max_shards in config; "
                     "default from config: 150)")
ap.add_argument("--epochs",       type=int, default=None,
                help="Override training.epochs from config (e.g. 400 to extend a 100-epoch run)")
ap.add_argument("--no-noise",     action="store_true",
                help="Disable Gaussian noise injection for this run (treats noise as already applied)")
ap.add_argument("--resume-best",  action="store_true",
                help="Resume from best checkpoint (sdp_best_e*.pt) instead of last (sdp_last_e*.pt)")
ap.add_argument("--reset-noise",  action="store_true",
                help="Reset noise trigger so it can fire again even if it already fired before")
ap.add_argument("--patience",     type=int, default=None,
                help="Override early stopping patience (default from config: 15)")
args = ap.parse_args()

print(f"  Config file  : {args.config}")
print(f"  Resume       : {args.resume}")
print(f"  Resume best  : {args.resume_best}")
print(f"  Max shards   : {args.max_shards or '(use training.max_shards from config)'}")
print(f"  Epochs       : {args.epochs or '(from config)'}")
print(f"  Reset noise  : {args.reset_noise}")
print(f"  Patience     : {args.patience or '(from config: 15)'}")
print(f"  No noise    : {args.no_noise}")
print("SECTION 2: ✓ Arguments parsed\n")


# =============================================================================
# SECTION 3: CONFIGURATION LOADING
# =============================================================================
print("="*70)
print("SECTION 3: LOADING CONFIGURATION")
print("="*70)

cfg_path = Path(args.config)
if not cfg_path.exists():
    raise FileNotFoundError(
        f"[ERROR] Config file not found: {args.config}\n"
        f"  Copy configs/kd_sdp.yaml and edit the paths."
    )

with open(cfg_path) as f:
    C = yaml.safe_load(f)

# --- Dual-drive manager (optional — graceful fallback if utils/ not present) ---
try:
    from utils.drives import load_drives as _load_drives
except ImportError:
    def _load_drives(cfg, **kw): return None
_drives = _load_drives(C)
if _drives:
    _drives.check_mounted()
    _drives.print_status()

# Extract commonly used sub-configs
P      = C["paths"]
TR     = C["training"]
OPT    = C["optimizer"]
CKP    = C["checkpointing"]
LOG    = C["logging"]
LSS    = C["loss"]
STU    = C["student"]
LW     = C.get("loss_weights", {"mae": 1.0, "bt": 0.5, "curve": 0.2,
                                 "kd_start": 1.0, "kd_end": 0.1})
SSL_CFG = C.get("ssl_window",  {"lengths": [1, 2, 3, 4, 6, 9, 12],
                                  "weights": [1, 1, 2, 1, 2, 1, 1],
                                  "mask_ratio": 0.75,
                                  "strategy_probs": [0.2, 0.2, 0.2, 0.2, 0.2],
                                  "view_keep_optical": [0.4, 1.0],
                                  "view_keep_radar": [0.5, 1.0],
                                  "p_view_no_dw": 0.5})
NOISE   = C.get("noise_trigger", {"check_epoch": 7,
                                    "eff_rank_min_delta": 0.5,
                                    "noise_scale": 0.02})

GEE_DATA_DIR = C.get("gee", {}).get("out_dir", "data/gee_shards")

# CLI --max-shards wins over config training.max_shards (default 150)
_cfg_max_shards   = TR.get("max_shards", 150)
max_shards_to_use = args.max_shards if args.max_shards is not None else _cfg_max_shards

# CLI --epochs overrides config training.epochs (use this to extend a run)
if args.epochs is not None:
    print(f"  [CLI] Overriding epochs: {TR['epochs']} → {args.epochs}")
    TR["epochs"] = args.epochs

print(f"  teacher_checkpoint : {P['teacher_checkpoint']}")
print(f"  sdp_data_dir       : {P['sdp_data_dir']}")
print(f"  gee_data_dir       : {GEE_DATA_DIR}")
print(f"  run_dir            : {P['run_dir']}")
print(f"  epochs             : {TR['epochs']}")
print(f"  batch_size         : {TR['batch_size']}")
print(f"  loss type (KD)     : {LSS['type']}")
print(f"  student init       : {STU['init']}")
print(f"  loss_weights       : mae={LW['mae']} bt={LW['bt']} curve={LW['curve']} "
      f"kd={LW['kd_start']}→{LW['kd_end']}")
print(f"  window lengths     : {SSL_CFG.get('lengths', 'full')}")
print(f"  window weights     : {SSL_CFG.get('weights', 'uniform')}")
print(f"  mask_ratio         : {SSL_CFG['mask_ratio']}")
print(f"  p_view_no_dw       : {SSL_CFG.get('p_view_no_dw', 0.0)}")
print(f"  noise trigger epoch: {NOISE['check_epoch']}")
print(f"  max_shards (eff.)  : {max_shards_to_use}")
print("SECTION 3: ✓ Configuration loaded\n")


# =============================================================================
# SECTION 4: REPRODUCIBILITY — RANDOM SEED SETUP
# =============================================================================
print("="*70)
print("SECTION 4: SETTING RANDOM SEEDS")
print("="*70)

SEED = TR.get("seed", 42)
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

SSL_RNG = np.random.default_rng(SEED)   # numpy RNG for two-view masking

print(f"  Seed set to {SEED} for: random, numpy, torch, torch.cuda, ssl_rng")
print("SECTION 4: ✓ Seeds fixed — training is reproducible\n")


# =============================================================================
# SECTION 5: DEVICE SELECTION
# =============================================================================
print("="*70)
print("SECTION 5: SELECTING COMPUTE DEVICE")
print("="*70)

device_cfg = TR.get("device", "auto")
if device_cfg == "auto":
    if torch.cuda.is_available():
        DEVICE = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        DEVICE = torch.device("mps")
    else:
        DEVICE = torch.device("cpu")
else:
    DEVICE = torch.device(device_cfg)

print(f"  Requested : {device_cfg}")
print(f"  Resolved  : {DEVICE}")
if DEVICE.type == "cuda":
    print(f"  GPU name  : {torch.cuda.get_device_name(0)}")
    print(f"  VRAM      : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
print("SECTION 5: ✓ Device selected\n")


# =============================================================================
# SECTION 6: OUTPUT DIRECTORY SETUP
# =============================================================================
print("="*70)
print("SECTION 6: SETTING UP OUTPUT DIRECTORY")
print("="*70)

run_dir  = Path(P["run_dir"])
ckpt_dir = run_dir / "checkpoints"
run_dir.mkdir(parents=True, exist_ok=True)
ckpt_dir.mkdir(parents=True, exist_ok=True)

# Save a copy of the config for reproducibility
import shutil
shutil.copy(cfg_path, run_dir / "config.yaml")

print(f"  Run directory        : {run_dir}")
print(f"  Checkpoint directory : {ckpt_dir}")
print(f"  Config backed up to  : {run_dir / 'config.yaml'}")

# Logs directory — lives at <output_root>/logs/ so all runs share one log folder
import datetime as _dt
logs_dir = run_dir.parent.parent / "logs"
logs_dir.mkdir(parents=True, exist_ok=True)

_IST = _dt.timezone(_dt.timedelta(hours=5, minutes=30))
_now_ist = _dt.datetime.now(_IST)
_log_fname = f"kd_train_{_now_ist.strftime('%Y-%m-%d_%H-%M-%S')}_IST.log"
_text_log_path = logs_dir / _log_fname
_text_log = open(_text_log_path, "w")
_text_log.write(f"# KD Training Log — {_now_ist.strftime('%Y-%m-%d %H:%M:%S IST')}\n")
_text_log.write(f"# Config  : {cfg_path}\n")
_text_log.write(f"# Run dir : {run_dir}\n")
_text_log.write(f"# Max shards: {max_shards_to_use}\n")
_text_log.write(f"# {'─'*64}\n\n")
_text_log.flush()

print(f"  Logs directory       : {logs_dir}")
print(f"  Epoch log file       : {_text_log_path.name}")
print("SECTION 6: ✓ Output directories ready\n")


# =============================================================================
# SECTION 6b: DOWNLOAD TEACHER WEIGHTS FROM MLFLOW
# =============================================================================
print("="*70)
print("SECTION 6b: DOWNLOADING TEACHER WEIGHTS FROM MLFLOW")
print("="*70)

import os as _os
import glob as _glob

_MLFLOW_TRACKING_URI   = "https://artifacts.vassarlabs.com/api/v4/projects/60/ml/mlflow"
_MLFLOW_TRACKING_TOKEN = "glpat-9h-ACY6z1BVNdmBINO8NLG86MQp1OmYH.01.0w0fl8wtn"
_MLFLOW_MODEL_NAME     = "Embeddings"
_MLFLOW_MODEL_VERSION  = "1.0.1"

_teacher_ckpt_path    = Path(P["teacher_checkpoint"])
_mlflow_download_dir  = None   # set below; used for cleanup in SECTION 14

if _teacher_ckpt_path.exists():
    # Weights already on disk — skip MLflow download entirely.
    print(f"  Weights found at {_teacher_ckpt_path} — skipping MLflow download.")
else:
    try:
        import mlflow as _mlflow

        # GitLab MLflow uses Bearer token — only set MLFLOW_TRACKING_TOKEN.
        # Setting USERNAME/PASSWORD alongside it causes Basic auth to override Bearer.
        _os.environ["MLFLOW_TRACKING_TOKEN"] = _MLFLOW_TRACKING_TOKEN
        _mlflow.set_tracking_uri(_MLFLOW_TRACKING_URI)

        print(f"  MLflow URI     : {_MLFLOW_TRACKING_URI}")
        print(f"  Model          : {_MLFLOW_MODEL_NAME}  version {_MLFLOW_MODEL_VERSION}")
        print(f"  Target path    : {_teacher_ckpt_path}")

        _teacher_ckpt_path.parent.mkdir(parents=True, exist_ok=True)

        # Use models:/<name>/<version> URI — _mv.source gives a GitLab URL
        # that MLflow's HTTP artifact repo cannot parse (ValueError: not enough values).
        _dl_dir = _mlflow.artifacts.download_artifacts(
            artifact_uri=f"models:/{_MLFLOW_MODEL_NAME}/{_MLFLOW_MODEL_VERSION}",
            dst_path=str(_teacher_ckpt_path.parent),
        )
        print(f"  Downloaded to  : {_dl_dir}")
        _mlflow_download_dir = _dl_dir

        # Find best.pt in the downloaded directory
        _dl_path = Path(_dl_dir)
        _candidates = list(_dl_path.rglob("best.pt")) if _dl_path.is_dir() else []
        if not _candidates:
            # fallback: any .pt file
            _candidates = list(_dl_path.rglob("*.pt")) if _dl_path.is_dir() else []
            if _dl_path.is_file() and _dl_path.suffix == ".pt":
                _candidates = [_dl_path]
        if not _candidates:
            raise FileNotFoundError(f"best.pt not found in MLflow artifacts at {_dl_dir}")
        _src_pt = _candidates[0]

        if Path(_src_pt).resolve() != _teacher_ckpt_path.resolve():
            shutil.copy2(_src_pt, _teacher_ckpt_path)
            print(f"  Copied {Path(_src_pt).name}  →  {_teacher_ckpt_path}")
        else:
            print(f"  Weights already at target path — no copy needed.")

    except ImportError:
        raise ImportError("[ERROR] mlflow not found. Run: pip install mlflow")
    except Exception as _e:
        raise RuntimeError(
            f"[ERROR] MLflow download failed:\n  {_e}\n"
            f"  Place weights manually at: {_teacher_ckpt_path}\n"
            f"  Then re-run kd_train.py (MLflow download is skipped if file exists)."
        )

print("SECTION 6b: ✓ Teacher weights ready\n")


# =============================================================================
# SECTION 7: TEACHER MODEL — LOAD AND FREEZE
# =============================================================================
print("="*70)
print("SECTION 7: LOADING TEACHER MODEL (FROZEN)")
print("="*70)

teacher = TeacherModel(
    checkpoint_path=P["teacher_checkpoint"],
    device=str(DEVICE),
    max_sequence_length=TR.get("max_sequence_length", 36),
)

# Verify teacher is frozen
trainable_teacher = sum(1 for p in teacher.parameters() if p.requires_grad)
if trainable_teacher > 0:
    raise RuntimeError(
        f"[ERROR] Teacher has {trainable_teacher} trainable parameters! "
        f"This should be 0. Check teacher_model.py."
    )
print(f"  Teacher trainable parameters: {trainable_teacher} (expected 0) ✓")
print("SECTION 7: ✓ Teacher loaded, frozen, eval mode\n")


# =============================================================================
# SECTION 8: STUDENT MODEL — INITIALIZE
# =============================================================================
print("="*70)
print("SECTION 8: SETTING UP STUDENT MODEL (TRAINABLE)")
print("="*70)

student_init = STU.get("init", "teacher")
teacher_ckpt_for_student = (
    P["teacher_checkpoint"] if student_init == "teacher" else None
)

student = StudentModel(
    teacher_checkpoint=teacher_ckpt_for_student,
    device=str(DEVICE),
    max_sequence_length=TR.get("max_sequence_length", 36),
)

print(f"  Initialization strategy: '{student_init}'")
if student_init == "teacher":
    print(f"  → Student starts with teacher weights (warm start)")
    print(f"  → Initial KD loss will be near-zero but non-zero because")
    print(f"    SDP and GEE preprocessing produce different pixel values")
    print(f"    for the same geographic area.")
else:
    print(f"  → Student starts with Xavier random weights")
    print(f"  → Initial KD loss will be large → fast early convergence")

trainable_student = sum(p.numel() for p in student.parameters() if p.requires_grad)
print(f"  Student trainable parameters: {trainable_student:,}")
print("SECTION 8: ✓ Student ready, all learned parameters trainable\n")


# =============================================================================
# SECTION 8b: SSL HEADS — PROJECTOR + CURVEHEAD
# =============================================================================
print("="*70)
print("SECTION 8b: INITIALIZING SSL HEADS (Projector + CurveHead)")
print("="*70)

projector  = Projector(d=128, h=512).to(DEVICE)
curve_head = CurveHead(d=128).to(DEVICE)
projector.train()
curve_head.train()

print(f"  Projector  : Linear(128->512)->BN->ReLU->Linear->BN->ReLU->Linear")
print(f"  CurveHead  : Linear(129->256)->GELU->Linear(256->36) -> (B,12,3)")
proj_params  = sum(p.numel() for p in projector.parameters())
curve_params = sum(p.numel() for p in curve_head.parameters())
print(f"  Projector  parameters: {proj_params:,}")
print(f"  CurveHead  parameters: {curve_params:,}")
print("SECTION 8b: ✓ SSL heads ready\n")


# =============================================================================
# SECTION 9: DATA LOADING — AUTO-COMPILE ZARR STORE + BUILD DATALOADERS
# =============================================================================
print("="*70)
print("SECTION 9: LOADING PAIRED SDP + GEE TRAINING DATA")
print("="*70)

# ---------------------------------------------------------------------------
# 70/30 shard-level split (spatially independent).
# Entire 64×64 shards go to either train or val — never split across the
# boundary — so spatially adjacent pixels don't leak between splits.
# ---------------------------------------------------------------------------
all_stems = scan_matched_stems(P["sdp_data_dir"], GEE_DATA_DIR,
                                max_shards=max_shards_to_use,
                                drives=_drives)
if len(all_stems) == 0:
    raise FileNotFoundError(
        f"[ERROR] No matched SDP/GEE shard pairs found.\n"
        f"  SDP: {P['sdp_data_dir']}\n  GEE: {GEE_DATA_DIR}"
    )

# --- Per-district shard count ---
_sdp_root = Path(P["sdp_data_dir"])
_stem_set = set(all_stems)
_district_counts: dict = {}
for _p in sorted(_sdp_root.glob("*/sdp_shards/**/*.npz")):
    if _p.stem in _stem_set:
        _dist = _p.parts[len(_sdp_root.parts)]   # first wildcard = district name
        _district_counts[_dist] = _district_counts.get(_dist, 0) + 1

_split_rng = random.Random(SEED)
_split_rng.shuffle(all_stems)
n_train_shards = max(1, int(len(all_stems) * 0.70))
train_stems    = set(all_stems[:n_train_shards])
val_stems      = set(all_stems[n_train_shards:])

print(f"  Max shards (config/CLI) : {max_shards_to_use}")
print(f"  Matched shard pairs     : {len(all_stems)}")
print(f"  Shards per district     :")
for _dist, _cnt in sorted(_district_counts.items()):
    print(f"    {_dist:<30s}: {_cnt:>4d} shards")
print(f"  Train shards (70%)      : {len(train_stems)}")
print(f"  Val   shards (30%)      : {len(val_stems)}")

# ---------------------------------------------------------------------------
# Zarr path from config (paths.zarr_path).  If set and zarr is installed,
# auto-compile any new shards and use ZarrPairedDataset.
# Falls back to PairedPixelDataset (NPZ) when zarr is not configured or not
# installed — no user action needed in either case.
# ---------------------------------------------------------------------------
_zarr_path_str = P.get("zarr_path", "").strip()
_use_zarr      = bool(_zarr_path_str) and _ZARR_OK

if _use_zarr:
    print(f"\n  Zarr store : {_zarr_path_str}")
    print(f"  Auto-compiling new shards (skips already-compiled ones) ...")
    _store_ok = ensure_zarr_store(
        _zarr_path_str, P["sdp_data_dir"], GEE_DATA_DIR,
        all_stems, verbose=True,
    )
    if not _store_ok:
        print("  [WARN] Zarr compilation failed — falling back to NPZ (PairedPixelDataset)")
        _use_zarr = False

if _use_zarr:
    _nw = TR.get("num_workers", 4)
    _disable_era5 = TR.get("disable_era5", False)
    _disable_s2   = TR.get("disable_s2",   False)
    print(f"\n  Building TRAIN ZarrPairedDataset ({len(train_stems)} shards) ...")
    train_dataset = ZarrPairedDataset(_zarr_path_str, stems=list(train_stems), verbose=True,
                                      disable_era5=_disable_era5, disable_s2=_disable_s2)
    print(f"  Building VAL   ZarrPairedDataset ({len(val_stems)} shards) ...")
    val_dataset   = ZarrPairedDataset(_zarr_path_str, stems=list(val_stems),   verbose=False,
                                      disable_era5=_disable_era5, disable_s2=_disable_s2)
    print(f"  DataLoader num_workers : {_nw}  (Zarr DirectoryStore is concurrent-read safe)")
else:
    _nw = TR.get("num_workers", 0)
    if not _zarr_path_str:
        print(f"\n  paths.zarr_path not set — using PairedPixelDataset (NPZ).")
        print(f"  TIP: add paths.zarr_path to {args.config} for faster startup + "
              f"multi-worker loading.")
    elif not _ZARR_OK:
        print(f"\n  zarr not installed — using PairedPixelDataset (NPZ).")
        print(f"  TIP: pip install zarr numcodecs")
    print(f"\n  Loading TRAIN PairedPixelDataset ({len(train_stems)} shards) ...")
    _disable_era5 = TR.get("disable_era5", False)
    _disable_s2   = TR.get("disable_s2",   False)
    train_dataset = PairedPixelDataset(
        sdp_dir=P["sdp_data_dir"], gee_dir=GEE_DATA_DIR,
        include_stems=train_stems, verbose=True,
        disable_era5=_disable_era5, disable_s2=_disable_s2,
        drives=_drives,
    )
    print(f"  Loading VAL   PairedPixelDataset ({len(val_stems)} shards) ...")
    val_dataset = PairedPixelDataset(
        sdp_dir=P["sdp_data_dir"], gee_dir=GEE_DATA_DIR,
        include_stems=val_stems, verbose=True,
        disable_era5=_disable_era5, disable_s2=_disable_s2,
        drives=_drives,
    )

_bs = TR["batch_size"]
_pm = (DEVICE.type == "cuda") and (_nw > 0)

train_loader = DataLoader(
    train_dataset, batch_size=_bs, shuffle=True,
    num_workers=_nw, collate_fn=paired_collate_fn,
    pin_memory=_pm, drop_last=True,
    persistent_workers=(_nw > 0),
)
val_loader = DataLoader(
    val_dataset, batch_size=_bs, shuffle=False,
    num_workers=_nw, collate_fn=paired_collate_fn,
    pin_memory=_pm, drop_last=False,
    persistent_workers=(_nw > 0),
)

_backend = "Zarr (LZ4-Blosc)" if _use_zarr else "NPZ (zlib)"
print(f"\n  Backend                 : {_backend}")
print(f"  Train pixels            : {len(train_dataset):,}")
print(f"  Val   pixels            : {len(val_dataset):,}")
print(f"  Train batches / epoch   : {len(train_loader)}")
print(f"  Val   batches           : {len(val_loader)}")
print(f"  Batch size              : {_bs}   Num workers: {_nw}")
print("SECTION 9: ✓ DataLoaders ready (70% train / 30% val at shard level)\n")


# =============================================================================
# SECTION 10: OPTIMIZER AND SCHEDULER SETUP
# =============================================================================
print("="*70)
print("SECTION 10: OPTIMIZER AND SCHEDULER SETUP")
print("="*70)

optimizer = torch.optim.AdamW(
    list(student.parameters()) +
    list(projector.parameters()) +
    list(curve_head.parameters()),
    lr=OPT["lr"],
    weight_decay=OPT.get("weight_decay", 0.05),
    betas=tuple(OPT.get("betas", [0.9, 0.95])),
)

total_steps   = TR["epochs"] * len(train_loader)
warmup_steps  = max(1, int(TR.get("warmup_frac", 0.05) * total_steps))
CLIP_GRAD     = OPT.get("clip_grad_norm", 1.0)

print(f"  Optimizer     : AdamW")
print(f"  Learning rate : {OPT['lr']}")
print(f"  Weight decay  : {OPT.get('weight_decay', 0.05)}")
print(f"  Betas         : {OPT.get('betas', [0.9, 0.95])}")
print(f"  Grad clip     : {CLIP_GRAD}")
print(f"  Warmup steps  : {warmup_steps}")
print(f"  Total steps   : {total_steps}")
print("SECTION 10: ✓ Optimizer configured\n")


# =============================================================================
# SECTION 11: LOSS FUNCTION
# =============================================================================
print("="*70)
print("SECTION 11: LOSS FUNCTION SETUP")
print("="*70)

kd_loss_fn = KDLoss(
    loss_type=LSS.get("type", "cosine"),
    cosine_weight=LSS.get("cosine_weight", 1.0),
    mse_weight=LSS.get("mse_weight", 0.0),
)
print(f"  Loss 1 (KD)    : {kd_loss_fn.name()}  weight {LW['kd_start']}→{LW['kd_end']} (cosine decay)")
print(f"  Loss 2 (MAE)   : MSE on hidden bands + CE on hidden DW  weight {LW['mae']}")
print(f"  Loss 3 (BT)    : Barlow Twins cross-correlation          weight {LW['bt']}")
print(f"  Loss 4 (Curve) : Smooth-L1 on monthly NDVI/VV/VH        weight {LW['curve']}")
print(f"  Combined       : {LW['mae']}*l_mae + {LW['bt']}*l_bt + "
      f"{LW['curve']}*l_curve + kd_w*l_kd")
print("SECTION 11: ✓ Loss functions ready\n")


# =============================================================================
# SECTION 12: RESUME FROM CHECKPOINT (if --resume)
# =============================================================================
print("="*70)
print("SECTION 12: RESUME CHECK")
print("="*70)

start_epoch = 0
best_loss   = float("inf")
global_step = 0
_resume_ck  = None   # holds the loaded checkpoint dict for noise/early-stop restore

# Find the checkpoint to resume from
if args.resume_best:
    _best_candidates = sorted(ckpt_dir.glob("sdp_best_e*.pt"))
    last_ckpt = _best_candidates[-1] if _best_candidates else None
    print(f"  --resume-best: looking for sdp_best_e*.pt → {last_ckpt or 'not found'}")
else:
    _last_candidates = sorted(ckpt_dir.glob("sdp_last_e*.pt"))
    last_ckpt = _last_candidates[-1] if _last_candidates else None

if (args.resume or args.resume_best) and last_ckpt is not None:
    print(f"  Resuming from: {last_ckpt}")
    ck = torch.load(last_ckpt, map_location="cpu", weights_only=False)
    student.encoder.load_state_dict(ck["student"])
    if "student_decoder" in ck:
        student.decoder.load_state_dict(ck["student_decoder"])
    if "projector" in ck:
        projector.load_state_dict(ck["projector"])
    if "curve_head" in ck:
        curve_head.load_state_dict(ck["curve_head"])
    optimizer.load_state_dict(ck["optimizer"])
    start_epoch = ck["epoch"] + 1
    best_loss   = ck.get("best_loss", float("inf"))
    global_step = ck.get("global_step", 0)
    _resume_ck  = ck
    print(f"  Resumed from epoch {ck['epoch']}, best_loss={best_loss:.6f}")
    print(f"  Continuing from epoch {start_epoch}")
elif args.resume or args.resume_best:
    print(f"  --resume/--resume-best set but no checkpoint found in {ckpt_dir}")
    print(f"  Starting fresh from epoch 0")
else:
    print(f"  Fresh training start (no --resume)")

print("SECTION 12: ✓ Resume check complete\n")


# =============================================================================
# SECTION 12b: TEACHER BASELINE EVALUATION
# =============================================================================
print("="*70)
print("SECTION 12b: TEACHER BASELINE EVALUATION")
print("  Running the frozen GEE teacher over the training data ONCE,")
print("  before any training starts. These are the scores the student must beat.")
print("="*70)

eval_every      = LOG.get("eval_every", 5)
eval_max_pixels = LOG.get("eval_max_pixels", 5000)
print(f"  Student eval cadence : every {eval_every} epochs  (logging.eval_every)")
print(f"  Max pixels per eval  : {eval_max_pixels}  (logging.eval_max_pixels)")

if eval_every > 0:
    t_eval = time.time()
    # Use val_loader for baseline — this is the data the model never trains on,
    # so it gives the true "starting point" eff_rank/bacc for comparison.
    base_eval = evaluate_encoder(teacher, val_loader, DEVICE, max_pixels=eval_max_pixels, use_gee=True)
    print(f"\n  ── Teacher Baseline (on VAL data) ────────────────────")
    print(f"     n_pixels  : {base_eval['n_pixels']:,}")
    print(f"     eff_rank  : {base_eval['eff_rank']}  "
          f"(out of 128 — higher = more dimensions used)")
    print(f"     bacc      : {base_eval['bacc']}  "
          f"(DW-class 5-NN, range [0,1] — higher = better clustering)")
    print(f"     eta2      : {base_eval['eta2']}  "
          f"(DW-class variance fraction — higher = class more predictive)")
    print(f"     mean_norm : {base_eval['mean_norm']}")
    print(f"     eval time : {time.time() - t_eval:.1f}s")
    print(f"  ──────────────────────────────────────────────────────")
    print(f"  The student must meet or exceed these numbers after training.")

    base_eval_path = run_dir / "base_eval.json"
    with open(base_eval_path, "w") as _bf:
        json.dump({"teacher_baseline": base_eval}, _bf, indent=2)
    print(f"  Baseline saved to: {base_eval_path}")
else:
    base_eval = {}
    print("  Skipping (eval_every=0). Set logging.eval_every > 0 to enable.")

print("SECTION 12b: ✓ Teacher baseline captured\n")


# =============================================================================
# SECTION 13: TRAINING LOOP
# =============================================================================
print("="*70)
print("SECTION 13: STARTING TRAINING LOOP")
print("="*70)
print(f"  Epochs         : {start_epoch} → {TR['epochs']-1}")
print(f"  Steps / epoch  : {len(train_loader)}")
print(f"  Total steps    : {total_steps}")
print(f"  Losses         : MAE + Barlow Twins + Curve + KD")
print(f"  Noise trigger  : epoch >= {NOISE['check_epoch']}, "
      f"min eff_rank delta = {NOISE['eff_rank_min_delta']}")
print()

# Noise trigger state — restore from checkpoint when resuming
_noise_applied      = _resume_ck.get("noise_applied", False) if _resume_ck else False
_no_noise_requested = args.no_noise   # user explicitly asked to block noise this run
if args.reset_noise:
    _noise_applied = False  # allow noise to fire again even if it already fired before
    print("  [--reset-noise] Noise trigger reset → can fire again this run")
elif _no_noise_requested:
    _noise_applied = True   # treat as already done → trigger never fires this run
_last_eval_eff_rank = None

# ---------------------------------------------------------------------------
# Validation tracking — the ONLY metrics used for model selection and
# early stopping. Training loss is logged but NOT used for either.
#
#   val_cos_sim  — computed every epoch (fast: ~2-5s on val_loader)
#                  primary early-stopping signal
#   val_bacc     — computed every eval_every epochs (slower: runs 5-NN probe)
#                  primary model-selection signal (save best.pt)
#
# Why not use training loss?
#   The model could drive training loss to zero by memorising training pixels.
#   val_cos_sim on held-out shards catches that: if training loss keeps
#   dropping but val_cos_sim stops improving, the model is overfitting.
# ---------------------------------------------------------------------------
best_val_cos_sim      = -1.0  # tracks best val cosine similarity seen (early stopping)
best_checkpoint_score = -1.0  # tracks best checkpoint score: val_cos + val_r2_ndvi - overfit_pen
no_improve_count = 0 if args.resume_best else (
    _resume_ck.get("no_improve_count", 0) if _resume_ck else 0
)
# Restore val tracking from checkpoint if resuming
if _resume_ck:
    best_val_cos_sim      = _resume_ck.get("best_val_cos_sim", -1.0)
    # support old checkpoints that stored best_val_bacc instead
    best_checkpoint_score = _resume_ck.get("best_checkpoint_score",
                            _resume_ck.get("best_val_bacc", -1.0))

_es_patience = args.patience if args.patience is not None else TR.get("early_stop_patience", 15)
print(f"  Early stopping patience : {_es_patience} epochs (on val_cos_sim)")
print(f"  Model selection         : save best.pt when (val_cos + val_r2_ndvi - overfit_pen) improves")

log_file = open(run_dir / "train_log.jsonl", "a")

for epoch in range(start_epoch, TR["epochs"]):

    # ----- Epoch header -----
    print(f"\n{'─'*70}")
    print(f"EPOCH {epoch:04d} / {TR['epochs']-1:04d}  |  "
          f"best_score={best_checkpoint_score:.4f}  best_val_cos={best_val_cos_sim:.4f}  "
          f"lr={optimizer.param_groups[0]['lr']:.2e}")
    print(f"{'─'*70}")

    student.backbone.train()
    projector.train()
    curve_head.train()
    t0             = time.time()
    epoch_losses   = []
    epoch_cos_sim  = []
    epoch_mae_vals = []
    epoch_bt_vals  = []
    epoch_cv_vals  = []

    # KD weight: cosine decay from kd_start to kd_end
    kd_progress = epoch / max(1, TR["epochs"] - 1)
    kd_w = LW["kd_end"] + 0.5 * (LW["kd_start"] - LW["kd_end"]) * (
        1.0 + math.cos(math.pi * kd_progress)
    )

    for batch_idx, batch in enumerate(train_loader):

        # ----- Learning rate schedule (cosine with warmup) -----
        step = global_step
        if step < warmup_steps:
            lr_scale = (step + 1) / warmup_steps
        else:
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            lr_scale = 0.5 * (1.0 + math.cos(math.pi * progress))
        for g in optimizer.param_groups:
            g["lr"] = OPT["lr"] * lr_scale

        # ----- Build two-view SSL batch from the standard SDP batch -----
        # make_two_view_batch samples a random window length (cfg.lengths),
        # slices both SDP and GEE sides to that window, and applies
        # optical/radar dropout + independent DW blanking (p_view_no_dw).
        ssl = make_two_view_batch(batch, SSL_CFG, SSL_RNG)

        # ----- Move all tensors to device -----
        latlon     = ssl["latlon"].to(DEVICE)          # (B, 2)
        months     = ssl["months"].to(DEVICE)          # (B, L*3)  SDP, windowed

        full_x     = ssl["full_x"].to(DEVICE)          # (B, L*3, 17)  SDP windowed
        full_bm    = ssl["full_band_mask"].to(DEVICE)  # (B, L*3, 17)  SDP windowed
        full_dw    = ssl["full_dw"].to(DEVICE)         # (B, L*3)      SDP windowed

        # GEE tensors for teacher — windowed to same L months as SDP above
        # (make_two_view_batch slices gee_x/gee_dw/gee_band_mask/gee_months
        #  with identical per-pixel start indices so KD compares matched windows)
        gee_x      = ssl["gee_x"].to(DEVICE)           # (B, L*3, 17)
        gee_bm     = ssl["gee_band_mask"].to(DEVICE)   # (B, L*3, 17)
        gee_dw     = ssl["gee_dw"].to(DEVICE)          # (B, L*3)
        gee_months = ssl["gee_months"].to(DEVICE)      # (B, L*3) actual GEE DOY

        a_x        = ssl["a_x"].to(DEVICE)
        a_bm       = ssl["a_band_mask"].to(DEVICE)
        a_dw       = ssl["a_dw"].to(DEVICE)
        a_mae_tok  = ssl["a_mae_tok"]                  # numpy (B,T,10) — stays CPU

        b_x        = ssl["b_x"].to(DEVICE)
        b_bm       = ssl["b_band_mask"].to(DEVICE)
        b_dw       = ssl["b_dw"].to(DEVICE)
        b_mae_tok  = ssl["b_mae_tok"]                  # numpy (B,T,10)

        curves     = ssl["curves"].to(DEVICE)          # (B, 12, 3)
        ctx        = ssl["ctx"].to(DEVICE)             # (B, 1)

        # =================================================================
        # LOSS 1 — KD: teacher embedding vs student embedding (full seq)
        # Teacher is frozen; receives GEE-preprocessed data for the same pixels.
        # Student receives SDP-preprocessed data. This is the domain gap the KD
        # loss bridges: student learns to embed SDP data like the teacher embeds GEE.
        # =================================================================
        with torch.no_grad():
            teacher_emb = teacher(gee_x, gee_dw, latlon, gee_months, gee_bm)  # (B,128)

        # Student full-sequence embedding (for KD + Curve)
        student_emb = student(full_x, full_dw, latlon, months, full_bm)      # (B,128)
        l_kd = kd_loss_fn(student_emb, teacher_emb)

        # =================================================================
        # LOSS 2 — MAE: reconstruct hidden tokens from view A and view B
        # Uses encode() (returns tokens) + decoder (predicts bands)
        # =================================================================
        pooled_a, tokens_a, keep_a = student.encoder.encode(
            a_x, a_dw, latlon, months, a_bm
        )
        pred_a, dw_logits_a = student.decoder(tokens_a, keep_a, months)

        pooled_b, tokens_b, keep_b = student.encoder.encode(
            b_x, b_dw, latlon, months, b_bm
        )
        pred_b, dw_logits_b = student.decoder(tokens_b, keep_b, months)

        l_mae_a, _, _ = mae_loss(pred_a, dw_logits_a,
                                  full_x, full_bm, full_dw, a_mae_tok)
        l_mae_b, _, _ = mae_loss(pred_b, dw_logits_b,
                                  full_x, full_bm, full_dw, b_mae_tok)
        l_mae = 0.5 * (l_mae_a + l_mae_b)

        # =================================================================
        # LOSS 3 — Barlow Twins: projections of view A and B embeddings
        # Prevents embedding collapse, keeps all 128 dims useful.
        # =================================================================
        za = projector(pooled_a)
        zb = projector(pooled_b)
        l_bt = barlow_twins(za, zb)

        # =================================================================
        # LOSS 4 — Curve: predict monthly NDVI/VV/VH from full embedding
        # Keeps phenology (crop growth cycle) information in the embedding.
        # =================================================================
        pred_curves = curve_head(student_emb, ctx)
        l_curve = curve_loss(pred_curves, curves)

        # =================================================================
        # COMBINED LOSS
        # loss = 1.0*l_mae + 0.5*l_bt + 0.2*l_curve + kd_w*l_kd
        # =================================================================
        loss = (LW["mae"]   * l_mae   +
                LW["bt"]    * l_bt    +
                LW["curve"] * l_curve +
                kd_w        * l_kd)

        # ----- Backpropagate through student + projector + curve_head -----
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            list(student.parameters()) +
            list(projector.parameters()) +
            list(curve_head.parameters()),
            CLIP_GRAD,
        )
        optimizer.step()

        # ----- Track metrics -----
        loss_val = float(loss.detach())
        epoch_losses.append(loss_val)
        cos_sim = float(
            F.cosine_similarity(student_emb.detach(), teacher_emb.detach(), dim=-1).mean()
        )
        epoch_cos_sim.append(cos_sim)
        epoch_mae_vals.append(float(l_mae.detach()))
        epoch_bt_vals.append(float(l_bt.detach()))
        epoch_cv_vals.append(float(l_curve.detach()))
        global_step += 1

        # ----- Per-batch logging -----
        if batch_idx % LOG.get("print_every", 20) == 0:
            print(f"  ep={epoch:04d} | batch={batch_idx:04d}/{len(train_loader)-1:04d} | "
                  f"loss={loss_val:.5f} "
                  f"(mae={float(l_mae.detach()):.4f} bt={float(l_bt.detach()):.4f} "
                  f"cv={float(l_curve.detach()):.4f} kd={float(l_kd.detach()):.4f}) | "
                  f"cos={cos_sim:.4f} kd_w={kd_w:.3f} "
                  f"lr={optimizer.param_groups[0]['lr']:.2e} gn={float(grad_norm):.3f}")

    # ----- Epoch summary -----
    epoch_loss    = float(np.mean(epoch_losses))
    epoch_cos_avg = float(np.mean(epoch_cos_sim))
    elapsed       = time.time() - t0

    # ------------------------------------------------------------------
    # Validation cosine similarity — computed every epoch on the held-out
    # val shards. This is the early-stopping signal.
    # Fast path: no gradient, no probe, just feed val batches through
    # student and teacher and compute mean cosine similarity.
    # ------------------------------------------------------------------
    val_cos = compute_val_cos_sim(student, teacher, val_loader, DEVICE)
    # Restore train mode after eval
    student.backbone.train(); projector.train(); curve_head.train()

    val_cos_improved = val_cos > best_val_cos_sim
    if val_cos_improved:
        best_val_cos_sim = val_cos
        no_improve_count = 0
    else:
        no_improve_count += 1

    # is_best is set to True only when val_bacc improves (checked every
    # eval_every epochs below). On non-eval epochs it stays False.
    is_best = False

    print(f"\n  ── Epoch {epoch:04d} Summary ──")
    print(f"     Train loss     : {epoch_loss:.6f}  (reference only)")
    print(f"     Train cos_sim  : {epoch_cos_avg:.4f}  (on TRAIN pixels)")
    print(f"     Val  cos_sim   : {val_cos:.4f}  {'← improved' if val_cos_improved else f'(no improve {no_improve_count}/{_es_patience})'}")
    print(f"     Best val_cos   : {best_val_cos_sim:.4f}")
    print(f"     Mean MAE       : {float(np.mean(epoch_mae_vals)):.5f}")
    print(f"     Mean BT        : {float(np.mean(epoch_bt_vals)):.5f}")
    print(f"     Mean Curve     : {float(np.mean(epoch_cv_vals)):.5f}")
    print(f"     KD weight      : {kd_w:.3f}")
    print(f"     Elapsed        : {elapsed:.1f}s")
    print(f"     Global step    : {global_step}")

    # ----- Per-epoch encoder quality evaluation (Rajesh-style frozen probe) -----
    # Runs every eval_every epochs (slower — fits LogisticRegression + Ridge).
    # Replaces the old dual evaluate_encoder calls:
    #   - LogisticRegression linear probe fitted on TRAIN, evaluated on VAL
    #   - Ridge NDVI regression fitted on TRAIN, scored on VAL
    #   - score = val_bacc + val_r2_ndvi − health_penalty  (Rajesh's formula)
    #   - Explicit overfitting gap = train_bacc − val_bacc
    probe = None
    if eval_every > 0 and (epoch + 1) % eval_every == 0:
        print(f"\n  ── Frozen Probe Eval (epoch {epoch}) ─────────────────")
        _t0_probe = time.time()
        probe = evaluate_frozen_probe(
            student, train_loader, val_loader, DEVICE,
            n_train=eval_max_pixels,
            n_val=max(1000, eval_max_pixels // 2),
            teacher_base_eff_rank=base_eval.get("eff_rank"),
        )
        # Restore train mode (evaluate_frozen_probe already does backbone, but
        # projector and curve_head also need train() after any eval path)
        projector.train(); curve_head.train()

        _overfit_pen    = max(0.0, (probe.get("overfit_gap") or 0.0) - 0.15) * 0.5
        _new_ckpt_score = val_cos + (probe.get("val_r2_ndvi") or 0.0) - _overfit_pen
        probe["score"]  = round(_new_ckpt_score, 4)   # override old val_bacc+val_r2_ndvi formula
        is_best = _new_ckpt_score > best_checkpoint_score
        if is_best:
            best_checkpoint_score = _new_ckpt_score

        def _cmp(v, b):
            if v is None or b is None or not np.isfinite(float(v if v is not None else float("nan"))):
                return str(v)
            arr = "▲" if v > b else ("▼" if v < b else "=")
            return f"{v}  {arr}  (baseline: {b})"

        b = base_eval
        print(f"  TRAIN eff_rank  : {_cmp(probe['train_eff_rank'],  b.get('eff_rank'))}")
        print(f"  TRAIN bacc      : {probe['train_bacc']}  (probe on training pixels)")
        print(f"  TRAIN eta2      : {_cmp(probe['train_eta2'],      b.get('eta2'))}")
        print(f"  VAL   eff_rank  : {_cmp(probe['val_eff_rank'],    b.get('eff_rank'))}")
        print(f"  VAL   bacc      : {_cmp(probe['val_bacc'],        b.get('bacc'))}")
        print(f"  VAL   eta2      : {_cmp(probe['val_eta2'],        b.get('eta2'))}")
        print(f"  VAL   r2_ndvi   : {probe['val_r2_ndvi']}  (Ridge, NDVI band 16)")
        print(f"  Overfit gap     : {probe['overfit_gap']}  "
              f"{'⚠ OVERFIT (>0.1)' if (probe['overfit_gap'] or 0) > 0.1 else '✓ OK'}")
        print(f"  Health          : {'OK' if probe['health_ok'] else '⚠ PENALTY -1.0'}  "
              f"(val_eff_rank={probe['val_eff_rank']} >= "
              f"{0.70 * (base_eval.get('eff_rank') or 1):.1f}?)")
        print(f"  Score (new)     : {_new_ckpt_score:.4f}  "
              f"(val_cos + val_r2_ndvi − overfit_pen)  {'← BEST MODEL' if is_best else ''}")
        print(f"  Best score      : {best_checkpoint_score:.4f}")
        print(f"  Probe time      : {time.time() - _t0_probe:.1f}s")
        print(f"  ──────────────────────────────────────────────────────")

        # ------------------------------------------------------------------
        # Gaussian noise trigger: stagnating val eff_rank → inject noise.
        # Applied ONCE only.
        # ------------------------------------------------------------------
        cur_rank = probe["val_eff_rank"]
        if (not _noise_applied
                and epoch >= NOISE["check_epoch"]
                and _last_eval_eff_rank is not None):
            delta = cur_rank - _last_eval_eff_rank
            if delta < NOISE["eff_rank_min_delta"]:
                print(f"\n  !! NOISE TRIGGER !! val eff_rank delta={delta:.3f} < "
                      f"{NOISE['eff_rank_min_delta']}")
                print(f"     Applying Gaussian weight perturbation "
                      f"(noise_scale={NOISE['noise_scale']}) ...")
                student.perturb_weights(noise_scale=NOISE["noise_scale"])
                _noise_applied = True
                print(f"     Noise applied. Will not apply again this run.")
        _last_eval_eff_rank = cur_rank

    # ----- Write JSON log -----
    log_record = {
        "epoch":          epoch,
        "train_loss":     epoch_loss,
        "train_cos_sim":  epoch_cos_avg,
        "val_cos_sim":    round(val_cos, 5),
        "best_val_cos":   round(best_val_cos_sim, 5),
        "mae_mean":       float(np.mean(epoch_mae_vals)),
        "bt_mean":        float(np.mean(epoch_bt_vals)),
        "curve_mean":     float(np.mean(epoch_cv_vals)),
        "kd_weight":      round(kd_w, 4),
        "lr":             optimizer.param_groups[0]["lr"],
        "elapsed_s":      round(elapsed, 1),
        "global_step":    global_step,
        "is_best":        is_best,
        "noise_applied":  _noise_applied,
        "no_improve_count": no_improve_count,
    }
    if probe is not None:
        log_record["probe"] = probe               # full frozen-probe dict (train+val)
    log_file.write(json.dumps(log_record) + "\n")
    log_file.flush()

    # Per-epoch human-readable text log (IST-timestamped file in logs/)
    _now_line = _dt.datetime.now(_IST).strftime('%Y-%m-%d %H:%M:%S IST')
    _line = (f"[{_now_line}] ep={epoch+1:04d}/{TR['epochs']:04d} | "
             f"train_loss={epoch_loss:.6f} | train_cos={epoch_cos_avg:.4f} | "
             f"val_cos={val_cos:.4f} | "
             f"mae={float(np.mean(epoch_mae_vals)):.5f} | "
             f"bt={float(np.mean(epoch_bt_vals)):.5f} | "
             f"curve={float(np.mean(epoch_cv_vals)):.5f} | "
             f"kd_w={kd_w:.3f} | lr={optimizer.param_groups[0]['lr']:.2e} | "
             f"elapsed={elapsed:.1f}s | "
             f"noise={'skip' if _no_noise_requested else ('YES' if _noise_applied else 'no')} | "
             f"es={no_improve_count}/{_es_patience}")
    if is_best:
        _line += "  ← VAL BEST"
    if probe is not None:
        _line += (f" | val_eff_rank={probe['val_eff_rank']} val_bacc={probe['val_bacc']}"
                  f" val_r2_ndvi={probe['val_r2_ndvi']} overfit_gap={probe['overfit_gap']}"
                  f" score={probe['score']}"
                  f" | tr_eff_rank={probe['train_eff_rank']} tr_bacc={probe['train_bacc']}")
    _text_log.write(_line + "\n")
    _text_log.flush()

    # ----- Checkpoint saving -----
    ckpt_payload = {
        "student":               student.encoder.state_dict(),
        "student_decoder":       student.decoder.state_dict(),
        "projector":             projector.state_dict(),
        "curve_head":            curve_head.state_dict(),
        "optimizer":             optimizer.state_dict(),
        "epoch":                 epoch,
        "train_loss":            epoch_loss,
        "val_cos_sim":           val_cos,
        "best_val_cos_sim":      best_val_cos_sim,
        "best_checkpoint_score": best_checkpoint_score,
        "global_step":           global_step,
        "kd_weight":             kd_w,
        "noise_applied":         _noise_applied,
        "no_improve_count":      no_improve_count,
        "max_sequence_length":   student.encoder.max_sequence_length,
        "config":                C,
    }

    # Always save last — delete previous sdp_last_* first so only one exists
    for _old_last in ckpt_dir.glob("sdp_last_e*.pt"):
        _old_last.unlink()
    last_path = ckpt_dir / f"sdp_last_e{epoch:04d}.pt"
    if _drives:
        last_path = _drives.atomic_save_pt(last_path, ckpt_payload)
    else:
        torch.save(ckpt_payload, last_path)
    print(f"  Saved: {last_path}")

    # Save best — keep all sdp_best_* (or delete old ones via keep_last below)
    if is_best:
        best_path = ckpt_dir / f"sdp_best_e{epoch:04d}.pt"
        if _drives:
            best_path = _drives.atomic_save_pt(best_path, ckpt_payload)
        else:
            torch.save(ckpt_payload, best_path)
        print(f"  Saved: {best_path}  (new best!)")

    # Save periodic checkpoint every save_every epochs
    save_every = CKP.get("save_every", 5)
    if (epoch + 1) % save_every == 0:
        ep_path = ckpt_dir / f"sdp_epoch_{epoch:04d}.pt"
        if _drives:
            ep_path = _drives.atomic_save_pt(ep_path, ckpt_payload)
        else:
            torch.save(ckpt_payload, ep_path)
        print(f"  Saved: {ep_path}")

        # Clean up old periodic checkpoints (keep last N)
        keep_last = CKP.get("keep_last", 3)
        periodic   = sorted(ckpt_dir.glob("sdp_epoch_*.pt"))
        for old in periodic[:-keep_last]:
            old.unlink()
            print(f"  Removed old checkpoint: {old.name}")

    # ----- Early stopping -----
    if no_improve_count >= _es_patience:
        print(f"\n{'!'*70}")
        print(f"  EARLY STOPPING — no improvement for {no_improve_count} consecutive epochs")
        print(f"  Patience : {_es_patience}  |  Best score : {best_checkpoint_score:.4f}  "
              f"Best val_cos : {best_val_cos_sim:.4f}")
        print(f"{'!'*70}")
        break


# =============================================================================
# SECTION 14: TRAINING COMPLETE
# =============================================================================
print("\n" + "="*70)
print("SECTION 14: TRAINING COMPLETE")
print("="*70)
print(f"  Best score     : {best_checkpoint_score:.4f}  (val_cos + val_r2_ndvi − overfit_pen)")
print(f"  Best val_cos   : {best_val_cos_sim:.4f}  (early-stopping criterion)")
print(f"  Total epochs   : {TR['epochs']}")
print(f"  Total steps    : {global_step}")
best_ckpts = sorted(ckpt_dir.glob("sdp_best_e*.pt"))
print(f"  Best checkpoint: {best_ckpts[-1] if best_ckpts else ckpt_dir / 'sdp_best_e????.pt'}")
print(f"  Training log   : {run_dir / 'train_log.jsonl'}")
print(f"  Epoch text log : {_text_log_path}")
print()
print("  To generate embeddings with the trained student, run:")
print(f"  python kd_infer.py --student {ckpt_dir / 'best.pt'} \\")
print(f"                     --tiles-dir <sdp_tile_dir> \\")
print(f"                     --out-dir   <output_dir>")
print("="*70)

_text_log.write(
    f"\n# Training complete — best_score={best_checkpoint_score:.4f} "
    f"best_val_cos={best_val_cos_sim:.4f} "
    f"total_epochs={TR['epochs']} total_steps={global_step}\n"
)
_text_log.close()
log_file.close()

# =============================================================================
# CLEANUP: Remove MLflow downloaded teacher weights
# =============================================================================
print("\n" + "="*70)
print("CLEANUP: REMOVING MLFLOW DOWNLOADED WEIGHTS")
print("="*70)
try:
    if _mlflow_download_dir and Path(_mlflow_download_dir).exists():
        shutil.rmtree(_mlflow_download_dir, ignore_errors=True)
        print(f"  Removed MLflow artifact cache : {_mlflow_download_dir}")
    if _teacher_ckpt_path.exists():
        _teacher_ckpt_path.unlink()
        print(f"  Removed teacher checkpoint    : {_teacher_ckpt_path}")
    print("CLEANUP: ✓ Done\n")
except Exception as _ce:
    print(f"  [WARNING] Cleanup failed (non-fatal): {_ce}")

print("\nDone.")

#!/usr/bin/env python3
"""
finetune.py — Kharif Seasonal SSL Fine-tuning Script.

Loads a student encoder from a KD checkpoint and fine-tunes it on
Kharif-season SDP data using pure self-supervised losses (no teacher,
no KD loss).

Three SSL losses (same as Rajesh's original teacher training):
    l_mae   — Masked AutoEncoder reconstruction (bands + DW)
    l_bt    — Barlow Twins collapse prevention
    l_curve — Monthly NDVI / VV / VH phenology prediction

Combined loss:  mae * l_mae + bt * l_bt + curve * l_curve

Run:
    python finetune.py --config configs/kharif_ap.yaml
    python finetune.py --config configs/kharif_ap.yaml --resume
    python finetune.py --config configs/kharif_ap.yaml --epochs 200

Checkpoint format (compatible with kd_train.py):
    ft_last_e{NNN}.pt  — always the most recent epoch
    ft_best_e{NNN}.pt  — lowest val_loss seen so far
    ft_epoch_{NNN}.pt  — periodic saves (every checkpointing.save_every epochs)

All stdout (sections, batch logs, epoch summaries) is automatically written
to a timestamped .log file under paths.run_dir/../logs/.
"""

# =============================================================================
# SECTION 0: PATH BOOTSTRAP — before any project imports
# =============================================================================
import sys
from pathlib import Path as _Path

_SF_ROOT = _Path(__file__).resolve().parent          # Seasonal_Finetune/
_KD_ROOT = _SF_ROOT.parent / "GEE_SDP_KD"
if not _KD_ROOT.exists():
    raise FileNotFoundError(
        f"GEE_SDP_KD not found at: {_KD_ROOT}\n"
        f"Make sure Seasonal_Finetune/ and GEE_SDP_KD/ are sibling folders."
    )
if str(_KD_ROOT) not in sys.path:
    sys.path.insert(0, str(_KD_ROOT))
if str(_SF_ROOT) not in sys.path:
    sys.path.insert(0, str(_SF_ROOT))   # SF ahead of KD so utils.drives resolves locally


# =============================================================================
# STDOUT TEE — write every print() to both terminal and .log file
# (set up in Section 6 once run_dir is known)
# =============================================================================
class _StdoutTee:
    """
    Redirect sys.stdout to both the terminal and a log file simultaneously.
    After setup every print() call is captured without any extra code.

    Usage:
        _tee = _StdoutTee("/path/to/finetune.log")
        ...
        _tee.close()   # restores original sys.stdout
    """
    def __init__(self, log_path: str):
        self._terminal = sys.stdout
        self._log      = open(log_path, "w", buffering=1, encoding="utf-8")
        sys.stdout     = self

    def write(self, msg: str) -> None:
        self._terminal.write(msg)
        self._log.write(msg)

    def flush(self) -> None:
        self._terminal.flush()
        self._log.flush()

    def fileno(self) -> int:               # needed by some subprocess / tqdm calls
        return self._terminal.fileno()

    def close(self) -> None:
        sys.stdout = self._terminal
        self._log.close()


_tee = None   # global reference — assigned in Section 6


# =============================================================================
# SECTION 1: IMPORTS
# =============================================================================
print("\n" + "="*70)
print("SECTION 1: IMPORTING LIBRARIES")
print("="*70)

import argparse
import json
import math
import random
import shutil
import time
import datetime as _dt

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

# GEE_SDP_KD modules (resolved via sys.path bootstrap above)
from vge.ssl_heads import (Projector, CurveHead, barlow_twins, curve_loss, mae_loss)
from student_model import StudentModel
from data.two_view import make_two_view_batch

# Seasonal_Finetune dataset — use importlib to avoid 'data'/'utils' namespace
# collision with GEE_SDP_KD/data/ and GEE_SDP_KD/utils/ which are already
# cached in sys.modules from the imports above.
import importlib.util as _ilu

def _load_sf_module(name: str, rel_path: str):
    spec = _ilu.spec_from_file_location(name, _SF_ROOT / rel_path)
    mod  = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_sdp_mod        = _load_sf_module("sdp_dataset",  "data/sdp_dataset.py")
SdpOnlyDataset  = _sdp_mod.SdpOnlyDataset
sdp_collate_fn  = _sdp_mod.sdp_collate_fn
scan_sdp_stems  = _sdp_mod.scan_sdp_stems

_drives_mod     = _load_sf_module("sf_drives",    "utils/drives.py")
_load_drives    = _drives_mod.load_drives

del _ilu, _load_sf_module, _sdp_mod, _drives_mod

print("  [OK] GEE_SDP_KD modules (vge, ssl_heads, student_model, data.two_view)")
print("  [OK] data.sdp_dataset (SdpOnlyDataset)")
print("  [OK] utils.drives")
print("SECTION 1: ✓ All imports successful\n")


# =============================================================================
# SECTION 2: ARGUMENT PARSING
# =============================================================================
print("="*70)
print("SECTION 2: PARSING ARGUMENTS")
print("="*70)

ap = argparse.ArgumentParser(
    description="Kharif Seasonal SSL Fine-tuning",
    formatter_class=argparse.RawDescriptionHelpFormatter,
    epilog=__doc__,
)
ap.add_argument("--config",     default="configs/kharif_ap.yaml",
                help="Path to kharif_ap.yaml  (default: configs/kharif_ap.yaml)")
ap.add_argument("--resume",      action="store_true",
                help="Resume from the latest ft_last_e*.pt checkpoint")
ap.add_argument("--resume-best", action="store_true",
                help="Resume from the best ft_best_e*.pt checkpoint (useful after adding new data)")
ap.add_argument("--epochs",     type=int, default=None,
                help="Override training.epochs from config")
ap.add_argument("--patience",   type=int, default=None,
                help="Override training.early_stop_patience from config")
ap.add_argument("--max-shards", type=int, default=None,
                help="Cap the number of merged shards loaded (overrides training.max_shards)")
ap.add_argument("--checkpoint", default=None,
                help="Override paths.checkpoint (starting weights)")
ap.add_argument("--plan",       action="store_true",
                help="Print dual-drive status and exit without training")
args = ap.parse_args()

print(f"  Config       : {args.config}")
print(f"  Resume       : {args.resume}")
print(f"  Resume best  : {args.resume_best}")
print(f"  Checkpoint   : {args.checkpoint or '(from config)'}")
print(f"  Epochs       : {args.epochs or '(from config)'}")
print("SECTION 2: ✓ Arguments parsed\n")


# =============================================================================
# SECTION 3: LOAD CONFIGURATION
# =============================================================================
print("="*70)
print("SECTION 3: LOADING CONFIGURATION")
print("="*70)

cfg_path = _Path(args.config)
if not cfg_path.exists():
    raise FileNotFoundError(f"Config not found: {cfg_path}")

with open(cfg_path) as f:
    C = yaml.safe_load(f)

TR             = C["training"]
PIXEL_SUBSAMPLE = TR.get("pixel_subsample", None)   # pixels randomly kept per shard; None = keep all
OPT     = C["optimizer"]
CKP     = C["checkpointing"]
LOG     = C["logging"]
LW      = C.get("loss_weights", {"mae": 1.0, "bt": 1.0, "curve": 0.2})
SSL_CFG = C.get("ssl_window", {
    "lengths": [1, 2, 3, 4, 6, 7],
    "weights": [1, 1, 2, 1, 2, 1],
    "mask_ratio": 0.75,
    "strategy_probs": [0.2, 0.2, 0.2, 0.2, 0.2],
    "view_keep_optical": [0.4, 1.0],
    "view_keep_radar":   [0.5, 1.0],
    "p_view_no_dw":      0.5,
})
SEASON      = C["season"]
MERGED_DIR  = C["paths"]["merged_dir"]
RUN_DIR     = _Path(C["paths"]["run_dir"])
CKPT_PATH   = args.checkpoint or C["paths"]["checkpoint"]

# --- Dual-drive manager (optional) ---
_drives = _load_drives(C)
if _drives:
    _drives.check_mounted()
    _drives.print_status()
    if args.plan:
        _ex = _Path(MERGED_DIR) / "example_district" / "sdp_shards" / "example_2024kh.npz"
        print(f"  [PLAN] Merged shards read from / checkpoints written to:")
        print(f"         {_drives.plan(_ex)}")
        sys.exit(0)

_cfg_max_shards   = TR.get("max_shards", 2000)
max_shards_to_use = args.max_shards if args.max_shards is not None else _cfg_max_shards

if args.epochs is not None:
    print(f"  [CLI] Overriding epochs: {TR['epochs']} → {args.epochs}")
    TR["epochs"] = args.epochs

print(f"  Checkpoint    : {CKPT_PATH}")
print(f"  Merged dir    : {MERGED_DIR}")
print(f"  Run dir       : {RUN_DIR}")
print(f"  Epochs        : {TR['epochs']}")
print(f"  Batch size    : {TR['batch_size']}")
print(f"  Max shards    : {max_shards_to_use}")
print(f"  Season years  : {SEASON['years']}")
print(f"  Season months : {SEASON['start_month']:02d} → "
      f"{SEASON['start_month'] + SEASON['n_months'] - 1:02d}  "
      f"({SEASON['n_months']} months, {SEASON['n_months']*3} dekads)")
print(f"  Loss weights  : mae={LW['mae']}  bt={LW['bt']}  curve={LW['curve']}  (no KD)")
print("SECTION 3: ✓ Configuration loaded\n")


# =============================================================================
# SECTION 4: REPRODUCIBILITY
# =============================================================================
SEED = TR.get("seed", 42)
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
SSL_RNG      = np.random.default_rng(SEED)
_SUBSAMP_RNG = torch.Generator().manual_seed(SEED)   # torch RNG for pixel sub-sampling
print(f"Seed {SEED} set for: random, numpy, torch, cuda, ssl_rng\n")


# =============================================================================
# SECTION 5: DEVICE
# =============================================================================
device_cfg = TR.get("device", "auto")
if device_cfg == "auto":
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
else:
    DEVICE = torch.device(device_cfg)
print(f"Device: {DEVICE}")
if DEVICE.type == "cuda":
    print(f"  GPU  : {torch.cuda.get_device_name(0)}")
    print(f"  VRAM : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
print()


# =============================================================================
# SECTION 6: OUTPUT DIRECTORIES + START CAPTURING ALL STDOUT TO LOG FILE
# =============================================================================
print("="*70)
print("SECTION 6: OUTPUT DIRECTORIES + LOG SETUP")
print("="*70)

ckpt_dir = RUN_DIR / "checkpoints"
RUN_DIR.mkdir(parents=True, exist_ok=True)
ckpt_dir.mkdir(parents=True, exist_ok=True)
shutil.copy(cfg_path, RUN_DIR / "config.yaml")

logs_dir = RUN_DIR.parent.parent / "logs"
logs_dir.mkdir(parents=True, exist_ok=True)

_IST      = _dt.timezone(_dt.timedelta(hours=5, minutes=30))
_now      = _dt.datetime.now(_IST)
_log_name = f"finetune_{_now.strftime('%Y-%m-%d_%H-%M-%S')}_IST.log"
_log_path = str(logs_dir / _log_name)

# Start capturing ALL stdout (every print from here on goes to both terminal + log)
_tee = _StdoutTee(_log_path)

print(f"  Run dir      : {RUN_DIR}")
print(f"  Checkpoint   : {ckpt_dir}")
print(f"  Config copy  : {RUN_DIR / 'config.yaml'}")
print(f"  Logs dir     : {logs_dir}")
print(f"  Log file     : {_log_name}  ← all stdout from here captured automatically")
print("SECTION 6: ✓ Output ready — stdout mirrored to log file\n")


# =============================================================================
# SECTION 7: STUDENT MODEL — LOAD FROM CHECKPOINT
# =============================================================================
print("="*70)
print("SECTION 7: LOADING STUDENT MODEL FROM CHECKPOINT")
print("="*70)

ckpt_file = _Path(CKPT_PATH)
if not ckpt_file.exists():
    _tee.close()
    raise FileNotFoundError(
        f"\n  Checkpoint not found: {ckpt_file}\n"
        f"  Set paths.checkpoint in {args.config} to a valid student .pt file."
    )

ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
if "student" not in ckpt:
    _tee.close()
    raise KeyError(
        f"  Checkpoint has no 'student' key.\n"
        f"  Keys found: {list(ckpt.keys())}\n"
        f"  This must be a KD student checkpoint produced by kd_train.py."
    )

msl     = int(ckpt.get("max_sequence_length", 36))
student = StudentModel(teacher_checkpoint=None, device=str(DEVICE), max_sequence_length=msl)
student.encoder.load_state_dict(ckpt["student"])
_decoder_loaded = "student_decoder" in ckpt
if _decoder_loaded:
    student.decoder.load_state_dict(ckpt["student_decoder"])

print(f"  Source      : {ckpt_file.name}")
print(f"  Source epoch: {ckpt.get('epoch', '?')}")
print(f"  Encoder     : loaded ✓")
print(f"  Decoder     : {'loaded ✓' if _decoder_loaded else 'fresh init (no decoder in checkpoint)'}")
print(f"  Max seq len : {msl}")
print("SECTION 7: ✓ Student ready\n")


# =============================================================================
# SECTION 8: SSL HEADS
# =============================================================================
print("="*70)
print("SECTION 8: INITIALIZING SSL HEADS")
print("="*70)

projector  = Projector(d=128, h=512).to(DEVICE)
curve_head = CurveHead(d=128).to(DEVICE)
projector.train()
curve_head.train()

_proj_params  = sum(p.numel() for p in projector.parameters())
_curve_params = sum(p.numel() for p in curve_head.parameters())
print(f"  Projector  : Linear(128→512)→BN→ReLU ×2 → Linear    params={_proj_params:,}")
print(f"  CurveHead  : Linear(129→256)→GELU → Linear(256→36)   params={_curve_params:,}")
print("SECTION 8: ✓ SSL heads ready\n")


# =============================================================================
# SECTION 9: DATA LOADING + YEAR VALIDATION
# =============================================================================
print("="*70)
print("SECTION 9: LOADING MERGED SDP SHARDS")
print("="*70)

all_stems = scan_sdp_stems(MERGED_DIR, max_shards=max_shards_to_use, drives=_drives)

# ----- Validate that every configured year has shards in merged_dir -----
_configured_years = SEASON["years"]
_missing_years    = []
_year_counts      = {}
for _yr in _configured_years:
    _suffix  = f"_{_yr}kh"
    _yr_stems = [s for s in all_stems if s.endswith(_suffix)]
    _year_counts[_yr] = len(_yr_stems)
    if not _yr_stems:
        _missing_years.append(_yr)

if _missing_years:
    # Print a clear, human-readable error block before exiting
    _w = 70
    print()
    print("!" * _w)
    print(f"  TRAINING PAUSED — Missing Kharif Season Data")
    print("!" * _w)
    print()
    print(f"  Merged dir   : {MERGED_DIR}")
    print(f"  Config years : {_configured_years}")
    print()
    print(f"  Year-by-year shard count:")
    for _yr in _configured_years:
        _n   = _year_counts[_yr]
        _tag = "  ← MISSING" if _yr in _missing_years else "  ✓"
        print(f"    {_yr}: {_n:4d} shards{_tag}")
    print()
    print(f"  Reason: training requires data for ALL configured years.")
    print(f"  Missing years: {_missing_years}")
    print()
    print(f"  Steps to fix:")
    print(f"    Step 1 — Prepare SDP shards per missing year:")
    for _yr in _missing_years:
        print(f"      python data/prepare_multi_year.py --config {args.config} --year {_yr}")
    print(f"    Step 2 — Merge shards (adds _{{year}}kh suffix):")
    print(f"      python data/merge_shards.py --config {args.config}")
    print(f"    Step 3 — Re-run fine-tuning:")
    print(f"      python finetune.py --config {args.config}")
    print()
    print("!" * _w)
    print()
    _tee.close()
    sys.exit(1)

# ----- Split 70 / 30 at shard level (spatially independent) -----
rng_split   = np.random.default_rng(SEED)
all_stems   = list(rng_split.permutation(all_stems))
split       = max(1, int(0.7 * len(all_stems)))
train_stems = all_stems[:split]
val_stems   = all_stems[split:]

print(f"  Merged dir    : {MERGED_DIR}")
print(f"  Years present :")
for _yr in _configured_years:
    print(f"    {_yr}: {_year_counts[_yr]} shards")
print(f"  Total shards  : {len(all_stems)}")
print(f"  Train shards  : {len(train_stems)} (70%)")
print(f"  Val shards    : {len(val_stems)} (30%)")

train_ds = SdpOnlyDataset(MERGED_DIR, train_stems, drives=_drives)
val_ds   = SdpOnlyDataset(MERGED_DIR, val_stems,   drives=_drives)

_nw = TR.get("num_workers", 4)
train_loader = DataLoader(
    train_ds, batch_size=TR.get("batch_size", 4), shuffle=True,
    collate_fn=sdp_collate_fn, num_workers=_nw, pin_memory=True,
    prefetch_factor=(2 if _nw > 0 else None),
)
val_loader = DataLoader(
    val_ds, batch_size=TR.get("batch_size", 4), shuffle=False,
    collate_fn=sdp_collate_fn, num_workers=_nw, pin_memory=True,
    prefetch_factor=(2 if _nw > 0 else None),
)
_bs = TR.get("batch_size", 4)
print(f"  Train batches : {len(train_loader)}")
print(f"  Val batches   : {len(val_loader)}")
print(f"  Num workers   : {_nw}")
if PIXEL_SUBSAMPLE is not None:
    print(f"  Pixel subsample : {PIXEL_SUBSAMPLE} px/shard  →  {_bs * PIXEL_SUBSAMPLE} px/step effective")
print("SECTION 9: ✓ DataLoaders ready\n")


# =============================================================================
# SECTION 10: OPTIMIZER + SCHEDULER
# =============================================================================
print("="*70)
print("SECTION 10: OPTIMIZER SETUP")
print("="*70)

optimizer = torch.optim.AdamW(
    list(student.parameters()) +
    list(projector.parameters()) +
    list(curve_head.parameters()),
    lr=OPT["lr"],
    weight_decay=OPT.get("weight_decay", 0.05),
    betas=tuple(OPT.get("betas", [0.9, 0.95])),
)

total_steps  = TR["epochs"] * len(train_loader)
warmup_steps = max(1, int(TR.get("warmup_frac", 0.05) * total_steps))
CLIP_GRAD    = OPT.get("clip_grad_norm", 1.0)

print(f"  Optimizer     : AdamW")
print(f"  Learning rate : {OPT['lr']:.2e}")
print(f"  Weight decay  : {OPT.get('weight_decay', 0.05)}")
print(f"  Betas         : {OPT.get('betas', [0.9, 0.95])}")
print(f"  Grad clip     : {CLIP_GRAD}")
print(f"  Warmup steps  : {warmup_steps}  ({TR.get('warmup_frac', 0.05)*100:.0f}% of {total_steps})")
print(f"  Total steps   : {total_steps}")
print("SECTION 10: ✓ Optimizer configured\n")


# =============================================================================
# SECTION 11: RESUME FROM CHECKPOINT
# =============================================================================
print("="*70)
print("SECTION 11: RESUME CHECK")
print("="*70)

start_epoch   = 0
best_val_loss = float("inf")
global_step   = 0
no_improve    = 0

# Determine which checkpoint to load
_resume_ck   = None
_resume_path = None

if args.resume_best:
    _cands = sorted(ckpt_dir.glob("ft_best_e*.pt"))
    _resume_path = _cands[-1] if _cands else None
    print(f"  --resume-best : looking for ft_best_e*.pt → {_resume_path.name if _resume_path else 'not found'}")
elif args.resume:
    _cands = sorted(ckpt_dir.glob("ft_last_e*.pt"))
    _resume_path = _cands[-1] if _cands else None
    print(f"  --resume      : looking for ft_last_e*.pt → {_resume_path.name if _resume_path else 'not found'}")

if _resume_path is not None:
    print(f"  Resuming from : {_resume_path.name}")
    _resume_ck = torch.load(_resume_path, map_location="cpu", weights_only=False)
    student.encoder.load_state_dict(_resume_ck["student"])
    if "student_decoder" in _resume_ck:
        student.decoder.load_state_dict(_resume_ck["student_decoder"])
    if "projector"       in _resume_ck:
        projector.load_state_dict(_resume_ck["projector"])
    if "curve_head"      in _resume_ck:
        curve_head.load_state_dict(_resume_ck["curve_head"])
    # When resuming from best (new data added), reset optimizer + no_improve so
    # the scheduler and early-stop restart cleanly from the new data distribution.
    if args.resume_best:
        print(f"  Optimizer     : reset (fresh start from best weights)")
        no_improve = 0
    else:
        optimizer.load_state_dict(_resume_ck["optimizer"])
        no_improve = _resume_ck.get("no_improve_count", 0)
    start_epoch   = _resume_ck["epoch"] + 1
    best_val_loss = _resume_ck.get("best_val_loss", float("inf"))
    global_step   = _resume_ck.get("global_step", 0)
    print(f"  Source epoch  : {_resume_ck['epoch']}  →  continuing from epoch {start_epoch}")
    print(f"  Val loss      : {_resume_ck.get('val_loss', float('nan')):.6f}  "
          f"(best so far: {best_val_loss:.6f})")
    print(f"  No-improve    : {no_improve}")
    if "config" in _resume_ck:
        _ck_shards = _resume_ck["config"].get("training", {}).get("max_shards", "?")
        print(f"  Checkpoint trained with max_shards={_ck_shards}  "
              f"(current config: {TR.get('max_shards', '?')})")
elif args.resume or args.resume_best:
    print(f"  No checkpoint found in {ckpt_dir} — starting fresh")
else:
    print(f"  Fresh training start (no --resume)")

_es_patience = args.patience if args.patience is not None else TR.get("early_stop_patience", 20)
print(f"  Early stop patience: {_es_patience} epochs (on val_loss)")
print("SECTION 11: ✓ Resume check done\n")


# =============================================================================
# HELPERS
# =============================================================================

@torch.no_grad()
def _eval_eff_rank(model, loader, device: str, max_px: int = 20000) -> dict:
    """Compute effective rank and mean L2 norm from SDP embeddings."""
    model.eval()
    all_emb = []
    n = 0
    for batch in loader:
        if n >= max_px:
            break
        emb = model(
            batch["x"].to(device),
            batch["dw"].to(device),
            batch["latlon"].to(device),
            batch["months"].to(device),
            batch["band_mask"].to(device),
        )
        all_emb.append(emb.cpu().numpy())
        n += emb.shape[0]
    model.train()

    embs    = np.concatenate(all_emb, axis=0)[:max_px]
    _, sv, _ = np.linalg.svd(embs - embs.mean(0, keepdims=True), full_matrices=False)
    sv_pos  = sv[sv > 0]
    p       = sv_pos / sv_pos.sum()
    return {
        "eff_rank":  round(float(np.exp(-np.sum(p * np.log(p + 1e-10)))), 2),
        "mean_norm": round(float(np.linalg.norm(embs, axis=1).mean()), 4),
        "n_pixels":  int(len(embs)),
    }


def _save_checkpoint(path: str, epoch: int,
                     train_loss: float = float("nan"),
                     val_loss:   float = float("nan")) -> str:
    """Save checkpoint atomically. Returns the actual path written (may be on drive[1])."""
    out = {
        "student":             student.encoder.state_dict(),
        "student_decoder":     student.decoder.state_dict(),
        "projector":           projector.state_dict(),
        "curve_head":          curve_head.state_dict(),
        "optimizer":           optimizer.state_dict(),
        "epoch":               epoch,
        "train_loss":          train_loss,
        "val_loss":            val_loss,
        "best_val_loss":       best_val_loss,
        "global_step":         global_step,
        "no_improve_count":    no_improve,
        "max_sequence_length": student.encoder.max_sequence_length,
        "config":              C,          # full config snapshot — useful after adding new data
    }
    _p = _Path(path)
    if _drives:
        _p = _drives.atomic_save_pt(_p, out)
    else:
        _p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(out, str(_p))
    return str(_p)


def _run_ssl_batch(batch: dict) -> tuple:
    """
    Run one forward pass for all three SSL losses.
    Returns (loss, l_mae, l_bt, l_curve) as tensors.
    """
    # Sub-sample pixels to control GPU memory (matches GEE_SDP_KD's ~256 px/batch).
    # batch keys with pixel dim 0: x, band_mask, dw, latlon, months (and gee_* copies).
    if PIXEL_SUBSAMPLE is not None:
        N = batch["x"].shape[0]
        if N > PIXEL_SUBSAMPLE:
            idx = torch.randperm(N, generator=_SUBSAMP_RNG)[:PIXEL_SUBSAMPLE]
            batch = {k: v[idx] for k, v in batch.items()}

    ssl    = make_two_view_batch(batch, SSL_CFG, SSL_RNG)
    latlon = ssl["latlon"].to(DEVICE)
    months = ssl["months"].to(DEVICE)
    full_x  = ssl["full_x"].to(DEVICE)
    full_bm = ssl["full_band_mask"].to(DEVICE)
    full_dw = ssl["full_dw"].to(DEVICE)

    a_x, a_bm, a_dw  = ssl["a_x"].to(DEVICE), ssl["a_band_mask"].to(DEVICE), ssl["a_dw"].to(DEVICE)
    b_x, b_bm, b_dw  = ssl["b_x"].to(DEVICE), ssl["b_band_mask"].to(DEVICE), ssl["b_dw"].to(DEVICE)
    a_mae_tok = ssl["a_mae_tok"]   # stays CPU (numpy)
    b_mae_tok = ssl["b_mae_tok"]

    # MAE
    pooled_a, tokens_a, keep_a = student.encoder.encode(a_x, a_dw, latlon, months, a_bm)
    pred_a, dw_logits_a        = student.decoder(tokens_a, keep_a, months)
    pooled_b, tokens_b, keep_b = student.encoder.encode(b_x, b_dw, latlon, months, b_bm)
    pred_b, dw_logits_b        = student.decoder(tokens_b, keep_b, months)

    l_mae_a, _, _ = mae_loss(pred_a, dw_logits_a, full_x, full_bm, full_dw, a_mae_tok)
    l_mae_b, _, _ = mae_loss(pred_b, dw_logits_b, full_x, full_bm, full_dw, b_mae_tok)
    l_mae = 0.5 * (l_mae_a + l_mae_b)

    # Barlow Twins
    l_bt = barlow_twins(projector(pooled_a), projector(pooled_b))

    # Curve
    student_emb = student(full_x, full_dw, latlon, months, full_bm)
    l_curve     = curve_loss(curve_head(student_emb, ssl["ctx"].to(DEVICE)), ssl["curves"].to(DEVICE))

    loss = LW["mae"] * l_mae + LW["bt"] * l_bt + LW["curve"] * l_curve
    return loss, l_mae, l_bt, l_curve


# =============================================================================
# SECTION 12: TRAINING LOOP
# =============================================================================
print("="*70)
print("SECTION 12: STARTING TRAINING LOOP")
print(f"  Epochs    : {start_epoch} → {TR['epochs']-1}  (total {TR['epochs']})")
print(f"  Steps/ep  : {len(train_loader)}")
print(f"  Losses    : {LW['mae']}×MAE + {LW['bt']}×BarlowTwins + {LW['curve']}×Curve  (no KD)")
print(f"  ES        : patience={_es_patience} epochs on val_loss")
print("="*70)
print()

log_file     = open(RUN_DIR / "train_log.jsonl", "a")
_keep_last   = CKP.get("keep_last", 3)
_save_every  = CKP.get("save_every", 5)
_eval_every  = LOG.get("eval_every", 5)
_print_every = LOG.get("print_every", 10)
_eval_max_px = LOG.get("eval_max_pixels", 20000)

_LINE = "─" * 70

for epoch in range(start_epoch, TR["epochs"]):

    # ---- TRAIN ----
    student.backbone.train()
    projector.train()
    curve_head.train()
    t0 = time.time()
    train_losses, train_mae_v, train_bt_v, train_cv_v = [], [], [], []

    for batch_idx, batch in enumerate(train_loader):

        # LR: linear warmup → cosine decay
        step = global_step
        if step < warmup_steps:
            lr_scale = (step + 1) / warmup_steps
        else:
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            lr_scale = 0.5 * (1.0 + math.cos(math.pi * progress))
        cur_lr = OPT["lr"] * lr_scale
        for g in optimizer.param_groups:
            g["lr"] = cur_lr

        loss, l_mae, l_bt, l_curve = _run_ssl_batch(batch)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            list(student.parameters()) +
            list(projector.parameters()) +
            list(curve_head.parameters()),
            CLIP_GRAD,
        )
        optimizer.step()

        _l   = float(loss.detach())
        _mae = float(l_mae.detach())
        _bt  = float(l_bt.detach())
        _cv  = float(l_curve.detach())
        train_losses.append(_l)
        train_mae_v.append(_mae)
        train_bt_v.append(_bt)
        train_cv_v.append(_cv)
        global_step += 1

        if batch_idx % _print_every == 0:
            print(f"  ep={epoch:04d} | step={global_step:06d} | "
                  f"batch={batch_idx:04d}/{len(train_loader)-1:04d} | "
                  f"loss={_l:.5f} | mae={_mae:.4f} bt={_bt:.4f} cv={_cv:.4f} | "
                  f"lr={cur_lr:.2e} gn={float(grad_norm):.3f}")

    train_loss = float(np.mean(train_losses))
    train_mae  = float(np.mean(train_mae_v))
    train_bt   = float(np.mean(train_bt_v))
    train_cv   = float(np.mean(train_cv_v))

    # ---- VAL ----
    student.eval()
    projector.eval()
    curve_head.eval()
    val_losses = []
    with torch.no_grad():
        for batch in val_loader:
            loss_v, _, _, _ = _run_ssl_batch(batch)
            val_losses.append(float(loss_v.detach()))
    val_loss = float(np.mean(val_losses)) if val_losses else float("inf")

    student.backbone.train()
    projector.train()
    curve_head.train()

    # ---- EVAL (eff_rank) ----
    probe = {}
    if _eval_every > 0 and (epoch % _eval_every == 0):
        student.eval()
        probe = _eval_eff_rank(student, val_loader, DEVICE, max_px=_eval_max_px)
        student.backbone.train()

    elapsed = time.time() - t0

    # ---- CHECKPOINT ----
    is_best = val_loss < best_val_loss
    if is_best:
        best_val_loss = val_loss
        no_improve    = 0
        # Save ft_best_e{NNN}.pt; remove old best files
        best_path = _save_checkpoint(str(ckpt_dir / f"ft_best_e{epoch:04d}.pt"), epoch,
                                     train_loss=train_loss, val_loss=val_loss)
        for _old in _Path(best_path).parent.glob("ft_best_e*.pt"):
            if str(_old) != best_path:
                _old.unlink(missing_ok=True)
    else:
        no_improve += 1

    # Always write ft_last_e{NNN}.pt; remove previous last files
    last_path = _save_checkpoint(str(ckpt_dir / f"ft_last_e{epoch:04d}.pt"), epoch,
                                 train_loss=train_loss, val_loss=val_loss)
    for _old in sorted(_Path(last_path).parent.glob("ft_last_e*.pt"))[:-1]:
        _old.unlink(missing_ok=True)

    # Periodic ft_epoch_{NNN}.pt
    if epoch % _save_every == 0:
        per_path  = _save_checkpoint(str(ckpt_dir / f"ft_epoch_{epoch:04d}.pt"), epoch,
                                     train_loss=train_loss, val_loss=val_loss)
        _periodics = sorted(_Path(per_path).parent.glob("ft_epoch_*.pt"))
        for _old in _periodics[:-_keep_last]:
            _old.unlink(missing_ok=True)

    # ---- EPOCH SUMMARY (clearly formatted) ----
    print()
    print(_LINE)
    print(f"  Epoch {epoch:04d} / {TR['epochs']-1:04d}   "
          f"time={elapsed:.1f}s   lr={optimizer.param_groups[0]['lr']:.2e}")
    print(f"  TRAIN  loss={train_loss:.5f}  "
          f"mae={train_mae:.4f}  bt={train_bt:.4f}  curve={train_cv:.4f}")
    print(f"  VAL    loss={val_loss:.5f}  "
          f"best={best_val_loss:.5f}  "
          f"{'▼ NEW BEST' if is_best else f'no_improve={no_improve}/{_es_patience}'}")
    if probe:
        print(f"  EVAL   eff_rank={probe['eff_rank']}  "
              f"mean_norm={probe['mean_norm']}  n={probe['n_pixels']:,}")
    print(_LINE)
    print()

    # ---- JSON LOG ----
    log_rec = {
        "epoch":        epoch,
        "train_loss":   round(train_loss, 6),
        "train_mae":    round(train_mae, 6),
        "train_bt":     round(train_bt, 6),
        "train_curve":  round(train_cv, 6),
        "val_loss":     round(val_loss, 6),
        "best_val_loss": round(best_val_loss, 6),
        "is_best":      is_best,
        "no_improve":   no_improve,
        "lr":           round(optimizer.param_groups[0]["lr"], 10),
        "elapsed_s":    round(elapsed, 1),
        "global_step":  global_step,
    }
    if probe:
        log_rec.update(probe)
    log_file.write(json.dumps(log_rec) + "\n")
    log_file.flush()

    # ---- EARLY STOP ----
    if no_improve >= _es_patience:
        print(f"  [Early stop] Val loss did not improve for {no_improve} consecutive epochs.")
        print(f"  Best val loss: {best_val_loss:.6f}  (patience={_es_patience})")
        break


# =============================================================================
# SECTION 13: DONE
# =============================================================================
print("=" * 70)
print("TRAINING COMPLETE")
print(f"  Best val_loss   : {best_val_loss:.6f}")
print(f"  Best checkpoint : {ckpt_dir}/ft_best_e*.pt")
print(f"  Run dir         : {RUN_DIR}")
print(f"  Log file        : {_log_path}")
print("=" * 70)

log_file.close()
if _tee is not None:
    _tee.close()

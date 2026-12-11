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

from vge.model       import Backbone
from teacher_model   import TeacherModel
from student_model   import StudentModel
from kd_loss         import KDLoss, embedding_stats
from data.pixel_store import SDPPixelDataset, sdp_collate_fn

print("  [OK] local modules (vge, teacher_model, student_model, kd_loss, data)")
print("SECTION 1: ✓ All imports successful\n")


# =============================================================================
# HELPER: evaluate_encoder
# =============================================================================
def evaluate_encoder(model, dataloader, device, max_pixels=5000):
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
            x         = batch["x"].to(device)
            dw        = batch["dw"].to(device)
            latlon    = batch["latlon"].to(device)
            months    = batch["months"].to(device)
            band_mask = batch["band_mask"].to(device)

            emb = model(x, dw, latlon, months, band_mask)   # (B, 128)
            all_emb.append(emb.cpu().numpy())

            # DW majority class per pixel (class 9 = missing sentinel)
            dw_np = dw.cpu().numpy()   # (B, T)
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
ap.add_argument("--config",     required=True, help="Path to YAML config file")
ap.add_argument("--resume",     action="store_true", help="Resume from last.pt checkpoint")
ap.add_argument("--max-shards", type=int, default=None,
                help="Limit number of NPZ shards loaded (for quick smoke tests)")
args = ap.parse_args()

print(f"  Config file : {args.config}")
print(f"  Resume      : {args.resume}")
print(f"  Max shards  : {args.max_shards or 'all'}")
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

# Extract commonly used sub-configs
P   = C["paths"]
TR  = C["training"]
OPT = C["optimizer"]
CKP = C["checkpointing"]
LOG = C["logging"]
LSS = C["loss"]
STU = C["student"]

print(f"  teacher_checkpoint : {P['teacher_checkpoint']}")
print(f"  sdp_data_dir       : {P['sdp_data_dir']}")
print(f"  run_dir            : {P['run_dir']}")
print(f"  epochs             : {TR['epochs']}")
print(f"  batch_size         : {TR['batch_size']}")
print(f"  loss type          : {LSS['type']}")
print(f"  student init       : {STU['init']}")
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

print(f"  Seed set to {SEED} for: random, numpy, torch, torch.cuda")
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
print("SECTION 6: ✓ Output directories ready\n")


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
# SECTION 9: DATA LOADING — SDP NPZ SHARDS
# =============================================================================
print("="*70)
print("SECTION 9: LOADING SDP TRAINING DATA")
print("="*70)

dataset = SDPPixelDataset(
    data_dir=P["sdp_data_dir"],
    max_shards=args.max_shards,
    verbose=True,
)

train_loader = DataLoader(
    dataset,
    batch_size=TR["batch_size"],
    shuffle=True,
    num_workers=TR.get("num_workers", 0),
    collate_fn=sdp_collate_fn,
    pin_memory=(DEVICE.type == "cuda"),
    drop_last=True,    # keep batch size constant
)

print(f"  Dataset size  : {len(dataset):,} pixels")
print(f"  Batch size    : {TR['batch_size']}")
print(f"  Steps / epoch : {len(train_loader)}")
print(f"  Num workers   : {TR.get('num_workers', 0)}")
print("SECTION 9: ✓ DataLoader ready\n")


# =============================================================================
# SECTION 10: OPTIMIZER AND SCHEDULER SETUP
# =============================================================================
print("="*70)
print("SECTION 10: OPTIMIZER AND SCHEDULER SETUP")
print("="*70)

optimizer = torch.optim.AdamW(
    student.parameters(),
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
print(f"  Loss type     : {kd_loss_fn.name()}")
print("SECTION 11: ✓ Loss function ready\n")


# =============================================================================
# SECTION 12: RESUME FROM CHECKPOINT (if --resume)
# =============================================================================
print("="*70)
print("SECTION 12: RESUME CHECK")
print("="*70)

start_epoch = 0
best_loss   = float("inf")
global_step = 0

last_ckpt = ckpt_dir / "last.pt"
if args.resume and last_ckpt.exists():
    print(f"  Resuming from: {last_ckpt}")
    ck = torch.load(last_ckpt, map_location="cpu", weights_only=False)
    student.encoder.load_state_dict(ck["student"])
    optimizer.load_state_dict(ck["optimizer"])
    start_epoch = ck["epoch"] + 1
    best_loss   = ck.get("best_loss", float("inf"))
    global_step = ck.get("global_step", 0)
    print(f"  Resumed from epoch {ck['epoch']}, best_loss={best_loss:.6f}")
    print(f"  Continuing from epoch {start_epoch}")
elif args.resume:
    print(f"  --resume set but no checkpoint found at {last_ckpt}")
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
    base_eval = evaluate_encoder(teacher, train_loader, DEVICE, max_pixels=eval_max_pixels)
    print(f"\n  ── Teacher Baseline ──────────────────────────────────")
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
print()

log_file = open(run_dir / "train_log.jsonl", "a")

for epoch in range(start_epoch, TR["epochs"]):

    # ----- Epoch header -----
    print(f"\n{'─'*70}")
    print(f"EPOCH {epoch:04d} / {TR['epochs']-1:04d}  |  "
          f"best_loss={best_loss:.6f}  lr={optimizer.param_groups[0]['lr']:.2e}")
    print(f"{'─'*70}")

    student.encoder.train()
    t0            = time.time()
    epoch_losses  = []
    epoch_cos_sim = []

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

        # ----- Move batch to device -----
        x          = batch["x"].to(DEVICE)           # (B, T, 17)
        dw         = batch["dw"].to(DEVICE)           # (B, T)
        latlon     = batch["latlon"].to(DEVICE)       # (B, 2)
        months     = batch["months"].to(DEVICE)       # (B, T)
        band_mask  = batch["band_mask"].to(DEVICE)    # (B, T, 17)

        # ----- TEACHER forward pass (frozen, no grad) -----
        with torch.no_grad():
            teacher_emb = teacher(x, dw, latlon, months, band_mask)   # (B, 128)

        # ----- STUDENT forward pass (trainable, with grad) -----
        student_emb = student(x, dw, latlon, months, band_mask)       # (B, 128)

        # ----- Compute KD loss -----
        loss = kd_loss_fn(student_emb, teacher_emb)

        # ----- Backpropagate through student ONLY -----
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            student.parameters(), CLIP_GRAD
        )
        optimizer.step()

        # ----- Track metrics -----
        loss_val = float(loss.detach())
        epoch_losses.append(loss_val)
        cos_sim = float(
            F.cosine_similarity(student_emb.detach(), teacher_emb.detach(), dim=-1).mean()
        )
        epoch_cos_sim.append(cos_sim)
        global_step += 1

        # ----- Per-batch logging -----
        if batch_idx % LOG.get("print_every", 20) == 0:
            print(f"  ep={epoch:04d} | batch={batch_idx:04d}/{len(train_loader)-1:04d} | "
                  f"loss={loss_val:.6f} | cos_sim={cos_sim:.4f} | "
                  f"lr={optimizer.param_groups[0]['lr']:.2e} | "
                  f"grad_norm={float(grad_norm):.3f}")

    # ----- Epoch summary -----
    epoch_loss    = float(np.mean(epoch_losses))
    epoch_cos_avg = float(np.mean(epoch_cos_sim))
    elapsed       = time.time() - t0
    is_best       = epoch_loss < best_loss

    print(f"\n  ── Epoch {epoch:04d} Summary ──")
    print(f"     Mean loss      : {epoch_loss:.6f} {'← BEST' if is_best else ''}")
    print(f"     Mean cos_sim   : {epoch_cos_avg:.4f}  (target → 1.0)")
    print(f"     Elapsed        : {elapsed:.1f}s")
    print(f"     Global step    : {global_step}")

    if is_best:
        best_loss = epoch_loss

    # ----- Per-epoch encoder quality evaluation -----
    ep_eval = None
    if eval_every > 0 and (epoch + 1) % eval_every == 0:
        print(f"\n  ── Encoder Quality Eval (epoch {epoch}) ──────────────")
        ep_eval = evaluate_encoder(student, train_loader, DEVICE,
                                   max_pixels=eval_max_pixels)
        student.encoder.train()   # restore train mode after eval()
        def _cmp(v, b):
            """Format a metric with a ▲/▼/= arrow vs the teacher baseline."""
            if v is None or b is None:
                return str(v)
            arr = "▲" if v > b else ("▼" if v < b else "=")
            return f"{v}  {arr}  (baseline: {b})"
        print(f"     eff_rank  : {_cmp(ep_eval['eff_rank'],  base_eval.get('eff_rank'))}")
        print(f"     bacc      : {_cmp(ep_eval['bacc'],      base_eval.get('bacc'))}")
        print(f"     eta2      : {_cmp(ep_eval['eta2'],      base_eval.get('eta2'))}")
        print(f"     mean_norm : {_cmp(ep_eval['mean_norm'], base_eval.get('mean_norm'))}")
        print(f"  ──────────────────────────────────────────────────────")

    # ----- Write JSON log -----
    log_record = {
        "epoch":        epoch,
        "loss":         epoch_loss,
        "cos_sim_mean": epoch_cos_avg,
        "lr":           optimizer.param_groups[0]["lr"],
        "elapsed_s":    round(elapsed, 1),
        "global_step":  global_step,
        "is_best":      is_best,
    }
    if ep_eval is not None:
        log_record["eval"] = ep_eval
    log_file.write(json.dumps(log_record) + "\n")
    log_file.flush()

    # ----- Checkpoint saving -----
    ckpt_payload = {
        "student":               student.encoder.state_dict(),
        "optimizer":             optimizer.state_dict(),
        "epoch":                 epoch,
        "loss":                  epoch_loss,
        "best_loss":             best_loss,
        "global_step":           global_step,
        "max_sequence_length":   student.encoder.max_sequence_length,
        "config":                C,
    }

    # Always save last
    torch.save(ckpt_payload, ckpt_dir / "last.pt")
    print(f"  Saved: {ckpt_dir / 'last.pt'}")

    # Save best
    if is_best:
        torch.save(ckpt_payload, ckpt_dir / "best.pt")
        print(f"  Saved: {ckpt_dir / 'best.pt'}  (new best!)")

    # Save periodic checkpoint
    save_every = CKP.get("save_every", 5)
    if (epoch + 1) % save_every == 0:
        ep_path = ckpt_dir / f"epoch_{epoch:04d}.pt"
        torch.save(ckpt_payload, ep_path)
        print(f"  Saved: {ep_path}")

        # Clean up old periodic checkpoints (keep last N)
        keep_last = CKP.get("keep_last", 3)
        periodic   = sorted(ckpt_dir.glob("epoch_*.pt"))
        for old in periodic[:-keep_last]:
            old.unlink()
            print(f"  Removed old checkpoint: {old.name}")


# =============================================================================
# SECTION 14: TRAINING COMPLETE
# =============================================================================
print("\n" + "="*70)
print("SECTION 14: TRAINING COMPLETE")
print("="*70)
print(f"  Best loss      : {best_loss:.6f}")
print(f"  Total epochs   : {TR['epochs']}")
print(f"  Total steps    : {global_step}")
print(f"  Best checkpoint: {ckpt_dir / 'best.pt'}")
print(f"  Training log   : {run_dir / 'train_log.jsonl'}")
print()
print("  To generate embeddings with the trained student, run:")
print(f"  python kd_infer.py --student {ckpt_dir / 'best.pt'} \\")
print(f"                     --tiles-dir <sdp_tile_dir> \\")
print(f"                     --out-dir   <output_dir>")
print("="*70)

log_file.close()
print("\nDone.")

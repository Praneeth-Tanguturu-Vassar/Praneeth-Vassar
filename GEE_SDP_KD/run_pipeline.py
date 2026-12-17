#!/usr/bin/env python3
"""
run_pipeline.py — End-to-end KD pipeline: data fetch + training.

Steps:
  1. Data preparation  — run_data_pipeline.py (SDP shards + GEE shards in parallel)
  2. KD training       — kd_train.py

Usage:
    # Full run (data + training)
    python run_pipeline.py --config configs/kd_sdp.yaml

    # Fetch data only (skip training)
    python run_pipeline.py --config configs/kd_sdp.yaml --skip-train

    # Train only (skip data fetch, data already on disk)
    python run_pipeline.py --config configs/kd_sdp.yaml --skip-data

    # Custom shard count + resume training from best checkpoint
    python run_pipeline.py --config configs/kd_sdp.yaml --max-shards 300 --resume-best --epochs 400
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

# =============================================================================
# ARGS
# =============================================================================
ap = argparse.ArgumentParser(
    description="End-to-end KD pipeline: data fetch + training",
    formatter_class=argparse.RawDescriptionHelpFormatter,
)

# Shared
ap.add_argument("--config",      default="configs/kd_sdp.yaml",
                help="Path to YAML config (default: configs/kd_sdp.yaml)")

# Data stage
ap.add_argument("--max-shards",  type=int, default=None,
                help="Max SDP shards to build (passed to run_data_pipeline.py)")
ap.add_argument("--gee-workers", type=int, default=None,
                help="Parallel GEE extraction threads (passed to run_data_pipeline.py)")
ap.add_argument("--sdp-workers", type=int, default=None,
                help="Parallel SDP tile workers (default: 4). Increase to 16 on multi-core machines.")
ap.add_argument("--skip-data",   action="store_true",
                help="Skip data fetch; assume shards already on disk")

# Training stage
ap.add_argument("--skip-train",  action="store_true",
                help="Skip training; only fetch data")
ap.add_argument("--resume",      type=str, default=None,
                help="Resume training from this checkpoint path")
ap.add_argument("--resume-best", action="store_true",
                help="Resume training from the best checkpoint auto-found in runs dir")
ap.add_argument("--epochs",      type=int, default=None,
                help="Override total training epochs")
ap.add_argument("--patience",    type=int, default=None,
                help="Override early-stopping patience")
ap.add_argument("--reset-noise", action="store_true",
                help="Re-enable noise injection if previously disabled")
ap.add_argument("--no-noise",    action="store_true",
                help="Disable noise injection for this run")

args = ap.parse_args()

# Validate
if args.skip_data and args.skip_train:
    sys.exit("[Pipeline] ERROR: --skip-data and --skip-train both set — nothing to do.")
if not Path(args.config).exists():
    sys.exit(f"[Pipeline] ERROR: config not found: {args.config}")

# =============================================================================
# HEADER
# =============================================================================
print("\n" + "=" * 70)
print("[Pipeline] END-TO-END KD PIPELINE")
print("=" * 70)
print(f"  Config      : {args.config}")
print(f"  Data stage  : {'SKIP' if args.skip_data else 'RUN'}")
print(f"  Train stage : {'SKIP' if args.skip_train else 'RUN'}")
print("=" * 70 + "\n")

t_pipeline_start = time.time()

# =============================================================================
# STEP 1 — DATA FETCH (SDP + GEE shards)
# =============================================================================
if not args.skip_data:
    print("[Pipeline] ── STEP 1: Data fetch (SDP + GEE shards) ──────────────────")

    data_cmd = [
        sys.executable, "-u",
        "run_data_pipeline.py",
        "--config", args.config,
    ]
    if args.max_shards is not None:
        data_cmd += ["--max-shards", str(args.max_shards)]
    if args.gee_workers is not None:
        data_cmd += ["--gee-workers", str(args.gee_workers)]
    if args.sdp_workers is not None:
        data_cmd += ["--sdp-workers", str(args.sdp_workers)]

    print(f"  Command: {' '.join(data_cmd)}\n")
    t0 = time.time()
    result = subprocess.run(data_cmd)
    elapsed = time.time() - t0

    if result.returncode != 0:
        sys.exit(
            f"\n[Pipeline] ERROR: Data fetch failed (exit code {result.returncode}). "
            f"Check output above. Training skipped."
        )

    print(f"\n[Pipeline] Data fetch done in {elapsed/60:.1f} min.\n")
else:
    print("[Pipeline] Skipping data fetch (--skip-data).\n")

# =============================================================================
# STEP 2 — KD TRAINING
# =============================================================================
if not args.skip_train:
    print("[Pipeline] ── STEP 2: KD training ──────────────────────────────────────")

    train_cmd = [
        sys.executable, "-u",
        "kd_train.py",
        "--config", args.config,
    ]
    if args.resume is not None:
        train_cmd += ["--resume", args.resume]
    if args.resume_best:
        train_cmd.append("--resume-best")
    if args.epochs is not None:
        train_cmd += ["--epochs", str(args.epochs)]
    if args.patience is not None:
        train_cmd += ["--patience", str(args.patience)]
    if args.reset_noise:
        train_cmd.append("--reset-noise")
    if args.no_noise:
        train_cmd.append("--no-noise")

    print(f"  Command: {' '.join(train_cmd)}\n")
    t0 = time.time()
    result = subprocess.run(train_cmd)
    elapsed = time.time() - t0

    if result.returncode != 0:
        sys.exit(
            f"\n[Pipeline] ERROR: Training failed (exit code {result.returncode}). "
            f"Check output above."
        )

    print(f"\n[Pipeline] Training done in {elapsed/60:.1f} min.\n")
else:
    print("[Pipeline] Skipping training (--skip-train).\n")

# =============================================================================
# SUMMARY
# =============================================================================
elapsed_total = time.time() - t_pipeline_start
print("=" * 70)
print("[Pipeline] ALL DONE")
print("=" * 70)
print(f"  Total time  : {elapsed_total/60:.1f} min")
print(f"  Config      : {args.config}")
print("=" * 70)

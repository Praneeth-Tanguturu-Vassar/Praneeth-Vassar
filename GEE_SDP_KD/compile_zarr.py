#!/usr/bin/env python3
"""
compile_zarr.py  —  Manual trigger for Zarr store compilation.

kd_train.py calls ensure_zarr_store() automatically on startup, so you
normally never need to run this script.

Use it only when you want to:
  - Pre-build the store before a training run (saves the first-run wait)
  - Force a full recompile after changing preprocessing
  - Inspect compilation progress outside of training

Usage:
    python compile_zarr.py --config configs/kd_sdp.yaml
    python compile_zarr.py --config configs/kd_sdp.yaml --max-shards 10   # smoke test
    python compile_zarr.py --config configs/kd_sdp.yaml --force           # full recompile
"""

import argparse
import shutil
import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import yaml

try:
    from data.zarr_store import ensure_zarr_store, _ZARR_OK
except ImportError as e:
    print(f"[ERROR] Cannot import zarr_store: {e}")
    sys.exit(1)

if not _ZARR_OK:
    print("[ERROR] zarr and numcodecs are required:  pip install zarr numcodecs")
    sys.exit(1)

from data.paired_store import scan_matched_stems


def main():
    ap = argparse.ArgumentParser(
        description="Pre-build or update the Zarr training store.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--config",     required=True, help="Path to kd_sdp.yaml")
    ap.add_argument("--max-shards", type=int, default=None,
                    help="Cap at N shard pairs (smoke test)")
    ap.add_argument("--force",      action="store_true",
                    help="Delete existing Zarr store and recompile from scratch")
    args = ap.parse_args()

    with open(args.config) as f:
        c = yaml.safe_load(f)

    sdp_dir       = c["paths"].get("sdp_data_dir", "")
    gee_dir       = c.get("gee", {}).get("out_dir", "")
    zarr_path_str = c["paths"].get("zarr_path", "")
    if not zarr_path_str:
        zarr_path_str = str(Path(sdp_dir).parent / "training.zarr")
        print(f"[compile_zarr] paths.zarr_path not set — using: {zarr_path_str}")

    max_sh    = args.max_shards or c.get("training", {}).get("max_shards")
    all_stems = scan_matched_stems(sdp_dir, gee_dir, max_shards=max_sh)
    if not all_stems:
        print("[compile_zarr] ERROR: no matched SDP+GEE shard pairs found.")
        sys.exit(1)

    if args.force and Path(zarr_path_str).exists():
        print(f"[compile_zarr] --force: removing {zarr_path_str}")
        shutil.rmtree(zarr_path_str)

    ok = ensure_zarr_store(zarr_path_str, sdp_dir, gee_dir, all_stems, verbose=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
patch_shards_clip_s2.py
=======================
One-time patch for existing NPZ shards: clip S2 band channels to 0.

WHAT IT DOES:
    Loads each .npz shard, checks if any S2 band value (channels 2–11 in
    the 17-channel tensor) is negative, clips those values to 0, and writes
    the file back atomically (temp file → rename).

WHY:
    Post-2022 Sentinel-2 tiles have a +1000 BOA offset. s2_reader.py
    subtracts 1000 to harmonize, but dark/shadow pixels with true
    reflectance < 0 end up stored as negative values. The GEE pipeline
    never has this because Cloud Score+ masks such pixels before they
    reach the subtraction step. Clipping to 0 makes SDP inputs consistent
    with the GEE distribution that BAND_MEAN/BAND_STD were computed from.

WHAT IT CHANGES:
    z["x"][:, :, 2:12]  — S2 bands (B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12)
    Values < 0 → set to 0.
    Nothing else is touched (S1 VV/VH, ERA5, SRTM, NDVI, lat/lon, dates etc.)

WHAT IT DOES NOT CHANGE:
    Shards that already have no negative S2 values are skipped (read-only).
    NaN values (missing/cloud-masked) are left as NaN — only negative
    finite values are clipped.

Usage:
    # Run on agri-cluster after git pull
    python scripts/patch_shards_clip_s2.py --config configs/kd_sdp.yaml

    # Or point directly at the shard directory
    python scripts/patch_shards_clip_s2.py --sdp-dir /path/to/sdp_shards_wc2

    # Dry run — reports what would be changed without touching any files
    python scripts/patch_shards_clip_s2.py --config configs/kd_sdp.yaml --dry-run
"""

import argparse
import os
import tempfile
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--config",   default="configs/kd_sdp.yaml",
                help="Path to kd_sdp.yaml (used to find sdp out_dir)")
ap.add_argument("--sdp-dir",  default=None,
                help="Override sdp dir from config (or use without config)")
ap.add_argument("--dry-run",  action="store_true",
                help="Scan and report only, do not write any files")
args = ap.parse_args()

# Resolve shard directory
if args.sdp_dir:
    sdp_dir = Path(args.sdp_dir)
else:
    import yaml
    with open(args.config) as f:
        C = yaml.safe_load(f)
    sdp_dir = Path(C["sdp"]["out_dir"])

print(f"\nShard directory : {sdp_dir}")
print(f"Dry run         : {args.dry_run}\n")

S2_START = 2    # first S2 channel index in the 17-channel tensor
S2_END   = 12   # one past last S2 channel (B2..B12 = indices 2..11)

shards = sorted(sdp_dir.rglob("*.npz"))
print(f"Found {len(shards)} NPZ shards to scan.\n")

n_patched   = 0
n_skipped   = 0
n_corrupt   = 0
total_neg   = 0

for sp in shards:
    try:
        z = np.load(sp, allow_pickle=False)
        x = z["x"]   # shape (N, T, 17), typically int16 or float32
    except Exception as e:
        print(f"  [CORRUPT] {sp.name}: {e}")
        n_corrupt += 1
        continue

    # Work on float32 copy for the S2 slice
    s2 = x[:, :, S2_START:S2_END].astype(np.float32)

    # Find negative finite values (NaN means missing/masked — leave alone)
    neg_mask = np.isfinite(s2) & (s2 < 0)
    n_neg = int(neg_mask.sum())

    if n_neg == 0:
        n_skipped += 1
        continue

    total_neg += n_neg
    print(f"  {sp.name:50s}  negative S2 values: {n_neg:,}")

    if args.dry_run:
        n_patched += 1
        continue

    # Clip: set negatives to 0
    s2_clipped = np.where(neg_mask, 0.0, s2)

    # Rebuild the full array with the same dtype as original
    orig_dtype = x.dtype
    x_new = x.astype(np.float32).copy()
    x_new[:, :, S2_START:S2_END] = s2_clipped
    x_new = x_new.astype(orig_dtype)

    # Write all keys back, replacing only "x"
    new_data = {k: (x_new if k == "x" else z[k]) for k in z.files}

    # Atomic write: temp file in same directory → rename
    tmp_fd, tmp_path = tempfile.mkstemp(dir=sp.parent, suffix=".npz.tmp")
    os.close(tmp_fd)
    try:
        np.savez_compressed(tmp_path, **new_data)
        # savez_compressed appends .npz if not already present
        saved = Path(tmp_path + ".npz") if not tmp_path.endswith(".npz") else Path(tmp_path)
        if not saved.exists():
            saved = Path(tmp_path)   # already had .npz extension
        os.replace(str(saved), str(sp))
    except Exception as e:
        # Clean up temp file on failure
        for p in [tmp_path, tmp_path + ".npz"]:
            if os.path.exists(p):
                os.remove(p)
        print(f"  [ERROR] Failed to write {sp.name}: {e}")
        continue

    n_patched += 1

print(f"\n{'─'*60}")
print(f"Shards scanned  : {len(shards)}")
print(f"Shards patched  : {n_patched}  {'(dry run — no files written)' if args.dry_run else ''}")
print(f"Shards skipped  : {n_skipped}  (no negative values, untouched)")
print(f"Shards corrupt  : {n_corrupt}  (could not load)")
print(f"Total negatives : {total_neg:,}  clipped to 0")
print(f"{'─'*60}\n")

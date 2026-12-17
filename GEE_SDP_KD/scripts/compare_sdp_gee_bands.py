#!/usr/bin/env python3
"""
compare_sdp_gee_bands.py — Compare S1 and S2 tile sizes and values between SDP and GEE shards.

Usage:
    python scripts/compare_sdp_gee_bands.py --config configs/kd_sdp.yaml
    python scripts/compare_sdp_gee_bands.py --config configs/kd_sdp.yaml --n-shards 5
    python scripts/compare_sdp_gee_bands.py --sdp-dir /path/to/sdp --gee-dir /path/to/gee
"""

import argparse
from pathlib import Path

import numpy as np
import yaml

# ---------------------------------------------------------------------------
# Band layout (must match vge/constants.py)
# ---------------------------------------------------------------------------
S1_IDX       = [0, 1]
S2_IDX       = list(range(2, 12))
S1_NAMES     = ["VV", "VH"]
S2_NAMES     = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]

# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------
ap = argparse.ArgumentParser()
ap.add_argument("--config",    default="configs/kd_sdp.yaml")
ap.add_argument("--sdp-dir",   default=None, help="Override sdp dir from config")
ap.add_argument("--gee-dir",   default=None, help="Override gee dir from config")
ap.add_argument("--n-shards",  type=int, default=3, help="Number of matched shard pairs to analyse")
args = ap.parse_args()

with open(args.config) as f:
    C = yaml.safe_load(f)

sdp_dir = Path(args.sdp_dir or C["sdp"]["out_dir"])
gee_dir = Path(args.gee_dir or C["gee"]["out_dir"])

# ---------------------------------------------------------------------------
# Find matched pairs
# ---------------------------------------------------------------------------
gee_index = {p.stem: p for p in gee_dir.rglob("*.npz")}
pairs = []
for sdp_path in sorted(sdp_dir.rglob("*.npz")):
    gee_path = gee_index.get(sdp_path.stem)
    if gee_path:
        pairs.append((sdp_path, gee_path))
    if len(pairs) >= args.n_shards:
        break

if not pairs:
    print("[ERROR] No matched SDP+GEE shard pairs found.")
    print(f"  SDP dir: {sdp_dir}")
    print(f"  GEE dir: {gee_dir}")
    raise SystemExit(1)

print(f"\n{'='*70}")
print(f"  SDP + GEE Band Comparison  ({len(pairs)} shard pair(s))")
print(f"  SDP dir : {sdp_dir}")
print(f"  GEE dir : {gee_dir}")
print(f"{'='*70}")


def _band_stats(x, band_idx, names):
    """Return per-band stats dict for x (N,T,17) over selected band indices."""
    rows = []
    for i, name in zip(band_idx, names):
        vals = x[:, :, i]
        valid = vals[np.isfinite(vals)]
        nan_pct = 100.0 * (1 - len(valid) / vals.size) if vals.size > 0 else 100.0
        rows.append({
            "band": name,
            "nan%": nan_pct,
            "mean": float(valid.mean()) if len(valid) > 0 else float("nan"),
            "std":  float(valid.std())  if len(valid) > 0 else float("nan"),
            "min":  float(valid.min())  if len(valid) > 0 else float("nan"),
            "max":  float(valid.max())  if len(valid) > 0 else float("nan"),
        })
    return rows


for idx, (sdp_path, gee_path) in enumerate(pairs):
    print(f"\n{'─'*70}")
    print(f"  Pair {idx+1}: {sdp_path.stem}")
    print(f"{'─'*70}")

    try:
        z_sdp = np.load(sdp_path, allow_pickle=False)
        z_gee = np.load(gee_path, allow_pickle=False)
    except Exception as e:
        print(f"  [ERROR] Could not load pair: {e}")
        continue

    sdp_x = z_sdp["x"].astype(np.float32)   # (N, T, 17)
    gee_x = z_gee["x"].astype(np.float32)

    N_sdp, T_sdp, C_sdp = sdp_x.shape
    N_gee, T_gee, C_gee = gee_x.shape

    # --- (1) Size ---
    print(f"\n  [1] TILE SIZE")
    print(f"  {'':20s}  {'SDP':>20s}  {'GEE':>20s}")
    print(f"  {'Pixels (N)':20s}  {N_sdp:>20,}  {N_gee:>20,}")
    print(f"  {'Timesteps (T)':20s}  {T_sdp:>20}  {T_gee:>20}")
    print(f"  {'Bands (C)':20s}  {C_sdp:>20}  {C_gee:>20}")
    print(f"  {'x dtype':20s}  {str(sdp_x.dtype):>20}  {str(gee_x.dtype):>20}")
    print(f"  {'x shape':20s}  {str(sdp_x.shape):>20}  {str(gee_x.shape):>20}")

    # --- Align pixels: GEE may have different ordering via pid ---
    pid_gee = z_gee["pid"].astype(np.int64) if "pid" in z_gee else np.arange(N_gee)
    sort_idx = np.argsort(pid_gee)
    sorted_pids = pid_gee[sort_idx]
    valid_mask = (sorted_pids >= 0) & (sorted_pids < N_sdp)
    sorted_pids = sorted_pids[valid_mask]
    sort_idx    = sort_idx[valid_mask]

    sdp_aligned = sdp_x[sorted_pids]          # (M, T, 17)
    gee_aligned = gee_x[sort_idx]             # (M, T, 17)
    M = len(sorted_pids)
    print(f"\n  Matched pixels for comparison: {M:,} / {min(N_sdp, N_gee):,}")

    # --- (2) S1 stats ---
    print(f"\n  [2] S1 (VV, VH)  — raw values (dB scale)")
    print(f"  {'Band':8s}  {'Source':6s}  {'NaN%':>6}  {'Mean':>10}  {'Std':>8}  {'Min':>10}  {'Max':>10}")
    print(f"  {'-'*62}")
    for band_name, bi in zip(S1_NAMES, S1_IDX):
        for label, arr in [("SDP", sdp_aligned), ("GEE", gee_aligned)]:
            vals  = arr[:, :, bi]
            valid = vals[np.isfinite(vals)]
            nan_p = 100.0 * (1 - len(valid) / vals.size)
            m, s, lo, hi = (float(valid.mean()), float(valid.std()),
                            float(valid.min()), float(valid.max())) if len(valid) > 0 else (float("nan"),)*4
            print(f"  {band_name:8s}  {label:6s}  {nan_p:6.1f}  {m:10.3f}  {s:8.3f}  {lo:10.3f}  {hi:10.3f}")

        # Diff on matched valid pixels
        sdp_v = sdp_aligned[:, :, bi]
        gee_v = gee_aligned[:, :, bi]
        both  = np.isfinite(sdp_v) & np.isfinite(gee_v)
        if both.any():
            diff = sdp_v[both] - gee_v[both]
            print(f"  {'':8s}  {'DIFF':6s}  {'':>6}  {diff.mean():10.3f}  {diff.std():8.3f}  {diff.min():10.3f}  {diff.max():10.3f}")
        print()

    # --- (3) S2 stats ---
    print(f"\n  [3] S2 (B2–B12)  — raw reflectance values")
    print(f"  {'Band':8s}  {'Source':6s}  {'NaN%':>6}  {'Mean':>8}  {'Std':>7}  {'Min':>8}  {'Max':>8}")
    print(f"  {'-'*58}")
    for band_name, bi in zip(S2_NAMES, S2_IDX):
        for label, arr in [("SDP", sdp_aligned), ("GEE", gee_aligned)]:
            vals  = arr[:, :, bi]
            valid = vals[np.isfinite(vals)]
            nan_p = 100.0 * (1 - len(valid) / vals.size)
            m, s, lo, hi = (float(valid.mean()), float(valid.std()),
                            float(valid.min()), float(valid.max())) if len(valid) > 0 else (float("nan"),)*4
            print(f"  {band_name:8s}  {label:6s}  {nan_p:6.1f}  {m:8.1f}  {s:7.1f}  {lo:8.1f}  {hi:8.1f}")

        # Diff
        sdp_v = sdp_aligned[:, :, bi]
        gee_v = gee_aligned[:, :, bi]
        both  = np.isfinite(sdp_v) & np.isfinite(gee_v)
        if both.any():
            diff  = sdp_v[both] - gee_v[both]
            corr  = float(np.corrcoef(sdp_v[both], gee_v[both])[0, 1])
            print(f"  {'':8s}  {'DIFF':6s}  {'':>6}  {diff.mean():8.1f}  {diff.std():7.1f}  {diff.min():8.1f}  {diff.max():8.1f}  corr={corr:.3f}")
        print()

    # --- (4) NaN timestep summary ---
    print(f"\n  [4] NaN TIMESTEPS SUMMARY (avg missing dekads per pixel out of {T_sdp})")
    for label, arr in [("SDP", sdp_aligned), ("GEE", gee_aligned)]:
        s2_valid   = np.isfinite(arr[:, :, 2]).sum(axis=1)   # B2 as S2 proxy
        s1_valid   = np.isfinite(arr[:, :, 0]).sum(axis=1)   # VV as S1 proxy
        print(f"  {label}  S2 valid dekads/px: {s2_valid.mean():.1f} ± {s2_valid.std():.1f}  "
              f"(min={s2_valid.min()}, max={s2_valid.max()})")
        print(f"  {label}  S1 valid dekads/px: {s1_valid.mean():.1f} ± {s1_valid.std():.1f}  "
              f"(min={s1_valid.min()}, max={s1_valid.max()})")

print(f"\n{'='*70}")
print("Done.")
print(f"{'='*70}\n")

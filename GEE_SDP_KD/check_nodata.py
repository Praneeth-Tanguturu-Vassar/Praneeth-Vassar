#!/usr/bin/env python3
"""
check_nodata.py — Verify that -9999 (GEE wire value) was replaced with NaN in NPZ shards.

Usage:
    python check_nodata.py data/gee_shards/
    python check_nodata.py data/gee_shards/cy2023/tile_xyz.npz   # single file
    python check_nodata.py data/sdp_shards/                       # works for SDP shards too
"""
import sys
import glob
from pathlib import Path

import numpy as np

SENT      = -9999.0
SENT_NEAR = SENT + 1   # anything <= this is considered -9999


def check_shard(path: Path) -> dict:
    """
    Load one NPZ shard and check for -9999 contamination in x.

    Returns a dict with:
        path            file path
        ok              True if no -9999 found in x
        n_pixels        number of pixels (N)
        n_timesteps     T
        n_total         N * T * 17
        n_sentinel      count of cells where x == -9999
        n_nan           count of NaN cells in x
        nan_frac        fraction of NaN in x
        dw_missing_frac fraction of DW == 9 (missing DW)
        has_x           whether the shard has an 'x' key (empty shards don't)
    """
    result = {"path": str(path), "ok": True, "has_x": False}
    try:
        z = np.load(path, allow_pickle=True)
    except Exception as e:
        result["ok"]    = False
        result["error"] = str(e)
        return result

    if "x" not in z:
        result["has_x"]  = False
        result["note"]   = f"empty shard (keys={list(z.keys())})"
        return result

    result["has_x"] = True
    x  = z["x"]                        # (N, T, 17) float32
    N, T, C = x.shape
    result["n_pixels"]    = N
    result["n_timesteps"] = T

    # Check for -9999 sentinel (should be 0 — all should be NaN)
    n_sentinel          = int((x <= SENT_NEAR).sum())
    result["n_sentinel"] = n_sentinel
    if n_sentinel > 0:
        result["ok"] = False

    # NaN stats
    n_nan               = int(np.isnan(x).sum())
    result["n_nan"]     = n_nan
    result["nan_frac"]  = round(n_nan / max(N * T * C, 1), 4)

    # DW missing (9 = no Dynamic World observation)
    if "dw" in z:
        dw = z["dw"]
        result["dw_missing_frac"] = round(float((dw == 9).mean()), 4)

    return result


def main():
    if len(sys.argv) < 2:
        print("Usage: python check_nodata.py <dir_or_npz>")
        sys.exit(1)

    target = Path(sys.argv[1])

    if target.is_file():
        paths = [target]
    elif target.is_dir():
        paths = sorted(target.rglob("*.npz"))
        if not paths:
            print(f"No .npz files found in {target}")
            sys.exit(1)
    else:
        print(f"Path not found: {target}")
        sys.exit(1)

    print(f"\nChecking {len(paths)} shard(s) in: {target}")
    print("=" * 70)

    n_ok       = 0
    n_bad      = 0
    n_empty    = 0
    total_pixels = 0
    total_nan  = 0
    total_cells = 0

    for path in paths:
        r = check_shard(path)

        if not r["has_x"]:
            n_empty += 1
            print(f"  [EMPTY] {Path(r['path']).name}  — {r.get('note', '')}")
            continue

        if r["ok"]:
            n_ok += 1
            status = "  [OK]   "
        else:
            n_bad += 1
            status = "  [FAIL] "

        total_pixels += r["n_pixels"]
        total_nan    += r["n_nan"]
        total_cells  += r["n_pixels"] * r["n_timesteps"] * 17

        sentinel_msg = ""
        if r["n_sentinel"] > 0:
            sentinel_msg = f"  *** {r['n_sentinel']} cells still have -9999 ***"

        print(f"{status} {Path(r['path']).name}"
              f"  pixels={r['n_pixels']}"
              f"  T={r['n_timesteps']}"
              f"  nan_frac={r['nan_frac']:.3f}"
              f"  dw_missing={r.get('dw_missing_frac', 'N/A')}"
              f"{sentinel_msg}")

    print("=" * 70)
    print(f"\nSUMMARY")
    print(f"  Shards checked : {len(paths)}")
    print(f"  OK (NaN clean) : {n_ok}")
    print(f"  FAIL (-9999)   : {n_bad}")
    print(f"  Empty shards   : {n_empty}")
    if total_cells > 0:
        print(f"  Total pixels   : {total_pixels:,}")
        print(f"  Overall NaN %%  : {100 * total_nan / total_cells:.1f}%%  "
              f"(expected: missing observations)")
    print()

    if n_bad > 0:
        print("ACTION NEEDED:")
        print("  -9999 values found in x — the save_shard conversion did not run correctly.")
        print("  These shards were likely saved before the fix was applied.")
        print("  Re-run gee_extract.py (delete the bad .npz files first to force re-extraction).")
        print()
        print("  To delete and re-extract bad shards:")
        print("    python check_nodata.py <dir>  # note which tiles are FAIL")
        print("    rm <tile>.npz")
        print("    python gee_extract.py --config configs/kd_sdp.yaml")
        sys.exit(1)
    else:
        print("All shards are clean — no -9999 found, only NaN for missing values.")
        sys.exit(0)


if __name__ == "__main__":
    main()

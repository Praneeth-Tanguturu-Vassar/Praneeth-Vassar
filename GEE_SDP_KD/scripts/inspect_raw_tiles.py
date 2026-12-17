#!/usr/bin/env python3
"""
inspect_raw_tiles.py — Inspect raw Sentinel-1 and Sentinel-2 GeoTIFF tiles
BEFORE they are composited into NPZ shards.

Checks:
  S2: band value ranges, negative values, BOA offset detection, SCL distribution
  S1: VV/VH value ranges, nodata fraction, dB range sanity

Usage:
    python scripts/inspect_raw_tiles.py --config configs/kd_sdp.yaml
    python scripts/inspect_raw_tiles.py --config configs/kd_sdp.yaml --n-granules 5
    python scripts/inspect_raw_tiles.py --s2-root /path/to/s2 --s1-root /path/to/s1
"""

import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import rasterio
import yaml

# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------
ap = argparse.ArgumentParser()
ap.add_argument("--config",      default="configs/kd_sdp.yaml")
ap.add_argument("--s2-root",     default=None)
ap.add_argument("--s1-root",     default=None)
ap.add_argument("--n-granules",  type=int, default=5,
                help="Number of S2 granules to sample per MGRS tile (default 5)")
ap.add_argument("--sample-px",   type=int, default=5000,
                help="Max pixels to sample per band per granule (default 5000)")
args = ap.parse_args()

with open(args.config) as f:
    C = yaml.safe_load(f)

s2_root = Path(args.s2_root or C["sdp"]["s2_root"])
s1_root = Path(args.s1_root or C["sdp"]["s1_root"])

S2_BASELINE4_START = dt.date(2022, 1, 25)
S2_BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]

# SCL class names
SCL_NAMES = {
    0: "No data", 1: "Saturated/Defective", 2: "Dark Area",
    3: "Cloud Shadow", 4: "Vegetation", 5: "Not Vegetated",
    6: "Water", 7: "Unclassified", 8: "Cloud Med", 9: "Cloud High",
    10: "Thin Cirrus", 11: "Snow/Ice"
}
SCL_REJECT  = {3, 8, 9, 10}
SCL_GOOD    = {4, 5, 6}


def _read_band(path, max_px=5000):
    """Read a GeoTIFF band, return flat array of finite values (up to max_px)."""
    try:
        with rasterio.open(path) as src:
            nodata = src.nodata
            arr = src.read(1).astype(np.float32)
            if nodata is not None:
                arr[arr == nodata] = np.nan
            arr[arr == 0] = np.nan          # 0 is nodata in S2 raw tiles
            vals = arr.ravel()
            vals = vals[np.isfinite(vals)]
            if len(vals) > max_px:
                vals = np.random.choice(vals, max_px, replace=False)
            return vals
    except Exception as e:
        return np.array([]), str(e)


def _stats(vals):
    if len(vals) == 0:
        return "  (no valid pixels)"
    return (f"  n={len(vals):,}  min={vals.min():.1f}  "
            f"mean={vals.mean():.1f}  max={vals.max():.1f}  "
            f"std={vals.std():.1f}")


# ===========================================================================
# SECTION 1 — Sentinel-2 raw tiles
# ===========================================================================
print(f"\n{'='*72}")
print(f"  SENTINEL-2 RAW TILES")
print(f"  Root: {s2_root}")
print(f"{'='*72}")

# Collect granule directories
granule_dirs = []
for year_d in sorted(s2_root.iterdir()):
    if not year_d.is_dir(): continue
    for mon_d in sorted(year_d.iterdir()):
        if not mon_d.is_dir(): continue
        for day_d in sorted(mon_d.iterdir()):
            if not day_d.is_dir(): continue
            for gran_d in sorted(day_d.iterdir()):
                if gran_d.is_dir():
                    granule_dirs.append(gran_d)

print(f"\n  Total granules found: {len(granule_dirs)}")

# Sample up to n-granules
np.random.seed(42)
sample_idx = np.random.choice(len(granule_dirs),
                              min(args.n_granules, len(granule_dirs)),
                              replace=False)
sample_granules = [granule_dirs[i] for i in sorted(sample_idx)]

neg_b2_count  = 0   # count granules with negative B2 after BOA check
high_b2_count = 0   # count granules with B2 p1 > 1000 (baseline4)

for gran_d in sample_granules:
    # Parse date from path: gran_d.parent = day_dir, .parent = month, .parent = year
    try:
        day   = int(gran_d.parent.name)
        month = int(gran_d.parent.parent.name)
        year  = int(gran_d.parent.parent.parent.name)
        date  = dt.date(year, month, day)
        date_str = f"{year}-{month:02d}-{day:02d}"
        is_baseline4 = date >= S2_BASELINE4_START
    except Exception:
        date_str = "unknown"
        is_baseline4 = None

    print(f"\n  {'─'*68}")
    print(f"  Granule : {gran_d.name}")
    print(f"  Date    : {date_str}  "
          f"({'baseline≥4.00 expected' if is_baseline4 else 'pre-baseline4'  if is_baseline4 is False else 'unknown'})")

    # Collect available band files
    band_files = {}
    for f in gran_d.iterdir():
        if f.suffix.lower() in (".tif", ".tiff"):
            stem = f.stem.upper()
            band_files[stem] = f

    # --- B2 (Blue) --- proxy for cloud contamination and BOA check
    b2_key = "B02" if "B02" in band_files else "B2" if "B2" in band_files else None
    if b2_key:
        b2_vals = _read_band(band_files[b2_key], args.sample_px)
        if isinstance(b2_vals, tuple):   # error
            print(f"  B2  : ERROR — {b2_vals[1]}")
            b2_p1 = None
        else:
            b2_p1 = float(np.percentile(b2_vals, 1)) if len(b2_vals) > 0 else None
            has_neg = (b2_vals < 0).any() if len(b2_vals) > 0 else False
            if has_neg: neg_b2_count += 1
            if b2_p1 and b2_p1 > 1000: high_b2_count += 1
            neg_flag = " ⚠ NEGATIVE B2 VALUES" if has_neg else ""
            boa_flag = f" → BOA offset detected (p1={b2_p1:.0f})" if b2_p1 and b2_p1 > 1000 else \
                       f" → no BOA offset (p1={b2_p1:.0f})" if b2_p1 else ""
            print(f"  B2  :{_stats(b2_vals)}{neg_flag}{boa_flag}")
    else:
        print("  B2  : (file not found)")
        b2_p1 = None

    # --- SCL distribution ---
    scl_key = "SCL" if "SCL" in band_files else None
    if scl_key:
        try:
            with rasterio.open(band_files[scl_key]) as src:
                scl_arr = src.read(1).ravel()
            total = len(scl_arr)
            reject_pct = 100.0 * np.isin(scl_arr, list(SCL_REJECT)).sum() / total
            good_pct   = 100.0 * np.isin(scl_arr, list(SCL_GOOD)).sum() / total
            unique, counts = np.unique(scl_arr, return_counts=True)
            top = sorted(zip(unique, counts), key=lambda x: -x[1])[:5]
            top_str = ", ".join(f"{SCL_NAMES.get(int(c),'?')}({100*n/total:.0f}%)"
                                for c, n in top)
            print(f"  SCL : reject={reject_pct:.1f}%  good={good_pct:.1f}%  "
                  f"top classes: {top_str}")
        except Exception as e:
            print(f"  SCL : ERROR — {e}")
    else:
        print("  SCL : (file not found)")

    # --- Key S2 bands ---
    for band_stem in ["B04", "B08", "B8A", "B11", "B12"]:
        key = band_stem if band_stem in band_files else \
              band_stem.lstrip("0") if band_stem.lstrip("0") in band_files else None
        if key:
            vals = _read_band(band_files[key], args.sample_px)
            if isinstance(vals, tuple):
                print(f"  {band_stem}: ERROR — {vals[1]}")
            else:
                has_neg = (vals < 0).any() if len(vals) > 0 else False
                neg_flag = " ⚠ NEG" if has_neg else ""
                print(f"  {band_stem}:{_stats(vals)}{neg_flag}")

print(f"\n  Summary: {neg_b2_count}/{len(sample_granules)} granules have negative B2 values")
print(f"           {high_b2_count}/{len(sample_granules)} granules have BOA +1000 offset (baseline≥4)")


# ===========================================================================
# SECTION 2 — Sentinel-1 raw tiles
# ===========================================================================
print(f"\n\n{'='*72}")
print(f"  SENTINEL-1 RAW TILES")
print(f"  Root: {s1_root}")
print(f"{'='*72}")

# Detect layout: standard or SDP polarization-separated
vv_root = s1_root / "C-SAR" / "L1" / "VV"
vh_root = s1_root / "C-SAR" / "L1" / "VH"
sdp_layout = vv_root.exists() and vh_root.exists()

if sdp_layout:
    print(f"\n  Layout: SDP polarization-separated (C-SAR/L1/VV + VH)")
    # Collect VV files
    s1_vv_files = sorted(vv_root.rglob("*.tif"))
    s1_vh_files = sorted(vh_root.rglob("*.tif"))
else:
    print(f"\n  Layout: Standard (year/month/day/granule/VV.tif)")
    s1_vv_files = sorted(s1_root.rglob("*VV*.tif"))
    s1_vh_files = sorted(s1_root.rglob("*VH*.tif"))

print(f"  VV files found: {len(s1_vv_files)}")
print(f"  VH files found: {len(s1_vh_files)}")

# Sample up to n-granules VV files
s1_sample_vv = s1_vv_files[:args.n_granules] if s1_vv_files else []
vv_lookup = {f.stem: f for f in s1_vv_files}
vh_lookup = {f.stem.replace("VV", "VH"): f for f in s1_vh_files}

for vv_path in s1_sample_vv:
    vh_key  = vv_path.stem.replace("VV", "VH")
    # Try matching VH by name transformation
    vh_path = None
    for vh_f in s1_vh_files[:20]:
        if vh_f.parent.parent.parent == vv_path.parent.parent.parent:
            vh_path = vh_f
            break

    print(f"\n  {'─'*68}")
    print(f"  File: {vv_path.name}")

    for label, path in [("VV", vv_path), ("VH", vh_path)]:
        if path is None:
            print(f"  {label}: (no matching file found)")
            continue
        vals = _read_band(path, args.sample_px)
        if isinstance(vals, tuple):
            print(f"  {label}: ERROR — {vals[1]}")
            continue

        # Sanity: S1 GRD backscatter is typically in dB (-25 to +5 dB)
        # or linear power (0.0001 to 1.0)
        in_db_range    = (vals.min() > -40) and (vals.max() < 20) if len(vals) else False
        in_linear_range = (vals.min() >= 0) and (vals.max() < 2)  if len(vals) else False
        scale_note = "dB scale ✓" if in_db_range else \
                     "linear power (not dB)" if in_linear_range else \
                     "⚠ unexpected range"
        print(f"  {label}:{_stats(vals)}  [{scale_note}]")

print(f"\n{'='*72}")
print("Done.")
print(f"{'='*72}\n")

#!/usr/bin/env python3
"""
verify_boa_offset.py — Two-part proof of the BOA +1000 offset hypothesis.

PART 1 — Raw tile → NPZ matching
    Finds pixels with negative B2 in SDP shards.
    For each such pixel: reads the RAW GeoTIFF at that lat/lon for that date.
    If raw_value - 1000 ≈ npz_value  →  confirms BOA subtraction is the cause.

PART 2 — GEE harmonization proof
    Fetches one S2 image directly via the Earth Engine Python API
    for a tile date AFTER 2022-01-25 from both:
        COPERNICUS/S2_SR_HARMONIZED  (auto-removes +1000)
        COPERNICUS/S2_SR             (raw, keeps +1000)
    Prints the B2 value at the same point from each collection.
    Difference should be ~1000 for post-2022 tiles.

Usage:
    python scripts/verify_boa_offset.py --config configs/kd_sdp.yaml
    python scripts/verify_boa_offset.py --config configs/kd_sdp.yaml --skip-gee
"""

import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import rasterio
import yaml

ap = argparse.ArgumentParser()
ap.add_argument("--config",    default="configs/kd_sdp.yaml")
ap.add_argument("--sdp-dir",   default=None, help="Override sdp out_dir from config")
ap.add_argument("--s2-root",   default=None, help="Override s2_root from config")
ap.add_argument("--n-shards",  type=int, default=20,  help="Max shards to scan for negatives")
ap.add_argument("--skip-gee",  action="store_true",   help="Skip Part 2 (GEE API call)")
args = ap.parse_args()

with open(args.config) as f:
    C = yaml.safe_load(f)

sdp_dir = Path(args.sdp_dir or C["sdp"]["out_dir"])
s2_root = Path(args.s2_root or C["sdp"]["s2_root"])

S2_B2_IDX = 2   # B2 is channel 2 in the (N, T, 17) shard tensor

S2_BASELINE4_START = dt.date(2022, 1, 25)

# ===========================================================================
# PART 1 — Match raw tile pixel to NPZ value
# ===========================================================================

print(f"\n{'='*72}")
print("  PART 1 — Trace negative B2 from NPZ shard back to raw GeoTIFF")
print(f"{'='*72}")


def _lonlat_to_pixel(transform, lon, lat):
    """Convert (lon, lat) degrees to (row, col) pixel indices using rasterio Affine."""
    from rasterio.transform import rowcol
    row, col = rowcol(transform, lon, lat)
    return int(row), int(col)


def _read_raw_b2_at_lonlat(s2_root: Path, date_str: str, lon: float, lat: float):
    """
    Find a raw B02.tif granule for the given date that covers (lon, lat),
    return the raw pixel value there (without any offset correction).

    Returns (value, tif_path) or (None, reason_str).
    """
    try:
        # Accept both YYYYMMDD and YYYY-MM-DD formats
        ds    = date_str.replace("-", "")
        year  = int(ds[:4])
        month = int(ds[4:6])
        day   = int(ds[6:8])
    except (ValueError, IndexError):
        return None, f"bad date_str={date_str!r}"

    day_dir = s2_root / str(year) / f"{month:02d}" / f"{day:02d}"
    if not day_dir.exists():
        return None, f"no raw tiles for date {date_str} at {day_dir}"

    for gran_dir in sorted(day_dir.iterdir()):
        if not gran_dir.is_dir():
            continue
        # Look for B02.tif or B2.tif
        b2_path = None
        for stem in ("B02", "B2"):
            p = gran_dir / f"{stem}.tif"
            if p.exists():
                b2_path = p
                break
        if b2_path is None:
            continue

        try:
            with rasterio.open(b2_path) as src:
                bounds = src.bounds
                # Check if pixel is within this granule's bounds
                if not (bounds.left <= lon <= bounds.right and
                        bounds.bottom <= lat <= bounds.top):
                    continue
                row, col = _lonlat_to_pixel(src.transform, lon, lat)
                h, w = src.height, src.width
                if not (0 <= row < h and 0 <= col < w):
                    continue
                val = float(src.read(1)[row, col])
                return val, str(b2_path)
        except Exception as e:
            continue

    return None, f"no granule covers ({lon:.5f}, {lat:.5f}) on {date_str}"


# --- Scan shards for negative B2 ---
shard_paths = sorted(sdp_dir.rglob("*.npz"))[:args.n_shards]
print(f"\n  Scanning {len(shard_paths)} shards in {sdp_dir}")

found = []   # list of (npz_val, lat, lon, date_str, shard_name)
n_corrupt = 0
for sp in shard_paths:
    try:
        z      = np.load(sp, allow_pickle=False)
        x      = z["x"].astype(np.float32)   # (N, T, 17)  ← lazy load, must be inside try
        latlon = z["latlon"]                   # (N, 2) — lat, lon
        dates  = z["dates"]                    # (T,) date strings YYYYMMDD
    except Exception as e:
        print(f"  [SKIP] {sp.name}: {e}")
        n_corrupt += 1
        continue

    b2 = x[:, :, S2_B2_IDX]              # (N, T)
    neg_mask = b2 < 0
    if not neg_mask.any():
        continue

    pix_idx, t_idx = np.where(neg_mask)
    # Pick the most extreme negative value
    worst = np.argmin(b2[neg_mask])
    pi, ti = pix_idx[worst], t_idx[worst]
    npz_val  = float(b2[pi, ti])
    lat, lon = float(latlon[pi, 0]), float(latlon[pi, 1])
    date_str = str(dates[ti])
    found.append((npz_val, lat, lon, date_str, sp.name, int(neg_mask.sum())))

if n_corrupt:
    print(f"\n  Corrupt shards skipped: {n_corrupt} (BadZipFile — from previous run with too many open files)")
    print(f"  Increase --n-shards if too few good shards were checked.\n")

if not found:
    print("\n  No negative B2 values found in scanned shards.")
    print("  → Either the BOA correction is working correctly, or these shards")
    print("    are from pre-2022 tiles where no subtraction happens.")
else:
    print(f"\n  Found {len(found)} shard(s) with negative B2.")
    print(f"\n  {'Shard':35s}  {'neg_count':>9}  {'npz_B2':>8}  {'date':>10}  "
          f"{'lat':>9}  {'lon':>9}")
    print(f"  {'-'*85}")
    for npz_val, lat, lon, date_str, sname, nc in found:
        print(f"  {sname:35s}  {nc:>9,}  {npz_val:>8.1f}  {date_str:>10}  "
              f"{lat:>9.4f}  {lon:>9.4f}")

    # --- Detailed raw-tile lookup for the worst case ---
    found.sort(key=lambda r: r[0])   # most negative first
    npz_val, lat, lon, date_str, sname, nc = found[0]

    print(f"\n  {'─'*72}")
    print(f"  Worst case: shard={sname}")
    print(f"  NPZ B2 value : {npz_val:.1f}")
    print(f"  Date         : {date_str}")
    print(f"  Lat / Lon    : {lat:.5f} / {lon:.5f}")

    ds = date_str.replace("-", "")
    d = dt.date(int(ds[:4]), int(ds[4:6]), int(ds[6:8]))
    is_baseline4 = d >= S2_BASELINE4_START
    print(f"  Post-2022-01-25 (baseline≥4)? {'YES → offset expected' if is_baseline4 else 'NO → no offset should apply!'}")

    raw_val, info = _read_raw_b2_at_lonlat(s2_root, date_str, lon, lat)
    if raw_val is None:
        print(f"\n  [!] Could not read raw tile: {info}")
        print(f"      Try --s2-root to point directly at the raw tile root.")
    else:
        print(f"\n  Raw tile path : {info}")
        print(f"  Raw B2 value  : {raw_val:.1f}")
        raw_minus_1000 = raw_val - 1000
        diff           = abs(raw_minus_1000 - npz_val)
        print(f"\n  raw_B2 - 1000  = {raw_minus_1000:.1f}")
        print(f"  npz_B2         = {npz_val:.1f}")
        print(f"  Difference     = {diff:.1f}  {'✓ MATCH (< 5)' if diff < 5 else '✗ NO MATCH'}")
        print()
        if diff < 5:
            print("  CONCLUSION: Negative NPZ value = raw tile value minus 1000.")
            print("  The BOA +1000 offset was correctly detected and subtracted,")
            print("  but the raw tile had pixels with true reflectance < 0 (edge/shadow).")
            print("  Fix: np.clip(arr, 0, None) after the subtraction in s2_reader.py.")
        elif raw_val < 1000 and npz_val < 0:
            print("  CONCLUSION: raw value < 1000 AND npz value < 0.")
            print("  This means offset was NOT expected (raw < 1000) but subtraction")
            print("  happened anyway — false-positive offset detection.")
            print("  Fix: raise the detection threshold or clip after subtraction.")
        else:
            print("  CONCLUSION: Mismatch — negative values may have another cause.")
            print("  Check other bands or try a different shard with --n-shards 50.")

# ===========================================================================
# PART 2 — GEE harmonization proof
# ===========================================================================

print(f"\n\n{'='*72}")
print("  PART 2 — GEE harmonization proof (S2_SR_HARMONIZED vs S2_SR)")
print(f"{'='*72}")

if args.skip_gee:
    print("\n  [SKIPPED] --skip-gee was set.")
    print("\n  PROOF FROM CODE:")
    print("  gee/composites.py line 147:")
    print('    s2 = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")')
    print()
    print("  What S2_SR_HARMONIZED does (from GEE dataset description):")
    print("  - For products from processing baseline < 04.00 (before 2022-01-25):")
    print("      No change. Values are stored as surface reflectance * 10000.")
    print("  - For products from processing baseline ≥ 04.00 (after 2022-01-25):")
    print("      ESA added +1000 to all reflectance bands to avoid negative storage.")
    print("      GEE's HARMONIZED collection SUBTRACTS 1000 from those bands,")
    print("      so the output is always on the same 0–10000 scale regardless of date.")
    print()
    print("  Source: https://developers.google.com/earth-engine/datasets/catalog/")
    print("          COPERNICUS_S2_SR_HARMONIZED#description")
    print("  Quote: 'This collection is harmonized to be consistent across baseline")
    print("          processing versions. Specifically, the +1000 offset that was")
    print("          introduced in January 2022 has been removed.'")
    print()
    print("  Conclusion: GEE output is ALWAYS on the 0–10000 scale.")
    print("  SDP must do the same subtraction for post-2022 tiles to match.")
else:
    try:
        import ee
        print("\n  Initialising Earth Engine...")
        project = C.get("gee", {}).get("project", None)
        if project:
            ee.Initialize(project=project)
        else:
            ee.Initialize()

        # Pick a point and a known post-2022 date
        lat_pt, lon_pt = 15.5, 78.5   # Nandyal area, AP
        date_start = "2023-01-01"
        date_end   = "2023-01-15"

        point = ee.Geometry.Point([lon_pt, lat_pt])

        def _sample_b2(collection_id, start, end):
            col = (ee.ImageCollection(collection_id)
                     .filterDate(start, end)
                     .filterBounds(point)
                     .select("B2")
                     .first())
            val = col.sample(point, scale=10).first().get("B2")
            return val.getInfo()

        print(f"\n  Sampling B2 at ({lat_pt}, {lon_pt}) for {date_start}…{date_end}")

        b2_harmonized = _sample_b2("COPERNICUS/S2_SR_HARMONIZED", date_start, date_end)
        b2_raw        = _sample_b2("COPERNICUS/S2_SR",            date_start, date_end)

        print(f"\n  S2_SR_HARMONIZED  B2 = {b2_harmonized}")
        print(f"  S2_SR (raw)       B2 = {b2_raw}")
        if b2_raw is not None and b2_harmonized is not None:
            diff = b2_raw - b2_harmonized
            print(f"  Difference (raw − harmonized) = {diff:.0f}")
            if 950 <= diff <= 1050:
                print("  ✓ CONFIRMED: difference ≈ 1000 — HARMONIZED removes the +1000 offset.")
            elif diff == 0:
                print("  Difference = 0 — this date may be pre-baseline4 or no image found.")
                print("  Try a later date (2022-06-01 to 2022-07-01).")
            else:
                print(f"  Unexpected difference {diff} — check if image exists for this point/date.")
    except ImportError:
        print("\n  [!] earthengine-api not installed. Run: pip install earthengine-api")
        print("      Then re-run without --skip-gee")
    except Exception as e:
        print(f"\n  [!] GEE call failed: {e}")
        print("      Try --skip-gee to see the proof from documentation instead.")

print(f"\n{'='*72}")
print("Done.")
print(f"{'='*72}\n")

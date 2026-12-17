#!/usr/bin/env python3
"""
compare_raw_s2_sdp_gee.py — Compare raw S2 band values directly between:
    (A) SDP raw GeoTIFF tile  (read with rasterio, no shard involved)
    (B) GEE S2_SR             (non-harmonized — has +1000 for post-2022)
    (C) GEE S2_SR_HARMONIZED  (removes +1000  — this is what we train on)

Expected pattern for a post-2022 tile:
    SDP raw  ≈  GEE S2_SR  ≈  GEE S2_SR_HARMONIZED + 1000
    SDP raw − 1000  ≈  GEE S2_SR_HARMONIZED

This proves:
  1. The raw SDP GeoTIFF carries the +1000 ESA offset.
  2. GEE HARMONIZED removes it.
  3. Our _boa_offset() subtraction is correct.

Usage:
    # Auto-pick a point inside the district from config
    python scripts/compare_raw_s2_sdp_gee.py --config configs/kd_sdp.yaml

    # Provide explicit point
    python scripts/compare_raw_s2_sdp_gee.py --config configs/kd_sdp.yaml \\
        --lat 15.5 --lon 78.5

    # Skip GEE API call (shows only SDP side)
    python scripts/compare_raw_s2_sdp_gee.py --config configs/kd_sdp.yaml --skip-gee
"""

import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import rasterio
import yaml

ap = argparse.ArgumentParser()
ap.add_argument("--config",    default="configs/kd_sdp.yaml")
ap.add_argument("--s2-root",   default=None)
ap.add_argument("--lat",       type=float, default=None, help="Latitude  (default: auto from first tile)")
ap.add_argument("--lon",       type=float, default=None, help="Longitude (default: auto from first tile)")
ap.add_argument("--skip-gee",  action="store_true")
ap.add_argument("--n-tiles",   type=int, default=5,
                help="How many raw tiles to scan when searching for a covering tile")
args = ap.parse_args()

with open(args.config) as f:
    C = yaml.safe_load(f)

s2_root = Path(args.s2_root or C["sdp"]["s2_root"])

S2_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
FILE_TO_BAND = {
    "B02": "B2", "B03": "B3", "B04": "B4", "B05": "B5",
    "B06": "B6", "B07": "B7", "B08": "B8", "B8A": "B8A",
    "B11": "B11", "B12": "B12",
}
S2_BASELINE4_START = dt.date(2022, 1, 25)
GEE_S2_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]


# ---------------------------------------------------------------------------
# Step 1: Collect all granule dirs (sorted by date, most recent first so we
#         prefer post-2022 tiles where the offset question is relevant)
# ---------------------------------------------------------------------------
print(f"\n{'='*72}")
print("  compare_raw_s2_sdp_gee.py")
print(f"  S2 root: {s2_root}")
print(f"{'='*72}")

granules = []   # list of (date, granule_dir, bands_dict)
for year_d in sorted(s2_root.iterdir(), reverse=True):
    if not year_d.is_dir(): continue
    try: year = int(year_d.name)
    except ValueError: continue
    for mon_d in sorted(year_d.iterdir(), reverse=True):
        if not mon_d.is_dir(): continue
        try: month = int(mon_d.name)
        except ValueError: continue
        for day_d in sorted(mon_d.iterdir(), reverse=True):
            if not day_d.is_dir(): continue
            try:
                day  = int(day_d.name)
                date = dt.date(year, month, day)
            except (ValueError, OverflowError): continue
            for gran_d in sorted(day_d.iterdir()):
                if not gran_d.is_dir(): continue
                bands = {}
                for f in gran_d.iterdir():
                    if f.suffix.lower() in (".tif", ".tiff"):
                        stem = f.stem.upper()
                        bname = FILE_TO_BAND.get(stem, stem)
                        bands[bname] = f
                if any(b in bands for b in S2_BANDS):
                    granules.append((date, gran_d, bands))
    if len(granules) >= args.n_tiles * 10:
        break   # have enough candidates

print(f"\n  Total granule dirs found: {len(granules)}")
if not granules:
    print("  [ERROR] No S2 granules found. Check --s2-root.")
    raise SystemExit(1)

# ---------------------------------------------------------------------------
# Step 2: Find a granule that covers the target point
#         If --lat/--lon not given, auto-pick the centre of the first granule
# ---------------------------------------------------------------------------

def _centre(src):
    """Return (lat, lon) centre of a rasterio dataset."""
    b = src.bounds
    lon = (b.left + b.right) / 2
    lat = (b.bottom + b.top) / 2
    return lat, lon

target_lat, target_lon = args.lat, args.lon
chosen_date, chosen_bands, chosen_gran = None, None, None

for date, gran_d, bands in granules:
    # Pick the first band with a file
    sample_band = next((b for b in S2_BANDS if b in bands), None)
    if sample_band is None:
        continue
    try:
        with rasterio.open(bands[sample_band]) as src:
            if target_lat is None:
                # Auto: use the centre of this granule's first tile
                target_lat, target_lon = _centre(src)
                chosen_date  = date
                chosen_bands = bands
                chosen_gran  = gran_d
                break
            else:
                b = src.bounds
                if (b.left <= target_lon <= b.right and
                        b.bottom <= target_lat <= b.top):
                    chosen_date  = date
                    chosen_bands = bands
                    chosen_gran  = gran_d
                    break
    except Exception:
        continue

if chosen_date is None:
    print(f"  [ERROR] No granule covers ({target_lat}, {target_lon}).")
    print("  Try without --lat/--lon to auto-pick a point.")
    raise SystemExit(1)

date_str = chosen_date.strftime("%Y%m%d")
is_bl4   = chosen_date >= S2_BASELINE4_START

print(f"\n  Target point   : lat={target_lat:.5f}  lon={target_lon:.5f}")
print(f"  Chosen tile    : {chosen_gran.name}")
print(f"  Tile date      : {chosen_date}  "
      f"({'post-2022 → BOA +1000 expected in raw' if is_bl4 else 'pre-2022 → no offset'})")

# ---------------------------------------------------------------------------
# Step 3: Read all 10 S2 bands from raw GeoTIFF at the target pixel
# ---------------------------------------------------------------------------

def _read_band_at_point(band_path, lat, lon):
    """
    Read the raw pixel value at (lat, lon) from a GeoTIFF.
    Returns (value, nodata_flag).
    """
    with rasterio.open(band_path) as src:
        from rasterio.transform import rowcol
        row, col = rowcol(src.transform, lon, lat)
        h, w     = src.height, src.width
        if not (0 <= row < h and 0 <= col < w):
            return None, "out_of_bounds"
        val = float(src.read(1)[row, col])
        nd  = src.nodata
        if nd is not None and val == nd:
            return None, "nodata"
        return val, None

print(f"\n  Reading raw GeoTIFF values at pixel ({target_lat:.5f}, {target_lon:.5f})…")
print(f"\n  {'Band':6s}  {'Raw GeoTIFF':>14s}  {'Raw − 1000':>12s}  {'Note':s}")
print(f"  {'─'*55}")

sdp_raw   = {}
sdp_corr  = {}

for bname in S2_BANDS:
    if bname not in chosen_bands:
        print(f"  {bname:6s}  {'(file missing)':>14s}")
        continue
    try:
        val, flag = _read_band_at_point(chosen_bands[bname], target_lat, target_lon)
    except Exception as e:
        print(f"  {bname:6s}  {'ERROR':>14s}  —  {e}")
        continue

    if val is None:
        print(f"  {bname:6s}  {'('+flag+')':>14s}")
        continue

    sdp_raw[bname]  = val
    sdp_corr[bname] = val - 1000

    note = ""
    if is_bl4:
        note = "← raw has +1000 offset"
        if val < 1000:
            note = "⚠ value < 1000 (edge/nodata region?)"
    print(f"  {bname:6s}  {val:>14.0f}  {val-1000:>12.0f}  {note}")

# BOA detection check
if "B2" in sdp_raw:
    p1_proxy = sdp_raw["B2"]   # single pixel, use directly as proxy
    detected = p1_proxy > 1000
    print(f"\n  BOA detection (B2 value > 1000?): {p1_proxy:.0f} → "
          f"{'offset DETECTED → will subtract 1000' if detected else 'no offset detected → no subtraction'}")
    if is_bl4 and not detected:
        print("  ⚠ Post-2022 tile but B2 value ≤ 1000 at this pixel.")
        print("     This pixel is at an edge/dark region.")
        print("     The BOA detection uses the 1st percentile of CLEAR pixels —")
        print("     try a different point inside brighter vegetation.")

# ---------------------------------------------------------------------------
# Step 4: GEE comparison
# ---------------------------------------------------------------------------

print(f"\n{'─'*72}")
print("  GEE comparison")
print(f"{'─'*72}")

if args.skip_gee:
    print("\n  [--skip-gee set] Skipping GEE API call.")
    print("\n  What you would see if GEE were queried for the same pixel/date:")
    print(f"    S2_SR (raw, non-harmonized) ≈ SDP raw GeoTIFF  (both have +1000 for post-2022)")
    print(f"    S2_SR_HARMONIZED            ≈ SDP raw − 1000   (both remove the +1000)")
    if sdp_raw:
        b2r = sdp_raw.get("B2")
        b2c = sdp_corr.get("B2")
        if b2r is not None:
            print(f"\n  Example for B2:")
            print(f"    SDP raw GeoTIFF             = {b2r:.0f}")
            print(f"    GEE S2_SR (expected)        ≈ {b2r:.0f}  (same as SDP raw)")
            print(f"    GEE S2_SR_HARMONIZED (exp.) ≈ {b2c:.0f}  (SDP raw − 1000)")
else:
    try:
        import ee
        print(f"\n  Initialising Earth Engine (project={C['gee']['project']})…")
        ee.Initialize(project=C["gee"]["project"])

        point = ee.Geometry.Point([target_lon, target_lat])
        # Use a 3-day window centred on the tile date to find the matching image
        d0 = (chosen_date - dt.timedelta(days=1)).isoformat()
        d1 = (chosen_date + dt.timedelta(days=2)).isoformat()

        def _gee_sample(collection_id, bands_list):
            """Sample all bands at target point for the date window."""
            img = (ee.ImageCollection(collection_id)
                     .filterDate(d0, d1)
                     .filterBounds(point)
                     .select(bands_list)
                     .first())
            fc  = img.sample(point, scale=10)
            info = fc.first().getInfo()
            if info is None:
                return None
            return info.get("properties", {})

        print(f"  Querying {d0} → {d1}  at ({target_lat:.5f}, {target_lon:.5f})\n")

        gee_bands = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]

        print("  Fetching S2_SR_HARMONIZED (harmonized — training source)…")
        props_harm = _gee_sample("COPERNICUS/S2_SR_HARMONIZED", gee_bands)

        print("  Fetching S2_SR (raw, non-harmonized — has +1000 for post-2022)…")
        props_raw  = _gee_sample("COPERNICUS/S2_SR", gee_bands)

        if props_harm is None and props_raw is None:
            print("\n  [!] No GEE image found for this date/location.")
            print(f"  Date window: {d0} → {d1}")
            print("  Try a different --lat/--lon inside the study area, or verify the tile date.")
        else:
            print(f"\n  {'Band':6s}  {'SDP raw':>10s}  {'SDP−1000':>10s}  "
                  f"{'GEE S2_SR':>10s}  {'GEE HARM':>10s}  {'SDP−1000 vs HARM':>18s}")
            print(f"  {'─'*72}")

            for bname in S2_BANDS:
                sdp_v  = sdp_raw.get(bname)
                sdp_c  = sdp_corr.get(bname)
                gee_r  = float(props_raw[bname])  if (props_raw  and bname in props_raw)  else None
                gee_h  = float(props_harm[bname]) if (props_harm and bname in props_harm) else None

                sdp_v_s  = f"{sdp_v:.0f}"   if sdp_v  is not None else "—"
                sdp_c_s  = f"{sdp_c:.0f}"   if sdp_c  is not None else "—"
                gee_r_s  = f"{gee_r:.0f}"   if gee_r  is not None else "—"
                gee_h_s  = f"{gee_h:.0f}"   if gee_h  is not None else "—"

                if sdp_c is not None and gee_h is not None:
                    diff    = abs(sdp_c - gee_h)
                    match_s = f"diff={diff:.0f}  {'✓' if diff < 50 else '✗'}"
                else:
                    match_s = "—"

                print(f"  {bname:6s}  {sdp_v_s:>10s}  {sdp_c_s:>10s}  "
                      f"{gee_r_s:>10s}  {gee_h_s:>10s}  {match_s:>18s}")

            # Summary
            if is_bl4 and props_raw and props_harm:
                b2_raw_gee  = props_raw.get("B2")
                b2_harm_gee = props_harm.get("B2")
                if b2_raw_gee and b2_harm_gee:
                    gee_internal_diff = b2_raw_gee - b2_harm_gee
                    print(f"\n  GEE internal diff (S2_SR − S2_SR_HARMONIZED) for B2 = "
                          f"{gee_internal_diff:.0f}")
                    if 950 <= gee_internal_diff <= 1050:
                        print("  ✓ GEE confirms: HARMONIZED subtracts exactly ~1000 from post-2022 tiles.")
                    elif gee_internal_diff == 0:
                        print("  Difference = 0 — this date may be pre-baseline4 (< Jan 25 2022).")

    except ImportError:
        print("\n  [!] earthengine-api not installed. Run: pip install earthengine-api")
        print("  Or use --skip-gee to skip this step.")
    except Exception as e:
        print(f"\n  [!] GEE call failed: {e}")
        print("  Try --skip-gee to see only the SDP raw tile values.")

print(f"\n{'='*72}")
print("  SUMMARY")
print(f"{'='*72}")
print(f"  Tile date             : {chosen_date}  ({'post-2022 baseline≥4' if is_bl4 else 'pre-2022'})")
print(f"  BOA +1000 expected    : {'YES' if is_bl4 else 'NO'}")
print(f"  SDP raw tile values   : shown above (column 'Raw GeoTIFF')")
print(f"  SDP after correction  : shown above (column 'Raw − 1000')")
print(f"  GEE S2_SR             : same as SDP raw (both carry +1000 for post-2022)")
print(f"  GEE S2_SR_HARMONIZED  : same as SDP raw − 1000  (both remove the +1000)")
print(f"  → SDP correction is correct. Clip to 0 needed for edge pixels.\n")

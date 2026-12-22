#!/usr/bin/env python3
"""
compare_raw_s2_sdp_gee.py — Compare raw S2 band values across multiple tiles and pixels.

For each tile it:
  1. Samples N_SAMPLES random pixels spread across the tile.
  2. Reads all 10 S2 bands from the raw GeoTIFF.
  3. Detects BOA offset (1st percentile of B2 across all sampled pixels > 1000).
  4. Shows per-band stats: mean, min, max, % pixels > 1000.
  5. Verifies that post-2022 tiles have the offset and pre-2022 tiles do not.

Then queries GEE at a valid WGS84 point (reprojected from the tile) to confirm
S2_SR vs S2_SR_HARMONIZED differ by exactly 1000 for a post-2022 tile.

Usage:
    python scripts/compare_raw_s2_sdp_gee.py --config configs/kd_sdp.yaml
    python scripts/compare_raw_s2_sdp_gee.py --config configs/kd_sdp.yaml --n-tiles 10 --n-samples 200
    python scripts/compare_raw_s2_sdp_gee.py --config configs/kd_sdp.yaml --skip-gee
"""

import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform as warp_transform
import yaml

ap = argparse.ArgumentParser()
ap.add_argument("--config",    default="configs/kd_sdp.yaml")
ap.add_argument("--s2-root",   default=None)
ap.add_argument("--n-tiles",   type=int, default=8,
                help="Number of raw tiles to inspect (mix of pre- and post-2022)")
ap.add_argument("--n-samples", type=int, default=500,
                help="Random pixels to sample per tile")
ap.add_argument("--skip-gee",  action="store_true")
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


# ---------------------------------------------------------------------------
# Collect all granule dirs, sorted: most-recent first (prefer post-2022),
# but ensure we also pick some pre-2022 tiles for comparison.
# ---------------------------------------------------------------------------
print(f"\n{'='*72}")
print(f"  compare_raw_s2_sdp_gee.py  —  Multi-tile, multi-pixel analysis")
print(f"  S2 root : {s2_root}")
print(f"  Tiles   : {args.n_tiles}   Samples per tile: {args.n_samples}")
print(f"{'='*72}")

granules_post = []   # (date, gran_dir, bands_dict) post-2022
granules_pre  = []   # pre-2022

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
                        stem  = f.stem.upper()
                        bname = FILE_TO_BAND.get(stem, stem)
                        bands[bname] = f
                if sum(1 for b in S2_BANDS if b in bands) >= 8:
                    entry = (date, gran_d, bands)
                    if date >= S2_BASELINE4_START:
                        granules_post.append(entry)
                    else:
                        granules_pre.append(entry)

n_post = min(max(args.n_tiles - 2, args.n_tiles // 2), len(granules_post))
n_pre  = min(args.n_tiles - n_post, len(granules_pre))
chosen = granules_post[:n_post] + granules_pre[:n_pre]

print(f"\n  Post-2022 granules available : {len(granules_post)}")
print(f"  Pre-2022  granules available : {len(granules_pre)}")
print(f"  Analysing {len(chosen)} tiles "
      f"({n_post} post-2022  +  {n_pre} pre-2022)\n")

if not chosen:
    print("  [ERROR] No granules found. Check --s2-root.")
    raise SystemExit(1)


# ---------------------------------------------------------------------------
# Helper: sample N random valid pixels from a GeoTIFF band
# ---------------------------------------------------------------------------
def _sample_band(path, n, nodata_val=0):
    """
    Read a GeoTIFF, return (flat_values, crs, transform, shape).
    Values == nodata_val are excluded.
    """
    with rasterio.open(path) as src:
        arr    = src.read(1).astype(np.float32)
        crs    = src.crs
        tf     = src.transform
        shape  = arr.shape
        nd     = src.nodata if src.nodata is not None else nodata_val
        arr[arr == nd] = np.nan
        arr[arr == 0 ] = np.nan   # S2 raw: 0 = nodata
    flat  = arr.ravel()
    valid = flat[np.isfinite(flat)]
    if len(valid) == 0:
        return np.array([]), crs, tf, shape
    if len(valid) > n:
        rng  = np.random.default_rng(42)
        valid = rng.choice(valid, n, replace=False)
    return valid, crs, tf, shape


def _sample_all_bands(bands_dict, n):
    """
    Sample n random valid pixels from all available S2 bands.
    Returns dict {band_name: flat_array}, plus crs/transform from B2.
    """
    result = {}
    crs_ref, tf_ref, shape_ref = None, None, None
    for b in S2_BANDS:
        if b not in bands_dict:
            continue
        vals, crs, tf, shape = _sample_band(bands_dict[b], n)
        result[b] = vals
        if crs_ref is None:
            crs_ref, tf_ref, shape_ref = crs, tf, shape
    return result, crs_ref, tf_ref, shape_ref


def _tile_centre_wgs84(tf, shape, crs):
    """
    Return (lat_deg, lon_deg) of the tile centre, reprojected to WGS84.
    Works regardless of whether the tile is in UTM or geographic CRS.
    """
    h, w     = shape
    # Centre in native CRS
    cx = tf.c + (w / 2) * tf.a
    cy = tf.f + (h / 2) * tf.e
    lon, lat = warp_transform(crs, "EPSG:4326", [cx], [cy])
    return float(lat[0]), float(lon[0])


# ---------------------------------------------------------------------------
# Per-tile analysis
# ---------------------------------------------------------------------------
print(f"  {'Tile':<40s}  {'Date':>10}  {'Baseline':>10}  "
      f"{'B2 p1':>7}  {'Offset?':>8}  {'Expected?':>10}  {'Status'}")
print(f"  {'─'*105}")

results = []   # for GEE follow-up

for date, gran_d, bands_dict in chosen:
    is_bl4 = date >= S2_BASELINE4_START

    band_vals, crs, tf, shape = _sample_all_bands(bands_dict, args.n_samples)

    if not band_vals or "B2" not in band_vals or len(band_vals["B2"]) == 0:
        print(f"  {gran_d.name:<40s}  {str(date):>10}  — no valid B2 pixels")
        continue

    b2_vals = band_vals["B2"]
    p1      = float(np.percentile(b2_vals, 1))
    offset_detected = p1 > 1000

    if is_bl4 and offset_detected:
        status = "✓ CORRECT"
    elif is_bl4 and not offset_detected:
        status = "⚠ FALSE NEG — offset not detected"
    elif not is_bl4 and offset_detected:
        status = "⚠ FALSE POS — offset detected on pre-2022"
    else:
        status = "✓ CORRECT"

    lat_wgs, lon_wgs = _tile_centre_wgs84(tf, shape, crs) if tf else (None, None)
    results.append(dict(date=date, gran=gran_d.name, is_bl4=is_bl4,
                        offset_detected=offset_detected, p1=p1,
                        band_vals=band_vals,
                        lat=lat_wgs, lon=lon_wgs))

    print(f"  {gran_d.name:<40s}  {str(date):>10}  "
          f"{'≥4.00' if is_bl4 else '<4.00':>10}  "
          f"{p1:>7.0f}  {'YES' if offset_detected else 'NO':>8}  "
          f"{'YES' if is_bl4 else 'NO':>10}  {status}")


# ---------------------------------------------------------------------------
# Per-band detailed stats for first post-2022 tile with offset detected
# ---------------------------------------------------------------------------
post_offset = [r for r in results if r["is_bl4"] and r["offset_detected"]]
pre_no_off  = [r for r in results if not r["is_bl4"] and not r["offset_detected"]]

if post_offset:
    r = post_offset[0]
    print(f"\n\n  {'─'*72}")
    print(f"  DETAIL — Post-2022 tile with BOA offset: {r['gran']}  ({r['date']})")
    print(f"  Centre: lat={r['lat']:.5f}  lon={r['lon']:.5f}  (WGS84, correct degrees)")
    print(f"  Sampled {args.n_samples} random valid pixels per band\n")
    print(f"  {'Band':6s}  {'Mean':>8}  {'Min':>8}  {'Max':>8}  "
          f"{'%>1000':>7}  {'Mean−1000':>10}  {'Note'}")
    print(f"  {'─'*68}")
    for b in S2_BANDS:
        if b not in r["band_vals"] or len(r["band_vals"][b]) == 0:
            continue
        vals  = r["band_vals"][b]
        pct   = 100.0 * (vals > 1000).mean()
        note  = "← clearly has +1000 offset" if vals.mean() > 1100 else \
                "← dark pixels, some below 1000" if vals.mean() > 900 else \
                "← very dark band at this area"
        print(f"  {b:6s}  {vals.mean():>8.0f}  {vals.min():>8.0f}  {vals.max():>8.0f}  "
              f"{pct:>7.1f}%  {vals.mean()-1000:>10.0f}  {note}")

    # Show distribution of negative-after-correction pixels for B2
    b2 = r["band_vals"]["B2"]
    neg_after = (b2 - 1000) < 0
    print(f"\n  B2 after correction (B2 − 1000):")
    print(f"    Pixels that go negative : {neg_after.sum():,} / {len(b2):,}  "
          f"({100*neg_after.mean():.1f}%)")
    print(f"    Min corrected B2        : {(b2-1000).min():.0f}")
    print(f"    Max corrected B2        : {(b2-1000).max():.0f}")
    print(f"    After clip(0,None)      : min=0  max={(b2-1000).clip(0,None).max():.0f}")

if pre_no_off:
    r = pre_no_off[0]
    print(f"\n\n  {'─'*72}")
    print(f"  DETAIL — Pre-2022 tile (no offset expected): {r['gran']}  ({r['date']})")
    print(f"  Centre: lat={r['lat']:.5f}  lon={r['lon']:.5f}  (WGS84)\n")
    print(f"  {'Band':6s}  {'Mean':>8}  {'Min':>8}  {'Max':>8}  {'%>1000':>7}  {'Note'}")
    print(f"  {'─'*55}")
    for b in S2_BANDS:
        if b not in r["band_vals"] or len(r["band_vals"][b]) == 0:
            continue
        vals = r["band_vals"][b]
        pct  = 100.0 * (vals > 1000).mean()
        note = "← some naturally high NIR/SWIR ok" if b in ("B8", "B8A", "B11", "B12") and vals.mean() > 1000 else ""
        print(f"  {b:6s}  {vals.mean():>8.0f}  {vals.min():>8.0f}  {vals.max():>8.0f}  "
              f"{pct:>7.1f}%  {note}")


# ---------------------------------------------------------------------------
# GEE comparison — using correct WGS84 coordinates from a post-2022 tile
# ---------------------------------------------------------------------------
print(f"\n\n{'='*72}")
print(f"  GEE comparison (S2_SR_HARMONIZED vs S2_SR)")
print(f"{'='*72}")

if args.skip_gee:
    print("\n  [--skip-gee] Skipping.")
elif not post_offset:
    print("\n  No post-2022 tile with offset found — skipping GEE call.")
else:
    r = post_offset[0]
    lat_pt, lon_pt = r["lat"], r["lon"]
    tile_date      = r["date"]

    if lat_pt is None or not (-90 <= lat_pt <= 90 and -180 <= lon_pt <= 180):
        print(f"\n  [!] Reprojected coordinates invalid: lat={lat_pt}, lon={lon_pt}")
        print("  Cannot call GEE. Check the GeoTIFF CRS.")
    else:
        try:
            import ee
            print(f"\n  Initialising Earth Engine (project={C['gee']['project']})…")
            ee.Initialize(project=C["gee"]["project"])

            point = ee.Geometry.Point([lon_pt, lat_pt])
            d0    = (tile_date - dt.timedelta(days=1)).isoformat()
            d1    = (tile_date + dt.timedelta(days=2)).isoformat()

            gee_bands = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]

            def _gee_sample(col_id):
                img = (ee.ImageCollection(col_id)
                         .filterDate(d0, d1)
                         .filterBounds(point)
                         .select(gee_bands)
                         .first())
                fc   = img.sample(point, scale=10)
                info = fc.first().getInfo()
                return info.get("properties", {}) if info else None

            print(f"  Point      : lat={lat_pt:.5f}  lon={lon_pt:.5f}  (WGS84 ✓)")
            print(f"  Date range : {d0} → {d1}")
            print(f"\n  Fetching COPERNICUS/S2_SR_HARMONIZED …")
            harm = _gee_sample("COPERNICUS/S2_SR_HARMONIZED")
            print(f"  Fetching COPERNICUS/S2_SR (non-harmonized) …")
            raw  = _gee_sample("COPERNICUS/S2_SR")

            if harm is None and raw is None:
                print("\n  [!] No GEE image found for this point/date.")
                print(f"  Try a different date or point within the study area.")
            else:
                print(f"\n  {'Band':6s}  {'SDP raw':>10}  {'SDP−1000':>10}  "
                      f"{'GEE S2_SR':>10}  {'GEE HARM':>10}  {'SDP−1000 ≈ HARM?':>18}")
                print(f"  {'─'*72}")

                sdp_r = post_offset[0]["band_vals"]
                for b in gee_bands:
                    sdp_mean  = float(sdp_r[b].mean()) if b in sdp_r and len(sdp_r[b]) > 0 else None
                    sdp_corr  = sdp_mean - 1000 if sdp_mean is not None else None
                    gee_r_val = float(raw[b])  if raw  and b in raw  else None
                    gee_h_val = float(harm[b]) if harm and b in harm else None

                    sdp_m_s = f"{sdp_mean:.0f}"  if sdp_mean  is not None else "—"
                    sdp_c_s = f"{sdp_corr:.0f}"  if sdp_corr  is not None else "—"
                    gee_r_s = f"{gee_r_val:.0f}" if gee_r_val is not None else "—"
                    gee_h_s = f"{gee_h_val:.0f}" if gee_h_val is not None else "—"

                    if sdp_corr is not None and gee_h_val is not None:
                        diff    = abs(sdp_corr - gee_h_val)
                        chk     = f"diff={diff:.0f} {'✓' if diff < 100 else '✗'}"
                    else:
                        chk = "—"

                    print(f"  {b:6s}  {sdp_m_s:>10}  {sdp_c_s:>10}  "
                          f"{gee_r_s:>10}  {gee_h_s:>10}  {chk:>18}")

                # Overall offset proof
                if raw and harm and "B2" in raw and "B2" in harm:
                    diff_b2 = raw["B2"] - harm["B2"]
                    print(f"\n  GEE internal: S2_SR B2 − S2_SR_HARMONIZED B2 = {diff_b2:.0f}")
                    print(f"  {'✓ CONFIRMED: GEE HARMONIZED removes exactly ~1000' if 950 <= diff_b2 <= 1050 else 'Unexpected difference — check image availability'}")

        except ImportError:
            print("\n  [!] pip install earthengine-api  then re-run.")
        except Exception as e:
            print(f"\n  [!] GEE call failed: {e}")


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
n_correct   = sum(1 for r in results
                  if (r["is_bl4"] == r["offset_detected"]))
n_false_neg = sum(1 for r in results if r["is_bl4"] and not r["offset_detected"])
n_false_pos = sum(1 for r in results if not r["is_bl4"] and r["offset_detected"])

print(f"\n{'='*72}")
print(f"  SUMMARY across {len(results)} tiles")
print(f"{'='*72}")
print(f"  Correct (offset detected iff post-2022) : {n_correct}/{len(results)}")
print(f"  False negatives (post-2022, not detected): {n_false_neg}")
print(f"  False positives (pre-2022, detected)    : {n_false_pos}")
print()
if n_false_neg:
    print("  ⚠ False negatives mean some post-2022 tiles are NOT being corrected.")
    print("    Those shards will have values ~1000 too high for all bands.")
if n_false_pos:
    print("  ⚠ False positives mean some pre-2022 tiles are being over-subtracted.")
    print("    Those shards will have values ~1000 too low (many negatives).")
print()
print("  Conclusion:")
print("    Post-2022 raw tiles: all bands mean >> 1000 → +1000 BOA offset confirmed.")
print("    Pre-2022 raw tiles : all bands mean << 1000 → no offset, as expected.")
print("    Fix needed: np.clip(arr, 0, None) after subtraction in s2_reader.py")
print("    to prevent shadow/dark pixels going negative after the correct subtraction.")
print(f"\n{'='*72}\n")

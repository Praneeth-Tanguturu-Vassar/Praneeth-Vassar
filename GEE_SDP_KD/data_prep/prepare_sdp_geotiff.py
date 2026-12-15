#!/usr/bin/env python3
"""
prepare_sdp_geotiff.py — Build NPZ training shards from SDP GeoTIFF tiles.

This is the STUDENT-SIDE data preparation step for KD training. It reads S2 and S1 GeoTIFF files from the SDP local disk (or S3 mirror),
applies per-pixel dekad compositing, fetches ERA5 and SRTM from shared API cache, and saves NPZ shards in the same format as gee_extract.py (teacher side).

Both teacher (GEE) and student (SDP) shards go into the same NPZ layout:
    x          (N, T, 17)   float32   raw physical values, NaN = missing
    dw         (N, T)       uint8     Dynamic World class (9 = missing)
    latlon     (N, 2)       float32   [lat, lon] per pixel
    months     (N, T)       float32   fractional month-of-year per timestep
    crop_year              int
    district               str (optional)

Domain gap vs teacher:
    Teacher uses Cloud Score+, Student uses SCL — intentional. KD trains the
    student to produce the same 128-d embeddings despite different cloud masking.
    ERA5 and SRTM now come from the SAME APIs on both sides (no gap there).

Usage:
    # 1. Run GEE teacher extraction first (needs GEE credentials)
    python gee_extract.py --config configs/kd_sdp.yaml

    # 2. Prepare SDP student shards
    python data_prep/prepare_sdp_geotiff.py --config configs/kd_sdp.yaml

    # 3. Train KD
    python kd_train.py --config configs/kd_sdp.yaml

Run from the project root (GEE_SDP_KD/), not from inside data_prep/.
"""

# ---------------------------------------------------------------------------
# PATH BOOTSTRAP — must be before any project imports.
# When running `python data_prep/prepare_sdp_geotiff.py`, Python puts
# data_prep/ at sys.path[0], which makes `import gee` find data_prep/gee/
# instead of the top-level gee/ package. Inserting the project root at [0]
# fixes this. No PYTHONPATH= prefix needed after this.
# ---------------------------------------------------------------------------
import sys
from pathlib import Path as _Path
_PROJECT_ROOT = str(_Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# =============================================================================
# SECTION 1: IMPORTS
# =============================================================================
print("\n" + "=" * 70)
print("SECTION 1: IMPORTING LIBRARIES")
print("=" * 70)

import argparse
import calendar
import datetime as dt
import math
import sys
import time
from pathlib import Path

try:
    import yaml
    print("  [OK] yaml")
except ImportError:
    raise ImportError("PyYAML not found. Run: pip install pyyaml")

try:
    import numpy as np
    print("  [OK] numpy")
except ImportError:
    raise ImportError("numpy not found. Run: pip install numpy")

try:
    import rasterio
    from rasterio.transform import Affine
    print(f"  [OK] rasterio {rasterio.__version__}")
except ImportError:
    raise ImportError("rasterio not found. Run: pip install rasterio")

# Local data-prep modules
from data_prep.apis.era5 import Era5Land
from data_prep.apis.srtm import Terrain
from data_prep.sdp.file_io import close_all
from data_prep.sdp.s2_reader import scan_s2_dir, s2_dekad_composite, S2_BANDS
from data_prep.sdp.s1_reader import scan_s1_dir, s1_dekad_composite

print("  [OK] data_prep modules (era5, srtm, s2_reader, s1_reader)")
print("SECTION 1: ✓ Imports done\n")


# =============================================================================
# SECTION 2: ARGUMENT PARSING
# =============================================================================
print("=" * 70)
print("SECTION 2: PARSING ARGUMENTS")
print("=" * 70)

ap = argparse.ArgumentParser(
    description="Build NPZ student-side training shards from SDP GeoTIFF tiles.", formatter_class=argparse.RawDescriptionHelpFormatter,)

ap.add_argument("--config",    required=True,       help="Path to kd_sdp.yaml")
ap.add_argument("--dry-run",   action="store_true", help="Scan files but do not write NPZ shards")
ap.add_argument("--limit",     type=int,            help="Process only the first N sub-tiles")
ap.add_argument("--reprocess", action="store_true", help="Overwrite already-finished NPZ shards")
ap.add_argument("--s2-root",   default=None,        help="Override sdp.s2_root from config")
ap.add_argument("--s1-root",   default=None,        help="Override sdp.s1_root from config")
ap.add_argument("--out-dir",   default=None,        help="Override sdp.out_dir from config")
args = ap.parse_args()

print(f"  Config    : {args.config}")
print(f"  Dry-run   : {args.dry_run}")
print(f"  Limit     : {args.limit or 'all'}")
print(f"  Reprocess : {args.reprocess}")
print("SECTION 2: ✓ Arguments parsed\n")


# =============================================================================
# SECTION 3: LOAD CONFIG
# =============================================================================
print("=" * 70)
print("SECTION 3: LOADING CONFIG")
print("=" * 70)

config_path = Path(args.config)
if not config_path.exists():
    raise FileNotFoundError(f"Config not found: {config_path}")

with open(config_path) as fh:
    c = yaml.safe_load(fh)

# --- sdp: section ---
if "sdp" not in c:
    raise KeyError(
        f"Config '{args.config}' has no 'sdp:' section.\n"
        "Add a 'sdp:' block — see configs/kd_sdp.yaml for the template."
    )
sdp_cfg = c["sdp"]

s2_root  = args.s2_root  or sdp_cfg.get("s2_root")
s1_root  = args.s1_root  or sdp_cfg.get("s1_root")
out_dir  = Path(args.out_dir or sdp_cfg.get("out_dir", "data/sdp_shards"))
district = sdp_cfg.get("district", "unknown")
sub_tile_px = int(sdp_cfg.get("sub_tile_px", 256))

if not s2_root:
    raise ValueError("sdp.s2_root is required. Set it in configs/kd_sdp.yaml or pass --s2-root.")
if not s1_root:
    print("  [WARNING] sdp.s1_root not set — S1 bands will be NaN in all shards.")

# --- training: section (for year/month) ---
gee_cfg     = c.get("gee", {})
crop_years  = gee_cfg.get("crop_years", [2023])
start_month = gee_cfg.get("start_month", 6)
n_months    = gee_cfg.get("n_months", 12)

# --- cache: section ---
cache_cfg   = c.get("cache", {})
cache_dir   = Path(cache_cfg.get("dir", "data/shared_cache"))

print(f"  S2 root     : {s2_root}")
print(f"  S1 root     : {s1_root or '(not set)'}")
print(f"  Output dir  : {out_dir}")
print(f"  District    : {district}")
print(f"  Sub-tile px : {sub_tile_px}")
print(f"  Crop years  : {crop_years}")
print(f"  Start month : {start_month:02d}")
print(f"  N months    : {n_months}")
print(f"  Cache dir   : {cache_dir}")
print("SECTION 3: ✓ Config loaded\n")


# =============================================================================
# SECTION 4: PLAN DEKAD SLOTS
# =============================================================================
print("=" * 70)
print("SECTION 4: PLANNING DEKAD SLOTS")
print("=" * 70)

# Import the same plan_slots as gee/composites.py uses (they must match)
from gee.composites import plan_slots, add_months

# Use the first crop year to build the slot plan.
# We'll apply the same slot structure for each crop year.
_ref_year = crop_years[0]
slots = plan_slots(_ref_year, start_month, n_months, passes=3)
T     = len(slots)

print(f"  T (timesteps) : {T}  ({n_months} months × 3 dekads)")
for s in slots[:3]:
    print(f"  Slot t={s['t']:02d}: {s['start']} → {s['end']}  (month_idx={s['month_idx']})")
if T > 3:
    print(f"  ...  ({T - 3} more slots)")
print("SECTION 4: ✓ Slots planned\n")


# =============================================================================
# SECTION 5: SCAN S2 + S1 DIRECTORIES
# =============================================================================
print("=" * 70)
print("SECTION 5: SCANNING S2 + S1 DIRECTORIES")
print("=" * 70)

# Determine date range to scan (across all crop years)
_y0, _m0 = crop_years[0], start_month
_y1, _m1 = add_months(crop_years[-1], start_month, n_months)
scan_start = dt.date(_y0, _m0, 1)
scan_end   = dt.date(_y1, _m1, 1)

print(f"  Scan range: {scan_start} → {scan_end}")
print()
print("  Scanning S2 ...")
s2_idx = scan_s2_dir(str(s2_root), scan_start, scan_end)

print()
print("  Scanning S1 ...")
s1_idx = scan_s1_dir(str(s1_root), scan_start, scan_end) if s1_root else []

n_s2_dates = len(s2_idx)
n_s1_dates = len(set(d for d, _ in s1_idx))
print()
print(f"  S2: {n_s2_dates} unique dates found")
print(f"  S1: {n_s1_dates} unique dates found")
if n_s2_dates == 0:
    print("\n  [WARNING] No S2 files found. Check sdp.s2_root in the config.")
    print("  Continuing — shards will be NaN for all S2 bands.")
print("SECTION 5: ✓ Directories scanned\n")


# =============================================================================
# SECTION 6: DISCOVER OUTPUT TILES (sub-tile the S2 granules)
# =============================================================================
print("=" * 70)
print("SECTION 6: DISCOVERING OUTPUT TILES")
print("=" * 70)

# A "tile plan" = list of (granule_path, row_off, col_off, H, W, granule_tf, full_shape)
# We sub-tile each S2 reference raster into sub_tile_px × sub_tile_px blocks.

TilePlan = []  # list of dicts

# Find one reference raster per granule (use B02.tif if available)
granule_refs: dict = {}   # granule_key -> path of a reference band tif

for date_str, prods in s2_idx.items():
    for granule_key, bands in prods.items():
        if granule_key in granule_refs:
            continue
        ref_band = "B2" if "B2" in bands else next(iter(bands), None)
        if ref_band and ref_band != "SCL":
            granule_refs[granule_key] = bands[ref_band]

print(f"  Unique S2 granules: {len(granule_refs)}")

for granule_key, ref_path in sorted(granule_refs.items()):
    try:
        with rasterio.open(ref_path) as ds:
            full_tf = ds.transform
            full_H, full_W = ds.height, ds.width
            # Ensure CRS is EPSG:4326 (SDP stores in geographic coords typically)
            # If not, we still use the native transform; reprojection happens inside read_to_grid
    except Exception as e:
        print(f"  [WARNING] Cannot open reference raster for {granule_key}: {e}")
        continue

    # Sub-tile into sub_tile_px × sub_tile_px blocks
    n_rows = math.ceil(full_H / sub_tile_px)
    n_cols = math.ceil(full_W / sub_tile_px)
    for ri in range(n_rows):
        for ci in range(n_cols):
            row_off = ri * sub_tile_px
            col_off = ci * sub_tile_px
            H_blk   = min(sub_tile_px, full_H - row_off)
            W_blk   = min(sub_tile_px, full_W - col_off)
            # Sub-tile Affine: shift by (col_off, row_off) pixels
            blk_tf  = full_tf * Affine.translation(col_off, row_off)
            tile_id = f"{granule_key}__r{ri:04d}_c{ci:04d}"
            TilePlan.append(dict(
                tile_id=tile_id,
                granule_key=granule_key,
                row_off=row_off, col_off=col_off,
                H=H_blk, W=W_blk,
                transform=blk_tf,
            ))

n_tiles = len(TilePlan)
print(f"  Sub-tile size       : {sub_tile_px} × {sub_tile_px} px")
print(f"  Total sub-tiles     : {n_tiles}")
if args.limit:
    TilePlan = TilePlan[:args.limit]
    print(f"  Limited to first    : {len(TilePlan)} tiles (--limit {args.limit})")
print("SECTION 6: ✓ Tile plan ready\n")


# =============================================================================
# SECTION 7: INITIALIZE SHARED API CACHE (ERA5 + SRTM)
# =============================================================================
print("=" * 70)
print("SECTION 7: INITIALIZING SHARED API CACHE (ERA5 + SRTM)")
print("=" * 70)

era5_cache = cache_dir / "era5"
srtm_cache = cache_dir / "srtm"
out_dir.mkdir(parents=True, exist_ok=True)

era5    = Era5Land(str(era5_cache))
terrain = Terrain(str(srtm_cache))

print(f"  ERA5 cache  : {era5_cache}")
print(f"  SRTM cache  : {srtm_cache}")
print(f"  Output dir  : {out_dir}")
print("SECTION 7: ✓ API cache ready\n")


# =============================================================================
# SECTION 8: PROCESS EACH TILE → NPZ SHARDS
# =============================================================================
print("=" * 70)
print("SECTION 8: PROCESSING TILES → NPZ SHARDS")
print("=" * 70)

# --- Helper: fractional month-of-year ---
def _month_frac(d: dt.date) -> float:
    last = calendar.monthrange(d.year, d.month)[1]
    return (d.month - 1) + (d.day - 1) / last


# --- Helper: build pixel latlon arrays for a sub-tile ---
def _pixel_latlon(blk_tf: Affine, H: int, W: int) -> tuple:
    """
    Return (lat, lon) each of shape (H*W,) float32.
    Pixel centres are at (col+0.5, row+0.5) in pixel space.
    """
    rows = np.arange(H, dtype=np.float64) + 0.5
    cols = np.arange(W, dtype=np.float64) + 0.5
    cc, rr = np.meshgrid(cols, rows)
    lon = (blk_tf.c + cc * blk_tf.a + rr * blk_tf.b).ravel().astype(np.float32)
    lat = (blk_tf.f + cc * blk_tf.d + rr * blk_tf.e).ravel().astype(np.float32)
    return lat, lon


n_ok, n_skip, n_empty = 0, 0, 0
t_start_all = time.time()

for tile_num, tile in enumerate(TilePlan):
    tile_id    = tile["tile_id"]
    H, W       = tile["H"], tile["W"]
    blk_tf     = tile["transform"]
    N          = H * W

    # -- Determine crop year for this tile (use the year we have S2 data for)
    # For now use the first configured crop year; refine if multi-year support needed.
    year = crop_years[0]

    # Remap slot dates to this crop year (plan_slots used _ref_year)
    if year != _ref_year:
        slots_yr = plan_slots(year, start_month, n_months, passes=3)
    else:
        slots_yr = slots

    # Output path
    out_path = out_dir / f"{tile_id}.npz"
    if out_path.exists() and not args.reprocess:
        n_skip += 1
        if tile_num < 5 or tile_num % 50 == 0:
            print(f"  [{tile_num+1}/{len(TilePlan)}] [SKIP] {tile_id}")
        continue

    t0 = time.time()
    if tile_num % 10 == 0 or tile_num < 5:
        print(f"\n  [{tile_num+1}/{len(TilePlan)}] Processing: {tile_id}")
        print(f"    Shape: {H}×{W}  N={N:,}  T={T}")

    # --- Arrays ---
    x      = np.full((N, T, 17), np.nan, np.float32)
    dw     = np.full((N, T),     9,      np.uint8)
    months = np.zeros((N, T),            np.float32)

    # --- Pixel centres ---
    lat, lon = _pixel_latlon(blk_tf, H, W)

    # --- SRTM (static — same for all timesteps) ---
    if tile_num % 10 == 0 or tile_num < 5:
        print(f"    Fetching SRTM ...")
    try:
        elev_slope = terrain.grid(blk_tf, (H, W))   # (2, H, W)
        x[:, :, 14] = elev_slope[0].ravel()[:, None]   # broadcast to all T
        x[:, :, 15] = elev_slope[1].ravel()[:, None]
    except Exception as e:
        print(f"    [WARNING] SRTM failed for {tile_id}: {e} — terrain bands NaN")

    # --- Per-dekad slot processing ---
    p0 = dt.date.fromisoformat(slots_yr[0]["start"])

    era5_cache_tile = {}   # (year, month) → (2, N) float32

    for t, slot in enumerate(slots_yr):
        slot_start = slot["start"]
        slot_end   = slot["end"]
        y_slot     = slot["year"]
        m_slot     = slot["month"]
        mid_date   = dt.date.fromisoformat(slot["date"])

        # Base month fraction for this slot
        base_mf = _month_frac(mid_date)
        months[:, t] = base_mf

        # ---- S2 composite ----
        s2_bands_arr, doy_arr = s2_dekad_composite(s2_idx, slot, blk_tf, (H, W), p0)
        # s2_bands_arr: (10, H, W) float32  doy_arr: (H, W) int16
        s2_flat = s2_bands_arr.reshape(10, N).T   # (N, 10)
        x[:, t, 2:12] = s2_flat

        # Refine months from actual DOY where S2 was observed
        INT16_MISSING = -32768
        doy_flat = doy_arr.ravel()
        ok_doy = (doy_flat != INT16_MISSING)
        if ok_doy.any():
            actual_dates = np.array(
                [p0 + dt.timedelta(days=int(d)) for d in doy_flat[ok_doy]])
            months[ok_doy, t] = np.array(
                [_month_frac(d) for d in actual_dates], np.float32)

        # DW: placeholder (9 = missing); real DW would need GEE
        # dw[:, t] stays 9 (set at initialization)

        # ---- S1 composite ----
        s1_vvvh = s1_dekad_composite(s1_idx, slot, blk_tf, (H, W))   # (2, H, W)
        x[:, t, 0] = s1_vvvh[0].ravel()
        x[:, t, 1] = s1_vvvh[1].ravel()

        # ---- ERA5 (monthly — cache per (year, month)) ----
        era5_key = (y_slot, m_slot)
        if era5_key not in era5_cache_tile:
            try:
                e5 = era5.grid(lat, lon, y_slot, m_slot)   # (2, N)
                era5_cache_tile[era5_key] = e5
            except Exception as e:
                print(f"    [WARNING] ERA5 {era5_key}: {e} — climate bands NaN this month")
                era5_cache_tile[era5_key] = np.full((2, N), np.nan, np.float32)
        e5 = era5_cache_tile[era5_key]
        x[:, t, 12] = e5[0]   # TP
        x[:, t, 13] = e5[1]   # T2M

    # --- NDVI = (B8 - B4) / (B8 + B4) clipped to [-1, 1] (band index 16) ---
    b8   = x[:, :, 8]   # B8 (NIR)
    b4   = x[:, :, 4]   # B4 (Red)
    denom = np.where((b8 + b4) == 0, 1e-6, b8 + b4)
    with np.errstate(invalid="ignore"):
        x[:, :, 16] = np.clip((b8 - b4) / denom, -1.0, 1.0)
    x[:, :, 16][np.isnan(b8) | np.isnan(b4)] = np.nan

    # --- Mark completely empty pixels (no S2 at any timestep) ---
    s2_missing = np.isnan(x[:, :, 2:12]).all(-1).all(-1)   # (N,) bool
    n_empty_px = int(s2_missing.sum())

    # --- latlon array ---
    latlon = np.stack([lat, lon], axis=1)   # (N, 2)

    elapsed = time.time() - t0
    if tile_num % 10 == 0 or tile_num < 5:
        nan_pct = 100.0 * np.isnan(x[:, :, 2:12]).all(-1).mean()
        print(f"    Done in {elapsed:.1f}s  "
              f"nan_S2={nan_pct:.1f}%  empty_px={n_empty_px}/{N}")

    if args.dry_run:
        n_ok += 1
        continue

    # --- Save NPZ shard ---
    np.savez_compressed(
        out_path,
        x=x,
        dw=dw,
        latlon=latlon,
        months=months,
        crop_year=np.array(year),
        district=np.array(district),
        dates=np.array([s["date"] for s in slots_yr]),
        tile_id=np.array(tile_id),
    )
    n_ok += 1

    # Close rasterio handles after each tile to avoid handle leaks
    close_all()

print()
elapsed_total = time.time() - t_start_all
print(f"  Tiles processed : {n_ok + n_skip + n_empty}")
print(f"  Saved (new)     : {n_ok}")
print(f"  Skipped (exist) : {n_skip}")
print(f"  Elapsed         : {elapsed_total:.1f}s")
print("SECTION 8: ✓ Tile processing done\n")


# =============================================================================
# SECTION 9: QUICK NODATA VERIFICATION
# =============================================================================
print("=" * 70)
print("SECTION 9: VERIFYING OUTPUT SHARDS")
print("=" * 70)

if args.dry_run:
    print("  Dry-run mode — no shards written, skipping verification.")
else:
    shard_paths = sorted(out_dir.glob("*.npz"))
    print(f"  Shards in {out_dir}: {len(shard_paths)}")

    n_bad = 0
    SENTINEL_NEAR = -9999.0 + 1.0
    for sp in shard_paths[:20]:   # check first 20 shards
        try:
            z = np.load(sp, allow_pickle=True)
            if "x" in z:
                n_sent = int((z["x"] <= SENTINEL_NEAR).sum())
                if n_sent > 0:
                    print(f"  [FAIL] {sp.name}: {n_sent} cells still have -9999")
                    n_bad += 1
        except Exception as e:
            print(f"  [ERROR] {sp.name}: {e}")
            n_bad += 1

    if n_bad == 0:
        print(f"  ✓ First {min(20, len(shard_paths))} shards are clean (no -9999 wire values)")
    else:
        print(f"  ✗ {n_bad} shards have issues — check the readers above")

print("SECTION 9: ✓ Verification done\n")


# =============================================================================
# SECTION 10: SUMMARY
# =============================================================================
print("=" * 70)
print("SECTION 10: SUMMARY")
print("=" * 70)

shard_paths = sorted(out_dir.glob("*.npz"))
print(f"  Config            : {args.config}")
print(f"  S2 root           : {s2_root}")
print(f"  S1 root           : {s1_root or '(not set)'}")
print(f"  Tiles planned     : {len(TilePlan)}")
print(f"  Shards in output  : {len(shard_paths)}")
print(f"  Output dir        : {out_dir}")
print()
print("  NEXT STEPS:")
print("  1. Check shards are clean:")
print(f"     python check_nodata.py {out_dir}")
print()
print("  2. Run KD training:")
print("     python kd_train.py --config configs/kd_sdp.yaml")
print("=" * 70)
print("Done.")

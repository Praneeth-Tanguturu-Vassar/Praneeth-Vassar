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
    from rasterio.crs import CRS as _CRS
    from rasterio.enums import Resampling as _Resampling
    from rasterio.transform import Affine
    from rasterio.transform import from_bounds as _tf_from_bounds
    from rasterio.warp import transform_bounds as _transform_bounds
    print(f"  [OK] rasterio {rasterio.__version__}")
except ImportError:
    raise ImportError("rasterio not found. Run: pip install rasterio")

# Local data-prep modules
from data_prep.apis.era5 import Era5Land
from data_prep.apis.srtm import Terrain
from data_prep.sdp.file_io import close_all, read_to_grid as _read_wc
from data_prep.sdp.s2_reader import (
    scan_s2_dir, s2_dekad_composite, S2_BANDS,
    select_top3_per_month, s2_dekad_from_top3,
)
from data_prep.sdp.s1_reader import scan_s1_dir, s1_dekad_composite, s1_around_date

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
ap.add_argument("--workers",    type=int, default=4,
                help="Parallel tile-processing workers (default: 4). "
                     "Values > 1 use ThreadPoolExecutor; each worker "
                     "gets its own ERA5/SRTM connection. "
                     "Recommended: half the CPU core count (e.g. 4 on 8-core).")
ap.add_argument("--max-shards", type=int, default=None,
                help="Stop after writing this many good shards "
                     "(overrides hardcoded 120 normal / 80 reprocess).")
args = ap.parse_args()

print(f"  Config    : {args.config}")
print(f"  Dry-run   : {args.dry_run}")
print(f"  Limit     : {args.limit or 'all'}")
print(f"  Reprocess : {args.reprocess}")
print(f"  Workers   : {args.workers}")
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

# WorldCover path — optional. If set and exists, enables class-based stratified
# pixel sampling matching Rajesh's GEE proportions. Falls back to NDVI quartiles
# if not set or the file is missing.
_wc_raw = sdp_cfg.get("worldcover_path")
if _wc_raw:
    worldcover_path = Path(_wc_raw)
    if not worldcover_path.exists():
        print(f"  [WARNING] worldcover_path={worldcover_path} not found — will use NDVI quartile fallback")
        worldcover_path = None
else:
    worldcover_path = None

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

print(f"  S2 root       : {s2_root}")
print(f"  S1 root       : {s1_root or '(not set)'}")
print(f"  Output dir    : {out_dir}")
print(f"  District      : {district}")
print(f"  Sub-tile px   : {sub_tile_px}")
print(f"  WorldCover    : {worldcover_path or '(not set — NDVI quartile fallback)'}")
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

# Find one reference raster per MGRS tile (e.g. T43PGS, T44PKB).
# The granule directory name includes the date (e.g. S2B_..._T43PGS_20250601),
# so we extract the MGRS code to avoid creating 8M+ sub-tiles (one set per
# date × tile instead of one set per unique tile footprint).
import re as _re
_MGRS_RE = _re.compile(r'T\d{2}[A-Z]{3}')   # e.g. T43PGS, T44PKB

granule_refs: dict = {}   # MGRS_tile_code -> path of a reference band tif

for date_str, prods in s2_idx.items():
    for granule_key, bands in prods.items():
        _m = _MGRS_RE.search(granule_key)
        mgrs_key = _m.group() if _m else granule_key   # e.g. "T43PGS"
        if mgrs_key in granule_refs:
            continue
        ref_band = "B2" if "B2" in bands else next((b for b in bands if b != "SCL"), None)
        if ref_band:
            granule_refs[mgrs_key] = bands[ref_band]

print(f"  Unique MGRS tiles : {len(granule_refs)}  ({sorted(granule_refs.keys())})")

# ---------------------------------------------------------------------------
# MGRS-level NaN pre-check (coarse resolution — fast, ~1 s per tile)
# Read the reference band at 1/20 resolution to get coverage estimate.
# If > 95% of the coarse pixels are nodata, the granule is entirely outside
# the S2 swath — skip ALL its sub-tiles before even creating them.
# ---------------------------------------------------------------------------
MGRS_NAN_LIMIT = 0.95   # skip whole MGRS tile if coarse S2 coverage < 5%
valid_mgrs: set = set()
print(f"  Running MGRS-level coverage pre-check (limit={MGRS_NAN_LIMIT:.0%}) ...")
for mgrs_key, ref_path in sorted(granule_refs.items()):
    try:
        with rasterio.open(ref_path) as ds:
            # Coarse read: 1/20 of native resolution (~550×550 px for S2)
            scale = 20
            crs_H = max(1, ds.height // scale)
            crs_W = max(1, ds.width  // scale)
            coarse = ds.read(1, out_shape=(crs_H, crs_W))
            nodata_val = ds.nodata if ds.nodata is not None else 0
            nan_frac = float((coarse == nodata_val).mean())
            if nan_frac > MGRS_NAN_LIMIT:
                print(f"    [SKIP MGRS] {mgrs_key}: {nan_frac*100:.0f}% nodata at coarse res → all sub-tiles skipped")
            else:
                valid_mgrs.add(mgrs_key)
                print(f"    [OK MGRS]   {mgrs_key}: {(1-nan_frac)*100:.0f}% valid coverage")
    except Exception as e:
        print(f"    [WARN MGRS] {mgrs_key}: coverage check failed ({e}) — including anyway")
        valid_mgrs.add(mgrs_key)

print(f"  Valid MGRS tiles  : {len(valid_mgrs)} / {len(granule_refs)}")

for granule_key, ref_path in sorted(granule_refs.items()):
    # Skip entirely if MGRS-level coverage check failed
    if granule_key not in valid_mgrs:
        continue

    try:
        with rasterio.open(ref_path) as ds:
            full_tf = ds.transform
            full_H, full_W = ds.height, ds.width
            src_crs = ds.crs or _CRS.from_epsg(4326)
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
                crs=src_crs,
            ))

# --reprocess targets 80 shards (refresh existing set); normal run targets 120 (build fresh set)
# CLI --max-shards overrides both defaults
MAX_SHARDS       = args.max_shards if args.max_shards is not None else (80 if args.reprocess else 120)
PIXELS_PER_SHARD = 1024  # pixels randomly sampled per shard (hardcoded)

# WorldCover class codes → target pixel count per shard.
# Proportions from Rajesh's gee/extract.py:
#   {40:32, 10:6, 20:4, 30:6, 50:4, 60:2, 80:4, 90:2}  (60 pixels total out of 64)
# Scaled to PIXELS_PER_SHARD=1024:  each_class / 60 × 1024
# Sum = 1022 → 2 deficit pixels are topped up from remaining valid pixels.
_WC_TARGETS: dict = {
    40: 546,  # Cropland       32/60 × 1024
    10: 102,  # Tree cover      6/60 × 1024
    30: 102,  # Grassland       6/60 × 1024
    20:  68,  # Shrubland       4/60 × 1024
    50:  68,  # Built-up        4/60 × 1024
    80:  68,  # Permanent water 4/60 × 1024
    60:  34,  # Bare / sparse   2/60 × 1024
    90:  34,  # Wetland         2/60 × 1024
}
_WC_NAMES: dict = {10: "tree", 20: "shrub", 30: "grass", 40: "crop",
                   50: "built", 60: "bare",  80: "water", 90: "wetland"}

n_tiles = len(TilePlan)
print(f"  Sub-tile size       : {sub_tile_px} × {sub_tile_px} px")
print(f"  Total sub-tiles     : {n_tiles}")

# Shuffle so we sample from throughout the granule (not just top-left corner,
# which may be outside the S2 swath).  Keep ALL tiles — the processing loop
# stops as soon as MAX_SHARDS tiles with actual S2 data have been written.
# Tiles that are 100% NaN in S2 (outside swath or entirely cloud-covered)
# are skipped automatically and the next tile is tried instead.
_plan_rng = np.random.default_rng(42)
_plan_idx  = _plan_rng.permutation(n_tiles)
TilePlan   = [TilePlan[i] for i in _plan_idx]   # all tiles, loop breaks at MAX_SHARDS good ones
print(f"  Shuffled {len(TilePlan)} tiles (seed=42)")
print(f"  Will stop after     : {MAX_SHARDS} tiles with real S2 data (skips 100%-NaN tiles)")
print(f"  Mode                : {'REPROCESS (overwrite existing, target 80)' if args.reprocess else 'NORMAL (skip valid existing, target 120)'}")
print(f"  Pixels per shard    : {PIXELS_PER_SHARD}  (random sample from {sub_tile_px*sub_tile_px:,} px/block)")
print(f"  Total training px   : {MAX_SHARDS * PIXELS_PER_SHARD:,}  (target)")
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

# skip_era5_srtm: when True, ERA5 (bands 12-13) and SRTM (bands 14-15) are left as
# NaN in SDP shards. paired_store.py overwrites those bands from the GEE shard at
# training time, so fetching them here from Open-Meteo / AWS Terrarium is wasted work.
skip_era5_srtm = sdp_cfg.get("skip_era5_srtm", False)

if skip_era5_srtm:
    era5    = None
    terrain = None
    print(f"  Output dir  : {out_dir}")
    print("  ERA5 + SRTM : SKIPPED (skip_era5_srtm=true) — bands 12-15 will be NaN.")
    print("                Values are overridden from GEE shards in paired_store.py.")
else:
    era5    = Era5Land(str(era5_cache))
    terrain = Terrain(str(srtm_cache))

    print(f"  ERA5 cache  : {era5_cache}")
    print(f"  SRTM cache  : {srtm_cache}")
    print(f"  Output dir  : {out_dir}")

    # --- ERA5 sanity check: one point, one month ---
    # If NaN here → API is broken/unavailable; ERA5 bands will be NaN in all shards.
    print("  ERA5 sanity check ...", flush=True)
    _e5_lat = np.array([15.3], np.float32)
    _e5_lon = np.array([78.5], np.float32)
    _e5_test = era5.grid(_e5_lat, _e5_lon, 2025, 11)
    if np.isfinite(_e5_test).all():
        print(f"  ERA5 ✓  Nov-2025 Nandyal:  TP={_e5_test[0,0]*1000:.1f}mm  T2M={_e5_test[1,0]-273.15:.1f}°C")
    else:
        print("  ERA5 ✗  API returned NaN — climate bands will be NaN in all shards.")
        print("          Check network/Open-Meteo API.  Continuing anyway.")

    # --- Pre-warm ERA5 cache for all required months (avoids slow first tiles) ---
    # Downloads all 12 months upfront in the main thread so worker threads hit the disk cache.
    print(f"  Pre-warming ERA5 cache for {n_months} months ...", flush=True)
    _t_warm = time.time()
    for _yr_m in slots:
        try:
            era5.grid(_e5_lat, _e5_lon, _yr_m["year"], _yr_m["month"])
        except Exception:
            pass   # API error already handled inside grid()
    print(f"  ERA5 pre-warm done in {time.time()-_t_warm:.1f}s")

# --- Build MGRS-indexed S2 data and select top-3 scenes per month ---
# Groups all S2 dates by MGRS tile code (e.g. T43PGS), scores each scene
# at MGRS level using SCL clear fraction (mirrors Rajesh's median Cloud Score+),
# then selects top-3 scenes per month ranked best-first.
#
# Within each dekad slot, s2_dekad_from_top3() filters the month's top-3 to
# scenes whose date falls in that dekad's window → 0→NaN, 1→direct, 2+→nanmedian.
# This eliminates within-MGRS boundary artifacts from per-pixel compositing.
print("  Building MGRS-indexed S2 data (best granule per date) ...", flush=True)
mgrs_s2_idx:      dict = {}   # {mgrs_code: {date_str: {band: path}}}
mgrs_date_scores: dict = {}   # {mgrs_code: {date_str: float}}  — best SCL score seen

def _scl_coarse_score(bands: dict, coarse_factor: int = 20) -> float:
    """
    Read SCL at 1/coarse_factor resolution and return SCL_GOOD clear fraction.
    Same logic as score_mgrs_scene_dates() but for a single granule dict.
    Returns 0.0 if SCL is missing or unreadable.
    """
    if "SCL" not in bands:
        return 0.0
    try:
        with rasterio.open(bands["SCL"]) as _ds:
            _H_c = max(1, _ds.height // coarse_factor)
            _W_c = max(1, _ds.width  // coarse_factor)
            _scl = _ds.read(1, out_shape=(_H_c, _W_c),
                            resampling=_Resampling.nearest).astype(np.int16)
        _valid = _scl > 0
        _n_valid = int(_valid.sum())
        if _n_valid == 0:
            return 0.0
        _good = _valid & np.isin(_scl, [4, 5, 6])
        return float(_good.sum()) / _n_valid
    except Exception:
        return 0.0

for _ds, _prods in s2_idx.items():
    for _gk, _bands in _prods.items():
        _m_re = _MGRS_RE.search(_gk)
        _mgrs = _m_re.group() if _m_re else _gk

        # Score this granule at coarse resolution (one SCL read)
        _new_score  = _scl_coarse_score(_bands)
        _prev_score = mgrs_date_scores.get(_mgrs, {}).get(_ds, -1.0)

        # Keep highest-scoring granule per (mgrs_code, date_str).
        # Strict (>) → tie keeps the FIRST granule seen, exactly like Rajesh's
        # dedupe_same_day which iterates best-score-first and skips any same-day
        # entry after the first.
        if _new_score > _prev_score:
            mgrs_s2_idx.setdefault(_mgrs, {})[_ds]      = _bands
            mgrs_date_scores.setdefault(_mgrs, {})[_ds] = _new_score

print(f"  MGRS tiles indexed: {sorted(mgrs_s2_idx.keys())}")

# Select top-3 per month per MGRS tile using the scores already computed above.
# mgrs_date_scores was built during indexing — no second SCL read needed.
print("  Selecting top-3 scenes per month per MGRS tile ...", flush=True)
mgrs_top3: dict = {}   # {mgrs_code: {(year, month): [(date_str, score), ...]}}
for _mgrs_code in sorted(valid_mgrs):
    if _mgrs_code not in mgrs_s2_idx:
        print(f"    [SKIP] {_mgrs_code}: no S2 dates in index")
        continue
    _scores      = mgrs_date_scores.get(_mgrs_code, {})
    _top3        = select_top3_per_month(_scores, crop_years[0], start_month, n_months, threshold=0.5)
    mgrs_top3[_mgrs_code] = _top3
    _n_with_data = sum(1 for v in _top3.values() if v)
    _all_scores  = list(_scores.values())
    _mean_score  = float(np.mean(_all_scores)) if _all_scores else 0.0
    print(f"    {_mgrs_code}: {len(_scores)} dates scored  "
          f"mean_clear={_mean_score:.2f}  "
          f"{_n_with_data}/{n_months} months with top-3 scenes")

# S1 — build date-indexed dict for fast ±5-day window lookup (Rajesh's s1_img approach)
print("  Building S1 date-indexed lookup ...", flush=True)
s1_by_date: dict = {}   # {date_str (YYYYMMDD): [{"VV": path, "VH": path}, ...]}
for _s1_ds, _s1_pols in s1_idx:
    s1_by_date.setdefault(_s1_ds, []).append(_s1_pols)
print(f"  MGRS tiles scored: {len(mgrs_top3)}  S1 unique dates: {len(s1_by_date)}")

print("SECTION 7: ✓ API cache ready\n")


# =============================================================================
# SECTION 8: PROCESS EACH TILE → NPZ SHARDS
# =============================================================================
print("=" * 70)
print("SECTION 8: PROCESSING TILES → NPZ SHARDS")
print("=" * 70)

import threading as _threading
import concurrent.futures as _cff
from concurrent.futures import ThreadPoolExecutor as _TPE

_print_lock = _threading.Lock()

def _safe_print(*a, **kw):
    with _print_lock:
        print(*a, **kw)

# ERA5 and Terrain are shared across all worker threads.
# Era5Land.lock (threading.Lock) serializes API fetches so only one thread
# hits Open-Meteo at a time — prevents 429 rate-limit errors that occurred
# when each thread had its own instance and all fetched simultaneously.
# Terrain is also shared for the same reason.
# (Both objects are thread-safe: fetches are locked, in-memory reads use the GIL.)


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


_total_tiles = len(TilePlan)


def _is_valid_npz(path: Path) -> bool:
    """
    Return True if the NPZ file is loadable and contains a well-formed 'x' array.
    A corrupted file (truncated, bad zip, wrong shape) returns False → will be reprocessed.
    """
    try:
        z = np.load(path, allow_pickle=True)
        x = z["x"]
        return x.ndim == 3 and x.shape[2] == 17
    except Exception:
        return False


def _process_one_tile(tile_num: int, tile: dict) -> str:
    """
    Process one sub-tile and write an NPZ shard.
    Returns: "skip" | "ok" | "dry" | "empty"
    Thread-safe: uses thread-local ERA5/Terrain and _safe_print for output.
    """
    tile_id = tile["tile_id"]
    H, W    = tile["H"], tile["W"]
    blk_tf  = tile["transform"]
    src_crs = tile["crs"]
    N       = H * W
    verbose = True   # print every tile (skips are fast; processing tiles show detailed stats)

    # Build WGS84 affine — ERA5/SRTM expect lat/lon degrees; blk_tf may be UTM metres.
    _wgs84 = _CRS.from_epsg(4326)
    if src_crs.to_epsg() != 4326:
        _x0 = blk_tf.c
        _y1 = blk_tf.f
        _x1 = _x0 + W * blk_tf.a
        _y0 = _y1 + H * blk_tf.e
        _west, _south, _east, _north = _transform_bounds(src_crs, _wgs84, _x0, _y0, _x1, _y1)
        wgs84_tf = _tf_from_bounds(_west, _south, _east, _north, W, H)
    else:
        wgs84_tf = blk_tf

    year     = crop_years[0]
    slots_yr = plan_slots(year, start_month, n_months, passes=3) if year != _ref_year else slots

    out_path = out_dir / f"{tile_id}.npz"
    if out_path.exists() and not args.reprocess:
        if _is_valid_npz(out_path):
            if verbose:
                _safe_print(f"  [{tile_num+1}/{_total_tiles}] [SKIP] {tile_id} (valid)")
            return "skip"
        else:
            _safe_print(f"  [{tile_num+1}/{_total_tiles}] [CORRUPT] {tile_id} — reprocessing")

    t0 = time.time()
    if verbose:
        _safe_print(f"\n  [{tile_num+1}/{_total_tiles}] Processing: {tile_id}")
        _safe_print(f"    Shape: {H}×{W}  N={N:,}  T={T}")

    x      = np.full((N, T, 17), np.nan, np.float32)
    dw     = np.full((N, T),     9,      np.uint8)
    months = np.zeros((N, T),            np.float32)

    lat, lon = _pixel_latlon(wgs84_tf, H, W)

    # SRTM (static — same value broadcast to all timesteps)
    # Skipped when skip_era5_srtm=True: bands 14-15 stay NaN and are filled
    # from the GEE shard by paired_store.py at training time.
    if terrain is not None:
        if verbose:
            _safe_print(f"    Fetching SRTM ...")
        try:
            elev_slope = terrain.grid(wgs84_tf, (H, W))   # (2, H, W) — shared instance
            x[:, :, 14] = elev_slope[0].ravel()[:, None]
            x[:, :, 15] = elev_slope[1].ravel()[:, None]
        except Exception as e:
            _safe_print(f"    [WARNING] SRTM failed for {tile_id}: {e} — terrain bands NaN")

    p0 = dt.date.fromisoformat(slots_yr[0]["start"])
    era5_cache_tile = {}   # (year, month) → (2, N) float32  — per-tile cache

    for t, slot in enumerate(slots_yr):
        y_slot   = slot["year"]
        m_slot   = slot["month"]
        mid_date = dt.date.fromisoformat(slot["date"])

        months[:, t] = _month_frac(mid_date)

        # S2 composite — top-3 MGRS-tile scenes for this month, filtered to this dekad.
        # Mirrors Rajesh's select_s2_scenes → build_slots approach on the SDP side:
        #   score at MGRS level (SCL clear fraction), pick top-3 per month,
        #   then per-dekad slot: filter to scenes in that window → 0→NaN, 1→direct, 2+→nanmedian.
        _mgrs_code  = tile["granule_key"]
        _top3_month = mgrs_top3.get(_mgrs_code, {})
        _top3_dates = _top3_month.get((slot["year"], slot["month"]), [])
        s2_bands_arr, doy_arr = s2_dekad_from_top3(
            mgrs_s2_idx.get(_mgrs_code, {}), _top3_dates, slot, wgs84_tf, (H, W), p0
        )
        x[:, t, 2:12] = s2_bands_arr.reshape(10, N).T

        # Refine month fraction from actual observed DOY
        INT16_MISSING = -32768
        doy_flat = doy_arr.ravel()
        ok_doy   = (doy_flat != INT16_MISSING)
        if ok_doy.any():
            actual_dates = np.array(
                [p0 + dt.timedelta(days=int(d)) for d in doy_flat[ok_doy]])
            months[ok_doy, t] = np.array(
                [_month_frac(d) for d in actual_dates], np.float32)

        # S1 — ±5 days around the actual S2 acquisition date (mirrors Rajesh's s1_img).
        # Anchor = chronological median of in-dekad top-3 S2 scenes.
        # If 0 S2 scenes in this dekad → slot["date"] (synthetic fallback,
        # same as Rajesh's s1_fallback_dates=True).
        _slot_start = dt.date.fromisoformat(slot["start"])
        _slot_end   = dt.date.fromisoformat(slot["end"])
        _in_dekad_s2 = sorted([
            dt.date(int(_d[:4]), int(_d[4:6]), int(_d[6:8]))
            for _d, _ in _top3_dates
            if _slot_start <= dt.date(int(_d[:4]), int(_d[4:6]), int(_d[6:8])) < _slot_end
        ])
        _s1_anchor = (
            _in_dekad_s2[len(_in_dekad_s2) // 2].isoformat()   # chronological median
            if _in_dekad_s2 else
            slot["date"]                                          # synthetic fallback
        )
        s1_vvvh = s1_around_date(s1_by_date, _s1_anchor, 5, wgs84_tf, (H, W))   # (2, H, W)
        x[:, t, 0] = s1_vvvh[0].ravel()
        x[:, t, 1] = s1_vvvh[1].ravel()

        # ERA5 (monthly — cache inside this tile to avoid redundant fetches)
        # Skipped when skip_era5_srtm=True: bands 12-13 stay NaN and are filled
        # from the GEE shard by paired_store.py at training time.
        if era5 is not None:
            era5_key = (y_slot, m_slot)
            if era5_key not in era5_cache_tile:
                try:
                    e5 = era5.grid(lat, lon, y_slot, m_slot)   # (2, N) — shared instance
                    era5_cache_tile[era5_key] = e5
                except Exception as e:
                    _safe_print(
                        f"    [WARNING] ERA5 {era5_key}: {e} — climate bands NaN this month")
                    era5_cache_tile[era5_key] = np.full((2, N), np.nan, np.float32)
            e5 = era5_cache_tile[era5_key]
            x[:, t, 12] = e5[0]   # TP (total precipitation)
            x[:, t, 13] = e5[1]   # T2M (2 m air temperature)

    # NDVI = (B8 − B4) / (B8 + B4), clipped to [−1, 1]
    b8    = x[:, :, 8]
    b4    = x[:, :, 4]
    denom = np.where((b8 + b4) == 0, 1e-6, b8 + b4)
    with np.errstate(invalid="ignore"):
        x[:, :, 16] = np.clip((b8 - b4) / denom, -1.0, 1.0)
    x[:, :, 16][np.isnan(b8) | np.isnan(b4)] = np.nan

    latlon = np.stack([lat, lon], axis=1)   # (N, 2)

    # --- Remove low-quality pixels: drop any pixel where >85% of S2 timesteps are NaN ---
    # A timestep is "valid" if at least one of the 10 S2 bands is non-NaN.
    # Pixels with <15% valid S2 timesteps have too little optical signal to train on.
    # S1 + ERA5 + SRTM (overridden from GEE) still provide signal even when S2 is NaN,
    # but keeping near-all-NaN S2 pixels confuses the KD loss with degenerate embeddings.
    S2_NAN_THRESH  = 0.85   # drop pixel if more than this fraction of its S2 timesteps are NaN
    s2_valid_per_t = np.isfinite(x[:, :, 2:12]).any(-1)      # (N, T) — True if any S2 band valid
    s2_nan_frac    = 1.0 - s2_valid_per_t.mean(-1)           # (N,)   — fraction of NaN timesteps
    s2_valid       = s2_nan_frac <= S2_NAN_THRESH             # (N,)   — True = pixel passes
    n_valid        = int(s2_valid.sum())
    n_removed      = N - n_valid

    if n_valid == 0:
        _safe_print(f"  [{tile_num+1}] [EMPTY] {tile_id}: "
                    f"all {N} pixels have >85% NaN S2 timesteps → skipping shard")
        return "empty"

    # Filter to valid pixels first
    x      = x[s2_valid]
    dw     = dw[s2_valid]
    latlon = latlon[s2_valid]
    months = months[s2_valid]

    # --- Stratified pixel sampling ---
    # Priority 1: WorldCover class-based sampling (Rajesh's proportions).
    # Priority 2: NDVI quartile fallback (when WorldCover not available).
    wc_sampled_classes = None   # (n_sampled,) int32 WorldCover codes, or None if fallback used
    if n_valid > PIXELS_PER_SHARD:
        _rng = np.random.default_rng(seed=tile_num)
        _used_wc = False

        if worldcover_path is not None:
            # Read WorldCover class (nearest-neighbour) for this sub-tile extent.
            # _read_wc uses the thread-local DS cache, so reads run fully in parallel.
            wc_grid = _read_wc(str(worldcover_path), wgs84_tf, (H, W),
                               _Resampling.nearest, src_nodata=0)
            if wc_grid is not None:
                # wc_flat: (N,) WorldCover code per original pixel (before NaN filtering)
                wc_flat  = np.round(wc_grid.ravel()).astype(np.int32)
                # Apply same s2_valid mask used to filter x, dw, latlon, months
                wc_valid = wc_flat[s2_valid]   # (n_valid,)

                selected = []
                for cls_code, n_target in _WC_TARGETS.items():
                    cls_idx = np.where(wc_valid == cls_code)[0]
                    if len(cls_idx) == 0:
                        continue
                    n_pick = min(n_target, len(cls_idx))
                    selected.append(_rng.choice(cls_idx, size=n_pick, replace=False))

                if selected:
                    idx = np.concatenate(selected)
                    # Top up to PIXELS_PER_SHARD from unsampled valid pixels
                    n_deficit = PIXELS_PER_SHARD - len(idx)
                    if n_deficit > 0:
                        mask_used = np.zeros(n_valid, dtype=bool)
                        mask_used[idx] = True
                        remaining = np.where(~mask_used)[0]
                        if len(remaining) > 0:
                            n_extra = min(n_deficit, len(remaining))
                            extra = _rng.choice(remaining, size=n_extra, replace=False)
                            idx = np.concatenate([idx, extra])
                    _rng.shuffle(idx)
                    wc_sampled_classes = wc_valid[idx]
                    x      = x[idx]
                    dw     = dw[idx]
                    latlon = latlon[idx]
                    months = months[idx]
                    _used_wc = True
                # else: WorldCover had no matching pixels → fall through to NDVI

        if not _used_wc:
            # NDVI quartile fallback — 4 quartiles × 256 px each
            mean_ndvi = np.nanmean(x[:, :, 16], axis=1)
            mean_ndvi = np.where(np.isfinite(mean_ndvi), mean_ndvi, 0.0)
            n_bins    = 4
            per_bin   = PIXELS_PER_SHARD // n_bins
            edges     = np.percentile(mean_ndvi, [0, 25, 50, 75, 100])
            selected  = []
            for b in range(n_bins):
                lo     = edges[b]
                hi     = edges[b + 1]
                in_bin = (mean_ndvi >= lo) & (mean_ndvi <= hi if b == n_bins - 1 else mean_ndvi < hi)
                bin_idx = np.where(in_bin)[0]
                if len(bin_idx) == 0:
                    continue
                n_pick = min(per_bin, len(bin_idx))
                selected.append(_rng.choice(bin_idx, size=n_pick, replace=False))
            idx    = np.concatenate(selected) if selected else _rng.choice(n_valid, PIXELS_PER_SHARD, replace=False)
            x      = x[idx]
            dw     = dw[idx]
            latlon = latlon[idx]
            months = months[idx]

    elapsed = time.time() - t0
    if verbose:
        nan_s1  = 100.0 * np.isnan(x[:, :, 0]).mean()
        era5_ok = int(np.isfinite(x[:, :, 12]).sum())
        if wc_sampled_classes is not None:
            # WorldCover-based sampling — show per-class counts
            wc_counts = {_WC_NAMES.get(c, str(c)): int((wc_sampled_classes == c).sum())
                         for c in _WC_TARGETS}
            wc_str = " ".join(f"{k}={v}" for k, v in wc_counts.items() if v > 0)
            _safe_print(f"    Done in {elapsed:.1f}s  "
                        f"valid={n_valid}/{N}  removed={n_removed}  nan_S1={nan_s1:.0f}%  "
                        f"era5_ok={era5_ok}  sampled={len(x)}  wc({wc_str})")
        else:
            # NDVI quartile fallback — show quartile counts
            ndvi_sampled = np.nanmean(x[:, :, 16], axis=1)
            ndvi_bins = [int((ndvi_sampled < 0).sum()),
                         int(((ndvi_sampled >= 0) & (ndvi_sampled < 0.2)).sum()),
                         int(((ndvi_sampled >= 0.2) & (ndvi_sampled < 0.5)).sum()),
                         int((ndvi_sampled >= 0.5).sum())]
            _safe_print(f"    Done in {elapsed:.1f}s  "
                        f"valid={n_valid}/{N}  removed={n_removed}  nan_S1={nan_s1:.0f}%  "
                        f"era5_ok={era5_ok}  sampled={len(x)}  ndvi_bins(w/b/s/d)={ndvi_bins}")

    if args.dry_run:
        return "dry"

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
    return "ok"


# --- Dispatch: serial or parallel ---
# Stop once MAX_SHARDS tiles with real S2 data are written.
# Tiles returning "empty" (100% NaN S2) are skipped and the next tile is tried.
n_ok, n_skip, n_empty = 0, 0, 0
t_start_all = time.time()

if args.workers <= 1:
    # Serial path — close rasterio handles after each tile to cap open-file count.
    for tile_num, tile in enumerate(TilePlan):
        n_good = n_ok + n_skip   # already-written shards (new + pre-existing)
        if n_good >= MAX_SHARDS:
            print(f"  Reached {MAX_SHARDS} good shards after {tile_num} tile attempts — done.")
            break
        status = _process_one_tile(tile_num, tile)
        if status in ("ok", "dry"):
            n_ok += 1
        elif status == "skip":
            n_skip += 1
        elif status == "empty":
            n_empty += 1
        close_all()
    else:
        print(f"  Exhausted all {len(TilePlan)} tiles. Good shards: {n_ok+n_skip}/{MAX_SHARDS}")
else:
    # Parallel path — ThreadPoolExecutor with adaptive submission.
    # Uses concurrent.futures.wait (not as_completed) so we can add new futures
    # to the pending set while the loop is running. as_completed() takes a
    # snapshot at creation time and misses futures added afterward — causing
    # the loop to exit after the initial batch (the original bug: 16 tiles only).
    _safe_print(f"  Parallel mode: {args.workers} workers\n")
    with _TPE(max_workers=args.workers) as pool:
        _submitted = 0
        _pending   = set()

        # Seed the pool: 2× workers so all threads start immediately
        _seed_n = min(len(TilePlan), args.workers * 2)
        for i in range(_seed_n):
            _pending.add(pool.submit(_process_one_tile, i, TilePlan[i]))
            _submitted += 1

        while _pending:
            _done, _pending = _cff.wait(_pending, return_when=_cff.FIRST_COMPLETED)
            for fut in _done:
                try:
                    status = fut.result()
                except Exception as exc:
                    _safe_print(f"  [ERROR] tile: {exc}")
                    status = "empty"
                if status in ("ok", "dry"):
                    n_ok += 1
                elif status == "skip":
                    n_skip += 1
                elif status == "empty":
                    n_empty += 1

                # Submit next tile only if we still need more good shards
                n_good = n_ok + n_skip
                if n_good < MAX_SHARDS and _submitted < len(TilePlan):
                    _pending.add(pool.submit(_process_one_tile, _submitted, TilePlan[_submitted]))
                    _submitted += 1

            if n_ok + n_skip >= MAX_SHARDS:
                _safe_print(f"  Reached {MAX_SHARDS} good shards — stopping.")
                break
    close_all()

print()
elapsed_total = time.time() - t_start_all
print(f"  Mode            : {'REPROCESS (target 80)' if args.reprocess else 'NORMAL (target 120)'}")
print(f"  Tiles attempted : {n_ok + n_skip + n_empty}")
print(f"  Saved (new)     : {n_ok}")
print(f"  Skipped (valid) : {n_skip}  ← existing NPZ passed corruption check")
print(f"  Skipped (empty) : {n_empty}  ← all pixels >85% S2 NaN (outside swath / heavy clouds)")
print(f"  Good shards     : {n_ok + n_skip} / {MAX_SHARDS}")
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

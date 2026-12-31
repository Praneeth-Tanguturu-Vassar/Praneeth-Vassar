#!/usr/bin/env python3
"""
gee_extract_spatial.py — Standalone GEE extraction for spatial attention training.

Creates 32×32 pixel spatial grids across AP districts and extracts GEE
time series at each grid point.  Output shards are compatible with
SpatialWindowDataset (spatial_train.py) — no SDP GeoTIFFs needed.

Storage layout
--------------
  {out_dir}/
    {district}/
      {year}/
        {tile_id}_r{row:02d}_c{col:02d}.npz
        Nandyal__x+07714567_y+0151234_r00_c00.npz
        Nandyal__x+07714567_y+0151234_r00_c01.npz
        ...

  Year folder keeps multi-year extractions separate and easy to browse.

  District name is embedded in the filename via tile_id (from plan_tiles).
  SpatialWindowDataset discovers shards via root.glob("**/*.npz").

Corrupt shard handling
----------------------
  If a shard file exists but fails validation:
    1. Log the corruption with reason.
    2. Delete the corrupt file.
    3. Re-extract from GEE (one retry).
    4. If re-extraction also fails → log "corrupt-failed" and move on.

Logging
-------
  Console  +  {out_dir}/extraction_log_{timestamp}_IST.log
  Per-district plan table printed at startup.
  Per-shard one-liner: index / total, name, status, timing.
  Final summary per district + overall.

Usage
-----
    # 1. Authenticate GEE (one-time per machine)
    earthengine authenticate

    # 2. Verify credentials and collection access
    python gee_extract_spatial.py --config configs/spatial.yaml --check-access

    # 3. Test one sub-tile (single-threaded, full errors visible)
    python gee_extract_spatial.py --config configs/spatial.yaml --debug-one

    # 4. Test a handful
    python gee_extract_spatial.py --config configs/spatial.yaml --limit 10

    # 5. Full extraction (resumable — re-run safely skips finished shards)
    python gee_extract_spatial.py --config configs/spatial.yaml

    # 6. Train
    python spatial_train.py --config configs/spatial.yaml
"""

# ---------------------------------------------------------------------------
# PATH BOOTSTRAP
# ---------------------------------------------------------------------------
import sys
from pathlib import Path as _Path
_PROJECT_ROOT = str(_Path(__file__).resolve().parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


# =============================================================================
# SECTION 1: IMPORTS
# =============================================================================
import argparse
import datetime as _dt
import time
import traceback
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace as _dc_replace
from pathlib import Path

try:
    import yaml
except ImportError:
    raise ImportError("PyYAML not found — run: pip install pyyaml")

try:
    import numpy as np
except ImportError:
    raise ImportError("numpy not found — run: pip install numpy")

from gee.extract import (
    ExtractConfig, check_access, extract_tile, init_ee,
    make_spatial_grid, make_sub_tiles,
)
from gee.regions import (
    load_districts, load_plan, plan_summary, plan_tiles, save_plan,
)


# =============================================================================
# LOGGING HELPERS — tee to console + text log file
# =============================================================================
SEP  = "=" * 70
SEP2 = "-" * 70
_log_file = None   # opened in main() after out_dir is known


def log(msg: str = "", flush: bool = True):
    """Print to stdout and write to the extraction log file."""
    print(msg, flush=flush)
    if _log_file is not None:
        _log_file.write(msg + "\n")
        if flush:
            _log_file.flush()


def log_section(title: str):
    log(f"\n{SEP}")
    log(f"  {title}")
    log(SEP)


# =============================================================================
# SECTION 2: ARGUMENT PARSING
# =============================================================================
ap = argparse.ArgumentParser(
    description="Standalone GEE spatial-grid extraction for spatial attention training.",
    formatter_class=argparse.RawDescriptionHelpFormatter,
)
ap.add_argument("--config",       default="configs/spatial.yaml",
                help="YAML config (same file used for spatial_train.py)")
ap.add_argument("--check-access", action="store_true",
                help="Verify GEE credentials and exit")
ap.add_argument("--debug-one",    action="store_true",
                help="Extract one sub-tile only (single-threaded, full errors visible)")
ap.add_argument("--limit",        type=int, default=0,
                help="Extract at most N sub-tiles total (0 = all)")
ap.add_argument("--replan",       action="store_true",
                help="Ignore existing tile_plan.csv and redraw tile positions")
ap.add_argument("--plan",         action="store_true",
                help="Print extraction plan and exit without downloading")
args = ap.parse_args()


# =============================================================================
# SECTION 3: LOAD CONFIG
# =============================================================================
config_path = Path(args.config)
if not config_path.exists():
    raise FileNotFoundError(f"Config not found: {config_path}")

with open(config_path) as fh:
    C = yaml.safe_load(fh)

for section in ("gee", "paths", "region"):
    if section not in C:
        raise KeyError(
            f"Config '{args.config}' missing section '{section}:'. "
            f"See configs/spatial.yaml.")

if "vector" not in C["region"]:
    raise KeyError(
        "Config 'region:' must have 'vector' key → path to AP district shapefile.\n"
        "Example:\n"
        "  region:\n"
        "    vector: /path/to/AP.shp\n"
        "    district_column: district_n")

gee_cfg    = C["gee"]
region_cfg = C["region"]

# FLAT output directory — all shards directly inside, no sub-folders
out_dir    = Path(gee_cfg.get("out_dir",
                              C["paths"].get("sdp_data_dir", "data/spatial_shards")))
out_dir.mkdir(parents=True, exist_ok=True)

# Grid and tiling parameters
GRID_SIZE         = int(gee_cfg.get("grid_size",          32))
N_SUB             = int(gee_cfg.get("sub_tiles",          10))
TILES_PER_DIST    = int(region_cfg.get("tiles_per_district", 12))
TILE_DEG          = float(gee_cfg.get("tile_deg",         0.06))
SUB_TILE_DEG      = TILE_DEG / N_SUB                     # 0.006° per sub-tile
PIXEL_SPACING_M   = SUB_TILE_DEG * 111_320 / GRID_SIZE   # metres between pixels


# =============================================================================
# OPEN LOG FILE
# =============================================================================
_IST       = _dt.timezone(_dt.timedelta(hours=5, minutes=30))
_now_ist   = _dt.datetime.now(_IST)
_log_name  = f"extraction_log_{_now_ist.strftime('%Y-%m-%d_%H-%M-%S')}_IST.log"
_log_path  = out_dir / _log_name
global _log_file
_log_file  = open(_log_path, "w")
_log_file.write(f"# GEE Spatial Extraction Log\n")
_log_file.write(f"# Started : {_now_ist.strftime('%Y-%m-%d %H:%M:%S IST')}\n")
_log_file.write(f"# Config  : {args.config}\n")
_log_file.write(f"# Out dir : {out_dir}\n\n")
_log_file.flush()


# =============================================================================
# STARTUP BANNER
# =============================================================================
log_section("GEE SPATIAL EXTRACTION  —  Neighborhood Attention Training Data")
log(f"  config         : {args.config}")
log(f"  output dir     : {out_dir}  (layout: district/year/shard.npz)")
log(f"  log file       : {_log_path}")
log(f"  grid size      : {GRID_SIZE}×{GRID_SIZE} = {GRID_SIZE**2} pixels/shard")
log(f"  sub-tiles      : {N_SUB}×{N_SUB} per Rajesh tile")
log(f"  sub-tile size  : {SUB_TILE_DEG:.4f}° ≈ {SUB_TILE_DEG*111320:.0f} m")
log(f"  pixel spacing  : ~{PIXEL_SPACING_M:.1f} m")
log(f"  NATTEN K=7     : 7×7 neighborhood = {7 * PIXEL_SPACING_M:.0f} m × {7 * PIXEL_SPACING_M:.0f} m")
log(f"  compositing    : {gee_cfg.get('compositing', 'dekad')}")
log(f"  crop years     : {gee_cfg.get('crop_years', [2025])}")
log(f"  n_months       : {gee_cfg.get('n_months', 12)}")
log(f"  workers        : {gee_cfg.get('workers', 4)}")
log(f"  shapefile      : {region_cfg['vector']}")
log(f"  district col   : {region_cfg.get('district_column', 'district')}")


# =============================================================================
# SECTION 4: BUILD ExtractConfig
# =============================================================================
cfg = ExtractConfig(
    out_dir           = str(out_dir),
    gee_project       = gee_cfg["project"],
    crop_years        = gee_cfg.get("crop_years",        [2025]),
    start_month       = gee_cfg.get("start_month",       6),
    n_months          = gee_cfg.get("n_months",          12),
    passes_per_month  = gee_cfg.get("passes_per_month",  3),
    cs_threshold      = gee_cfg.get("cs_threshold",      0.6),
    s1_window_days    = gee_cfg.get("s1_window_days",    5),
    dw_window_days    = gee_cfg.get("dw_window_days",    5),
    s1_fallback_dates = gee_cfg.get("s1_fallback_dates", True),
    dedupe_same_day   = gee_cfg.get("dedupe_same_day",   True),
    tile_deg          = TILE_DEG,
    n_tiles           = TILES_PER_DIST * 30,
    points_per_tile   = GRID_SIZE * GRID_SIZE,
    workers           = gee_cfg.get("workers",           4),
    seed              = gee_cfg.get("seed",              42),
    scale             = gee_cfg.get("scale",             10.0),
    tile_scale        = gee_cfg.get("tile_scale",        4),
    with_worldcereal  = False,
    same_points_across_years = gee_cfg.get("same_points_across_years", True),
    compositing       = gee_cfg.get("compositing",       "dekad"),
    era5_bilinear     = gee_cfg.get("era5_bilinear",     True),
    srtm_bilinear     = gee_cfg.get("srtm_bilinear",     True),
)
T = cfg.n_months * cfg.passes_per_month


# =============================================================================
# SECTION 5: CHECK-ACCESS MODE
# =============================================================================
if args.check_access:
    log_section("GEE ACCESS CHECK")
    log(f"  Initializing Earth Engine (project={cfg.gee_project}) ...")
    init_ee(cfg.gee_project)
    check_access(cfg.gee_project)
    log(f"  ✓ GEE access OK — ready to extract")
    _log_file.close()
    sys.exit(0)


# =============================================================================
# SECTION 6: LOAD DISTRICTS FROM SHAPEFILE + PLAN TILES
# =============================================================================
log_section("LOADING DISTRICTS FROM SHAPEFILE")

district_col = region_cfg.get("district_column", "district")
districts    = region_cfg.get("districts", None)   # None = all

log(f"  Reading: {region_cfg['vector']}")
gdf = load_districts(region_cfg["vector"], district_col, districts)
district_names = sorted(gdf[district_col].tolist())
log(f"  Districts found : {len(district_names)}")
for d in district_names:
    log(f"    {d}")

# Plan 0.06° tiles (saved to tile_plan.csv, reused across runs)
plan_dir = out_dir / "_tile_plan"
plan_dir.mkdir(parents=True, exist_ok=True)

plan = None if args.replan else load_plan(str(plan_dir))
if plan is None:
    log(f"\n  Drawing {TILES_PER_DIST} tiles/district (seed={cfg.seed}) ...")
    plan = plan_tiles(
        gdf, district_col,
        tiles_per_district = TILES_PER_DIST,
        tile_deg           = TILE_DEG,
        min_overlap        = region_cfg.get("min_tile_overlap", 0.6),
        seed               = cfg.seed,
    )
    save_plan(plan, str(plan_dir))
    log(f"  Tile plan saved → {plan_dir / 'tile_plan.csv'}")
else:
    log(f"\n  Reusing existing plan → {plan_dir / 'tile_plan.csv'}")
    log(f"  (use --replan to redraw tile positions)")


# =============================================================================
# SECTION 7: BUILD JOB LIST + PRINT DISTRICT PLAN TABLE
# =============================================================================
log_section("EXTRACTION PLAN")

# Count tiles per district from plan
tiles_per_district: dict[str, int] = defaultdict(int)
for tile in plan:
    tiles_per_district[tile["district"]] += 1

# Shards per sub-tile per crop-year
shards_per_tile      = N_SUB * N_SUB                        # 100 sub-tiles
shards_per_tile_year = shards_per_tile * len(cfg.crop_years) # × years

# Header: District | Tiles | one column per year | Max/yr
year_list = cfg.crop_years
yr_w = 10  # width per year column
hdr_years = "".join(f"  {str(y):>{yr_w}}" for y in year_list)
log(f"  {'District':<35}  {'Tiles':>5}{hdr_years}  {'Max/yr':>8}")
log(f"  {'-'*35}  {'-----':>5}" + "".join(f"  {'-'*yr_w}" for _ in year_list) + f"  {'--------':>8}")
grand_planned = 0
for d in district_names:
    n_tiles   = tiles_per_district.get(d, 0)
    n_per_yr  = n_tiles * shards_per_tile        # shards per year for this district
    n_max_yr  = TILES_PER_DIST * shards_per_tile # max per year
    grand_planned += n_per_yr * len(year_list)
    yr_cols = "".join(f"  {n_per_yr:>{yr_w},}" for _ in year_list)
    log(f"  {d:<35}  {n_tiles:>5}{yr_cols}  {n_max_yr:>8,}")
log(f"  {'─'*35}  {'─'*5}" + "".join(f"  {'─'*yr_w}" for _ in year_list) + f"  {'─'*8}")
grand_max = len(district_names) * TILES_PER_DIST * shards_per_tile
log(f"  {'TOTAL':<35}  {len(plan):>5}" +
    "".join(f"  {sum(tiles_per_district.get(d,0)*shards_per_tile for d in district_names):>{yr_w},}"
            for _ in year_list) +
    f"  {grand_max:>8,}")
log()
log(f"  Pixels per shard  : {GRID_SIZE**2:,}  ({GRID_SIZE}×{GRID_SIZE})")
log(f"  Total pixels      : {grand_planned * GRID_SIZE**2:,}")
est_size_gb = grand_planned * GRID_SIZE**2 * T * 17 * 4 / (1024**3) * 0.25  # ~25% compression
log(f"  Est. storage      : ~{est_size_gb:.0f} GB  (compressed NPZ)")

# Build flat job list
all_jobs = []
for tile in plan:
    tile_id  = tile["tile_id"]   # already includes district slug, e.g. "Nandyal__x+..."
    district = tile["district"]
    bbox     = tuple(tile["bbox"])
    for year in cfg.crop_years:
        for row, col, sub_bbox in make_sub_tiles(bbox, N_SUB):
            all_jobs.append({
                "tile_id":  tile_id,
                "district": district,
                "row":      row,
                "col":      col,
                "sub_bbox": sub_bbox,
                "year":     year,
            })

log(f"\n  Total jobs queued : {len(all_jobs):,}")

if args.plan:
    log("\n  [--plan] Exiting without extraction.")
    _log_file.close()
    sys.exit(0)

if args.debug_one:
    all_jobs = all_jobs[:1]
    log(f"  [--debug-one] Limiting to 1 sub-tile.")
elif args.limit:
    all_jobs = all_jobs[:args.limit]
    log(f"  [--limit {args.limit}] Limiting to first {args.limit} sub-tiles.")


# =============================================================================
# SECTION 8: EXTRACTION FUNCTION — one 32×32 sub-tile
# =============================================================================

def _validate_shard(path: Path) -> str | None:
    """
    Validate an existing NPZ shard.
    Returns None if valid, or an error string if corrupt/incomplete.
    """
    try:
        z = np.load(path, allow_pickle=False)
        if "empty" in z:
            return "empty marker"
        if "x" not in z or "latlon" not in z:
            return "missing keys: x or latlon"
        if z["x"].shape[0] != GRID_SIZE ** 2:
            return f"pixel count {z['x'].shape[0]} ≠ {GRID_SIZE**2}"
        if z["x"].shape[2] != 17:
            return f"band count {z['x'].shape[2]} ≠ 17"
        return None   # valid
    except Exception as e:
        return str(e)


def extract_spatial_sub_tile(job: dict, is_retry: bool = False) -> tuple:
    """
    Extract one 32×32 sub-tile from GEE and save as NPZ shard.

    Filename: {out_dir}/{tile_id}_r{row:02d}_c{col:02d}.npz
    District name is embedded in tile_id (e.g. Nandyal__x+07714567_...).

    Returns
    -------
    (shard_stem, status)
    status: "skipped" | "done" | "empty" | "corrupt-reextracted" |
            "corrupt-failed" | "error:<msg>"
    """
    tile_id  = job["tile_id"]
    district = job["district"]
    row      = job["row"]
    col      = job["col"]
    sub_bbox = job["sub_bbox"]
    year     = job["year"]

    # Structured output: {out_dir}/{district}/{year}/{tile_id}_r{row:02d}_c{col:02d}.npz
    shard_stem = f"{tile_id}_r{row:02d}_c{col:02d}"
    shard_dir  = out_dir / district / str(year)
    shard_dir.mkdir(parents=True, exist_ok=True)
    out_path   = shard_dir / f"{shard_stem}.npz"

    # --- Check existing shard ---
    if out_path.exists() and not is_retry:
        err = _validate_shard(out_path)
        if err is None:
            return shard_stem, "skipped"
        else:
            # Corrupt — delete and re-extract (once)
            log(f"  [CORRUPT] {shard_stem}: {err}  → deleting and re-extracting")
            try:
                out_path.unlink()
            except OSError as e:
                log(f"  [WARN] Could not delete {out_path}: {e}")
            # Recurse with is_retry=True to prevent infinite loop
            return extract_spatial_sub_tile(job, is_retry=True)

    # --- Build 32×32 lat/lon grid in row-major order ---
    points = make_spatial_grid(sub_bbox, GRID_SIZE)

    # --- Route cfg.out_dir to district/year subfolder ---
    _call_cfg = _dc_replace(cfg, out_dir=str(shard_dir))

    # --- Call GEE extraction ---
    try:
        result = extract_tile(
            tile_id  = shard_stem,
            bbox     = sub_bbox,
            year     = year,
            cfg      = _call_cfg,
            points   = points,     # GRID_SIZE² explicit (lat, lon) points
            district = district,
        )
    except Exception as e:
        if is_retry:
            return shard_stem, f"corrupt-failed:{e}"
        return shard_stem, f"error:{e}"

    if result is None:
        return shard_stem, "empty"

    # --- Validate the freshly written shard ---
    err = _validate_shard(out_path if out_path.exists() else result)
    if err:
        if is_retry:
            # Second failure — remove and give up
            try:
                out_path.unlink(missing_ok=True)
            except OSError:
                pass
            return shard_stem, f"corrupt-failed:{err}"
        log(f"  [WARN] Fresh shard failed validation: {err} — keeping anyway")

    return shard_stem, ("corrupt-reextracted" if is_retry else "done")


# =============================================================================
# SECTION 9: RUN EXTRACTION
# =============================================================================
log_section(f"RUNNING EXTRACTION  —  {len(all_jobs):,} sub-tiles  |  "
            f"{cfg.workers} workers")

log(f"  Initializing GEE (project={cfg.gee_project}) ...")
init_ee(cfg.gee_project)
log(f"  GEE initialized ✓\n")

# Per-(district, year) counters
dy_done    = defaultdict(int)   # {(district, year): count}
dy_skip    = defaultdict(int)
dy_empty   = defaultdict(int)
dy_corrupt = defaultdict(int)   # successfully re-extracted corrupt shards
dy_cfailed = defaultdict(int)   # corrupt + re-extraction also failed
dy_error   = defaultdict(int)

n_total  = len(all_jobs)
n_done   = n_skip = n_empty = n_corrupt = n_cfailed = n_error = 0
t_start  = time.time()

log(f"  {'#':>8}  {'status':<18}  {'time':>6}  shard")
log(f"  {SEP2}")

if args.debug_one:
    # --- Single-threaded debug mode ---
    log(f"  DEBUG MODE: single-threaded, full error tracebacks\n")
    job = all_jobs[0]
    log(f"  → Extracting: {job['tile_id']}_r{job['row']:02d}_c{job['col']:02d}")
    log(f"    district={job['district']}  year={job['year']}")
    log(f"    sub_bbox={job['sub_bbox']}")
    log(f"    grid={GRID_SIZE}×{GRID_SIZE}={GRID_SIZE**2} pixels\n")
    t0 = time.time()
    stem, status = extract_spatial_sub_tile(job)
    elapsed = time.time() - t0
    log(f"  Status  : {status}")
    log(f"  Elapsed : {elapsed:.1f}s")

    if status in ("done", "corrupt-reextracted"):
        z = np.load(out_dir / f"{stem}.npz", allow_pickle=False)
        log(f"\n  Shard inspection:")
        log(f"    file       : {out_dir / (stem + '.npz')}")
        log(f"    x shape    : {z['x'].shape}  "
            f"({GRID_SIZE}×{GRID_SIZE} pixels, T={T} timesteps, 17 bands)")
        log(f"    latlon     : {z['latlon'].shape}")
        log(f"    months     : {z['months'].shape}")
        log(f"    crop_year  : {z.get('crop_year', 'n/a')}")
        log(f"    district   : {z.get('district', 'n/a')}")
        log(f"    S2 valid   : {np.isfinite(z['x'][:, :, 2]).mean():.1%}")
        log(f"    S1 valid   : {np.isfinite(z['x'][:, :, 0]).mean():.1%}")
        log(f"    ERA5 valid : {np.isfinite(z['x'][:, :, 12]).mean():.1%}")
        log(f"\n  Reshape to spatial grid:")
        log(f"    z['x'].reshape({GRID_SIZE}, {GRID_SIZE}, {T}, 17)")

else:
    # --- Multi-threaded ---
    with ThreadPoolExecutor(max_workers=cfg.workers) as pool:
        futures = {pool.submit(extract_spatial_sub_tile, job): job
                   for job in all_jobs}

        for i, fut in enumerate(as_completed(futures), 1):
            job = futures[fut]
            district = job["district"]
            year     = job["year"]
            dy_key   = (district, year)
            t0 = time.time()
            try:
                stem, status = fut.result()
            except Exception as e:
                stem   = f"{job['tile_id']}_r{job['row']:02d}_c{job['col']:02d}"
                status = f"error:{e}"
                traceback.print_exc()
            elapsed = time.time() - t0

            # Update counters
            if status == "skipped":
                n_skip   += 1; dy_skip[dy_key]   += 1
            elif status in ("done", "corrupt-reextracted"):
                n_done   += 1; dy_done[dy_key]   += 1
                if status == "corrupt-reextracted":
                    n_corrupt += 1; dy_corrupt[dy_key] += 1
            elif status == "empty":
                n_empty  += 1; dy_empty[dy_key]  += 1
            elif status.startswith("corrupt-failed"):
                n_cfailed += 1; dy_cfailed[dy_key] += 1
                log(f"  [CORRUPT-FAILED] {stem}: {status}")
            else:
                n_error  += 1; dy_error[dy_key]  += 1
                log(f"  [ERROR] {stem}: {status}")

            # Progress log — every shard for debug, every 0.5% otherwise
            log_every = max(1, n_total // 200)
            if i % log_every == 0 or i == n_total or status not in ("skipped", "done"):
                elapsed_total = time.time() - t_start
                rate = i / max(elapsed_total, 1)
                eta  = (n_total - i) / max(rate, 1e-3)
                log(f"  {i:>8}/{n_total}  "
                    f"{status:<18}  {elapsed:>5.1f}s  {stem}  "
                    f"[eta {eta/60:.0f}min]")


# =============================================================================
# SECTION 10: FINAL SUMMARY
# =============================================================================
log_section("EXTRACTION COMPLETE — SUMMARY")

total_elapsed = time.time() - t_start

# Count actual shards on disk (district/year/*.npz)
n_shards_disk = len(list(out_dir.glob("**/*.npz")))

log(f"  {'District':<35}  {'Year':>6}  {'Done':>6}  {'Skip':>6}  "
    f"{'Empty':>6}  {'Corrupt✓':>8}  {'CorruptX':>8}  {'Error':>6}  "
    f"{'Total':>6}  {'MaxPlan':>8}")
log(f"  {'-'*35}  {'------':>6}  {'------':>6}  {'------':>6}  "
    f"{'------':>6}  {'--------':>8}  {'--------':>8}  {'------':>6}  "
    f"{'------':>6}  {'--------':>8}")

prev_district = None
for d in district_names:
    for y in sorted(year_list):
        dy_key = (d, y)
        done  = dy_done[dy_key]
        skip  = dy_skip[dy_key]
        empty = dy_empty[dy_key]
        corr  = dy_corrupt[dy_key]
        cfall = dy_cfailed[dy_key]
        err   = dy_error[dy_key]
        total = done + skip + empty + corr + cfall + err
        maxp  = tiles_per_district.get(d, 0) * shards_per_tile
        # Print district name only on first year row; blank for subsequent years
        d_col = d if d != prev_district else ""
        prev_district = d
        # Count shards actually on disk for this district/year
        n_on_disk = len(list((out_dir / d / str(y)).glob("*.npz"))) if (out_dir / d / str(y)).exists() else 0
        log(f"  {d_col:<35}  {y:>6}  {done:>6}  {skip:>6}  "
            f"{empty:>6}  {corr:>8}  {cfall:>8}  {err:>6}  "
            f"{total:>6}  {maxp:>8}   [{n_on_disk} on disk]")

log(f"  {'─'*35}  {'─'*6}  {'─'*6}  {'─'*6}  {'─'*6}  {'─'*8}  {'─'*8}  {'─'*6}  {'─'*6}  {'─'*8}")
log(f"  {'TOTAL':<35}  {'':>6}  {n_done:>6}  {n_skip:>6}  "
    f"{n_empty:>6}  {n_corrupt:>8}  {n_cfailed:>8}  {n_error:>6}  "
    f"{n_done+n_skip+n_empty+n_corrupt+n_cfailed+n_error:>6}  "
    f"{grand_planned:>8,}")

log(SEP2)
log(f"  Shards on disk   : {n_shards_disk:,}")
log(f"  Total pixels     : {n_shards_disk * GRID_SIZE**2:,}")
log(f"  Total elapsed    : {total_elapsed:.0f}s  ({total_elapsed/3600:.1f} hrs)")
log(f"  Avg / shard      : {total_elapsed / max(n_done + n_skip, 1):.1f}s")
log(f"  Log file         : {_log_path}")

log(f"""
  LEGEND
    Done      : freshly extracted ✅
    Skip      : already existed and valid ✅
    Empty     : GEE returned no pixels (outside coverage)
    Corrupt✓  : corrupt on disk → deleted → re-extracted successfully
    CorruptX  : corrupt on disk → deleted → re-extraction also failed
    Error     : GEE API error (see log for details)
""")

log(SEP2)
log(f"\n  NEXT STEPS:")
log(f"\n  1. Verify a shard:")
log(f"       import numpy as np")
log(f"       z = np.load('{out_dir}/<shard>.npz')")
log(f"       print(z['x'].shape)      # ({GRID_SIZE**2}, {T}, 17)")
log(f"       print(z['district'])     # district name from shapefile")
log(f"       grid = z['x'].reshape({GRID_SIZE}, {GRID_SIZE}, {T}, 17)")
log(f"\n  2. Check for any -9999 sentinel values:")
log(f"       python check_nodata.py {out_dir}")
log(f"\n  3. Verify sdp_data_dir in config points here:")
log(f"       paths:")
log(f"         sdp_data_dir: {out_dir}")
log(f"\n  4. Train:")
log(f"       python spatial_train.py --config configs/spatial.yaml")
log(SEP)

_log_file.close()
print(f"\nLog saved → {_log_path}")

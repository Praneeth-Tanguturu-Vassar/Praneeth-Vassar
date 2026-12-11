#!/usr/bin/env python3
"""
gee_extract.py — Download GEE pixel time series for teacher-side training data.

This is the data preparation step for the TEACHER side of KD training.
Run this BEFORE kd_train.py. It downloads pixel-level satellite time series
from Google Earth Engine and saves them as NPZ shards in the same format
as prepare_sdp_data.py (student side).

Flow:
    GEE (S2 + S1 + ERA5 + SRTM + DW)
         ↓  Cloud Score+ masking (cs_cdf >= 0.6)
         ↓  Dekad compositing (qualityMosaic per 10-day window)
         ↓  Pixel sampling (stratified by WorldCover)
         ↓  NPZ shards  →  kd_train.py (teacher forward pass)

Output format (identical to prepare_sdp_data.py):
    data/gee_shards/cy<year>/<tile_id>.npz
    Keys: x (N,T,17), dw (N,T), latlon (N,2), months (N,T), crop_year, district

Usage:
    # 1. Authenticate GEE (one-time)
    earthengine authenticate

    # 2. Check GEE access
    python gee_extract.py --config configs/kd_sdp.yaml --check-access

    # 3. Draw tile plan and exit (inspect tile_plan.geojson in QGIS)
    python gee_extract.py --config configs/kd_sdp.yaml --plan-only

    # 4. Test one tile (full errors visible, no threads)
    python gee_extract.py --config configs/kd_sdp.yaml --debug-one

    # 5. Test a few tiles
    python gee_extract.py --config configs/kd_sdp.yaml --limit 5

    # 6. Full extraction (resumable: re-run skips already-finished tiles)
    python gee_extract.py --config configs/kd_sdp.yaml

    # 7. Train
    python kd_train.py --config configs/kd_sdp.yaml

IMPORTANT:
    Set gee.project in configs/kd_sdp.yaml to your GEE project.
    Do NOT use ee-rajeshkatta (personal account, will expire).
    Use sustained-pod-261418 or your org project.
"""

# =============================================================================
# SECTION 1: IMPORTS
# =============================================================================
print("\n" + "=" * 70)
print("SECTION 1: IMPORTING LIBRARIES")
print("=" * 70)

import argparse
import sys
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

from gee.extract import ExtractConfig, check_access, run_sampled, debug_one, make_plan

print("  [OK] gee.extract")
print("SECTION 1: ✓ Imports done\n")


# =============================================================================
# SECTION 2: ARGUMENT PARSING
# =============================================================================
print("=" * 70)
print("SECTION 2: PARSING ARGUMENTS")
print("=" * 70)

ap = argparse.ArgumentParser(
    description="Download GEE pixel time series for KD teacher training data",
    formatter_class=argparse.RawDescriptionHelpFormatter,
)
ap.add_argument("--config",       required=True,      help="Path to kd_sdp.yaml")
ap.add_argument("--check-access", action="store_true", help="Verify GEE credentials and exit")
ap.add_argument("--plan-only",    action="store_true", help="Draw tile plan and exit (inspect in QGIS)")
ap.add_argument("--replan",       action="store_true", help="Redraw random tile plan from scratch")
ap.add_argument("--debug-one",    action="store_true", help="Extract one tile, single-threaded, full errors")
ap.add_argument("--limit",        type=int,            help="Extract only N tiles (one per district) for testing")
args = ap.parse_args()

print(f"  Config     : {args.config}")
print(f"  Mode       : "
      f"{'check-access' if args.check_access else 'plan-only' if args.plan_only else 'debug-one' if args.debug_one else f'limit={args.limit}' if args.limit else 'full'}")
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

if "gee" not in c:
    raise KeyError(
        f"Config '{args.config}' has no 'gee:' section.\n"
        "Add a 'gee:' block — see the template at the bottom of configs/kd_sdp.yaml.")

if "region" not in c:
    raise KeyError(
        f"Config '{args.config}' has no 'region:' section.\n"
        "Add either:\n"
        "  region:\n"
        "    bbox: [lon0, lat0, lon1, lat1]\n"
        "or:\n"
        "  region:\n"
        "    vector: data/ap_districts.shp\n"
        "    district_column: district")

gee_cfg  = c["gee"]
region   = c["region"]

print(f"  GEE project : {gee_cfg.get('project', '(NOT SET)')}")
print(f"  Out dir     : {gee_cfg.get('out_dir', 'data/gee_shards')}")
print(f"  Crop years  : {gee_cfg.get('crop_years', [2023])}")
print(f"  Period      : {gee_cfg.get('start_month', 6):02d}/{gee_cfg.get('start_year', 'N/A')} "
      f"+ {gee_cfg.get('n_months', 12)} months")
print(f"  Compositing : {gee_cfg.get('compositing', 'tile_scenes')}")
print(f"  cs_threshold: {gee_cfg.get('cs_threshold', 0.6)}")
print(f"  Tiles       : {gee_cfg.get('n_tiles', 300)}")
print(f"  Workers     : {gee_cfg.get('workers', 4)}")

if "bbox" in region:
    print(f"  Region bbox : {region['bbox']}")
elif "vector" in region:
    print(f"  Region shp  : {region['vector']}")
print("SECTION 3: ✓ Config loaded\n")


# =============================================================================
# SECTION 4: BUILD ExtractConfig
# =============================================================================
print("=" * 70)
print("SECTION 4: BUILDING ExtractConfig")
print("=" * 70)

# Map kd_sdp.yaml gee: keys to ExtractConfig fields
cfg = ExtractConfig(
    out_dir         = gee_cfg.get("out_dir", "data/gee_shards"),
    gee_project     = gee_cfg["project"],
    crop_years      = gee_cfg.get("crop_years", [2023]),
    start_month     = gee_cfg.get("start_month", 6),
    n_months        = gee_cfg.get("n_months", 12),
    passes_per_month= gee_cfg.get("passes_per_month", 3),
    cs_threshold    = gee_cfg.get("cs_threshold", 0.6),
    s1_window_days  = gee_cfg.get("s1_window_days", 5),
    dw_window_days  = gee_cfg.get("dw_window_days", 5),
    s1_fallback_dates = gee_cfg.get("s1_fallback_dates", True),
    dedupe_same_day = gee_cfg.get("dedupe_same_day", True),
    tile_deg        = gee_cfg.get("tile_deg", 0.06),
    n_tiles         = gee_cfg.get("n_tiles", 300),
    points_per_tile = gee_cfg.get("points_per_tile", 64),
    workers         = gee_cfg.get("workers", 4),
    seed            = gee_cfg.get("seed", 0),
    scale           = gee_cfg.get("scale", 10.0),
    tile_scale      = gee_cfg.get("tile_scale", 4),
    with_worldcereal= gee_cfg.get("with_worldcereal", False),
    same_points_across_years = gee_cfg.get("same_points_across_years", True),
    compositing     = gee_cfg.get("compositing", "tile_scenes"),
    era5_bilinear   = gee_cfg.get("era5_bilinear", True),
    srtm_bilinear   = gee_cfg.get("srtm_bilinear", True),
)

T = cfg.n_months * cfg.passes_per_month
print(f"  T (timesteps)      : {T}  ({cfg.n_months} months × {cfg.passes_per_month} dekads)")
print(f"  Total tiles x years: {cfg.n_tiles} × {len(cfg.crop_years)} = "
      f"{cfg.n_tiles * len(cfg.crop_years)} jobs")
print(f"  With WorldCereal   : {cfg.with_worldcereal}")
print("SECTION 4: ✓ ExtractConfig ready\n")


# =============================================================================
# SECTION 5: RUN
# =============================================================================
print("=" * 70)
print("SECTION 5: RUNNING EXTRACTION")
print("=" * 70)

if args.check_access:
    print("  Running GEE access check ...")
    check_access(cfg.gee_project)
    print("SECTION 5: ✓ GEE access OK — ready to extract\n")
    sys.exit(0)

elif args.plan_only:
    print("  Drawing tile plan only (--plan-only) ...")
    from gee.extract import make_plan
    plan = make_plan(cfg, region, args.replan)
    out_dir = Path(cfg.out_dir)
    print(f"\n  Inspect the plan:")
    print(f"    CSV    : {out_dir / 'tile_plan.csv'}")
    print(f"    GeoJSON: {out_dir / 'tile_plan.geojson'}  (open in QGIS)")
    print("SECTION 5: ✓ Plan drawn — re-run without --plan-only to extract\n")

elif args.debug_one:
    print("  Running debug extraction (one tile, no threads) ...")
    debug_one(cfg, region)
    print("SECTION 5: ✓ Debug extraction done\n")

else:
    print(f"  Starting full extraction "
          f"{'(limit=' + str(args.limit) + ')' if args.limit else ''} ...")
    run_sampled(cfg, region, replan=args.replan, limit=args.limit)
    print("\nSECTION 5: ✓ Extraction complete\n")


# =============================================================================
# SECTION 6: SUMMARY
# =============================================================================
print("=" * 70)
print("SECTION 6: SUMMARY")
print("=" * 70)

out_dir  = Path(cfg.out_dir)
n_shards = len(list(out_dir.rglob("*.npz")))
print(f"  Output dir  : {out_dir}")
print(f"  NPZ shards  : {n_shards}")
print()
print("  NEXT STEPS:")
print("  1. Prepare SDP (student) data:")
print("     python prepare_sdp_data.py --tiles-dir /path/to/sdp --out-dir data/sdp_shards \\")
print("         --year 2023 --month 6 --nmonths 12")
print()
print("  2. Run KD training:")
print("     python kd_train.py --config configs/kd_sdp.yaml")
print("=" * 70)
print("Done.")

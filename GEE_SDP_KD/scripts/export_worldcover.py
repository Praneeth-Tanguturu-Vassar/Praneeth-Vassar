"""
scripts/export_worldcover.py — Export ESA WorldCover v200 for the AOI to local GeoTIFF.

Run once before prepare_sdp_geotiff.py to download the WorldCover raster.
The output GeoTIFF is used for stratified pixel sampling (crop/tree/grass/etc.)
to match Rajesh's gee/extract.py sampling strategy.

GEE pixel limit: each dimension must be ≤ 32768 px.
    AP at 10 m  → 89056×81763  ✗ exceeds limit
    AP at 30 m  → 29685×27254  ✓ fits, good quality
    India at 100 m → 32745×34410  ✗ just over
    India at 150 m → 21830×22940  ✓ fits

Usage:
    # Andhra Pradesh at 30 m (recommended — covers all AP districts):
    python scripts/export_worldcover.py --config configs/kd_sdp.yaml \
        --out /media/agri-cluster-1/Expansion_1/GeoAI/Ruman/Embeddings/worldcover_ap.tif \
        --bbox 76.7 12.6 84.7 19.9 --scale 30

    # India-wide at 150 m:
    python scripts/export_worldcover.py --config configs/kd_sdp.yaml \
        --out /media/agri-cluster-1/Expansion_1/GeoAI/Ruman/Embeddings/worldcover_india.tif \
        --scale 150

WorldCover class codes (ESA/WorldCover/v200):
    10 = Tree cover        20 = Shrubland      30 = Grassland
    40 = Cropland          50 = Built-up        60 = Bare / sparse veg
    70 = Snow / ice        80 = Permanent water  90 = Herbaceous wetland
    95 = Mangroves        100 = Moss / lichen

Note: Run from a machine with internet access (not agri-cluster).
"""
import argparse
import sys
from pathlib import Path

import yaml

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True, help="Path to kd_sdp.yaml")
ap.add_argument("--out",    required=True, help="Output GeoTIFF path")
ap.add_argument("--scale",  type=int, default=200,
                help="Export resolution in metres (default 200; GEE caps at 50 MB per request)")
ap.add_argument("--bbox",   type=float, nargs=4, metavar=("W", "S", "E", "N"),
                default=[76.7, 12.6, 84.7, 19.9],
                help="Bounding box W S E N in degrees (default: Andhra Pradesh)")
args = ap.parse_args()

with open(args.config) as f:
    cfg = yaml.safe_load(f)

bbox    = args.bbox
project = cfg.get("gee", {}).get("project", "sustained-pod-261418")

import math
w_deg   = abs(bbox[2] - bbox[0])
h_deg   = abs(bbox[3] - bbox[1])
w_px    = math.ceil(w_deg * 111_000 / args.scale)
h_px    = math.ceil(h_deg * 111_000 / args.scale)
est_mb  = w_px * h_px * 2 / 1e6   # ~2 bytes/pixel after GEE overhead
print(f"  GEE project : {project}")
print(f"  AOI bbox    : {bbox}  (W, S, E, N)")
print(f"  Scale       : {args.scale} m  →  {w_px:,} × {h_px:,} pixels  (~{est_mb:.0f} MB)")
print(f"  Output      : {args.out}")

# GEE hard limits: 32768 px per dimension AND 50 MB per request (~25 M pixels at 2 B/px)
_MAX_DIM  = 32_768
_MAX_PIX  = 25_000_000
if w_px > _MAX_DIM or h_px > _MAX_DIM:
    min_scale = math.ceil(max(w_deg, h_deg) * 111_000 / _MAX_DIM)
    print(f"\n  ERROR: dimensions ({w_px:,} × {h_px:,}) exceed GEE's {_MAX_DIM:,} px/dim limit.")
    print(f"  Use --scale {min_scale} or larger.")
    sys.exit(1)
if w_px * h_px > _MAX_PIX:
    min_scale = math.ceil(math.sqrt(w_deg * h_deg * 111_000**2 / _MAX_PIX))
    print(f"\n  ERROR: ~{est_mb:.0f} MB exceeds GEE's 50 MB per-request limit.")
    print(f"  Use --scale {min_scale} or larger.")
    sys.exit(1)

try:
    import ee
    ee.Initialize(project=project)
    print("  GEE initialized ✓")
except Exception as e:
    print(f"  GEE init failed: {e}")
    print("  Run: earthengine authenticate  (and run from a machine with internet)")
    sys.exit(1)

try:
    import geemap
except ImportError:
    print("  geemap not found — installing ...")
    import subprocess
    subprocess.run([sys.executable, "-m", "pip", "install", "geemap", "-q"], check=True)
    import geemap

aoi = ee.Geometry.Rectangle(bbox)   # [west, south, east, north]

wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map").clip(aoi)

out_path = Path(args.out)
out_path.parent.mkdir(parents=True, exist_ok=True)

# Remove stale/empty file from a previous failed attempt
if out_path.exists() and out_path.stat().st_size < 1024:
    out_path.unlink()

print("  Downloading WorldCover GeoTIFF (this may take a few minutes) ...")
try:
    geemap.ee_export_image(
        wc,
        filename=str(out_path),
        scale=args.scale,
        region=aoi,
        file_per_band=False,
    )
except Exception as e:
    print(f"\n  ERROR during download: {e}")
    sys.exit(1)

if not out_path.exists() or out_path.stat().st_size < 1024:
    print(f"\n  ERROR: output file missing or empty after download.")
    print(f"  Check GEE errors above.")
    sys.exit(1)

size_mb = out_path.stat().st_size / 1e6
print(f"  Saved → {out_path}  ({size_mb:.1f} MB)")
print()
print("  Next step: update configs/kd_sdp.yaml:")
print(f"    sdp:")
print(f"      worldcover_path: \"{out_path.resolve()}\"")

"""
scripts/export_worldcover.py — Export ESA WorldCover v200 for the AOI to local GeoTIFF.

Run once before prepare_sdp_geotiff.py to download the WorldCover raster.
The output GeoTIFF is used for stratified pixel sampling (crop/tree/grass/etc.)
to match Rajesh's gee/extract.py sampling strategy.

Usage:
    python scripts/export_worldcover.py --config configs/kd_sdp.yaml --out data/worldcover_nandyal.tif

WorldCover class codes (ESA/WorldCover/v200):
    10 = Tree cover        20 = Shrubland      30 = Grassland
    40 = Cropland          50 = Built-up        60 = Bare / sparse veg
    70 = Snow / ice        80 = Permanent water  90 = Herbaceous wetland
    95 = Mangroves        100 = Moss / lichen
"""
import argparse
import sys
from pathlib import Path

import yaml

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True, help="Path to kd_sdp.yaml")
ap.add_argument("--out",    required=True, help="Output GeoTIFF path (e.g. data/worldcover_nandyal.tif)")
ap.add_argument("--scale",  type=int, default=10, help="Export resolution in metres (default 10 = native)")
args = ap.parse_args()

with open(args.config) as f:
    cfg = yaml.safe_load(f)

bbox   = cfg.get("region", {}).get("bbox", [77.0, 12.5, 84.5, 20.0])
project = cfg.get("gee", {}).get("project", "sustained-pod-261418")

print(f"  GEE project : {project}")
print(f"  AOI bbox    : {bbox}  (W, S, E, N)")
print(f"  Scale       : {args.scale} m")
print(f"  Output      : {args.out}")

try:
    import ee
    ee.Initialize(project=project)
    print("  GEE initialized ✓")
except Exception as e:
    print(f"  GEE init failed: {e}")
    print("  Run: earthengine authenticate")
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

print("  Downloading WorldCover GeoTIFF (this may take a few minutes) ...")
geemap.ee_export_image(
    wc,
    filename=str(out_path),
    scale=args.scale,
    region=aoi,
    file_per_band=False,
)

print(f"  Saved → {out_path}")
print()
print("  Next step: add to configs/kd_sdp.yaml:")
print(f"    sdp:")
print(f"      worldcover_path: \"{out_path.resolve()}\"")

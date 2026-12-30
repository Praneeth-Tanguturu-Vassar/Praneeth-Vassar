"""
Download monthly ERA5 precipitation and temperature for 3 tiles in Nandyal district,
using the existing Era5Land class in data_prep/apis/era5.py.

Run from the folder that contains data_prep/:
    pip install numpy requests rasterio
    python download_era5_nandyal.py                          # 2023, all months
    python download_era5_nandyal.py --year 2024 --months 6 7 8 9

To get the tile containing a point, plus its west and east neighbours:
    python download_era5_nandyal.py --at 15.33 77.88

To match existing tiles exactly (same position, size and pixels), pass them:
    python download_era5_nandyal.py --like a_emb.tif b_emb.tif c_emb.tif

Output: one float32 GeoTIFF per tile, with two bands per month:
    tp_m_YYYYMM   total precipitation (m)
    t2m_K_YYYYMM  mean 2 m temperature (K)
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin, xy

sys.path.insert(0, str(Path.cwd()))
from data_prep.apis import era5 as era5_module

# (tx, ty) of each tile, counted from lon 0 / lat 0. Edit to choose other tiles.
TILES = {
    "nandyal": (1706, 336),
    "banaganapalle": (1700, 333),
    "atmakur": (1708, 345),
}
TILE_PX = 512
PIXEL_DEG = 8.983e-05


def default_tiles():
    size = TILE_PX * PIXEL_DEG
    for place, (tx, ty) in TILES.items():
        transform = from_origin(tx * size, (ty + 1) * size, PIXEL_DEG, PIXEL_DEG)
        yield f"tx{tx:+06d}_ty{ty:+06d}_{place}", transform, TILE_PX, TILE_PX


def tiles_at(lat, lon):
    """The tile containing (lat, lon), with its west and east neighbours."""
    size = TILE_PX * PIXEL_DEG
    tx, ty = math.floor(lon / size), math.floor(lat / size)
    for x in (tx - 1, tx, tx + 1):
        transform = from_origin(x * size, (ty + 1) * size, PIXEL_DEG, PIXEL_DEG)
        yield f"tx{x:+06d}_ty{ty:+06d}", transform, TILE_PX, TILE_PX


def tiles_like(paths):
    for p in paths:
        with rasterio.open(p) as src:
            if src.crs is None or src.crs.to_epsg() != 4326:
                sys.exit(f"{p}: expected EPSG:4326, got {src.crs}")
            yield Path(p).stem.removesuffix("_emb"), src.transform, src.width, src.height


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, default=2023)
    ap.add_argument("--months", type=int, nargs="+", default=list(range(1, 13)),
                    choices=range(1, 13), metavar="1-12")
    where = ap.add_mutually_exclusive_group()
    where.add_argument("--like", nargs="+", metavar="TIF", help="copy the grid of these tiles")
    where.add_argument("--at", nargs=2, type=float, metavar=("LAT", "LON"),
                       help="3 tiles around this point")
    ap.add_argument("--out", type=Path, default=Path("data/era5_nandyal"))
    ap.add_argument("--cache", default="data/shared_cache/era5")
    args = ap.parse_args()

    era5 = era5_module.Era5Land(cache_dir=args.cache)
    args.out.mkdir(parents=True, exist_ok=True)

    if args.like:
        tiles = tiles_like(args.like)
    elif args.at:
        tiles = tiles_at(*args.at)
    else:
        tiles = default_tiles()

    missing = False
    for name, transform, width, height in tiles:
        rows, cols = np.mgrid[0:height, 0:width]
        lon, lat = (np.asarray(v).ravel() for v in xy(transform, rows.ravel(), cols.ravel()))
        print(f"\n{name}: lon {lon.min():.4f}..{lon.max():.4f}, lat {lat.min():.4f}..{lat.max():.4f}")

        bands, labels = [], []
        for month in args.months:
            tp, t2m = era5.grid(lat, lon, args.year, month)
            stamp = f"{args.year}{month:02d}"
            bands += [tp.reshape(height, width), t2m.reshape(height, width)]
            labels += [f"tp_m_{stamp}", f"t2m_K_{stamp}"]
            print(f"  {stamp}  rain {tp.mean() * 1000:7.1f} mm   temp {t2m.mean() - 273.15:5.1f} C")
            if np.isnan(tp).any() or np.isnan(t2m).any():
                missing = True
                print(f"  {stamp}  WARNING: some values are missing (NaN)")

        path = args.out / f"{name}_era5_{args.year}.tif"
        with rasterio.open(path, "w", driver="GTiff", width=width, height=height,
                           count=len(bands), dtype="float32", crs="EPSG:4326",
                           transform=transform, nodata=float("nan"),
                           compress="deflate", predictor=3, tiled=True) as dst:
            dst.write(np.stack(bands))
            dst.descriptions = labels
        print(f"  saved {path}")

    if missing:
        sys.exit("\nFinished, but some months have missing values. See the warnings above.")


if __name__ == "__main__":
    main()


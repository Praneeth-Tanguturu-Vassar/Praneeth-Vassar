#!/usr/bin/env python3
"""
download_data.py
=================
Standalone pre-download script for ERA5-Land and SRTM (Terrarium) data.

Reads a job config (same format as config_nandyal.json), derives the AOI
bounding box from the geojson / shapefile entry, then pre-fetches:

  ERA5-Land  — one JSON file per (ERA5 node, month) covering the AOI.
               Stored in <cache_dir>/era5/
               Files that already exist are skipped automatically.

  SRTM       — one .npy file per Terrarium tile (zoom 13) covering the AOI.
               Stored in <cache_dir>/srtm/
               Tiles already on disk are never re-downloaded (static data).

Run this once before the main pipeline to avoid on-the-fly downloads during
embedding generation.

Usage
-----
    python download_data.py                      # uses config_nandyal.json
    python download_data.py my_config.json       # custom config
"""
from __future__ import annotations

import datetime as dt
import json
import math
import sys
from pathlib import Path

# ── sys.path so we can import data_prep modules ───────────────────────────────
_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT / "Embeddings"))

import numpy as np
from data_prep.era5 import Era5Land, ERA5_NODE_DEG
from data_prep.srtm import Terrain, TERRARIUM_ZOOM


# ── helpers ───────────────────────────────────────────────────────────────────

def _next_month(year: int, month: int):
    """Advance one calendar month."""
    if month == 12:
        return year + 1, 1
    return year, month + 1


def _load_geojson(value, shp_column=None, shp_value=None):
    """Accept dict, JSON string, .json/.geojson file, or .shp/.gpkg shapefile."""
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        p = Path(value)
        if p.exists():
            if p.suffix.lower() in (".shp", ".gpkg"):
                import geopandas as gpd
                from shapely.geometry import mapping
                gdf = gpd.read_file(str(p)).to_crs("EPSG:4326")
                if shp_column and shp_value:
                    mask = (gdf[shp_column].astype(str).str.strip().str.lower()
                            == str(shp_value).strip().lower())
                    gdf = gdf[mask]
                    if gdf.empty:
                        raise ValueError(
                            f"No features with {shp_column}={shp_value!r} in {p}"
                        )
                geom = (gdf.geometry.union_all()
                        if hasattr(gdf.geometry, "union_all")
                        else gdf.geometry.unary_union)
                return {"type": "Feature", "geometry": mapping(geom), "properties": {}}
            with open(p) as f:
                return json.load(f)
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            raise ValueError(f"Not a valid JSON string or existing file: {value!r}")
    raise TypeError(f"geojson must be dict or string; got {type(value)}")


def _bbox(geojson: dict):
    """Return (lon_min, lat_min, lon_max, lat_max) from a GeoJSON Feature/geometry."""
    import shapely.geometry as sg
    gj = geojson
    if gj.get("type") == "Feature":
        gj = gj["geometry"]
    return sg.shape(gj).bounds   # (minx, miny, maxx, maxy)


# ── ERA5 download ─────────────────────────────────────────────────────────────

def download_era5(
    era5_cache_dir: Path,
    geojson: dict,
    start_year: int,
    start_month: int,
    n_months: int,
):
    """
    Download ERA5-Land monthly data for every node covering *geojson* and every
    month in [start_year/start_month, +n_months).  Already-cached files are
    skipped automatically inside Era5Land._fetch().
    """
    lon_min, lat_min, lon_max, lat_max = _bbox(geojson)
    s = ERA5_NODE_DEG   # 0.1 °

    # ERA5 nodes covering the bbox with 1-node margin on each side
    i_min = int(math.floor(lat_min / s)) - 1
    i_max = int(math.floor(lat_max / s)) + 1
    j_min = int(math.floor(lon_min / s)) - 1
    j_max = int(math.floor(lon_max / s)) + 1
    nodes = [(i, j)
             for i in range(i_min, i_max + 1)
             for j in range(j_min, j_max + 1)]

    print(f"\n[ERA5] bbox   : lon=[{lon_min:.3f}, {lon_max:.3f}]  "
          f"lat=[{lat_min:.3f}, {lat_max:.3f}]")
    print(f"[ERA5] nodes  : {len(nodes)}  "
          f"(i=[{i_min}, {i_max}], j=[{j_min}, {j_max}])")
    print(f"[ERA5] period : {start_year}-{start_month:02d}  ×{n_months} months")
    print(f"[ERA5] cache  : {era5_cache_dir}")

    era5 = Era5Land(str(era5_cache_dir))

    y, m = start_year, start_month
    for _ in range(n_months):
        already = sum(
            1 for i, j in nodes
            if (era5_cache_dir / f"{y}{m:02d}" / f"n{i:+05d}_{j:+05d}.json").exists()
        )
        print(f"[ERA5] {y}-{m:02d} : {already}/{len(nodes)} already cached "
              f"— fetching {len(nodes) - already} …")
        era5._fetch(nodes, y, m)
        cached = sum(
            1 for i, j in nodes
            if (era5_cache_dir / f"{y}{m:02d}" / f"n{i:+05d}_{j:+05d}.json").exists()
        )
        print(f"[ERA5] {y}-{m:02d} : done  ({cached}/{len(nodes)} on disk)")
        y, m = _next_month(y, m)


# ── SRTM download ─────────────────────────────────────────────────────────────

def download_srtm(srtm_cache_dir: Path, geojson: dict, zoom: int = TERRARIUM_ZOOM):
    """
    Download all Terrarium SRTM tiles (at *zoom*) covering *geojson*.
    Tiles already in *srtm_cache_dir* are never re-downloaded.
    """
    lon_min, lat_min, lon_max, lat_max = _bbox(geojson)
    n = 2 ** zoom

    def _ll_to_tile(lon: float, lat: float):
        tx = (lon + 180.0) / 360.0 * n
        lr = math.radians(lat)
        ty = (1.0 - math.log(math.tan(lr) + 1.0 / math.cos(lr)) / math.pi) / 2.0 * n
        return int(math.floor(tx)), int(math.floor(ty))

    # top-left corner → smaller ty; bottom-right → larger ty
    xa, ya = _ll_to_tile(lon_min, lat_max)
    xb, yb = _ll_to_tile(lon_max, lat_min)

    # 1-tile margin on each side (matches Terrain.grid logic)
    xs = range(xa - 1, xb + 2)
    ys = range(ya - 1, yb + 2)
    total = len(xs) * len(ys)

    print(f"\n[SRTM] bbox   : lon=[{lon_min:.3f}, {lon_max:.3f}]  "
          f"lat=[{lat_min:.3f}, {lat_max:.3f}]")
    print(f"[SRTM] tiles  : {total}  "
          f"(x=[{xs.start}, {xs.stop-1}], y=[{ys.start}, {ys.stop-1}], zoom={zoom})")
    print(f"[SRTM] cache  : {srtm_cache_dir}")

    terrain = Terrain(str(srtm_cache_dir), zoom=zoom)

    downloaded = 0
    skipped    = 0
    for ty in ys:
        for tx in xs:
            p = srtm_cache_dir / f"{zoom}_{tx}_{ty}.npy"
            if p.exists():
                skipped += 1
            else:
                terrain._tile(tx, ty)
                downloaded += 1

    print(f"[SRTM] done   : {downloaded} downloaded, {skipped} already cached "
          f"({total} total)")


# ── main ──────────────────────────────────────────────────────────────────────

def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]

    config_path = Path(argv[0]) if argv else Path("config_nandyal.json")
    if not config_path.exists():
        print(f"ERROR: config not found: {config_path}", file=sys.stderr)
        sys.exit(1)

    with open(config_path) as f:
        cfg = json.load(f)

    # ── cache dirs ────────────────────────────────────────────────────────────
    output_dir = Path(cfg.get("output_dir", "output"))
    cache_dir  = Path(cfg.get("cache_dir", str(output_dir / "cache")))
    era5_cache = cache_dir / "era5"
    srtm_cache = cache_dir / "srtm"

    # ── resolve AOI ───────────────────────────────────────────────────────────
    print(f"Loading AOI geometry …")
    geojson = _load_geojson(
        cfg["geojson"],
        shp_column=cfg.get("shp_column"),
        shp_value=cfg.get("shp_value"),
    )
    print(f"AOI loaded  ({geojson.get('type', '?')})")

    # ── period ────────────────────────────────────────────────────────────────
    s = dt.datetime.strptime(str(cfg["startdate"]), "%Y%m%d").date()
    start_year, start_month = s.year, s.month
    n_months = int(cfg["n_months"])

    active = {
        "S1": True, "S2": True, "ERA5": True, "SRTM": True,
        **cfg.get("active", {}),
    }

    print("=" * 60)
    print("Embeddings-SDP — Pre-download ERA5 + SRTM")
    print("=" * 60)
    print(f"Config    : {config_path.resolve()}")
    print(f"Cache dir : {cache_dir}")
    print(f"Period    : {start_year}-{start_month:02d}  ×{n_months} months")

    if active.get("ERA5", True):
        download_era5(era5_cache, geojson, start_year, start_month, n_months)
    else:
        print("\n[ERA5] Skipped (disabled in config)")

    if active.get("SRTM", True):
        download_srtm(srtm_cache, geojson)
    else:
        print("\n[SRTM] Skipped (disabled in config)")

    print("\n" + "=" * 60)
    print("Pre-download complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()

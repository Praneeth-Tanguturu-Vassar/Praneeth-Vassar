"""
data_prep/run_data_pipeline.py
==============================
Data-preparation layer for the Embeddings-SDP pipeline.

Responsibilities
----------------
  1. Scan local S1 and S2 directory trees.
  2. Initialise lazy ERA5-Land and SRTM/Terrarium fetchers
     (data is downloaded on first use and cached to disk).
  3. Plan dekad slots and the global tile grid for the requested period.
  4. Return a *sources* dict that is passed directly to
     embeddings_pipeline.generate_embeddings().

Main function
-------------
    prepare_sources(config: dict) -> dict

Sources dict keys
-----------------
    s2_idx   : {YYYYMMDD: {granule_key: {band_name: path}}}
    s1_idx   : [(YYYYMMDD, {"VV": path, "VH": path}), ...]
    era5     : Era5Land instance  (None if ERA5 inactive)
    terrain  : Terrain instance   (None if SRTM inactive)
    slots    : list of dekad slot dicts (from vge2_core.plan_slots)
    tiles    : list of Tile objects covering the AOI
    geom     : Shapely geometry of the AOI
    active   : {modality: bool}

Utilities
---------
    _geometry(geojson)  — parse GeoJSON to a Shapely geometry.
                          Also imported by embeddings_pipeline.py.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from vge2_core import add_months, DEFAULT_RES_DEG, plan_slots, tiles_for_geometry
from data_prep.era5 import Era5Land
from data_prep.srtm import Terrain
from data_prep.s1_reader import scan_s1_dir
from data_prep.s2_reader import scan_s2_dir

# Default modality on/off switches
# ERA5=False: no Open-Meteo API fetch; era5=None passed to build_tile_stack →
# ERA5 bands 12-13 decoded as NaN → band_mask=1 → encoder ignores ERA5.
# Must match training: training.disable_era5=true in kd_sdp.yaml.
_DEFAULT_ACTIVE: Dict[str, bool] = dict(
    S1=True, S2=True, ERA5=False, SRTM=True, DYNAMIC_WORLD=False
)


# ---------------------------------------------------------------------------
# Shared geometry helper (also imported by embeddings_pipeline.py)
# ---------------------------------------------------------------------------

def _geometry(geojson):
    """
    Parse a GeoJSON Feature, FeatureCollection, or bare geometry dict (or JSON
    string) into a Shapely geometry.  Raises ValueError if the result is empty.
    """
    import geopandas as gpd

    gj = json.loads(geojson) if isinstance(geojson, str) else geojson
    if gj.get("type") == "FeatureCollection":
        feats = gj["features"]
    elif gj.get("type") == "Feature":
        feats = [gj]
    else:
        feats = [{"type": "Feature", "geometry": gj, "properties": {}}]

    _gs = gpd.GeoDataFrame.from_features(feats, crs="EPSG:4326").geometry.buffer(0)
    geom = _gs.union_all() if hasattr(_gs, "union_all") else _gs.unary_union
    if geom.is_empty:
        raise ValueError("AOI geometry is empty")
    return geom


# ---------------------------------------------------------------------------
# Main data-preparation function
# ---------------------------------------------------------------------------

def prepare_sources(config: dict) -> dict:
    """
    Scan S1/S2, initialise ERA5/SRTM fetchers, plan dekad slots and tiles.

    Parameters
    ----------
    config : dict
        Required keys:
            s1_root     (str)  : Root of S1 GeoTIFF tree.
            s2_root     (str)  : Root of S2 GeoTIFF tree.
            startdate   (int)  : YYYYMMDD period start.
            n_months    (int)  : Number of months (1–12).
            geojson     (dict/str) : AOI as GeoJSON or JSON string.
            output_dir  (str)  : Used to derive default cache_dir.
        Optional keys:
            cache_dir   (str)  : ERA5/SRTM disk cache (default: output_dir/cache).
            tile_px     (int)  : Tile size in pixels (default 512).
            active      (dict) : Per-modality on/off switches.

    Returns
    -------
    dict  with keys: s2_idx, s1_idx, era5, terrain, slots, tiles, geom, active.
    """
    s1_root    = config["s1_root"]
    s2_root    = config["s2_root"]
    startdate  = config["startdate"]
    n_months   = int(config["n_months"])
    geojson    = config["geojson"]
    output_dir = Path(config["output_dir"])
    cache_dir  = Path(config.get("cache_dir", str(output_dir / "cache")))
    tile_px    = int(config.get("tile_px", 512))
    active     = {**_DEFAULT_ACTIVE, **config.get("active", {})}

    # ------------------------------------------------------------------ period
    s = dt.datetime.strptime(str(startdate), "%Y%m%d").date()
    start_year, start_month = s.year, s.month
    slots      = plan_slots(start_year, start_month, n_months)
    scan_start = dt.date(start_year, start_month, 1)
    ey, em     = add_months(start_year, start_month, n_months)
    scan_end   = dt.date(ey, em, 1)   # exclusive: first day of the month AFTER the window

    print(f"[DataPrep] Period : {slots[0]['start']} .. {slots[-1]['end']}  "
          f"({n_months} month(s), {len(slots)} dekads)")
    print(f"[DataPrep] Scanning: {scan_start} → {scan_end}")

    # -------------------------------------------------------------------- S2
    print(f"[DataPrep] Scanning S2: {s2_root}")
    s2_idx = scan_s2_dir(s2_root, scan_start, scan_end) if active.get("S2", True) else {}

    # -------------------------------------------------------------------- S1
    print(f"[DataPrep] Scanning S1: {s1_root}")
    s1_idx = scan_s1_dir(s1_root, scan_start, scan_end) if active.get("S1", True) else []

    # ------------------------------------------------------------------ ERA5
    cache_dir.mkdir(parents=True, exist_ok=True)
    if active.get("ERA5", True):
        era5 = Era5Land(str(cache_dir / "era5"))
        print(f"[DataPrep] ERA5  cache: {cache_dir / 'era5'}")
    else:
        era5 = None
        print("[DataPrep] ERA5  : disabled")

    # ------------------------------------------------------------------ SRTM
    if active.get("SRTM", True):
        terrain = Terrain(str(cache_dir / "srtm"))
        print(f"[DataPrep] SRTM  cache: {cache_dir / 'srtm'}")
    else:
        terrain = None
        print("[DataPrep] SRTM  : disabled")

    # ------------------------------------------------------------- AOI tiles
    geom  = _geometry(geojson)
    tiles = tiles_for_geometry(geom, tile_px, DEFAULT_RES_DEG)
    print(f"[DataPrep] AOI grid tiles: {len(tiles)}")

    # ------------------------------------------------------- window summary
    in_window = (
        lambda d:
        slots[0]["start"].replace("-", "") <= d < slots[-1]["end"].replace("-", "")
    )
    n_s2 = sum(len(v) for d, v in s2_idx.items() if in_window(d))
    n_s1 = sum(1 for d, _ in s1_idx if in_window(d))
    print(f"[DataPrep] S2 products in window : {n_s2}")
    print(f"[DataPrep] S1 acquisitions in window : {n_s1}")

    if active.get("S2") and n_s2 == 0:
        print("[DataPrep] WARNING: no S2 products found in the time window")
    if active.get("S1") and n_s1 == 0:
        print("[DataPrep] WARNING: no S1 acquisitions found in the time window")

    return dict(
        s2_idx  = s2_idx,
        s1_idx  = s1_idx,
        era5    = era5,
        terrain = terrain,
        slots   = slots,
        tiles   = tiles,
        geom    = geom,
        active  = active,
    )

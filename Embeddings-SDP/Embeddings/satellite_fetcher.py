"""
satellite_fetcher.py
====================
Builds the per-tile int16 input stack for the VGE-2 encoder from local-disk sources.

Data sources
    S1    local disk — scanned with data_prep.s1_reader.scan_s1_dir()
    S2    local disk — scanned with data_prep.s2_reader.scan_s2_dir()
    ERA5  Open-Meteo archive API  (data_prep.era5.Era5Land, cached as JSON)
    SRTM  AWS Terrarium tiles     (data_prep.srtm.Terrain, cached as .npy)
    DW    Earth Engine (optional, off by default)

The int16 layout is identical to the GEE reference so the same TileDecoder
and VGE-2 encoder run on both paths.
"""
from __future__ import annotations

import datetime as dt
from typing import Dict, List, Optional, Tuple

import numpy as np

from vge2_core import (
    INT16_MISSING, NS, S2_BANDS, SCALE, SLOT_SUFFIXES, Tile,
)
from data_prep.era5 import Era5Land
from data_prep.srtm import Terrain
from data_prep.file_io import close_all                        # noqa: F401  (re-export for callers)
from data_prep.s1_reader import scan_s1_dir, s1_dekad_composite
from data_prep.s2_reader import scan_s2_dir, s2_dekad_composite


# --------------------------------------------------------------------------- optional DW
def dw_dekad_mode(ee, slot: dict, tile: Tile) -> Optional[np.ndarray]:
    """Dekad mode of Dynamic World 'label' via Earth Engine. Returns None on failure."""
    try:
        col = (ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1")
               .filterDate(slot["start"], slot["end"])
               .select("label"))
        img = col.mode().unmask(255).toUint8()
        arr = ee.data.computePixels({
            "expression": img,
            "fileFormat": "NUMPY_NDARRAY",
            "grid": tile.ee_grid(),
        })
        a = np.asarray(arr["label"]).astype(np.float32)
        a[a > 8] = np.nan
        return a
    except Exception:
        return None


# --------------------------------------------------------------------------- helpers
def _q(values: np.ndarray, scale: float) -> np.ndarray:
    """float32 (possibly with NaN) → int16 in the reference int16 encoding."""
    v = np.round(np.nan_to_num(values, nan=0.0) * scale)
    v = np.clip(v, -32767, 32767).astype(np.int16)
    v[~np.isfinite(values)] = INT16_MISSING
    return v


# --------------------------------------------------------------------------- main
def build_tile_stack(
    tile: Tile,
    slots: List[dict],
    s2_idx: Dict[str, Dict[str, Dict[str, str]]],
    s1_idx: List[Tuple[str, Dict[str, str]]],
    era5: Optional[Era5Land],
    terrain: Optional[Terrain],
    active: Dict[str, bool],
    ee=None,
    *,
    dst_tf=None,
    dst_px: int = 0,
) -> np.ndarray:
    """
    Assemble the int16 array (P*P, NS*T + 2) from all active data sources.

    Inactive or missing sources are filled with INT16_MISSING so the encoder
    hides them via the attention mask rather than seeing zeros.

    Args:
        tile     : Tile metadata (grid coords, transform, pixel size).
        slots    : Dekad slots from vge2_core.plan_slots().
        s2_idx   : S2 index from scan_s2_dir()   {YYYYMMDD: {granule: {band: path}}}.
        s1_idx   : S1 index from scan_s1_dir()   [(YYYYMMDD, {VV: path, VH: path})].
        era5     : Era5Land instance (or None if ERA5 is inactive).
        terrain  : Terrain instance (or None if SRTM is inactive).
        active   : {S1, S2, ERA5, SRTM, DYNAMIC_WORLD} → bool.
        ee       : Earth Engine module (only used when DYNAMIC_WORLD is active).
        dst_tf   : Optional rasterio Affine transform. When set, used instead of
                   tile.transform. Pass an extended transform for overlap reads.
        dst_px   : Optional pixel size (width = height). When set, used instead of
                   tile.tile_px. Pass tile_px + 2*overlap_px for overlap reads.

    Returns:
        (P*P, NS*T + 2) int16 array, where P = dst_px if given, else tile.tile_px.
    """
    P  = dst_px if dst_px else tile.tile_px
    tf = dst_tf if dst_tf is not None else tile.transform
    T  = len(slots)
    N  = P * P
    A  = np.full((N, NS * T + 2), INT16_MISSING, np.int16)
    p0 = dt.date.fromisoformat(slots[0]["start"])
    col = {s: i for i, s in enumerate(SLOT_SUFFIXES)}

    # Pixel centres derived from transform — works for both normal and extended grids.
    # tf.a = +res, tf.e = -res, tf.c = x_origin, tf.f = y_origin (top edge)
    _c   = np.arange(P)
    _r   = np.arange(P)
    _lon = tf.c + (_c + 0.5) * tf.a
    _lat = tf.f + (_r + 0.5) * tf.e      # tf.e is negative → lat decreases downward
    _la, _lo = np.meshgrid(_lat, _lon, indexing="ij")
    lat, lon = _la.ravel(), _lo.ravel()

    era_cache: Dict[Tuple[int, int], np.ndarray] = {}

    for s in slots:
        base = s["t"] * NS

        # S2 —— per-pixel clearest observation in the dekad
        if active.get("S2", True) and s2_idx:
            bands, doy = s2_dekad_composite(s2_idx, s, tf, (P, P), p0)
            for i, name in enumerate(S2_BANDS):
                A[:, base + col[name]] = _q(bands[i].ravel(), SCALE[name])
            A[:, base + col["DOY"]] = doy.ravel()

        # S1 —— median VV/VH over the dekad with 5×5 boxcar smoothing
        if active.get("S1", True) and s1_idx:
            v = s1_dekad_composite(s1_idx, s, tf, (P, P))
            A[:, base + col["VV"]] = _q(v[0].ravel(), SCALE["VV"])
            A[:, base + col["VH"]] = _q(v[1].ravel(), SCALE["VH"])

        # ERA5 —— monthly precipitation and 2 m temperature (same value for all pixels in tile)
        if active.get("ERA5", True) and era5 is not None:
            key = (s["year"], s["month"])
            if key not in era_cache:
                try:
                    era_cache[key] = era5.grid(lat, lon, *key)
                except Exception as exc:
                    print(f"[ERA5] {key}: {exc} — weather hidden for this month")
                    era_cache[key] = np.full((2, N), np.nan, np.float32)
            e5 = era_cache[key]
            A[:, base + col["TP"]]  = _q(e5[0], SCALE["TP"])
            A[:, base + col["T2M"]] = _q(e5[1], SCALE["T2M"])

        # Dynamic World (optional)
        if active.get("DYNAMIC_WORLD", False) and ee is not None:
            d = dw_dekad_mode(ee, s, tile)
            if d is not None:
                A[:, base + col["DW"]] = _q(d.ravel(), 1.0)

    # SRTM —— elevation and slope, one value per pixel, constant across time
    if active.get("SRTM", True) and terrain is not None:
        try:
            t = terrain.grid(tf, (P, P))
            A[:, NS * T]     = _q(t[0].ravel(), SCALE["ELEV"])
            A[:, NS * T + 1] = _q(t[1].ravel(), SCALE["SLOPE"])
        except Exception as exc:
            print(f"[SRTM] {tile.tid}: {exc} — terrain hidden for this tile")

    return A

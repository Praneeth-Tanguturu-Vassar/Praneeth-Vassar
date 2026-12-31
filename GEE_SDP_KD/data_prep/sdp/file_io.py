"""
data_prep/sdp/file_io.py — Shared rasterio utilities for SDP GeoTIFF reading.

SOURCE: Ported from geo_emb_sdp_pipeline/Embeddings_v2/Embeddings/SatelliteDataFetcher.py
        (functions _open, close_all, read_to_grid). All SDP imports removed.

Thread-safe dataset cache: each thread keeps its own LRU cache of open rasterio
DatasetReaders (up to _DS_LIMIT per thread). No shared lock is needed — threads
never share handles, so reads run fully in parallel.

Main function:
    read_to_grid(path, dst_transform, shape, resampling, src_nodata, band)
        → (H, W) float32 with NaN where the source has no data,
          or None if the source does not cover the target grid at all.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import from_bounds as window_from_bounds

# ---------------------------------------------------------------------------
# Thread-local dataset cache (one LRU dict per worker thread — no shared lock)
# ---------------------------------------------------------------------------
_tl       = threading.local()
_DS_LIMIT = 64   # max open handles per thread


def _get_cache() -> Dict[str, rasterio.DatasetReader]:
    """Return this thread's dataset cache, creating it on first access."""
    if not hasattr(_tl, "cache"):
        _tl.cache = {}
    return _tl.cache


def _open(path: str) -> rasterio.DatasetReader:
    """Return cached DatasetReader for path (thread-local), opening and evicting as needed."""
    cache = _get_cache()
    ds = cache.get(path)
    if ds is None:
        if len(cache) >= _DS_LIMIT:
            evict = next(iter(cache))
            try:
                cache.pop(evict).close()
            except Exception:
                pass
        ds = rasterio.open(path)
        cache[path] = ds
    return ds


def close_all():
    """Close all cached dataset handles for the current thread."""
    cache = _get_cache()
    for ds in cache.values():
        try:
            ds.close()
        except Exception:
            pass
    cache.clear()


# ---------------------------------------------------------------------------
# Core reprojection helper
# ---------------------------------------------------------------------------

def read_to_grid(
    path: str, dst_transform: Affine, shape: Tuple[int, int], resampling: Resampling, src_nodata: float = 0, band: int = 1, ) -> Optional[np.ndarray]:
    """
    Read one band of a raster file and reproject it onto an EPSG:4326 output grid.

    Only the window of the source raster that overlaps the destination is read,
    keeping memory usage low even for large Sentinel-2 granules (10980×10980 px).

    Args:
        path          Absolute path to the GeoTIFF.
        dst_transform Affine transform of the destination grid (EPSG:4326).
        shape         (H, W) pixel dimensions of the destination grid.
        resampling    Rasterio Resampling enum (e.g., Resampling.nearest for SCL,
                      Resampling.bilinear for continuous bands).
        src_nodata    Source nodata value to treat as NaN (default 0).
        band          1-based band index to read (default 1).

    Returns:
        (H, W) float32 array with NaN where source has no data,
        or None if the source file does not cover the destination at all.
    """
    H, W = shape
    lon0, lat1 = dst_transform.c, dst_transform.f
    lon1, lat0 = lon0 + W * dst_transform.a, lat1 + H * dst_transform.e

    try:
        src = _open(path)

        # --- Corruption guard: no geotransform → identity matrix → reproject hangs ---
        if src.transform.is_identity:
            # Evict from cache and close before deleting
            _get_cache().pop(path, None)
            try:
                src.close()
            except Exception:
                pass
            try:
                Path(path).unlink()
                print(f"    [file_io] REMOVED (no geotransform): {path}")
            except Exception as _del_err:
                print(f"    [file_io] CORRUPTED (no geotransform, could not remove): "
                      f"{Path(path).name}: {_del_err}")
            return None

        s_crs  = src.crs or CRS.from_epsg(4326)
        # Transform destination bounds to source CRS for window calculation
        if s_crs.to_epsg() != 4326:
            l, b, r, t = transform_bounds(
                CRS.from_epsg(4326), s_crs, lon0, lat0, lon1, lat1, densify_pts=21)
        else:
            l, b, r, t = lon0, lat0, lon1, lat1
        px  = max(abs(src.transform.a), abs(src.transform.e))
        win = window_from_bounds(
            l - 2 * px, b - 2 * px, r + 2 * px, t + 2 * px,
            transform=src.transform,
        )
        import math as _math
        if any(not _math.isfinite(v) for v in
               [win.col_off, win.row_off, win.width, win.height]):
            return None
        win  = win.round_offsets().round_lengths()
        full = rasterio.windows.Window(0, 0, src.width, src.height)
        try:
            win = win.intersection(full)
        except Exception:
            return None
        if win.width <= 0 or win.height <= 0:
            return None
        data   = src.read(band, window=win).astype(np.float32)
        w_tf   = src.window_transform(win)
        nodata = src.nodata if src.nodata is not None else src_nodata

        # Mark nodata as NaN
        if nodata is not None:
            data[data == nodata] = np.nan

        # Reproject to destination grid
        out = np.full((H, W), np.nan, np.float32)
        reproject(
            source=data,
            destination=out,
            src_transform=w_tf,
            src_crs=s_crs,
            dst_transform=dst_transform,
            dst_crs=CRS.from_epsg(4326),
            resampling=resampling,
            src_nodata=np.nan,
            dst_nodata=np.nan,
            tolerance=0,   # exact transform avoids tile-dependent rounding
        )
        return out

    except Exception as e:
        # Don't propagate; caller treats None as "file doesn't cover this area"
        print(f"    [file_io] Warning: {Path(path).name}: {e}")
        return None

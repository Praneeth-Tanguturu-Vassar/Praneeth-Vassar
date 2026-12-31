"""
data_prep/apis/srtm.py — SRTM elevation and slope from AWS Terrarium tiles.

SOURCE: Ported from geo_emb_sdp_pipeline/Embeddings_v2/Embeddings/SatelliteDataFetcher.py
        (class Terrain). All SDP-specific imports removed; standalone module.

Data source:
    AWS Terrarium elevation tiles (Web Mercator PNG, zoom 13).
    URL: https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png

Elevation decoding (Terrarium format):
    elevation = (R * 256 + G + B / 256) - 32768  (metres)

Slope computation:
    Computed on the native Terrarium (Web Mercator) grid using NumPy gradient,
    then bilinearly resampled to the target 10m grid — matching the reference
    GEE pipeline (which also computes slope on SRTM, then resamples).

Disk cache:
    <cache_dir>/<zoom>_<x>_<y>.npy  — one file per Terrarium tile.
    Tiles are cached permanently (SRTM is static).

Usage:
    from data_prep.apis.srtm import Terrain
    srtm = Terrain(cache_dir="data/shared_cache/srtm")
    # dst_tf: rasterio Affine in EPSG:4326; shape: (H, W)
    elev_slope = srtm.grid(dst_tf, shape=(256, 256))   # (2, H, W) [elev_m, slope_deg]
"""
from __future__ import annotations

import io
import math
import os
import threading
import time
from pathlib import Path
from typing import Optional, Tuple

_TID = threading.get_ident  # unique per-thread; os.getpid() alone is not safe in ThreadPoolExecutor

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TERRARIUM_URL  = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
TERRARIUM_ZOOM = 13       # 10–20m resolution at this zoom
HTTP_TIMEOUT   = 30
HTTP_RETRIES   = 4
_EARTH_R       = 6378137.0   # WGS84 semi-major axis (metres)


# ---------------------------------------------------------------------------
# HTTP helper
# ---------------------------------------------------------------------------

def _http_get_binary(url: str) -> bytes:
    """GET binary content with retry on 429 / 5xx."""
    import requests
    last: Optional[Exception] = None
    for k in range(HTTP_RETRIES):
        try:
            r = requests.get(url, timeout=HTTP_TIMEOUT)
            if r.status_code == 429 or r.status_code >= 500:
                raise RuntimeError(f"HTTP {r.status_code}")
            r.raise_for_status()
            return r.content
        except Exception as e:
            last = e
            wait = min(60, 3 * 2 ** k)
            print(f"    [SRTM] HTTP retry {k+1}/{HTTP_RETRIES} in {wait}s: {e}")
            time.sleep(wait)
    raise RuntimeError(f"GET {url} failed after {HTTP_RETRIES} tries: {last}")


# ---------------------------------------------------------------------------
# Terrain
# ---------------------------------------------------------------------------

class Terrain:
    """
    Elevation (m) and slope (degrees) from AWS Terrarium SRTM tiles.

    Slope is computed on the native Web-Mercator grid (preserving the same
    pixel-square ground assumption as the GEE reference), then both elevation
    and slope are bilinearly resampled to the caller's EPSG:4326 target grid.

    Thread-safe (one write-lock per tile file).

    Args:
        cache_dir   Directory for the per-tile .npy cache (created if missing).
        zoom        Terrarium zoom level (default 13 ≈ 9.5m/pixel at equator).
    """

    def __init__(self, cache_dir: str, zoom: int = TERRARIUM_ZOOM):
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.z    = zoom
        self.lock = threading.Lock()
        print(f"  [SRTM] Cache dir: {self.cache}  zoom={zoom}")

    # --- Tile coordinate helpers ---

    def _lonlat_to_tile(self, lon: float, lat: float) -> Tuple[float, float]:
        """Convert (lon, lat) to fractional tile coordinates at self.z."""
        n  = 2 ** self.z
        tx = (lon + 180.0) / 360.0 * n
        lr = math.radians(lat)
        ty = (1.0 - math.log(math.tan(lr) + 1.0 / math.cos(lr)) / math.pi) / 2.0 * n
        return tx, ty

    def _tile(self, tx: int, ty: int) -> np.ndarray:
        """
        Return (256, 256) float32 elevation array for tile (tx, ty).
        Downloads and caches if not present.
        """
        p = self.cache / f"{self.z}_{tx}_{ty}.npy"
        with self.lock:
            if p.exists():
                return np.load(p)

            from PIL import Image
            url = TERRARIUM_URL.format(z=self.z, x=tx, y=ty)
            png = _http_get_binary(url)
            rgb = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"), np.float32)
            # Terrarium encoding: elev = R*256 + G + B/256 - 32768
            elev = (rgb[..., 0] * 256.0 + rgb[..., 1] + rgb[..., 2] / 256.0 - 32768.0).astype(np.float32)

            # Atomic write (safe even with concurrent processes)
            tmp = p.with_name(p.name + f".{os.getpid()}.{_TID()}.tmp")
            with open(tmp, "wb") as fh:
                np.save(fh, elev)
            os.replace(tmp, p)
            return elev

    def grid(self, dst_tf, shape: Tuple[int, int]) -> np.ndarray:
        """
        Return (2, H, W) float32 [elevation_m, slope_deg] on the given
        EPSG:4326 rasterio grid (dst_tf: Affine, shape: (H, W)).

        Steps:
            1. Determine which Terrarium tiles cover the extent.
            2. Download / load from cache.
            3. Mosaic them into one Mercator raster.
            4. Compute slope with numpy.gradient on that Mercator grid.
            5. Bilinearly reproject elevation + slope to dst_tf / shape.
        """
        from rasterio.crs import CRS
        from rasterio.enums import Resampling
        from rasterio.transform import Affine as _Affine
        from rasterio.warp import reproject

        H, W = shape
        # Destination extent (EPSG:4326)
        lon0, lat1 = dst_tf.c, dst_tf.f
        lon1, lat0 = lon0 + W * dst_tf.a, lat1 + H * dst_tf.e

        # Tile range covering the extent (+1 tile margin each side)
        xa, ya = self._lonlat_to_tile(lon0, lat1)
        xb, yb = self._lonlat_to_tile(lon1, lat0)
        xs = range(int(math.floor(xa)) - 1, int(math.floor(xb)) + 2)
        ys = range(int(math.floor(ya)) - 1, int(math.floor(yb)) + 2)

        # Mosaic all tiles into one Mercator raster
        mos = np.zeros((len(ys) * 256, len(xs) * 256), np.float32)
        for yi, ty in enumerate(ys):
            for xi, tx in enumerate(xs):
                mos[yi * 256:(yi + 1) * 256, xi * 256:(xi + 1) * 256] = self._tile(tx, ty)

        # Mercator transform for the mosaic
        world = 2 * math.pi * _EARTH_R           # metres around equator in Web Mercator
        res   = world / (256 * 2 ** self.z)      # metres per Mercator pixel
        mx0   = xs[0] * 256 * res - world / 2
        my0   = world / 2 - ys[0] * 256 * res
        mtf   = _Affine(res, 0, mx0, 0, -res, my0)

        # Slope: gradient on Mercator (pixel size ≈ same in both directions at this zoom)
        lat_c = (lat0 + lat1) / 2
        g     = res * math.cos(math.radians(lat_c))   # ground-metres per Mercator pixel at lat_c
        dzdy, dzdx = np.gradient(mos.astype(np.float64), g, g)
        slope = np.degrees(np.arctan(np.hypot(dzdx, dzdy))).astype(np.float32)

        # Reproject elevation + slope to EPSG:4326 target grid
        out = np.full((2, H, W), np.nan, np.float32)
        for k, src in enumerate((mos, slope)):
            reproject(
                source=src,
                destination=out[k],
                src_transform=mtf,
                src_crs=CRS.from_epsg(3857),
                dst_transform=dst_tf,
                dst_crs=CRS.from_epsg(4326),
                resampling=Resampling.bilinear,
                tolerance=0,
            )
        return out

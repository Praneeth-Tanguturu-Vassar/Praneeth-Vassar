"""
data_prep/apis/era5.py — ERA5-Land monthly precipitation and temperature.

SOURCE: Ported from geo_emb_sdp_pipeline/Embeddings_v2/Embeddings/SatelliteDataFetcher.py
        (class Era5Land). All SDP-specific imports removed; standalone module.

Data source:
    Open-Meteo archive API  (ERA5-Land model, 0.1 deg native grid)
    URL: https://archive-api.open-meteo.com/v1/archive

Output:
    Monthly total precipitation (m)  — matches GEE ECMWF/ERA5_LAND/MONTHLY_AGGR
    2m mean temperature (K)          — same

Disk cache:
    <cache_dir>/<YYYYMM>/n{lat_node:+05d}_{lon_node:+05d}.json
    Each file holds [tp_m, t2m_K] for one (node, month).
    Only complete calendar months are cached (incomplete months refetched each run).

Usage:
    from data_prep.apis.era5 import Era5Land
    era5 = Era5Land(cache_dir="data/shared_cache/era5")
    vals = era5.grid(lat, lon, year=2023, month=6)   # (2, N) float32  [tp_m, t2m_K]
"""
from __future__ import annotations

import calendar
import datetime as dt
import json
import os
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Used to make tmp filenames unique per-thread (os.getpid() alone is not enough
# because all threads share the same PID — two threads writing the same node
# would collide on the .{pid}.tmp file name and corrupt each other's writes).
_TID = threading.get_ident  # called at write time, not import time

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
ERA5_NODE_DEG        = 0.1    # native grid spacing (degrees)
ERA5_URL             = "https://archive-api.open-meteo.com/v1/archive"
HTTP_TIMEOUT         = 30     # seconds per request
HTTP_RETRIES         = 5      # total attempts (1 try + 4 retries)
HTTP_REQUEST_DELAY_S = 0.5    # sleep before every HTTP call (throttle: ≤2 req/s per worker)
# 429 "Too Many Requests" means the quota window (per-minute or hourly) is exhausted.
# Wait long enough for the window to reset before retrying — not just a few seconds.
HTTP_429_WAITS = (60, 120, 240, 480, 600)   # seconds: ~1 min → 10 min


# ---------------------------------------------------------------------------
# HTTP helper (retries with exponential back-off; 429-aware)
# ---------------------------------------------------------------------------

def _http_get(url: str, params=None) -> object:
    """
    GET JSON from url with retry.

    429 (rate-limit): waits HTTP_429_WAITS[k] seconds (60 → 600 s) so the
    quota window has time to reset before the next attempt.

    5xx (server error): short exponential back-off (3 → 6 → 12 → 24 s).
    """
    import requests
    last: Optional[Exception] = None
    for k in range(HTTP_RETRIES):
        try:
            r = requests.get(url, params=params, timeout=HTTP_TIMEOUT)
            if r.status_code == 429:
                wait = HTTP_429_WAITS[min(k, len(HTTP_429_WAITS) - 1)]
                print(f"    [ERA5] HTTP 429 (rate-limit) — quota window active; "
                      f"waiting {wait}s before retry {k+1}/{HTTP_RETRIES} ...")
                time.sleep(wait)
                last = RuntimeError("HTTP 429")
                continue
            if r.status_code >= 500:
                raise RuntimeError(f"HTTP {r.status_code}")
            r.raise_for_status()
            return r.json()
        except Exception as e:
            last = e
            wait = min(30, 3 * 2 ** k)   # short back-off for non-429 errors
            print(f"    [ERA5] HTTP retry {k+1}/{HTTP_RETRIES} in {wait}s: {e}")
            time.sleep(wait)
    raise RuntimeError(f"GET {url} failed after {HTTP_RETRIES} tries: {last}")


# ---------------------------------------------------------------------------
# Era5Land
# ---------------------------------------------------------------------------

class Era5Land:
    """
    Monthly ERA5-Land precipitation (m) and 2m temperature (K) on the 0.1 deg
    node lattice, cached on disk, bilinearly interpolated to pixel centres.

    Thread-safe (one API fetch lock per instance).

    Args:
        cache_dir   Directory for the per-node per-month JSON cache.
                    Created automatically if it doesn't exist.
    """

    def __init__(self, cache_dir: str):
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.mem: Dict[Tuple[int, int, int, int], Tuple[float, float]] = {}
        self.lock = threading.Lock()
        print(f"  [ERA5] Cache dir: {self.cache}")

    def _path(self, i: int, j: int, y: int, m: int) -> Path:
        """Disk path for one (lat_node, lon_node, year, month) entry."""
        return self.cache / f"{y}{m:02d}" / f"n{i:+05d}_{j:+05d}.json"

    def _fetch(self, nodes: List[Tuple[int, int]], y: int, m: int):
        """
        Populate self.mem for the given nodes and month.
        Nodes not yet in mem and not cached on disk are fetched from Open-Meteo in batches of 50 (API limit per request).
        Only complete months are written to disk.
        """
        todo = []
        for i, j in nodes:
            key = (i, j, y, m)
            if key in self.mem:
                continue
            p = self._path(i, j, y, m)
            if p.exists():
                try:
                    self.mem[key] = tuple(json.loads(p.read_text()))
                    continue
                except Exception:
                    pass   # corrupt cache — refetch
            todo.append((i, j))

        if not todo:
            return

        last_day = calendar.monthrange(y, m)[1]
        a = dt.date(y, m, 1)
        b = dt.date(y, m, last_day)
        # Don't request beyond 6 days ago (ERA5-Land is not real-time)
        b = min(b, dt.date.today() - dt.timedelta(days=6))

        for k in range(0, len(todo), 50):
            chunk = todo[k:k + 50]
            if b < a:
                # Month is entirely in the future / too recent
                for i, j in chunk:
                    self.mem[(i, j, y, m)] = (float("nan"), float("nan"))
                continue

            time.sleep(HTTP_REQUEST_DELAY_S)   # throttle: ≤2 req/s per worker
            payload = _http_get(ERA5_URL, params=dict(
                latitude=",".join(f"{i * ERA5_NODE_DEG:.4f}" for i, _ in chunk),
                longitude=",".join(f"{j * ERA5_NODE_DEG:.4f}" for _, j in chunk),
                start_date=a.isoformat(),
                end_date=b.isoformat(),
                daily="precipitation_sum,temperature_2m_mean",
                timezone="GMT",
            ))
            # API may return a dict (single location) or list
            if isinstance(payload, dict):
                payload = [payload]

            for (i, j), pl in zip(chunk, payload):
                d = pl.get("daily", {})
                # Debug: print API response keys so we can spot variable-name changes
                if not d:
                    print(f"    [ERA5] WARNING: empty 'daily' in response for node ({i},{j}) {y}-{m:02d}. "
                          f"Response keys: {list(pl.keys())}")
                pr = np.array(
                    [np.nan if v is None else v for v in d.get("precipitation_sum", [])],
                    np.float64,
                )
                tc = np.array(
                    [np.nan if v is None else v for v in d.get("temperature_2m_mean", [])],
                    np.float64,
                )
                n = int(np.isfinite(pr).sum())
                if n == 0:
                    _keys = list(d.keys())
                    print(f"    [ERA5] WARNING: precipitation_sum missing/empty for node ({i},{j}) "
                          f"{y}-{m:02d}. Available daily keys: {_keys}")
                # Monthly total precip (m); scale partial month same as GEE daily fallback
                tp = float(np.nansum(pr) / 1000.0 * last_day / n) if n else float("nan")
                # Monthly mean temperature in Kelvin
                t2 = float(np.nanmean(tc) + 273.15) if np.isfinite(tc).any() else float("nan")
                val = (tp, t2)
                self.mem[(i, j, y, m)] = val

                # Cache only when we have the full month
                if n == last_day:
                    p = self._path(i, j, y, m)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    tmp = p.with_name(p.name + f".{os.getpid()}.{_TID()}.tmp")
                    tmp.write_text(json.dumps(val))
                    os.replace(tmp, p)   # atomic rename (also across processes)

    def grid(self, lat: np.ndarray, lon: np.ndarray, year: int, month: int) -> np.ndarray:
        """
        Bilinear interpolation of ERA5-Land monthly values to arbitrary pixel centres.

        Args:
            lat, lon  (N,) float arrays of pixel centre coordinates.
            year      Calendar year.
            month     1-based month (1-12).

        Returns:
            (2, N) float32  [total_precipitation_m, temperature_2m_K]
            NaN where the API returned no data for that node.
        """
        s   = ERA5_NODE_DEG
        fi  = lat / s
        fj  = lon / s
        i0  = np.floor(fi).astype(int)
        j0  = np.floor(fj).astype(int)

        # Collect the 4 surrounding nodes for every pixel
        nodes = {(i, j)
                 for i in range(int(i0.min()), int(i0.max()) + 2)
                 for j in range(int(j0.min()), int(j0.max()) + 2)}

        with self.lock:
            self._fetch(sorted(nodes), year, month)

        di = (fi - i0).astype(np.float64)
        dj = (fj - j0).astype(np.float64)
        out = np.zeros((2, lat.size), np.float64)

        # 2D bilinear: weight = (di if a else 1-di) * (dj if b else 1-dj)
        for a in (0, 1):
            for b in (0, 1):
                w    = (di if a else 1 - di) * (dj if b else 1 - dj)
                vals = np.array(
                    [self.mem[(i, j, year, month)]
                     for i, j in zip(i0 + a, j0 + b)],
                    np.float64,
                ).T                       # (2, N)
                out += w * vals

        return out.astype(np.float32)

"""
data_prep/sdp/s2_reader.py — Sentinel-2 GeoTIFF scanner and dekad compositor.

SOURCE: Ported from geo_emb_sdp_pipeline/Embeddings_v2/Embeddings/SatelliteDataFetcher.py
        (functions build_s2_index_from_config, s2_dekad_composite). Scan logic
        adapted to the SDP directory structure (year/month/day/granule).

Cloud masking — SCL-based (instead of Cloud Score+ used in GEE):
    Reject: SCL classes {3,8,9,10}       (cloud shadow, cloud medium/high probability, thin cirrus)
    Good:   SCL classes {4,5,6}         (vegetation, bare soil, water)
    OK:     SCL classes {0,1,2,3,7,10,11} (all others — medium priority, used if no Good obs)
    For equal SCL rank, highest B2 (blue reflectance) wins (tiebreaker).

BOA offset (+1000):
    Products from L2A processing baseline ≥ 04.00 (from 2022-01-25) have an extra +1000
    added to reflectances. GEE's S2_SR_HARMONIZED removes it automatically.
    Here it is detected from the data ("auto") and removed.

Directory structure expected:
    {s2_root}/{year}/{month:02d}/{day:02d}/{granule_dir}/
        B02.tif, B03.tif, B04.tif, B05.tif, B06.tif, B07.tif,
        B08.tif, B8A.tif, B11.tif, B12.tif, SCL.tif

Band names inside each granule dict: B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12, SCL.
"""
from __future__ import annotations

import datetime as dt
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from rasterio.enums import Resampling
from rasterio.transform import Affine

from data_prep.sdp.file_io import read_to_grid

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# SCL class sets (Sentinel-2 Scene Classification Layer)
SCL_REJECT = frozenset({3, 8, 9, 10})           # cloud shadow, cloud med/high prob, thin cirrus
SCL_GOOD   = frozenset({4, 5, 6})               # vegetation, bare soil, water (best observations)

# Pre-converted lists for np.isin() — frozenset→list conversion is O(n) and
# was previously done on every product inside the inner loop. Done once here.
_SCL_GOOD_LIST   = list(SCL_GOOD)    # [4, 5, 6]
_SCL_REJECT_LIST = list(SCL_REJECT)  # [3, 8, 9, 10]

# Products from baseline ≥ 04.00 (25 Jan 2022 onwards) have +1000 BOA offset
S2_BASELINE4_START = dt.date(2022, 1, 25)

# Standard S2 band names (match vge/constants.py exactly)
S2_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]

# File stem → band name mapping (handles B02 → B2, B8A → B8A, etc.)
_FILE_TO_BAND = {
    "B01": "B1",  "B02": "B2",  "B03": "B3",  "B04": "B4",
    "B05": "B5",  "B06": "B6",  "B07": "B7",  "B08": "B8",
    "B09": "B9",  "B8A": "B8A", "B11": "B11", "B12": "B12",
    "SCL": "SCL",
}

# ---------------------------------------------------------------------------
# BOA offset detection (once per product, cached)
# ---------------------------------------------------------------------------
_OFFSET_DECISION: Dict[str, int] = {}
_OFFSET_LOCK = threading.Lock()


def _boa_offset(prod_key: str, date_str: str, b2: np.ndarray, clear_mask: np.ndarray) -> int:
    """
    Detect and return the BOA +1000 offset for this product.

    Before 2022-01-25: always 0.
    After: decided once from data — 1st percentile of clear B2 > 1000 → offset 1000.
    Too few clear pixels: returns 0 (defer to next tile).
    """
    d = dt.date(int(date_str[:4]), int(date_str[4:6]), int(date_str[6:8]))
    if d < S2_BASELINE4_START:
        return 0
    with _OFFSET_LOCK:
        if prod_key in _OFFSET_DECISION:
            return _OFFSET_DECISION[prod_key]
    vals = b2[clear_mask & np.isfinite(b2)]
    if vals.size < 500:
        return 0   # too few clear pixels on this sub-tile; decide later
    p1  = float(np.percentile(vals, 1))
    off = 1000 if p1 > 1000 else 0
    with _OFFSET_LOCK:
        _OFFSET_DECISION[prod_key] = off
    if off:   # only log when +1000 offset is actually detected (baseline ≥ 04.00)
        print(f"    [S2] {prod_key}: BOA +1000 offset detected (B2 p1={p1:.0f})")
    return off


# ---------------------------------------------------------------------------
# S2 directory scanner
# ---------------------------------------------------------------------------

def scan_s2_dir(
    s2_root: str,
    start_date: dt.date,
    end_date: dt.date,
) -> Dict[str, Dict[str, Dict[str, str]]]:
    """
    Scan the SDP S2 directory tree and build a date-indexed product index.

    Args:
        s2_root      Root of the S2 tree:
                     {s2_root}/{year}/{month:02d}/{day:02d}/{granule}/B02.tif, ...
        start_date   First date to include (inclusive).
        end_date     Last date to exclude (exclusive).

    Returns:
        {date_str (YYYYMMDD): {granule_key: {band_name: path}}}

        band_name keys: B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12, SCL.
        A granule is included only if it has at least one of the S2_BANDS.
    """
    idx: Dict[str, Dict[str, Dict[str, str]]] = {}
    s2_root = Path(s2_root)
    if not s2_root.exists():
        print(f"  [S2] WARNING: s2_root does not exist: {s2_root}")
        return idx

    n_prods = 0
    for year_dir in sorted(s2_root.iterdir()):
        if not year_dir.is_dir():
            continue
        try:
            year = int(year_dir.name)
        except ValueError:
            continue
        for month_dir in sorted(year_dir.iterdir()):
            if not month_dir.is_dir():
                continue
            try:
                month = int(month_dir.name)
            except ValueError:
                continue
            for day_dir in sorted(month_dir.iterdir()):
                if not day_dir.is_dir():
                    continue
                try:
                    day = int(day_dir.name)
                    date = dt.date(year, month, day)
                except (ValueError, OverflowError):
                    continue
                if not (start_date <= date < end_date):
                    continue
                date_str = f"{year}{month:02d}{day:02d}"
                for granule_dir in sorted(day_dir.iterdir()):
                    if not granule_dir.is_dir():
                        continue
                    bands: Dict[str, str] = {}
                    for f in granule_dir.iterdir():
                        if f.suffix.lower() in (".tif", ".tiff"):
                            stem = f.stem.upper()
                            band = _FILE_TO_BAND.get(stem, stem)
                            bands[band] = str(f)
                    if any(b in bands for b in S2_BANDS):
                        idx.setdefault(date_str, {})[granule_dir.name] = bands
                        n_prods += 1

    print(f"  [S2] Scanned {s2_root}  →  {len(idx)} unique dates, {n_prods} products")
    return idx


def scan_s2_dir_multi(
    s2_roots: List[str],
    start_date: dt.date,
    end_date: dt.date,
) -> Dict[str, Dict[str, Dict[str, str]]]:
    """
    Scan multiple S2 root directories and merge into one index.

    Roots are searched in priority order (index 0 first).  When the same
    granule key appears on more than one drive the copy from the lower-index
    root is kept — no duplicate compositing.  Granules unique to a later root
    are added, so scenes spread across two drives are both included.

    Args:
        s2_roots   List of S2 root paths in priority order.
        start_date / end_date  Passed through to scan_s2_dir.

    Returns:
        Merged {date_str: {granule_key: {band_name: path}}} index.
    """
    merged: Dict[str, Dict[str, Dict[str, str]]] = {}
    for root in s2_roots:
        partial = scan_s2_dir(root, start_date, end_date)
        for date_str, prods in partial.items():
            existing = merged.setdefault(date_str, {})
            for granule_key, bands in prods.items():
                if granule_key not in existing:   # priority: first root wins
                    existing[granule_key] = bands
    n_dates = len(merged)
    n_prods = sum(len(v) for v in merged.values())
    print(f"  [S2] Multi-root merged → {n_dates} unique dates, {n_prods} products "
          f"(across {len(s2_roots)} root(s))")
    return merged


# ---------------------------------------------------------------------------
# Dekad compositor
# ---------------------------------------------------------------------------

def _in_slot(date_str: str, slot: dict) -> bool:
    """True if date_str (YYYYMMDD) falls inside slot[start, end)."""
    d = dt.date(int(date_str[:4]), int(date_str[4:6]), int(date_str[6:8]))
    return dt.date.fromisoformat(slot["start"]) <= d < dt.date.fromisoformat(slot["end"])


def s2_dekad_composite(
    s2_idx: Dict[str, Dict[str, Dict[str, str]]],
    slot: dict,
    dst_tf: Affine,
    shape: Tuple[int, int],
    p0: dt.date,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Per-pixel clearest Sentinel-2 observation in one dekad window.

    For each pixel, the observation with the best SCL class is chosen.
    Within the same class, highest B2 (blue) wins (tiebreaker).

    Args:
        s2_idx    Index from scan_s2_dir().
        slot      Slot dict with keys: start, end (ISO date strings).
        dst_tf    Rasterio Affine transform for the output grid (EPSG:4326).
        shape     (H, W) output pixel dimensions.
        p0        Reference date (start of the whole time window); DOY is relative to it.

    Returns:
        bands  (10, H, W) float32  S2 reflectance, NaN where no clear obs.
        doy    (H, W)     int16    days since p0 for the chosen observation,
                                  INT16_MISSING (= -32768) where no clear obs.
    """
    H, W = shape
    INT16_MISSING = -32768

    # Pre-parse slot boundaries once — avoids fromisoformat() on every date in the index
    slot_start = dt.date.fromisoformat(slot["start"])
    slot_end   = dt.date.fromisoformat(slot["end"])

    best_rank = np.zeros((H, W), np.int8)       # 0 = nothing yet
    best_b2   = np.full((H, W), -np.inf, np.float32)
    out       = np.full((10, H, W), np.nan, np.float32)
    doy       = np.full((H, W), INT16_MISSING, np.int16)

    for date_str, prods in s2_idx.items():
        # Parse date once — reused for both the slot check and d_off (was parsed twice before)
        d = dt.date(int(date_str[:4]), int(date_str[4:6]), int(date_str[6:8]))
        if not (slot_start <= d < slot_end):
            continue
        d_off = (d - p0).days

        for prod_key, bands in prods.items():
            # Need at least 9/10 S2 bands (allows one corrupted/missing band file)
            if sum(1 for b in S2_BANDS if b in bands) < 9:
                continue

            # Read SCL (nearest-neighbour — do NOT bilinear-interpolate class codes)
            scl: Optional[np.ndarray] = None
            if "SCL" in bands:
                scl = read_to_grid(bands["SCL"], dst_tf, shape, Resampling.nearest, src_nodata=0)
                if scl is None:
                    continue   # product does not cover this sub-tile

            # Read all 10 S2 bands (nearest-neighbour to match GEE resampling)
            arr = np.full((10, H, W), np.nan, np.float32)
            for i, b in enumerate(S2_BANDS):
                if b not in bands:
                    continue   # band file missing (e.g. corrupted file was removed)
                r = read_to_grid(bands[b], dst_tf, shape, Resampling.nearest, src_nodata=0)
                if r is not None:
                    arr[i] = r

            # Pixels where we have valid reflectance.
            # Require B2 (index 0) to be readable + at least 7/10 bands non-NaN.
            # This tolerates corrupted individual band files (e.g. B07.tif ZIPDecode error)
            # while still skipping pixels with no meaningful optical signal.
            _n_valid = np.isfinite(arr).sum(0)
            have = np.isfinite(arr[0]) & (_n_valid >= 7) & (arr > 0).any(0)

            # SCL-based ranking
            if scl is not None:
                s = np.where(np.isfinite(scl), scl, 0).astype(np.int16)
                rank = np.where(np.isin(s, _SCL_GOOD_LIST), 2, 1).astype(np.int8)
                rank[np.isin(s, _SCL_REJECT_LIST)] = 0
            else:
                # No SCL: treat all pixels as usable but lowest priority
                rank = np.ones((H, W), np.int8)
                print(f"    [S2] {prod_key}: no SCL — cloud masking unavailable for this product")

            rank[~have] = 0
            if not rank.any():
                continue

            # TEMPORARILY DISABLED — BOA +1000 offset assumed already applied to raw data.
            # Re-enable if working with fresh L2A tiles from baseline ≥ 04.00 (post 2022-01-25).
            # off = _boa_offset(prod_key, date_str, arr[0], rank == 2)
            # if off:
            #     arr -= off
            #     arr = np.clip(arr, 0, None)   # reflectance cannot be negative after BOA subtraction

            # Per-pixel: update where this observation is better (higher rank, or same rank + higher B2)
            b2     = np.where(np.isfinite(arr[0]), arr[0], -np.inf)
            better = (rank > best_rank) | ((rank == best_rank) & (rank > 0) & (b2 > best_b2))
            if better.any():
                out[:, better]   = arr[:, better]
                best_rank[better] = rank[better]
                best_b2[better]   = b2[better]
                doy[better]       = d_off

    return out, doy

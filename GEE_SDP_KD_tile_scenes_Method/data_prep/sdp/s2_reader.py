"""
data_prep/sdp/s2_reader.py — Sentinel-2 GeoTIFF scanner and dekad compositor.

SOURCE: Ported from geo_emb_sdp_pipeline/Embeddings_v2/Embeddings/SatelliteDataFetcher.py
        (functions build_s2_index_from_config, s2_dekad_composite). Scan logic
        adapted to the SDP directory structure (year/month/day/granule).

Cloud masking — SCL-based (instead of Cloud Score+ used in GEE):
    Reject: SCL classes {3,8,9,10}       (cloud shadow, cloud medium/high probability, thin cirrus)
    Good:   SCL classes {4,5,6}         (vegetation, bare soil, water)
    OK:     SCL classes {0,1,2,3,7,10,11} (all others — medium priority, used if no Good obs)
    For equal SCL rank, lowest B2 (blue reflectance) wins (haze/cloud-edge tiebreaker).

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
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine

from data_prep.sdp.file_io import read_to_grid

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# SCL class sets (Sentinel-2 Scene Classification Layer)
SCL_REJECT = frozenset({3, 8, 9, 10})           # cloud shadow, cloud med/high prob, thin cirrus
SCL_GOOD   = frozenset({4, 5, 6})               # vegetation, bare soil, water (best observations)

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
    Within the same class, lowest B2 (blue) wins (cloud/haze tiebreaker).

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

    best_rank = np.zeros((H, W), np.int8)       # 0 = nothing yet
    best_b2   = np.full((H, W), np.inf, np.float32)
    out       = np.full((10, H, W), np.nan, np.float32)
    doy       = np.full((H, W), INT16_MISSING, np.int16)

    for date_str, prods in s2_idx.items():
        if not _in_slot(date_str, slot):
            continue
        d_off = (dt.date(int(date_str[:4]), int(date_str[4:6]), int(date_str[6:8])) - p0).days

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
                rank = np.where(np.isin(s, list(SCL_GOOD)), 2, 1).astype(np.int8)
                rank[np.isin(s, list(SCL_REJECT))] = 0
            else:
                # No SCL: treat all pixels as usable but lowest priority
                rank = np.ones((H, W), np.int8)
                print(f"    [S2] {prod_key}: no SCL — cloud masking unavailable for this product")

            rank[~have] = 0
            if not rank.any():
                continue

            # Remove BOA +1000 offset if needed
            off = _boa_offset(prod_key, date_str, arr[0], rank == 2)
            if off:
                arr -= off
                arr = np.clip(arr, 0, None)   # reflectance cannot be negative after BOA subtraction

            # Per-pixel: update where this observation is better (higher rank, or same rank + lower B2)
            b2     = np.where(np.isfinite(arr[0]), arr[0], np.inf)
            better = (rank > best_rank) | ((rank == best_rank) & (rank > 0) & (b2 < best_b2))
            if better.any():
                out[:, better]   = arr[:, better]
                best_rank[better] = rank[better]
                best_b2[better]   = b2[better]
                doy[better]       = d_off

    return out, doy


# ---------------------------------------------------------------------------
# Top-3 scene selection — MGRS-tile-level (mirrors Rajesh's select_s2_scenes)
# ---------------------------------------------------------------------------

def score_mgrs_scene_dates(
    mgrs_bands_by_date: Dict[str, Dict[str, str]],
    coarse_factor: int = 20,
) -> Dict[str, float]:
    """
    Score each S2 scene date at MGRS tile level by SCL clear fraction.

    Analogous to Rajesh's median Cloud Score+ (cs_cdf) scoring: instead of
    Cloud Score+, we read the SCL at coarse resolution (~550×550 px for S2)
    and compute the fraction of valid pixels that are "good" (SCL ∈ {4,5,6}).

    Args:
        mgrs_bands_by_date  {date_str: {band: path}} for ONE MGRS tile code.
        coarse_factor       Downsample factor for fast SCL reading (default 20).

    Returns:
        {date_str: clear_fraction}  Dates without SCL file return 0.0.
    """
    scores: Dict[str, float] = {}

    for date_str, bands in mgrs_bands_by_date.items():
        if "SCL" not in bands:
            scores[date_str] = 0.0
            continue
        try:
            with rasterio.open(bands["SCL"]) as ds:
                H_c = max(1, ds.height // coarse_factor)
                W_c = max(1, ds.width  // coarse_factor)
                scl = ds.read(
                    1, out_shape=(H_c, W_c),
                    resampling=Resampling.nearest,
                ).astype(np.int16)
        except Exception:
            scores[date_str] = 0.0
            continue

        # Valid pixels: nodata value 0 excluded
        valid = scl > 0
        n_valid = int(valid.sum())
        if n_valid == 0:
            scores[date_str] = 0.0
            continue

        good = valid & np.isin(scl, list(SCL_GOOD))
        scores[date_str] = float(good.sum()) / n_valid

    return scores


def _add_months(year: int, month: int, delta: int) -> Tuple[int, int]:
    """Add delta months to (year, month). Returns (year, month)."""
    m = month - 1 + delta
    return year + m // 12, m % 12 + 1


def select_top3_per_month(
    date_scores: Dict[str, float],
    year: int,
    start_month: int,
    n_months: int,
    passes: int = 3,
    threshold: float = 0.0,
) -> Dict[Tuple[int, int], List[Tuple[str, float]]]:
    """
    For each month in the requested window, select the top `passes` scenes
    ranked by SCL clear fraction (mirrors Rajesh's select_s2_scenes).

    Rajesh sorts scenes best-first by median Cloud Score+, deduplicates
    same-day granules, then keeps the top-3. We do the same with
    SCL clear_fraction and no same-day deduplication (mgrs_s2_idx already
    has one granule per date).

    Args:
        date_scores   {date_str: clear_fraction} from score_mgrs_scene_dates().
        year          First year of the crop window.
        start_month   First month of the crop window (1–12).
        n_months      Number of months in the window.
        passes        Maximum scenes to keep per month (default 3).
        threshold     Minimum clear fraction to include a scene (default 0.0 —
                      keep all; per-pixel SCL masking in s2_dekad_from_top3
                      handles cloudy pixels at full resolution).

    Returns:
        {(year, month): [(date_str, score), ...]}  — sorted best-score-first,
        at most `passes` entries. Months with no qualifying scenes return [].
    """
    # Initialise every month in the window with an empty list
    result: Dict[Tuple[int, int], List[Tuple[str, float]]] = {}
    for mi in range(n_months):
        result[_add_months(year, start_month, mi)] = []

    # Group scores by (year, month) — only for months inside the window
    by_month: Dict[Tuple[int, int], List[Tuple[str, float]]] = {}
    for date_str, score in date_scores.items():
        try:
            y = int(date_str[:4])
            m = int(date_str[4:6])
        except (ValueError, IndexError):
            continue
        key = (y, m)
        if key in result:
            by_month.setdefault(key, []).append((date_str, score))

    for key, candidates in by_month.items():
        # Filter by threshold (default 0.0 → keep all)
        candidates = [(d, s) for d, s in candidates if s >= threshold]
        # Sort: best score first; break ties by date (earlier date first)
        candidates.sort(key=lambda ds: (-ds[1], ds[0]))
        result[key] = candidates[:passes]

    return result


def s2_dekad_from_top3(
    mgrs_bands_by_date: Dict[str, Dict[str, str]],
    top3_dates: List[Tuple[str, float]],
    slot: dict,
    dst_tf: Affine,
    shape: Tuple[int, int],
    p0: dt.date,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Composite S2 bands for one dekad slot from the month's top-3 scenes.

    Filters top3_dates to those whose acquisition date falls within the
    slot's dekad window (slot["start"] ≤ date < slot["end"]):
      - 0 qualifying scenes → all NaN, all INT16_MISSING doy
      - 1 qualifying scene  → read that scene directly (SCL-masked + BOA-corrected)
      - 2+ qualifying scenes → nanmedian across the qualifying scenes

    Per-pixel SCL cloud masking and BOA +1000 correction are applied to each
    qualifying scene before compositing (same logic as s2_dekad_composite).

    Args:
        mgrs_bands_by_date  {date_str: {band: path}} for this MGRS tile.
        top3_dates          [(date_str, score), ...] from select_top3_per_month()
                            for this slot's (year, month). May be empty.
        slot                Slot dict with keys: start, end, date, t, ...
        dst_tf              WGS84 Affine transform for the output grid.
        shape               (H, W) output dimensions in pixels.
        p0                  Reference date; DOY is days since p0.

    Returns:
        bands  (10, H, W) float32  S2 reflectance, NaN where no obs / SCL-rejected.
        doy    (H, W)     int16    days since p0 (median of qualifying scene dates);
                                  INT16_MISSING (= −32768) where all NaN.
    """
    H, W = shape
    INT16_MISSING = -32768

    slot_start = dt.date.fromisoformat(slot["start"])
    slot_end   = dt.date.fromisoformat(slot["end"])

    # Filter top-3 to scenes whose date falls inside this dekad window
    in_dekad: List[Tuple[str, float]] = []
    for date_str, score in top3_dates:
        try:
            d = dt.date(int(date_str[:4]), int(date_str[4:6]), int(date_str[6:8]))
        except (ValueError, IndexError):
            continue
        if slot_start <= d < slot_end:
            in_dekad.append((date_str, score))

    out = np.full((10, H, W), np.nan, np.float32)
    doy = np.full((H, W), INT16_MISSING, np.int16)

    if not in_dekad:
        return out, doy

    scene_arrs:  List[np.ndarray] = []   # each (10, H, W)
    scene_doffs: List[int]        = []

    for date_str, _ in in_dekad:
        bands = mgrs_bands_by_date.get(date_str)
        if bands is None:
            continue
        if sum(1 for b in S2_BANDS if b in bands) < 9:
            continue

        # Derive prod_key from granule directory name (for BOA offset cache)
        _first_path = next(iter(bands.values()), None)
        prod_key = str(Path(_first_path).parent.name) if _first_path else date_str

        # Read SCL at full output resolution (nearest-neighbour — class codes)
        scl_arr: Optional[np.ndarray] = None
        if "SCL" in bands:
            scl_arr = read_to_grid(bands["SCL"], dst_tf, shape, Resampling.nearest, src_nodata=0)

        # Read all 10 S2 bands
        arr = np.full((10, H, W), np.nan, np.float32)
        for i, b in enumerate(S2_BANDS):
            if b not in bands:
                continue
            r = read_to_grid(bands[b], dst_tf, shape, Resampling.nearest, src_nodata=0)
            if r is not None:
                arr[i] = r

        # Validity: B2 readable + ≥7/10 bands non-NaN + at least one positive value
        _n_valid = np.isfinite(arr).sum(0)
        have = np.isfinite(arr[0]) & (_n_valid >= 7) & (arr > 0).any(0)

        # Apply SCL cloud mask — same as s2_dekad_composite
        if scl_arr is not None:
            s = np.where(np.isfinite(scl_arr), scl_arr, 0).astype(np.int16)
            cloud = np.isin(s, list(SCL_REJECT))
            have  = have & ~cloud

        # Remove BOA +1000 offset if needed
        off = _boa_offset(prod_key, date_str, arr[0], have)
        if off:
            arr -= off
            arr = np.clip(arr, 0, None)

        # Mask rejected pixels to NaN
        arr[:, ~have] = np.nan

        d_obj = dt.date(int(date_str[:4]), int(date_str[4:6]), int(date_str[6:8]))
        scene_arrs.append(arr)
        scene_doffs.append((d_obj - p0).days)

    if not scene_arrs:
        return out, doy

    if len(scene_arrs) == 1:
        out = scene_arrs[0]
        valid_px = np.isfinite(out).any(0)
        doy[valid_px] = scene_doffs[0]
    else:
        stack = np.stack(scene_arrs, axis=0)        # (n, 10, H, W)
        out   = np.nanmedian(stack, axis=0).astype(np.float32)
        valid_px     = np.isfinite(out).any(0)
        median_doff  = int(round(float(np.median(scene_doffs))))
        doy[valid_px] = median_doff

    return out, doy

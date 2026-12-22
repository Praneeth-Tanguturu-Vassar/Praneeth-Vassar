"""
data_prep/sdp/s1_reader.py — Sentinel-1 GeoTIFF scanner and dekad compositor.

SOURCE: Ported from geo_emb_sdp_pipeline/Embeddings_v2/Embeddings/SatelliteDataFetcher.py
        (functions build_s1_index_from_config, s1_dekad_composite, _boxcar_db).
        Scan logic adapted to SDP directory structure.

Processing pipeline (matches GEE reference):
    1. Collect all S1 acquisitions in the dekad window.
    2. Median VV and VH in dB across acquisitions.
    3. 5×5 boxcar smoothing in linear power (dB → linear → smooth → dB).
       Computed on a padded sub-tile (+2 pixels each side) so tile borders
       use real neighbours, avoiding seams.

SDP S1 files store values as int16 = dB × 100.

Directory structure expected:
    {s1_root}/{year}/{month:02d}/{day:02d}/{granule_dir}/VV.tif, VH.tif
"""
  
from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from rasterio.enums import Resampling
from rasterio.transform import Affine

from data_prep.sdp.file_io import read_to_grid

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
S1_SCALE_FACTOR = 100.0   # SDP int16 encoding: int16 = dB × 100
S1_BOXCAR_RADIUS = 2       # 5×5 (2*r+1 = 5) pixels in linear power space


# ---------------------------------------------------------------------------
# S1 directory scanner
# ---------------------------------------------------------------------------

def scan_s1_dir(
    s1_root: str,
    start_date: dt.date,
    end_date: dt.date,
) -> List[Tuple[str, Dict[str, str]]]:
    """
    Scan the SDP S1 directory tree and build a date-ordered product list.

    Auto-detects two directory layouts:

    Layout A — Standard (VV/VH files inside the same granule dir):
        {s1_root}/{year}/{month}/{day}/{granule}/VV.tif
        {s1_root}/{year}/{month}/{day}/{granule}/VH.tif

    Layout B — SDP polarization-separated (each polarization in its own subtree):
        {s1_root}/C-SAR/L1/VV/{year}/{month}/{day}/{granule}/*.tif
        {s1_root}/C-SAR/L1/VH/{year}/{month}/{day}/{granule}/*.tif
        Layout B is selected automatically when C-SAR/L1/VV or C-SAR/L1/VH exists
        under s1_root. The .tif files can have any name (granule ID).

    Args:
        s1_root      Root of the S1 tree (see layouts above).
        start_date   First date to include (inclusive).
        end_date     Last date to exclude (exclusive).

    Returns:
        [(date_str (YYYYMMDD), {"VV": path, "VH": path}), ...]
        sorted by date_str ascending.
        Only products with BOTH VV and VH are included.
    """
    s1_root = Path(s1_root)
    if not s1_root.exists():
        print(f"  [S1] WARNING: s1_root does not exist: {s1_root}")
        return []

    # --- Auto-detect Layout B (SDP polarization-separated structure) ---
    pol_vv_root = s1_root / "C-SAR" / "L1" / "VV"
    pol_vh_root = s1_root / "C-SAR" / "L1" / "VH"
    if pol_vv_root.exists() or pol_vh_root.exists():
        print(f"  [S1] Detected SDP polarization-separated layout (C-SAR/L1/VV + VH)")
        return _scan_s1_sdp_layout(pol_vv_root, pol_vh_root, start_date, end_date, s1_root)

    # --- Layout A: standard {year}/{month}/{day}/{granule}/VV.tif VH.tif ---
    products: Dict[str, List[Dict[str, str]]] = {}   # date_str → list of {VV, VH}
    for year_dir in sorted(s1_root.iterdir()):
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
                    day  = int(day_dir.name)
                    date = dt.date(year, month, day)
                except (ValueError, OverflowError):
                    continue
                if not (start_date <= date < end_date):
                    continue
                date_str = f"{year}{month:02d}{day:02d}"
                for granule_dir in sorted(day_dir.iterdir()):
                    if not granule_dir.is_dir():
                        continue
                    pols: Dict[str, str] = {}
                    for f in granule_dir.iterdir():
                        stem = f.stem.upper()
                        if stem in ("VV", "VH") and f.suffix.lower() in (".tif", ".tiff"):
                            pols[stem] = str(f)
                    if "VV" in pols and "VH" in pols:
                        products.setdefault(date_str, []).append(pols)

    out: List[Tuple[str, Dict[str, str]]] = []
    for date_str in sorted(products):
        for pols in products[date_str]:
            out.append((date_str, pols))

    n_days  = len(set(d for d, _ in out))
    n_prods = len(out)
    print(f"  [S1] Scanned {s1_root}  →  {n_days} unique dates, {n_prods} products")
    return out


def _scan_s1_sdp_layout(
    pol_vv_root: Path,
    pol_vh_root: Path,
    start_date: dt.date,
    end_date: dt.date,
    display_root: Path,
) -> List[Tuple[str, Dict[str, str]]]:
    """
    Scan SDP polarization-separated S1 layout.

    Directory structure:
        {pol_root}/{year}/{month}/{day}/{granule}/*.tif

    VV and VH are paired by (date_str, granule_key). The .tif file inside
    each granule directory can have any name (the granule ID is used as the key).
    """

    def _scan_pol(pol_root: Path, label: str) -> Dict[Tuple[str, str], str]:
        """Return {(date_str, granule_key): tif_path} for one polarization."""
        out: Dict[Tuple[str, str], str] = {}
        if not pol_root.exists():
            print(f"  [S1] WARNING: polarization root not found: {pol_root}")
            return out
        for year_dir in sorted(pol_root.iterdir()):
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
                        day  = int(day_dir.name)
                        date = dt.date(year, month, day)
                    except (ValueError, OverflowError):
                        continue
                    if not (start_date <= date < end_date):
                        continue
                    date_str = f"{year}{month:02d}{day:02d}"
                    for granule_dir in sorted(day_dir.iterdir()):
                        if not granule_dir.is_dir():
                            continue
                        # Pick first .tif file in the granule directory
                        tifs = [f for f in granule_dir.iterdir()
                                if f.suffix.lower() in (".tif", ".tiff")]
                        if tifs:
                            out[(date_str, granule_dir.name)] = str(tifs[0])
        return out

    vv_map = _scan_pol(pol_vv_root, "VV")
    vh_map = _scan_pol(pol_vh_root, "VH")

    # Inner join: keep only products where both VV and VH exist
    products: Dict[str, List[Dict[str, str]]] = {}
    for key, vv_path in vv_map.items():
        if key in vh_map:
            date_str, _ = key
            products.setdefault(date_str, []).append({"VV": vv_path, "VH": vh_map[key]})

    out: List[Tuple[str, Dict[str, str]]] = []
    for date_str in sorted(products):
        for pols in products[date_str]:
            out.append((date_str, pols))

    n_days  = len(set(d for d, _ in out))
    n_prods = len(out)
    print(f"  [S1] Scanned {display_root}  →  {n_days} unique dates, {n_prods} products (SDP layout)")
    return out


# ---------------------------------------------------------------------------
# Boxcar smoothing in linear power
# ---------------------------------------------------------------------------

def _boxcar_db(db: np.ndarray, r: int) -> np.ndarray:
    """
    5×5 boxcar smoothing (radius r=2) in linear power, returned in dB.

    NaN-aware: pixels without data stay NaN after smoothing.
    Uses scipy.ndimage.uniform_filter with mode='constant' (zero-padding)
    so edge effects are properly tracked via the count array.

    Args:
        db  (H, W) float32 backscatter in dB.
        r   Boxcar half-width (5×5 → r=2).

    Returns:
        (H, W) float32 smoothed dB.
    """
    from scipy.ndimage import uniform_filter
    valid = np.isfinite(db)
    lin   = np.where(valid, 10.0 ** (db / 10.0), 0.0)
    k     = 2 * r + 1
    cnt   = uniform_filter(valid.astype(np.float64), size=k, mode="constant")
    s     = uniform_filter(lin,                       size=k, mode="constant")
    with np.errstate(divide="ignore", invalid="ignore"):
        out = 10.0 * np.log10(np.maximum(s / cnt, 1e-10))
    return np.where(valid & (cnt > 0), out, np.nan).astype(np.float32)


# ---------------------------------------------------------------------------
# Dekad compositor
# ---------------------------------------------------------------------------

def _in_slot(date_str: str, slot: dict) -> bool:
    """True if date_str (YYYYMMDD) falls inside slot[start, end)."""
    d = dt.date(int(date_str[:4]), int(date_str[4:6]), int(date_str[6:8]))
    return dt.date.fromisoformat(slot["start"]) <= d < dt.date.fromisoformat(slot["end"])


def s1_dekad_composite(
    s1_idx: List[Tuple[str, Dict[str, str]]],
    slot: dict,
    dst_tf: Affine,
    shape: Tuple[int, int],
) -> np.ndarray:
    """
    Median VV/VH (dB) over the dekad's acquisitions, with 5×5 boxcar smoothing.

    The boxcar is computed on a sub-tile padded by the boxcar radius so that
    tile boundary pixels use their actual neighbours (no seams in mosaics).

    Args:
        s1_idx    Index from scan_s1_dir().
        slot      Slot dict with 'start' and 'end' keys (ISO date strings).
        dst_tf    Rasterio Affine for the unpadded output grid (EPSG:4326).
        shape     (H, W) pixel dimensions of the unpadded output.

    Returns:
        (2, H, W) float32  [VV_dB, VH_dB], NaN where no S1 data.
    """
    H, W = shape
    r    = S1_BOXCAR_RADIUS

    # Padded grid: shift transform by -r pixels and expand shape by 2r each side
    ptf    = dst_tf * Affine.translation(-r, -r)
    pshape = (H + 2 * r, W + 2 * r)

    vv_list: List[np.ndarray] = []
    vh_list: List[np.ndarray] = []

    for date_str, pols in s1_idx:
        if not _in_slot(date_str, slot):
            continue
        # Read on padded grid; src_nodata=0 (SDP stores zero for invalid pixels)
        vv = read_to_grid(pols["VV"], ptf, pshape, Resampling.nearest, src_nodata=0)
        vh = read_to_grid(pols["VH"], ptf, pshape, Resampling.nearest, src_nodata=0)
        if vv is None or vh is None:
            continue
        # Convert from int16 (dB × 100) to float dB; zero means nodata
        vv_list.append(vv / S1_SCALE_FACTOR)
        vh_list.append(vh / S1_SCALE_FACTOR)

    if not vv_list:
        return np.full((2, H, W), np.nan, np.float32)

    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN slices → NaN
        mv = np.nanmedian(np.stack(vv_list), 0)
        mh = np.nanmedian(np.stack(vh_list), 0)

    # Apply boxcar on padded grid, then crop back to unpadded shape
    out = np.stack([_boxcar_db(mv, r), _boxcar_db(mh, r)])
    return out[:, r:r + H, r:r + W]


# ---------------------------------------------------------------------------
# ±N-day window compositor (mirrors Rajesh's s1_img)
# ---------------------------------------------------------------------------

def s1_around_date(
    s1_by_date: Dict[str, List[Dict[str, str]]],
    center_date_str: str,
    window_days: int,
    dst_tf: Affine,
    shape: Tuple[int, int],
) -> np.ndarray:
    """
    Median VV/VH within center_date ± window_days, with 5×5 boxcar smoothing.

    Mirrors Rajesh's s1_img() (extract.py):
        col = s1base.filterDate(d.advance(-window, "day"), d.advance(+window, "day"))
        med = col.median()   # then boxcar in linear power

    Args:
        s1_by_date       {date_str (YYYYMMDD): [{"VV": path, "VH": path}, ...]}
                         Built once from scan_s1_dir() output — fast date lookup.
        center_date_str  ISO date string (YYYY-MM-DD) — the S2 acquisition date
                         or the slot midpoint when no S2 scene was selected.
        window_days      Half-width in days (Rajesh uses 5 → 10-day window).
        dst_tf           WGS84 Affine for the output grid.
        shape            (H, W) output dimensions.

    Returns:
        (2, H, W) float32 [VV_dB, VH_dB], NaN where no S1 data in window.
    """
    H, W = shape
    r    = S1_BOXCAR_RADIUS

    center    = dt.date.fromisoformat(center_date_str)
    win_start = center - dt.timedelta(days=window_days)
    win_end   = center + dt.timedelta(days=window_days)

    # Padded grid for seamless boxcar (same as s1_dekad_composite)
    ptf    = dst_tf * Affine.translation(-r, -r)
    pshape = (H + 2 * r, W + 2 * r)

    vv_list: List[np.ndarray] = []
    vh_list: List[np.ndarray] = []

    for date_str, pols_list in s1_by_date.items():
        d = dt.date(int(date_str[:4]), int(date_str[4:6]), int(date_str[6:8]))
        if not (win_start <= d <= win_end):
            continue
        for pols in pols_list:
            vv = read_to_grid(pols["VV"], ptf, pshape, Resampling.nearest, src_nodata=0)
            vh = read_to_grid(pols["VH"], ptf, pshape, Resampling.nearest, src_nodata=0)
            if vv is None or vh is None:
                continue
            vv_list.append(vv / S1_SCALE_FACTOR)
            vh_list.append(vh / S1_SCALE_FACTOR)

    if not vv_list:
        return np.full((2, H, W), np.nan, np.float32)

    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN slices → NaN
        mv = np.nanmedian(np.stack(vv_list), 0)
        mh = np.nanmedian(np.stack(vh_list), 0)

    out = np.stack([_boxcar_db(mv, r), _boxcar_db(mh, r)])
    return out[:, r:r + H, r:r + W]

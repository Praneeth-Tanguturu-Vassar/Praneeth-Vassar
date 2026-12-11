#!/usr/bin/env python3
"""
bund_aggregation_helpers.py
============================
Helper functions for bund-level crop / non-crop aggregation.

Core idea
---------
For each agricultural bund polygon, count the classified (agri) pixels that
fall inside it and the subset of those that are crop.  Apply a configurable
fraction threshold:

    crop_ratio = crop_pixels / agri_pixels   (agri = non-nodata)

    decision:
        crop_ratio > bund_filter_threshold  →  entire bund  = CROP
        crop_ratio ≤ bund_filter_threshold  →  entire bund  = NON-CROP
        no agri pixels at all              →  leave as NODATA (0)

Pixels outside bunds are set to NODATA in the output — only bund pixels are retained.

Class values  (must match the classification pipeline)
------------------------------------------------------
    OUT_NODATA  = 0   outside agri mask / no prediction
    OUT_NONCROP = 1   classified as non-crop
    OUT_CROP    = 2   classified as crop

Discovery flow
--------------
The pipeline builds a deterministic ensemble_prefix from config:

    {CLASSIFICATION_PREFIX}/{district}/prediction/
        {CROP}_{PERIOD}_output[_{RUN_TAG}]/ensemble/

Then discover_threshold_folders() lists only the immediate threshold_*
sub-folders inside that single ensemble path — it never searches outside it.

For each threshold_* folder, find_nonsieved_raster_key() picks the
non-sieved classification .tif (the file whose name does NOT contain
"_sieved", "agri_clipped", or "mosaic").

Exported symbols
----------------
    setup_logger
    make_s3_client
    s3_key_exists
    download_from_s3
    upload_file_to_s3
    upload_folder_to_s3
    list_s3_prefix
    download_shapefile_from_s3
    discover_threshold_folders
    find_nonsieved_raster_key
    pixel_area_ha
    area_stats_from_raster
    area_stats_bund_masked
    load_and_reproject_bunds
    rasterize_bund_ids
    apply_bund_aggregation_vectorized
    write_classified_raster
    build_area_stats

Requires: boto3, botocore, geopandas, numpy, rasterio, shapely
"""

import datetime as _dt
import logging
import os
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import boto3
import numpy as np
import geopandas as gpd
import rasterio
from botocore.client import Config as BotoCfg
from botocore.exceptions import ClientError
from boto3.s3.transfer import TransferConfig
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.features import rasterize as rio_rasterize
from rasterio.warp import calculate_default_transform, reproject as rio_reproject
from rasterio.windows import Window
from rasterio.windows import transform as window_transform
from shapely.geometry import mapping


# ══════════════════════════════════════════════════════════════════════════════
# CLASS VALUE CONSTANTS  (must match classification pipeline)
# ══════════════════════════════════════════════════════════════════════════════

OUT_NODATA  = 0   # outside agri mask / no prediction
OUT_NONCROP = 1   # classified as non-crop
OUT_CROP    = 2   # classified as crop

AREA_CRS    = "EPSG:32644"   # UTM zone 44N – standard for Maharashtra
WINDOW_SIZE = 2048            # tile size for windowed raster reads

_TRANSFER_CFG = TransferConfig(
    multipart_threshold=50 * 1024 * 1024,
    multipart_chunksize=50 * 1024 * 1024,
)


# ══════════════════════════════════════════════════════════════════════════════
# LOGGING
# ══════════════════════════════════════════════════════════════════════════════

def setup_logger(log_dir: Path, name: str = "bund_aggregation") -> logging.Logger:
    """
    Create (or retrieve) a named logger writing to both console and a
    timestamped log file under log_dir.
    """
    log = logging.getLogger(name)
    log.setLevel(logging.INFO)
    if log.handlers:
        return log

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")

    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    log.addHandler(sh)

    log_dir.mkdir(parents=True, exist_ok=True)
    ist = _dt.timezone(_dt.timedelta(hours=5, minutes=30))
    ts  = _dt.datetime.now(ist).strftime("%Y%m%d_%H%M%S")
    fh  = logging.FileHandler(log_dir / f"bund_aggregation_{ts}IST.log")
    fh.setFormatter(fmt)
    log.addHandler(fh)
    return log


# ══════════════════════════════════════════════════════════════════════════════
# S3 HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def make_s3_client(endpoint: str, access_key: str, secret_key: str):
    """Return a boto3 S3 client for the project endpoint."""
    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        config=BotoCfg(signature_version="s3v4"),
    )


def s3_key_exists(s3, bucket: str, key: str) -> bool:
    """Return True if s3://bucket/key exists, False otherwise (never raises)."""
    try:
        s3.head_object(Bucket=bucket, Key=key)
        return True
    except ClientError as e:
        if e.response["Error"]["Code"] in ("404", "NoSuchKey"):
            return False
        return False
    except Exception:
        return False


def download_from_s3(s3, bucket: str, s3_key: str,
                     local_path: Path, log: logging.Logger) -> None:
    """Download s3://bucket/s3_key to local_path, creating parent dirs as needed."""
    local_path.parent.mkdir(parents=True, exist_ok=True)
    log.info(f"  [S3↓] s3://{bucket}/{s3_key}")
    s3.download_file(bucket, s3_key, str(local_path), Config=_TRANSFER_CFG)
    log.info(f"       -> {local_path}")


def upload_file_to_s3(s3, bucket: str, local_path: Path,
                      s3_key: str, log: logging.Logger) -> None:
    """Upload local_path to s3://bucket/s3_key."""
    log.info(f"  [S3↑] {local_path.name} -> s3://{bucket}/{s3_key}")
    s3.upload_file(str(local_path), bucket, s3_key, Config=_TRANSFER_CFG)


def upload_folder_to_s3(s3, bucket: str, local_folder: Path,
                        s3_prefix: str, log: logging.Logger) -> int:
    """
    Upload every file inside local_folder (recursively) to
    s3://bucket/s3_prefix/, preserving relative sub-paths.

    Returns the number of files uploaded.
    """
    files = sorted(f for f in local_folder.rglob("*") if f.is_file())
    log.info(f"  [S3↑] {len(files)} file(s) -> s3://{bucket}/{s3_prefix}/")
    for f in files:
        rel    = f.relative_to(local_folder)
        s3_key = f"{s3_prefix}/{rel}"
        s3.upload_file(str(f), bucket, s3_key, Config=_TRANSFER_CFG)
        log.info(f"       -> s3://{bucket}/{s3_key}")
    return len(files)


def list_s3_prefix(s3, bucket: str, prefix: str) -> List[str]:
    """Return a sorted list of all S3 object keys under prefix."""
    keys      = []
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            keys.append(obj["Key"])
    return sorted(keys)


def download_shapefile_from_s3(
    s3,
    bucket: str,
    s3_prefix: str,
    local_dir: Path,
    log: logging.Logger,
) -> Optional[Path]:
    """
    Download vector layer files found under s3_prefix/ into local_dir.

    Priority:
      1. .shp  (+ all sidecar files downloaded alongside)
      2. .gpkg
      3. .zip  (extracted locally; .shp inside is returned)

    Returns the local path to the .shp or .gpkg file, or None if none found.
    """
    keys = list_s3_prefix(s3, bucket, s3_prefix)
    if not keys:
        log.warning(f"  [S3] No files found at s3://{bucket}/{s3_prefix}")
        return None

    shp_local: Optional[Path] = None
    gpkg_local: Optional[Path] = None
    zip_local: Optional[Path] = None
    prefix_stripped = s3_prefix.rstrip("/") + "/"

    for key in keys:
        rel = key[len(prefix_stripped):]
        if not rel:
            continue
        local_file = local_dir / rel
        local_file.parent.mkdir(parents=True, exist_ok=True)
        s3.download_file(bucket, key, str(local_file), Config=_TRANSFER_CFG)
        log.info(f"  [S3↓] {rel}")
        lower = key.lower()
        if lower.endswith(".shp"):
            shp_local = local_file
        elif lower.endswith(".gpkg"):
            gpkg_local = local_file
        elif lower.endswith(".zip"):
            zip_local = local_file

    if shp_local:
        return shp_local
    if gpkg_local:
        return gpkg_local

    # Fallback: extract .zip and find the .shp inside
    if zip_local:
        log.info(f"  [zip] No .shp/.gpkg found — extracting {zip_local.name} ...")
        extract_dir = local_dir / zip_local.stem
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_local, "r") as zf:
            zf.extractall(extract_dir)
        shp_candidates = sorted(extract_dir.rglob("*.shp"))
        if shp_candidates:
            log.info(f"  [zip] Using .shp: {shp_candidates[0].name}")
            return shp_candidates[0]
        log.warning(f"  [zip] No .shp found inside {zip_local.name}")

    return None


# ══════════════════════════════════════════════════════════════════════════════
# DISCOVERY HELPERS
# These operate only within the deterministic ensemble_prefix path
# constructed by the pipeline from CROP, PERIOD, RUN_TAG, and district.
# ══════════════════════════════════════════════════════════════════════════════

def discover_threshold_folders(
    s3,
    bucket: str,
    ensemble_prefix: str,
    log: logging.Logger,
) -> List[Tuple[str, float]]:
    """
    List all ``threshold_*`` sub-folders that exist immediately inside
    ensemble_prefix on S3.

    The search is scoped to:
        s3://bucket/{ensemble_prefix}/threshold_*/
    which is fully determined by the pipeline config as:
        {CLASSIFICATION_PREFIX}/{district}/prediction/
            {CROP}_{PERIOD}_output[_{RUN_TAG}]/ensemble/

    No other part of the bucket is touched.

    Parameters
    ----------
    ensemble_prefix : exact S3 prefix of the ensemble/ directory, e.g.
        "Embeddings_testing/Embeddings_12102026/District/Jalna/prediction/
         Soybean_2025-06_2025-10_output/ensemble"

    Returns
    -------
    List of (threshold_s3_prefix, threshold_value) sorted by value, e.g.:
        [("…/ensemble/threshold_0.6", 0.6),
         ("…/ensemble/threshold_0.65", 0.65), …]

    Folders that cannot be parsed as floats are skipped with a warning.
    """
    prefix = ensemble_prefix.rstrip("/") + "/"
    all_keys = list_s3_prefix(s3, bucket, prefix)

    # Collect unique immediate sub-folder names that start with "threshold_"
    seen: set = set()
    for key in all_keys:
        rel = key[len(prefix):]          # path relative to ensemble/
        top = rel.split("/")[0]          # first component only
        if top.startswith("threshold_"):
            seen.add(top)

    result: List[Tuple[str, float]] = []
    for folder in sorted(seen):
        raw = folder.replace("threshold_", "", 1)   # "0.6", "0.65", …
        try:
            thr_val = float(raw)
        except ValueError:
            log.warning(f"  [discover] Cannot parse threshold value from "
                        f"folder name '{folder}' — skipping")
            continue
        result.append((f"{prefix.rstrip('/')}/{folder}", thr_val))

    result.sort(key=lambda x: x[1])

    if result:
        log.info(f"  [discover] Found {len(result)} threshold folder(s) "
                 f"in ensemble: {[t for _, t in result]}")
    else:
        log.warning(f"  [discover] No threshold_* folders found inside "
                    f"s3://{bucket}/{ensemble_prefix}")
    return result


def find_nonsieved_raster_key(
    s3,
    bucket: str,
    threshold_prefix: str,
    expected_stem: str,
    log: logging.Logger,
) -> Optional[str]:
    """
    Find the non-sieved classification raster (.tif) directly inside a
    threshold_* folder, validating that the filename belongs to the correct
    district / crop / period combination.

    Parameters
    ----------
    threshold_prefix : S3 prefix of the threshold_* folder.
    expected_stem    : Required filename prefix, e.g.
                       ``"Jalna_Soybean_2026-06_2026-09_0_6"``
                       Built from ``{district}_{CROP}_{PERIOD}_{thr_str}``.
                       Only a file whose name STARTS WITH this string is accepted.
                       This prevents picking up rasters from a different period
                       that may have been placed in the same folder.

    Selection criteria (ALL must hold):
      - File sits directly in the threshold folder (no sub-path).
      - Extension is ``.tif`` (case-insensitive).
      - Filename starts with ``expected_stem`` (period + crop validation).
      - Filename does NOT contain ``_sieved``.
      - Filename does NOT contain ``agri_clipped`` or ``mosaic``.

    Returns the full S3 key, or None if nothing matches.
    """
    prefix   = threshold_prefix.rstrip("/") + "/"
    all_keys = list_s3_prefix(s3, bucket, prefix)

    for key in all_keys:
        rel   = key[len(prefix):]        # path relative to threshold folder
        if "/" in rel:                   # skip files in sub-folders
            continue
        lower = rel.lower()
        rel_norm = rel.replace(".", "_")             # normalise dot → underscore for district names like Ch.Sambhajinagar
        if (lower.endswith(".tif")
                and rel_norm.startswith(expected_stem)   # ← period/crop guard
                and "_sieved" not in lower
                and "agri_clipped" not in lower
                and "mosaic" not in lower):
            log.info(f"  [discover] Non-sieved raster found: {rel}")
            return key

    log.warning(f"  [discover] No non-sieved .tif matching '{expected_stem}*.tif' "
                f"found in s3://{bucket}/{threshold_prefix}")
    return None


# ══════════════════════════════════════════════════════════════════════════════
# RASTER AREA UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

def _tile_windows(width: int, height: int, size: int = WINDOW_SIZE):
    """Yield non-overlapping rasterio Windows that tile a width×height grid."""
    for r in range(0, height, size):
        for c in range(0, width, size):
            yield Window(c, r, min(size, width - c), min(size, height - r))


def pixel_area_ha(tif_path: Path) -> float:
    """
    Compute the area (hectares) of one pixel after (virtual) reprojection to
    AREA_CRS (EPSG:32644 / UTM 44N).  No file is written.
    """
    with rasterio.open(tif_path) as src:
        dst_crs = CRS.from_user_input(AREA_CRS)
        if src.crs == dst_crs:
            tf = src.transform
        else:
            tf, _, _ = calculate_default_transform(
                src.crs, dst_crs, src.width, src.height, *src.bounds)
    return abs(tf.a * tf.e) / 10_000.0   # m² → ha


def area_stats_from_raster(tif_path: Path) -> Dict[int, Dict]:
    """
    Count pixels per class and convert to area, using the same method as the
    classification pipeline (apply_extra_thresholds.py / compute_area):

    - If the raster CRS == AREA_CRS: read directly, pixel area from transform.
    - Otherwise: reproject each tile to AREA_CRS first (Resampling.nearest),
      then count pixels in the reprojected grid.

    This ensures "before bund aggregation" area numbers are identical to the
    area stats already stored in the existing threshold-level JSON files.

    Returns
    -------
    dict  {class_value: {"pixels": int, "area_ha": float, "area_km2": float}}
    OUT_NODATA pixels (value == 0) are excluded.
    """
    counts: Dict[int, int] = defaultdict(int)

    with rasterio.open(tif_path) as src:
        dst_crs = CRS.from_user_input(AREA_CRS)

        if src.crs == dst_crs:
            # Already in the area CRS — read directly, no reprojection needed
            ha_per_px = abs(src.transform.a * src.transform.e) / 10_000.0
            for win in _tile_windows(src.width, src.height):
                data = src.read(1, window=win)
                vals, cnts = np.unique(data, return_counts=True)
                for v, c in zip(vals.tolist(), cnts.tolist()):
                    if v != OUT_NODATA:
                        counts[v] += c
        else:
            # Reproject to AREA_CRS tile-by-tile, then count
            # (identical logic to compute_area in apply_extra_thresholds.py)
            dst_tf, dw, dh = calculate_default_transform(
                src.crs, dst_crs, src.width, src.height, *src.bounds)
            ha_per_px = abs(dst_tf.a * dst_tf.e) / 10_000.0

            for win in _tile_windows(dw, dh):
                blk = np.zeros(
                    (int(win.height), int(win.width)), dtype=np.uint8)
                rio_reproject(
                    source      = rasterio.band(src, 1),
                    destination = blk,
                    src_transform = src.transform,
                    src_crs       = src.crs,
                    dst_transform = window_transform(win, dst_tf),
                    dst_crs       = dst_crs,
                    resampling    = Resampling.nearest,
                    src_nodata    = OUT_NODATA,
                    dst_nodata    = OUT_NODATA,
                )
                vals, cnts = np.unique(blk, return_counts=True)
                for v, c in zip(vals.tolist(), cnts.tolist()):
                    if v != OUT_NODATA:
                        counts[v] += c

    return {
        k: {
            "pixels":   v,
            "area_ha":  round(v * ha_per_px, 2),
            "area_km2": round(v * ha_per_px / 100, 4),
        }
        for k, v in sorted(counts.items())
    }


def area_stats_bund_masked(
    class_arr: np.ndarray,
    bund_arr:  np.ndarray,
    ref_tif:   Path,
) -> Dict[int, Dict]:
    """
    Compute area stats for the classification raster restricted to bund pixels.

    Pixels where bund_arr == 0 (outside any bund polygon) are treated as nodata
    and excluded from counts.  Uses the same pixel-area method as
    area_stats_from_raster so "before" and "after" numbers are directly
    comparable.

    Parameters
    ----------
    class_arr : full classification array (uint8, values 0/1/2)
    bund_arr  : rasterized bund-ID array (0 = outside bunds)
    ref_tif   : the source .tif — used only to read CRS / transform for ha/px
    """
    masked = np.where(bund_arr > 0, class_arr, OUT_NODATA)

    with rasterio.open(ref_tif) as src:
        dst_crs = CRS.from_user_input(AREA_CRS)
        if src.crs == dst_crs:
            ha_per_px = abs(src.transform.a * src.transform.e) / 10_000.0
        else:
            dst_tf, _, _ = calculate_default_transform(
                src.crs, dst_crs, src.width, src.height, *src.bounds)
            ha_per_px = abs(dst_tf.a * dst_tf.e) / 10_000.0

    counts: Dict[int, int] = defaultdict(int)
    vals, cnts = np.unique(masked, return_counts=True)
    for v, c in zip(vals.tolist(), cnts.tolist()):
        if v != OUT_NODATA:
            counts[v] += c

    return {
        k: {
            "pixels":   v,
            "area_ha":  round(v * ha_per_px, 2),
            "area_km2": round(v * ha_per_px / 100, 4),
        }
        for k, v in sorted(counts.items())
    }


# ══════════════════════════════════════════════════════════════════════════════
# BUND PROCESSING – LOAD / RASTERISE / AGGREGATE
# ══════════════════════════════════════════════════════════════════════════════

def load_and_reproject_bunds(
    shp_path: Path,
    target_crs: CRS,
    log: logging.Logger,
) -> gpd.GeoDataFrame:
    """
    Load the bunds shapefile, reproject to target_crs, and add a ``_bund_id``
    column (1-based integer, unique per feature).

    Empty / null geometries are dropped with a warning.
    """
    gdf = gpd.read_file(shp_path)
    log.info(f"  [bunds] Loaded {len(gdf)} features from {shp_path.name}")

    if gdf.crs is None:
        log.warning("  [bunds] Shapefile has no CRS — assuming EPSG:4326")
        gdf = gdf.set_crs("EPSG:4326")

    if gdf.crs.to_epsg() != target_crs.to_epsg():
        gdf = gdf.to_crs(target_crs)
        log.info(f"  [bunds] Reprojected to {target_crs.to_string()}")

    n_before = len(gdf)
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].reset_index(drop=True)
    dropped = n_before - len(gdf)
    if dropped:
        log.warning(f"  [bunds] Dropped {dropped} empty/null geometries "
                    f"({len(gdf)} remain)")

    gdf["_bund_id"] = gdf.index + 1   # 1-based; 0 = no bund in raster
    return gdf


def rasterize_bund_ids(
    gdf: gpd.GeoDataFrame,
    ref_tif: Path,
    log: logging.Logger,
) -> np.ndarray:
    """
    Burn bund polygon IDs onto a raster grid matching ref_tif exactly.

    Uses ``all_touched=False`` — only pixels whose centre point falls inside
    a polygon are assigned to that bund.

    Returns
    -------
    2D numpy array — uint16 (≤ 65 535 bunds) or uint32.
    Value 0 means the pixel belongs to no bund.

    Memory note
    -----------
    For a 10 m raster covering a 5 000 km² district this array is ~200–400 MB.
    """
    with rasterio.open(ref_tif) as src:
        transform = src.transform
        width, height = src.width, src.height

    max_id = int(gdf["_bund_id"].max())
    dtype  = np.uint16 if max_id <= 65_535 else np.uint32

    shapes = [
        (mapping(row.geometry), int(row["_bund_id"]))
        for _, row in gdf.iterrows()
        if row.geometry is not None and not row.geometry.is_empty
    ]

    log.info(f"  [rasterize] Burning {len(shapes)} bund polygons "
             f"(dtype={dtype.__name__}) onto {width}×{height} grid ...")

    bund_arr = rio_rasterize(
        shapes,
        out_shape=(height, width),
        transform=transform,
        fill=0,
        dtype=dtype,
        all_touched=False,
    )

    n_bund_px = int(np.sum(bund_arr > 0))
    log.info(f"  [rasterize] Done — {n_bund_px:,} pixels inside bunds "
             f"({n_bund_px / (width * height) * 100:.1f}% of grid)")
    return bund_arr


def apply_bund_aggregation_vectorized(
    class_arr:   np.ndarray,
    bund_arr:    np.ndarray,
    filter_frac: float,
    log:         logging.Logger,
) -> Tuple[np.ndarray, Dict[int, int]]:
    """
    Apply bund-level crop / non-crop aggregation — fully vectorised NumPy,
    no per-bund Python loop.

    Algorithm
    ---------
    1. Flatten both arrays.
    2. np.bincount accumulates per bund ID:
         total_agri  = non-nodata pixels in the bund
         total_crop  = crop-class pixels in the bund
    3. crop_ratio = total_crop / total_agri  (or -1 if no agri pixels)
    4. Decision array (indexed by bund_id):
         crop_ratio > filter_frac  →  OUT_CROP    (2)
         crop_ratio ≤ filter_frac  →  OUT_NONCROP (1)
         total_agri == 0           →  OUT_NODATA  (0)  bund left untouched
    5. Fancy-index decisions back onto only non-nodata pixels inside bunds.

    Returns
    -------
    out_arr  : modified classification array (uint8, same shape)
    decision : dict {bund_id: OUT_CROP | OUT_NONCROP | OUT_NODATA}
    """
    max_id = int(bund_arr.max())
    if max_id == 0:
        log.warning("  [agg] No bund pixels in raster extent — nothing to aggregate")
        return class_arr.copy().astype(np.uint8), {}

    flat_class = class_arr.ravel().astype(np.int32)
    flat_bund  = bund_arr.ravel().astype(np.int64)

    agri_mask = flat_class != OUT_NODATA
    crop_mask = flat_class == OUT_CROP

    total_agri = np.bincount(flat_bund[agri_mask],             minlength=max_id + 1)
    total_crop = np.bincount(flat_bund[agri_mask & crop_mask], minlength=max_id + 1)

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(
            total_agri > 0,
            total_crop.astype(np.float64) / total_agri,
            -1.0,
        )

    decision_arr = np.full(max_id + 1, OUT_NODATA, dtype=np.uint8)
    ids_with_agri = np.where(total_agri[1:] > 0)[0] + 1
    decision_arr[ids_with_agri] = np.where(
        ratio[ids_with_agri] > filter_frac,
        OUT_CROP,
        OUT_NONCROP,
    ).astype(np.uint8)

    n_crop    = int(np.sum(decision_arr[1:] == OUT_CROP))
    n_noncrop = int(np.sum(decision_arr[1:] == OUT_NONCROP))
    n_noagri  = int(np.sum(decision_arr[1:] == OUT_NODATA))
    log.info(f"  [agg@{int(filter_frac * 100)}%]  "
             f"bund decisions  crop={n_crop}  non-crop={n_noncrop}  "
             f"no-agri-pixels={n_noagri}")

    # Output starts as all-nodata — only bund pixels get classified values.
    # Pixels outside bunds are left as OUT_NODATA (0).
    in_bund_agri = (flat_bund > 0) & agri_mask
    out_flat = np.zeros_like(flat_class)
    out_flat[in_bund_agri] = decision_arr[flat_bund[in_bund_agri]]
    out_arr = out_flat.reshape(class_arr.shape).astype(np.uint8)

    unique_bund_ids = np.unique(flat_bund[flat_bund > 0])
    decision = {int(bid): int(decision_arr[bid]) for bid in unique_bund_ids}
    return out_arr, decision


# ══════════════════════════════════════════════════════════════════════════════
# RASTER OUTPUT
# ══════════════════════════════════════════════════════════════════════════════

def write_classified_raster(
    arr:     np.ndarray,
    ref_tif: Path,
    out_tif: Path,
    log:     logging.Logger,
) -> None:
    """
    Write arr as a compressed tiled uint8 GeoTIFF, copying CRS and affine
    transform from ref_tif.  Atomic write (.tmp → final path).
    """
    with rasterio.open(ref_tif) as src:
        prof = src.profile.copy()

    prof.update({
        "driver":     "GTiff",
        "dtype":      "uint8",
        "count":      1,
        "nodata":     OUT_NODATA,
        "compress":   "lzw",
        "tiled":      True,
        "blockxsize": 256,
        "blockysize": 256,
        "BIGTIFF":    "IF_SAFER",
    })

    out_tif.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(out_tif) + ".tmp"
    with rasterio.open(tmp, "w", **prof) as dst:
        dst.write(arr, 1)
    os.replace(tmp, str(out_tif))
    log.info(f"  [write] {out_tif.name}")


# ══════════════════════════════════════════════════════════════════════════════
# AREA STATISTICS JSON
# ══════════════════════════════════════════════════════════════════════════════

def build_area_stats(
    district:          str,
    crop:              str,
    period:            str,
    raster_threshold:  float,
    bund_filter_pct:   float,
    stats_before:      Dict[int, Dict],
    stats_after:       Dict[int, Dict],
    input_s3_key:      str,
    output_s3_key:     str,
) -> Dict:
    """
    Build the complete area statistics payload as a Python dict (ready for
    json.dump).

    Includes:
      - Configuration metadata (district, crop, thresholds, CRS)
      - Before bund aggregation: per-class pixel counts + area (ha / km²)
      - After  bund aggregation: same
      - Delta crop area (ha) = after_crop_ha − before_crop_ha
    """
    CLASS_NAMES = {OUT_NONCROP: "non_crop", OUT_CROP: f"crop_{crop}"}

    def _rows(stats: Dict[int, Dict]) -> List[Dict]:
        return [
            {
                "class_value": k,
                "class_name":  CLASS_NAMES.get(k, f"class_{k}"),
                "pixels":      stats[k]["pixels"],
                "area_ha":     stats[k]["area_ha"],
                "area_km2":    stats[k]["area_km2"],
            }
            for k in sorted(stats)
        ]

    before_crop_ha = stats_before.get(OUT_CROP, {}).get("area_ha", 0.0)
    after_crop_ha  = stats_after.get(OUT_CROP,  {}).get("area_ha", 0.0)

    return {
        "district":          district,
        "crop":              crop,
        "period":            period,
        "raster_threshold":  raster_threshold,
        "bund_filter_pct":   bund_filter_pct,
        "input_s3_key":      input_s3_key,
        "output_s3_key":     output_s3_key,
        "area_crs":          AREA_CRS,
        "before_bund_aggregation": {
            "description": "Pixel-level classification from the input raster (no bund aggregation)",
            "classes":     _rows(stats_before),
            "total_ha":    round(sum(v["area_ha"] for v in stats_before.values()), 2),
            "crop_ha":     before_crop_ha,
        },
        "after_bund_aggregation": {
            "description": (
                f"Area after reclassifying each bund with >{int(bund_filter_pct * 100)}% "
                "crop pixels as fully crop, and the rest as fully non-crop"
            ),
            "classes":  _rows(stats_after),
            "total_ha": round(sum(v["area_ha"] for v in stats_after.values()), 2),
            "crop_ha":  after_crop_ha,
        },
        "delta_crop_ha": round(after_crop_ha - before_crop_ha, 2),
    }

#!/usr/bin/env python3
"""
apply_extra_thresholds.py
=========================
Applies thresholds 0.50 and 0.55 to existing agri_clipped probability TIFs
for the specified districts. Downloads each agri_clipped.tif from S3, generates
binary classification rasters + area stats + sieved outputs, then uploads
everything to S3 — using exactly the same folder structure and naming
convention as the main classification pipeline.

Districts : Parbhani, Akola, Jalna, Nagpur
Crop      : Soybean
Period    : 2026-06_2026-09
Thresholds: 0.50, 0.55

S3 outputs (per district, per threshold):
  {S3_PREFIX}/{district}/prediction/Soybean_2026-06_2026-09_output/ensemble/
    threshold_0.5/
      {district}_Soybean_2026-06_2026-09_0_5.tif
      {district}_Soybean_2026-06_2026-09_0_5.csv
      {district}_Soybean_2026-06_2026-09_0_5.json
      {district}_Soybean_2026-06_2026-09_0_5_sieved.tif
      {district}_Soybean_2026-06_2026-09_0_5_sieved.csv
      {district}_Soybean_2026-06_2026-09_0_5_sieved.json
    threshold_0.55/
      {district}_Soybean_2026-06_2026-09_0_55.tif
      {district}_Soybean_2026-06_2026-09_0_55.csv
      {district}_Soybean_2026-06_2026-09_0_55.json
      {district}_Soybean_2026-06_2026-09_0_55_sieved.tif
      {district}_Soybean_2026-06_2026-09_0_55_sieved.csv
      {district}_Soybean_2026-06_2026-09_0_55_sieved.json

Usage:
    python3 apply_extra_thresholds.py

Requires: boto3 numpy rasterio tqdm
Optional: gdal (osgeo) for the sieve filter step
"""

import csv
import datetime as _dt
import json
import logging
import math
import os
import shutil
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import boto3
import numpy as np
import rasterio
from botocore.client import Config as BotoCfg
from boto3.s3.transfer import TransferConfig
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.warp import calculate_default_transform, reproject, transform_bounds
from rasterio.windows import Window
from rasterio.windows import transform as window_transform
from tqdm import tqdm


# ══════════════════════════════════════════════════════════════════════
# S3 CONFIG  (same endpoint/bucket as the main pipeline)
# ══════════════════════════════════════════════════════════════════════

S3_ENDPOINT   = "https://s3.object.webwerksvmx.com"
S3_BUCKET     = "vaassarlabs"
S3_PREFIX     = "Embeddings_testing/Embeddings_12102026/District"
S3_ACCESS_KEY = "K-B1UOFELh9FPLDWWNxvv911xvZDwHEI"
S3_SECRET_KEY = "fEYnYAMZywE7TQq6ePr6XEWimuf9l5Hj"

# ══════════════════════════════════════════════════════════════════════
# JOB CONFIG  – edit here if needed
# ══════════════════════════════════════════════════════════════════════

DISTRICTS  = ["Parbhani", "Akola", "Jalna", "Nagpur"]
CROP       = "Soybean"
PERIOD     = "2026-06_2026-09"
THRESHOLDS = [0.50, 0.55]

# How many districts to process concurrently
PARALLEL_DISTRICTS = 2

# Local temp directory for downloads and outputs before S3 upload
LOCAL_WORK_DIR = Path("/tmp/extra_thresholds")

# ══════════════════════════════════════════════════════════════════════
# PIPELINE CONSTANTS  (must match main pipeline exactly)
# ══════════════════════════════════════════════════════════════════════

OUT_NODATA        = 0       # outside agri mask / no prediction
OUT_NONCROP       = 1       # probability <= threshold
OUT_CROP          = 2       # probability >  threshold
NODATA_PROB       = -1.0
WINDOW_SIZE       = 2048    # block size for windowed processing
AREA_CRS          = "EPSG:32644"
SIEVE_THRESHOLD   = 100     # remove patches smaller than this many pixels
SIEVE_CONNECTIVITY = 4      # 4 (edge) or 8 (edge + corner)


# ══════════════════════════════════════════════════════════════════════
# LOGGING
# ══════════════════════════════════════════════════════════════════════

def _setup_logger() -> logging.Logger:
    log = logging.getLogger("extra_thresholds")
    log.setLevel(logging.INFO)
    if log.handlers:
        return log

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")
    # Console
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    log.addHandler(sh)
    # File
    log_dir = LOCAL_WORK_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    ist = _dt.timezone(_dt.timedelta(hours=5, minutes=30))
    ts  = _dt.datetime.now(ist).strftime("%Y%m%d_%H%M%S")
    fh  = logging.FileHandler(log_dir / f"extra_thresholds_{ts}IST.log")
    fh.setFormatter(fmt)
    log.addHandler(fh)
    return log


log = _setup_logger()


# ══════════════════════════════════════════════════════════════════════
# S3 HELPERS
# ══════════════════════════════════════════════════════════════════════

_TRANSFER_CFG = TransferConfig(
    multipart_threshold=50 * 1024 * 1024,
    multipart_chunksize=50 * 1024 * 1024,
)


def _s3_client():
    return boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT,
        aws_access_key_id=S3_ACCESS_KEY,
        aws_secret_access_key=S3_SECRET_KEY,
        config=BotoCfg(signature_version="s3v4"),
    )


def download_from_s3(s3_key: str, local_path: Path) -> None:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    log.info(f"  [S3↓] s3://{S3_BUCKET}/{s3_key}")
    _s3_client().download_file(S3_BUCKET, s3_key, str(local_path), Config=_TRANSFER_CFG)
    log.info(f"       -> {local_path}")


def upload_folder_to_s3(local_folder: Path, s3_prefix: str) -> None:
    s3    = _s3_client()
    files = sorted(f for f in local_folder.rglob("*") if f.is_file())
    log.info(f"  [S3↑] Uploading {len(files)} file(s) to s3://{S3_BUCKET}/{s3_prefix}/")
    for f in files:
        rel    = f.relative_to(local_folder)
        s3_key = f"{s3_prefix}/{rel}"
        s3.upload_file(str(f), S3_BUCKET, s3_key, Config=_TRANSFER_CFG)
        log.info(f"       -> s3://{S3_BUCKET}/{s3_key}")


# ══════════════════════════════════════════════════════════════════════
# RASTER UTILITIES
# ══════════════════════════════════════════════════════════════════════

def _windows(width: int, height: int, size: int):
    for r in range(0, height, size):
        for c in range(0, width, size):
            yield Window(c, r, min(size, width - c), min(size, height - r))


def _tmp_path(path: Path) -> str:
    """Return a .tmp sibling path; parent dir is created if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    return f"{path}.tmp"


# ══════════════════════════════════════════════════════════════════════
# STEP 5 – THRESHOLD
# Reads the float32 probability raster, writes uint8 class raster:
#   0 = nodata (outside agri mask)
#   1 = non-crop (probability <= threshold)
#   2 = crop     (probability >  threshold)
# ══════════════════════════════════════════════════════════════════════

def apply_threshold(clipped_tif: Path, out_tif: Path, threshold: float) -> None:
    if out_tif.exists():
        log.info(f"  [thr] Exists, skipping: {out_tif.name}")
        return

    log.info(f"  [thr] Applying threshold > {threshold}  ->  {out_tif.name}")
    with rasterio.open(clipped_tif) as src:
        prof = {
            "driver": "GTiff", "dtype": "uint8", "nodata": OUT_NODATA,
            "count": 1, "width": src.width, "height": src.height,
            "crs": src.crs, "transform": src.transform,
            "compress": "lzw", "tiled": True,
            "blockxsize": 256, "blockysize": 256, "BIGTIFF": "IF_SAFER",
        }
        tmp = _tmp_path(out_tif)
        with rasterio.open(tmp, "w", **prof) as dst:
            wins = list(_windows(src.width, src.height, WINDOW_SIZE))
            for win in tqdm(wins, desc=f"  Threshold {threshold}", unit="blk", leave=False):
                prob    = src.read(1, window=win)
                invalid = ~np.isfinite(prob) | (prob < 0)
                if src.nodata is not None:
                    invalid |= (prob == src.nodata)
                out = np.where(prob > threshold, OUT_CROP, OUT_NONCROP).astype(np.uint8)
                out[invalid] = OUT_NODATA
                dst.write(out, 1, window=win)
    os.replace(tmp, str(out_tif))
    log.info(f"  [thr] Written: {out_tif.name}")


# ══════════════════════════════════════════════════════════════════════
# STEP 6 – AREA CALCULATION
# Reprojects to AREA_CRS (EPSG:32644) and counts crop / non-crop pixels.
# Writes a .csv and a .json summary file.
# ══════════════════════════════════════════════════════════════════════

def _utm_crs_for(src) -> CRS:
    """Auto-detect UTM CRS from raster centre when AREA_CRS is not set."""
    l, b, r, t = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
    lon  = (l + r) / 2
    lat  = (b + t) / 2
    zone = int((lon + 180) / 6) + 1
    return CRS.from_epsg((32600 if lat >= 0 else 32700) + zone)


def compute_area(thr_tif: Path, area_csv: Path, area_json: Path,
                 threshold: float, crop_name: str) -> None:
    if area_csv.exists() and area_json.exists():
        log.info(f"  [area] Exists, skipping: {area_csv.name}")
        return

    class_names = {OUT_NONCROP: "non_crop", OUT_CROP: f"crop_{crop_name}"}
    area_ha = defaultdict(float)
    counts  = defaultdict(int)

    with rasterio.open(thr_tif) as src:
        if src.crs is None:
            raise ValueError(f"No CRS in {thr_tif}")

        dst_crs = (CRS.from_user_input(AREA_CRS) if AREA_CRS
                   else (src.crs if src.crs.is_projected else _utm_crs_for(src)))

        if src.crs != dst_crs:
            dst_tf, dw, dh = calculate_default_transform(
                src.crs, dst_crs, src.width, src.height, *src.bounds)
            reproj = True
        else:
            dst_tf, dw, dh, reproj = src.transform, src.width, src.height, False

        pixel_ha = abs(dst_tf.a * dst_tf.e) / 10_000.0
        log.info(f"  [area] CRS: {dst_crs.to_string()} | "
                 f"pixel = {pixel_ha * 10_000:.2f} m² | grid {dw}×{dh}")

        wins = list(_windows(dw, dh, WINDOW_SIZE))
        for win in tqdm(wins, desc="  Area", unit="blk", leave=False):
            if reproj:
                blk = np.zeros((int(win.height), int(win.width)), dtype=np.uint8)
                reproject(
                    source=rasterio.band(src, 1), destination=blk,
                    src_transform=src.transform, src_crs=src.crs,
                    dst_transform=window_transform(win, dst_tf), dst_crs=dst_crs,
                    resampling=Resampling.nearest,
                    src_nodata=OUT_NODATA, dst_nodata=OUT_NODATA)
            else:
                blk = src.read(1, window=win)
            vals, cnts = np.unique(blk, return_counts=True)
            for v, c in zip(vals, cnts):
                if int(v) == OUT_NODATA:
                    continue
                counts[int(v)]  += int(c)
                area_ha[int(v)] += int(c) * pixel_ha

    rows = [
        {
            "class_value": k,
            "class_name":  class_names.get(k, f"class_{k}"),
            "pixels":      counts[k],
            "area_ha":     round(area_ha[k], 2),
            "area_km2":    round(area_ha[k] / 100, 4),
        }
        for k in sorted(area_ha)
    ]
    total = round(sum(area_ha.values()), 2)

    area_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(area_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["class_value", "class_name",
                                          "pixels", "area_ha", "area_km2"])
        w.writeheader()
        w.writerows(rows)
        w.writerow({
            "class_value": "", "class_name": "TOTAL (agri area)",
            "pixels":   sum(counts.values()),
            "area_ha":  total,
            "area_km2": round(total / 100, 4),
        })

    with open(area_json, "w") as f:
        json.dump({
            "input":     str(thr_tif),
            "area_crs":  dst_crs.to_string(),
            "threshold": threshold,
            "classes":   rows,
            "total_ha":  total,
        }, f, indent=2)

    for r in rows:
        log.info(f"    Class {r['class_value']} ({r['class_name']}): "
                 f"{r['area_ha']:,.2f} ha")
    log.info(f"    Total: {total:,.2f} ha")
    log.info(f"  [area] Written: {area_csv.name}, {area_json.name}")


# ══════════════════════════════════════════════════════════════════════
# SIEVE FILTER  (removes isolated patches < SIEVE_THRESHOLD pixels)
# Requires osgeo/gdal — non-fatal if unavailable.
# ══════════════════════════════════════════════════════════════════════

def sieve_raster(src_path: Path, dst_path: Path) -> bool:
    """Apply GDAL sieve filter. Returns True on success, False otherwise."""
    try:
        from osgeo import gdal
        gdal.UseExceptions()
    except ImportError:
        log.warning("[sieve] osgeo/gdal not available — skipping sieve step.")
        return False

    try:
        src_ds   = gdal.Open(str(src_path), gdal.GA_ReadOnly)
        if src_ds is None:
            raise RuntimeError(f"GDAL could not open {src_path}")
        src_band = src_ds.GetRasterBand(1)

        driver = gdal.GetDriverByName("GTiff")
        dst_ds = driver.Create(
            str(dst_path),
            src_ds.RasterXSize, src_ds.RasterYSize, 1,
            src_band.DataType,
            options=["COMPRESS=LZW", "TILED=YES", "BLOCKXSIZE=512", "BLOCKYSIZE=512"],
        )
        dst_ds.SetGeoTransform(src_ds.GetGeoTransform())
        dst_ds.SetProjection(src_ds.GetProjection())
        dst_band = dst_ds.GetRasterBand(1)

        nd = src_band.GetNoDataValue()
        if nd is not None:
            dst_band.SetNoDataValue(nd)

        # Copy raster into dst, then sieve in-place on dst_band
        data = src_band.ReadRaster(0, 0, src_ds.RasterXSize, src_ds.RasterYSize)
        dst_band.WriteRaster(0, 0, src_ds.RasterXSize, src_ds.RasterYSize, data)
        dst_band.FlushCache()

        gdal.SieveFilter(
            srcBand=src_band, maskBand=None, dstBand=dst_band,
            threshold=SIEVE_THRESHOLD, connectedness=SIEVE_CONNECTIVITY,
        )

        dst_band.FlushCache()
        dst_ds = src_ds = None

        log.info(f"  [sieve] threshold={SIEVE_THRESHOLD}px, "
                 f"connectivity={SIEVE_CONNECTIVITY} -> {dst_path.name}")
        return True

    except Exception as e:
        log.warning(f"  [sieve] Failed for {src_path.name}: {e}")
        if dst_path.exists():
            dst_path.unlink()
        return False


# ══════════════════════════════════════════════════════════════════════
# PER-DISTRICT PIPELINE
# ══════════════════════════════════════════════════════════════════════

def process_district(district: str) -> Optional[str]:
    """
    Full workflow for one district:
      1. Download agri_clipped.tif from S3
      2. For each threshold in THRESHOLDS:
           a. Step 5  -> binary class TIF
           b. Step 6  -> area .csv + .json
           c. Sieve   -> _sieved.tif
           d. Step 6  -> sieved area .csv + .json
      3. Upload new threshold_* folders to S3
      4. Clean up local files

    Returns None on success, error label string on failure.
    """
    run_name = f"{district}_{CROP}_{PERIOD}"
    label    = f"{district}/{CROP}/{PERIOD}"
    t_start  = time.time()

    log.info("=" * 70)
    log.info(f"  District  : {district}")
    log.info(f"  Crop      : {CROP}  |  Period: {PERIOD}")
    log.info(f"  Thresholds: {THRESHOLDS}")
    log.info("=" * 70)

    # ── Local paths ───────────────────────────────────────────────────
    ensemble_dir = LOCAL_WORK_DIR / district / "ensemble"
    ensemble_dir.mkdir(parents=True, exist_ok=True)
    clipped_tif  = ensemble_dir / f"{run_name}_agri_clipped.tif"

    # ── 1. Download agri_clipped.tif ─────────────────────────────────
    agri_clipped_s3_key = (
        f"{S3_PREFIX}/{district}/prediction/"
        f"{CROP}_{PERIOD}_output/ensemble/{run_name}_agri_clipped.tif"
    )
    if clipped_tif.exists():
        log.info(f"  [download] Already local: {clipped_tif.name}")
    else:
        try:
            download_from_s3(agri_clipped_s3_key, clipped_tif)
        except Exception as e:
            log.error(f"[FAIL] Could not download agri_clipped.tif for {district}: {e}")
            return label

    # ── 2. Per-threshold steps ────────────────────────────────────────
    new_thr_dirs = []   # collected for S3 upload

    for t in THRESHOLDS:
        thr_str  = str(t).replace(".", "_")          # 0.5  -> "0_5"
        thr_dir  = ensemble_dir / f"threshold_{t}"   # threshold_0.5
        thr_dir.mkdir(parents=True, exist_ok=True)
        new_thr_dirs.append(thr_dir)

        thr_tif   = thr_dir / f"{run_name}_{thr_str}.tif"
        area_csv  = thr_dir / f"{run_name}_{thr_str}.csv"
        area_json = thr_dir / f"{run_name}_{thr_str}.json"

        log.info(f"  ── Threshold {t} ──────────────────────────────")

        # Step 5: threshold
        try:
            apply_threshold(clipped_tif, thr_tif, t)
        except Exception as e:
            log.error(f"[FAIL] Step 5 (threshold {t}) for {district}: {e}")
            return label

        # Step 6: area on raw threshold raster
        try:
            compute_area(thr_tif, area_csv, area_json, t, CROP)
        except Exception as e:
            log.error(f"[FAIL] Step 6 (area, threshold {t}) for {district}: {e}")
            return label

        # Sieve filter (non-fatal)
        sieved_tif  = thr_dir / f"{run_name}_{thr_str}_sieved.tif"
        sieved_csv  = thr_dir / f"{run_name}_{thr_str}_sieved.csv"
        sieved_json = thr_dir / f"{run_name}_{thr_str}_sieved.json"

        sieve_ok = sieve_raster(thr_tif, sieved_tif)
        if sieve_ok:
            try:
                compute_area(sieved_tif, sieved_csv, sieved_json, t, CROP)
            except Exception as e:
                log.warning(f"  [sieve] Area stats on sieved raster failed "
                            f"(threshold {t}): {e}")

    # ── 3. Upload each new threshold folder to S3 ─────────────────────
    ensemble_s3_prefix = (
        f"{S3_PREFIX}/{district}/prediction/"
        f"{CROP}_{PERIOD}_output/ensemble"
    )
    for thr_dir in new_thr_dirs:
        s3_thr_prefix = f"{ensemble_s3_prefix}/{thr_dir.name}"
        try:
            upload_folder_to_s3(thr_dir, s3_thr_prefix)
        except Exception as e:
            log.error(f"[FAIL] S3 upload of {thr_dir.name} for {district}: {e}")
            return label

    # ── 4. Clean up local files ───────────────────────────────────────
    local_district_dir = LOCAL_WORK_DIR / district
    shutil.rmtree(local_district_dir, ignore_errors=True)
    log.info(f"  [cleanup] Removed local dir: {local_district_dir}")

    elapsed = time.time() - t_start
    log.info(f"  Done: {district} in {elapsed:.1f}s")
    return None


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════

def main():
    LOCAL_WORK_DIR.mkdir(parents=True, exist_ok=True)

    log.info("=" * 70)
    log.info("  apply_extra_thresholds.py")
    log.info(f"  Districts  : {DISTRICTS}")
    log.info(f"  Thresholds : {THRESHOLDS}")
    log.info(f"  Parallel   : {PARALLEL_DISTRICTS}")
    log.info(f"  S3 bucket  : {S3_BUCKET}")
    log.info(f"  S3 prefix  : {S3_PREFIX}")
    log.info(f"  Work dir   : {LOCAL_WORK_DIR}")
    log.info("=" * 70)

    failed = []
    with ThreadPoolExecutor(max_workers=PARALLEL_DISTRICTS) as pool:
        futures = {pool.submit(process_district, d): d for d in DISTRICTS}
        for fut in as_completed(futures):
            district = futures[fut]
            try:
                result = fut.result()
            except Exception as exc:
                log.error(f"[FAIL] Unexpected error for {district}: {exc}")
                failed.append(district)
                continue
            if result is not None:
                failed.append(result)

    ok = len(DISTRICTS) - len(failed)
    log.info("=" * 70)
    log.info(f"Finished: {ok}/{len(DISTRICTS)} district(s) successful.")
    if failed:
        log.error(f"Failed: {failed}")
        sys.exit(1)
    log.info("All done.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
bund_aggregation_pipeline.py
============================
Complete pipeline for bund-level crop / non-crop aggregation.

Overview
--------
For every district the pipeline:

  1. Constructs the deterministic ensemble_prefix from config:
       {CLASSIFICATION_PREFIX}/{district}/prediction/
           {CROP}_{PERIOD}_output[_{RUN_TAG}]/ensemble/

  2. Discovers which threshold_* sub-folders actually exist inside that
     ensemble path on S3 (no hardcoded list — uses whatever was produced
     by the classification pipeline).

  3. Downloads the bunds shapefile for the district from S3.

  4. For each discovered threshold_* folder:
       a. Locates the NON-SIEVED classification raster inside it
          (file directly in the folder, .tif, no "_sieved" / "agri_clipped"
          / "mosaic" in the name).
       b. Computes "before" area statistics from that raster.
       c. Rasterises bund polygon IDs onto the raster grid (done once per
          threshold, reused for all bund filter thresholds below).
       d. For each bund filter threshold in BUND_FILTER_THRESHOLDS:
            - Aggregates: bunds with > X% crop pixels → fully crop;
                          bunds with <= X% crop pixels → fully non-crop.
            - Writes the output GeoTIFF.
            - Computes "after" area statistics.
            - Writes a JSON with before / after / delta areas.
            - Uploads both files to S3 INSIDE that threshold folder.

  5. Cleans up the local workspace.

S3 input paths  (auto-discovered, not hardcoded)
-------------------------------------------------
Ensemble directory (built from config):
  {CLASSIFICATION_PREFIX}/{district}/prediction/
    {CROP}_{PERIOD}_output[_{RUN_TAG}]/ensemble/
      threshold_0.6/
        {district}_{CROP}_{PERIOD}_0_6.tif          <- used as input (non-sieved)
        {district}_{CROP}_{PERIOD}_0_6_sieved.tif   <- ignored
        ...
      threshold_0.65/  ...
      threshold_0.7/   ...

Bunds shapefiles:
  {BUNDS_PREFIX}/{district}/
    *.shp  *.dbf  *.shx  *.prj  ...

S3 output paths  (stored INSIDE each existing threshold folder)
---------------------------------------------------------------
  .../ensemble/threshold_{x}/
    bund_aggregation/
      bund_filter_30pct/
        {stem}_bund_30pct.tif
        {stem}_bund_30pct_area_stats.json
      bund_filter_40pct/
        ...
      bund_filter_50pct/
        ...

Usage
-----
  python3 bund_aggregation_pipeline.py

Edit the configuration blocks below to change districts, periods, or thresholds.

Requires
--------
  boto3  botocore  geopandas  numpy  rasterio  shapely
"""

import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import rasterio

sys.path.insert(0, str(Path(__file__).parent))
import bund_aggregation_helpers as bh


# ======================================================================
# S3 CONFIGURATION
# ======================================================================

S3_ENDPOINT   = "https://s3.object.webwerksvmx.com"
S3_BUCKET     = "vaassarlabs"
S3_ACCESS_KEY = os.environ.get("S3_ACCESS_KEY", "K-B1UOFELh9FPLDWWNxvv911xvZDwHEI")
S3_SECRET_KEY = os.environ.get("S3_SECRET_KEY", "fEYnYAMZywE7TQq6ePr6XEWimuf9l5Hj")

# Root prefix where per-district classification outputs live
CLASSIFICATION_PREFIX = "Embeddings_testing/Embeddings_12102026/District"

# Root prefix where per-district bunds shapefiles are stored:
#   {BUNDS_PREFIX}/{district}/*.shp  (+ .dbf / .shx / .prj ...)
BUNDS_PREFIX = "Embeddings_testing/district_wise_all_bunds"


# ======================================================================
# JOB CONFIGURATION  -- edit here
# ======================================================================

# Districts to process
DISTRICTS = ["Amravati"]

# Crop label and time period -- must match what was used in the
# classification pipeline (they form the prediction output folder name).
CROP   = "Soybean"
PERIOD = "2026-06_2026-10"

# Optional run-tag appended to the output folder name.
# Set to "" if the classification pipeline was run without a run_tag.
# e.g. "GT_2025", "GT_2026", or ""
RUN_TAG = "Using_NDVI_GT_2026"

# Bund-level filter thresholds:
#   "what fraction of the agri (non-nodata) pixels inside a bund must be
#    crop for the entire bund to be reclassified as crop?"
BUND_FILTER_THRESHOLDS = [0.30, 0.35, 0.40, 0.45, 0.50]

# How many districts to process in parallel
PARALLEL_DISTRICTS = 2

# Local workspace for temporary downloads and intermediates
LOCAL_WORK_DIR = Path("/tmp/bund_aggregation")


# ======================================================================
# PATH HELPERS
# ======================================================================

def _ensemble_prefix(district: str) -> str:
    """
    Return the S3 prefix of the ensemble/ directory for a district.

    Built deterministically from config as:
        {CLASSIFICATION_PREFIX}/{district}/prediction/
            {CROP}_{PERIOD}_output[_{RUN_TAG}]/ensemble
    """
    tag = f"_{RUN_TAG}" if RUN_TAG else ""
    return (
        f"{CLASSIFICATION_PREFIX}/{district}/prediction/"
        f"{CROP}_{PERIOD}_output{tag}/ensemble"
    )


def _bunds_s3_prefix(district: str) -> str:
    """S3 prefix that contains all bunds shapefile components for a district."""
    return f"{BUNDS_PREFIX}/{district}/"


def _thr_str(thr_val: float) -> str:
    """0.6 -> '0_6',  0.65 -> '0_65',  0.70 -> '0_7'."""
    return str(thr_val).replace(".", "_")


def _expected_stem(district: str, thr_val: float) -> str:
    """
    Build the exact filename prefix the non-sieved classification TIF must
    start with, e.g. ``"Jalna_Soybean_2026-06_2026-09_0_6"``.

    Used by find_nonsieved_raster_key() to reject TIFs from a different
    crop/period that may be present in the same threshold folder.
    """
    return f"{district}_{CROP}_{PERIOD}_{_thr_str(thr_val)}"


def _bund_output_s3_prefix(threshold_prefix: str, bund_frac: float) -> str:
    """
    S3 prefix for the bund aggregation outputs of one filter threshold.
    Stored INSIDE the existing threshold folder:

        {threshold_prefix}/bund_aggregation/bund_filter_{X}pct/
    """
    filter_str = f"{int(bund_frac * 100)}pct"
    return f"{threshold_prefix}/bund_aggregation/bund_filter_{filter_str}"


# ======================================================================
# PER-DISTRICT PIPELINE
# ======================================================================

def process_district(district: str, log, *,
                     crop=None, period=None, run_tag=None,
                     bund_filter_thresholds=None,
                     classification_prefix=None,
                     bunds_prefix=None,
                     s3_bucket=None, s3_endpoint=None,
                     s3_access_key=None, s3_secret_key=None) -> Optional[str]:
    """
    Run the full bund aggregation workflow for one district.

    All config values default to module-level globals so standalone runs
    (python3 bund_aggregation_pipeline.py) continue to work unchanged.
    When called from a parallel orchestrator, pass explicit keyword args to
    avoid race conditions on module globals between threads.

    - Discovers threshold_* folders dynamically from the ensemble prefix.
    - Uses only the non-sieved classification raster from each folder.
    - Stores all results inside each existing threshold folder on S3
      under bund_aggregation/bund_filter_{X}pct/.

    Returns None on full success, or the district name if any step failed.
    Partial failures are logged but do not abort other combinations.
    """
    # Resolve effective config — explicit args win over module globals
    _crop         = crop                  or CROP
    _period       = period                or PERIOD
    _run_tag      = run_tag               if run_tag is not None else RUN_TAG
    _bund_thrs    = bund_filter_thresholds or BUND_FILTER_THRESHOLDS
    _cls_prefix   = classification_prefix or CLASSIFICATION_PREFIX
    _bunds_prefix = bunds_prefix          or BUNDS_PREFIX
    _bucket       = s3_bucket             or S3_BUCKET
    _endpoint     = s3_endpoint           or S3_ENDPOINT
    _access_key   = s3_access_key         or S3_ACCESS_KEY
    _secret_key   = s3_secret_key         or S3_SECRET_KEY

    t_start  = time.time()
    work_dir = LOCAL_WORK_DIR / district
    work_dir.mkdir(parents=True, exist_ok=True)

    log.info("=" * 70)
    log.info(f"  District            : {district}")
    log.info(f"  Crop / Period       : {_crop} / {_period}")
    log.info(f"  Run tag             : {_run_tag or '(none)'}")
    log.info(f"  Bund filter pcts    : {[int(b * 100) for b in _bund_thrs]}%")
    log.info("=" * 70)

    s3 = bh.make_s3_client(_endpoint, _access_key, _secret_key)

    tag        = f"_{_run_tag}" if _run_tag else ""
    ens_prefix = (f"{_cls_prefix}/{district}/prediction/"
                  f"{_crop}_{_period}_output{tag}/ensemble")
    any_failure = False

    # -- Step 1: discover threshold_* folders inside the ensemble prefix -------
    log.info(f"[discover] Listing s3://{_bucket}/{ens_prefix}/threshold_*/")
    thr_folders = bh.discover_threshold_folders(s3, _bucket, ens_prefix, log)

    if not thr_folders:
        log.error(
            f"[FAIL] No threshold_* folders found for {district}. "
            f"Check CROP / PERIOD / RUN_TAG config or verify the S3 path:\n"
            f"       s3://{_bucket}/{ens_prefix}/"
        )
        return district

    # -- Step 2: download bunds shapefile -------------------------------------
    bunds_local_dir = work_dir / "bunds"
    bunds_local_dir.mkdir(parents=True, exist_ok=True)
    district_bunds_prefix = f"{_bunds_prefix}/{district}/"

    log.info(f"[bunds] Downloading from s3://{_bucket}/{district_bunds_prefix}")
    try:
        shp_path = bh.download_shapefile_from_s3(
            s3, _bucket, district_bunds_prefix, bunds_local_dir, log)
    except Exception as e:
        log.error(f"[FAIL] Bunds download failed for {district}: {e}")
        return district

    if shp_path is None:
        log.error(f"[FAIL] No .shp, .gpkg, or .zip (containing .shp) found at s3://{_bucket}/{district_bunds_prefix}")
        return district

    # -- Step 3: iterate over discovered threshold folders --------------------
    for thr_s3_prefix, thr_val in thr_folders:
        thr_label = f"{district}/threshold_{thr_val}"
        log.info(f"-- {thr_label} " + "-" * 40)

        # a) Find the non-sieved .tif directly inside this threshold folder
        expected_stem = f"{district}_{_crop}_{_period}_{_thr_str(thr_val)}"
        input_key = bh.find_nonsieved_raster_key(
            s3, _bucket, thr_s3_prefix, expected_stem, log)
        if input_key is None:
            log.warning(f"  [skip] No non-sieved .tif found in {thr_s3_prefix}")
            continue

        # b) Download the classification raster locally
        class_tif_local = work_dir / f"class_{_thr_str(thr_val)}.tif"
        try:
            bh.download_from_s3(s3, _bucket, input_key, class_tif_local, log)
        except Exception as e:
            log.error(f"[FAIL] Download failed for {thr_label}: {e}")
            any_failure = True
            continue

        # Output stem comes directly from the input raster filename
        # e.g. "Akola_Soybean_2026-06_2026-09_0_6"
        stem = Path(input_key).stem

        # c) Read raster CRS (needed to reproject bunds)
        with rasterio.open(class_tif_local) as src:
            raster_crs = src.crs

        # d) Load and reproject bunds to match the raster CRS
        try:
            gdf = bh.load_and_reproject_bunds(shp_path, raster_crs, log)
        except Exception as e:
            log.error(f"[FAIL] Bunds loading failed for {thr_label}: {e}")
            any_failure = True
            if class_tif_local.exists():
                class_tif_local.unlink()
            continue

        if gdf.empty:
            log.warning(f"  [skip] No valid bund geometries for {district}")
            if class_tif_local.exists():
                class_tif_local.unlink()
            continue

        # e) Rasterise bund IDs -- done once, reused for all bund filter pcts
        try:
            bund_arr = bh.rasterize_bund_ids(gdf, class_tif_local, log)
        except Exception as e:
            log.error(f"[FAIL] Bund rasterisation failed for {thr_label}: {e}")
            any_failure = True
            if class_tif_local.exists():
                class_tif_local.unlink()
            continue

        # Read class array once (shared across all bund filter thresholds)
        with rasterio.open(class_tif_local) as src:
            class_arr = src.read(1)

        # f) Before area stats — restricted to bund pixels only
        #    (matches the clipped output so before/after are directly comparable)
        log.info("  [area] Computing BEFORE area stats (bund pixels only) ...")
        try:
            stats_before = bh.area_stats_bund_masked(
                class_arr, bund_arr, class_tif_local)
            log.info(
                f"  [area] Before -- "
                f"crop={stats_before.get(bh.OUT_CROP, {}).get('area_ha', 0):.1f} ha  "
                f"non-crop={stats_before.get(bh.OUT_NONCROP, {}).get('area_ha', 0):.1f} ha"
            )
        except Exception as e:
            log.error(f"[FAIL] Before-area stats failed for {thr_label}: {e}")
            any_failure = True
            if class_tif_local.exists():
                class_tif_local.unlink()
            continue

        # -- Step 4: apply each bund filter threshold -------------------------
        for bund_frac in _bund_thrs:
            filter_pct   = int(bund_frac * 100)
            filter_label = f"{thr_label}/bund={filter_pct}%"
            log.info(f"  -- Bund filter {filter_pct}% " + "-" * 30)

            # i) Aggregate bunds
            try:
                out_arr, _ = bh.apply_bund_aggregation_vectorized(
                    class_arr, bund_arr, bund_frac, log)
            except Exception as e:
                log.error(f"[FAIL] Bund aggregation failed for {filter_label}: {e}")
                any_failure = True
                continue

            # ii) Write output raster to local dir
            out_dir  = (work_dir
                        / f"thr_{_thr_str(thr_val)}"
                        / f"bund_{filter_pct}pct")
            out_dir.mkdir(parents=True, exist_ok=True)
            out_tif  = out_dir / f"{stem}_bund_{filter_pct}pct.tif"
            out_json = out_dir / f"{stem}_bund_{filter_pct}pct_area_stats.json"

            try:
                bh.write_classified_raster(out_arr, class_tif_local, out_tif, log)
            except Exception as e:
                log.error(f"[FAIL] Write raster failed for {filter_label}: {e}")
                any_failure = True
                continue

            # iii) After area stats
            try:
                stats_after = bh.area_stats_from_raster(out_tif)
                before_crop = stats_before.get(bh.OUT_CROP, {}).get("area_ha", 0)
                after_crop  = stats_after.get(bh.OUT_CROP,  {}).get("area_ha", 0)
                log.info(
                    f"  [area] After  -- crop={after_crop:.1f} ha  "
                    f"(delta {after_crop - before_crop:+.1f} ha)"
                )
            except Exception as e:
                log.error(f"[FAIL] After-area stats failed for {filter_label}: {e}")
                any_failure = True
                continue

            # iv) Build and write area-stats JSON
            s3_out_prefix = _bund_output_s3_prefix(thr_s3_prefix, bund_frac)
            s3_out_tif    = f"{s3_out_prefix}/{out_tif.name}"

            stats_payload = bh.build_area_stats(
                district         = district,
                crop             = _crop,
                period           = _period,
                raster_threshold = thr_val,
                bund_filter_pct  = bund_frac,
                stats_before     = stats_before,
                stats_after      = stats_after,
                input_s3_key     = input_key,
                output_s3_key    = s3_out_tif,
            )
            try:
                with open(out_json, "w") as f:
                    json.dump(stats_payload, f, indent=2)
                log.info(f"  [json] Written: {out_json.name}")
            except Exception as e:
                log.error(f"[FAIL] JSON write failed for {filter_label}: {e}")
                any_failure = True
                continue

            # v) Upload TIF + JSON into the existing threshold folder on S3
            try:
                n = bh.upload_folder_to_s3(
                    s3, _bucket, out_dir, s3_out_prefix, log)
                log.info(f"  [S3] {n} file(s) uploaded to {s3_out_prefix}/")
            except Exception as e:
                log.error(f"[FAIL] S3 upload failed for {filter_label}: {e}")
                any_failure = True
                continue

        # Free the downloaded raster after all filter variants for this threshold
        if class_tif_local.exists():
            class_tif_local.unlink()
            log.info(f"  [cleanup] Removed local raster: {class_tif_local.name}")

    # -- Final cleanup ---------------------------------------------------------
    shutil.rmtree(work_dir, ignore_errors=True)
    log.info(f"[cleanup] Removed local work dir: {work_dir}")

    elapsed = time.time() - t_start
    status  = "FAILED (partial)" if any_failure else "OK"
    log.info(f"[{status}] {district} finished in {elapsed:.1f}s")
    return district if any_failure else None


# ======================================================================
# MAIN
# ======================================================================

def main():
    LOCAL_WORK_DIR.mkdir(parents=True, exist_ok=True)
    log = bh.setup_logger(LOCAL_WORK_DIR / "logs")

    log.info("=" * 70)
    log.info("  Bund Aggregation Pipeline")
    log.info(f"  Districts             : {DISTRICTS}")
    log.info(f"  Crop / Period         : {CROP} / {PERIOD}")
    log.info(f"  Run tag               : {RUN_TAG or '(none)'}")
    log.info(f"  Bund filter pcts      : {[int(b * 100) for b in BUND_FILTER_THRESHOLDS]}%")
    log.info(f"  Input raster          : non-sieved only")
    log.info(f"  Threshold folders     : auto-discovered from ensemble/ on S3")
    log.info(f"  Parallel districts    : {PARALLEL_DISTRICTS}")
    log.info(f"  S3 bucket             : {S3_BUCKET}")
    log.info(f"  Classification prefix : {CLASSIFICATION_PREFIX}")
    log.info(f"  Bunds prefix          : {BUNDS_PREFIX}")
    log.info(f"  Output location       : inside each threshold_* folder on S3")
    log.info(f"  Local work dir        : {LOCAL_WORK_DIR}")
    log.info("=" * 70)

    failed = []

    with ThreadPoolExecutor(max_workers=PARALLEL_DISTRICTS) as pool:
        futures = {pool.submit(process_district, d, log): d for d in DISTRICTS}
        for fut in as_completed(futures):
            district = futures[fut]
            try:
                result = fut.result()
            except Exception as exc:
                log.error(f"[FAIL] Unexpected exception for {district}: {exc}")
                failed.append(district)
                continue
            if result is not None:
                failed.append(result)

    ok = len(DISTRICTS) - len(failed)
    log.info("=" * 70)
    log.info(f"Finished: {ok}/{len(DISTRICTS)} district(s) fully successful.")
    if failed:
        log.error(f"Districts with failures: {failed}")
        sys.exit(1)
    log.info("All done.")


if __name__ == "__main__":
    main()

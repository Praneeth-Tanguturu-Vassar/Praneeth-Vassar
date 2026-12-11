#!/usr/bin/env python3
"""
run_classification_pipeline.py
================================
Orchestrator for crop classification – multiple districts, parallel jobs.

Modes per job
-------------
  "training"   -> Step 1 (train) then Steps 2-6 (predict) in sequence.
                  Provide gt_mask_tif; training_model_dir is derived automatically.
                  Models saved to:
                    output_base/{district}/training/{crop}_{period}_models/
                  Prediction output saved to:
                    output_base/{district}/prediction/{crop}_{period}_output/
                  Both uploaded to S3 under {S3_PREFIX}/{district}/

  "prediction" -> Steps 2-6 only (inference → mosaic → agri-clip → threshold → area).
                  Requires training_model_dir pointing to an existing models folder.
                  Steps 5-6 repeat for every value in THRESHOLDS.
                  Output mirrored to S3 in the same folder structure.

Folder structure produced
-------------------------
  output_base/
    {district}/
      agri_mask/
        {district}_agri_mask.tif              <- clipped from MH_AGRI_MASK using shp_path
      training/
        {crop}_{period}_models/
          model_rf.joblib
          model_xgb.joblib
          model_ensemble.joblib
          train_meta.joblib
          metrics.json
          training_info_{crop}_{period}.json
      prediction/
        {crop}_{period}_output/
          ensemble/
            chips/                              <- step 2: per-chip probability TIFs
            {district}_{crop}_{period}_mosaic.tif
            {district}_{crop}_{period}_agri_clipped.tif
            threshold_0.3/
              {district}_{crop}_0_3_{period}.tif
              {district}_{crop}_0_3_{period}.json
              {district}_{crop}_0_3_{period}_confusion_matrix.json  (if gt_mask_tif provided)
            threshold_0.5/
              ...
            threshold_0.7/
              ...
    logs/
      classification_{date}_{IST_time}.log

S3 structure (mirrors local)
----------------------------
  Training:
    {S3_PREFIX}/{district}/training/{crop}_{period}_models/
      model_rf.joblib  model_xgb.joblib  model_ensemble.joblib
      train_meta.joblib  metrics.json  training_info_*.json

  Prediction:
    {S3_PREFIX}/{district}/prediction/{crop}_{period}_output/
    ensemble/
      chips/...
      threshold_0.3/...
      threshold_0.5/...
      threshold_0.7/...

How to run
----------
  python3 run_classification_pipeline.py

Requires: boto3 geopandas numpy rasterio scikit-learn xgboost joblib tqdm
"""

import datetime as _dt
import json
import logging
import os
import shutil
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import boto3
from botocore.client import Config as BotoCfg
from boto3.s3.transfer import TransferConfig

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "Bund_Aggregation"))
import Crop_Classification as cc          # noqa: E402
import bund_aggregation_pipeline as bap   # noqa: E402


# ══════════════════════════════════════════════════════════════════════
# S3 CONFIG
# ══════════════════════════════════════════════════════════════════════

S3_ENDPOINT   = "https://s3.object.webwerksvmx.com"
S3_BUCKET     = "vaassarlabs"
S3_PREFIX     = "Embeddings_testing/Embeddings_12102026/District"
S3_ACCESS_KEY = os.environ.get("S3_ACCESS_KEY", "K-B1UOFELh9FPLDWWNxvv911xvZDwHEI")
S3_SECRET_KEY = os.environ.get("S3_SECRET_KEY", "fEYnYAMZywE7TQq6ePr6XEWimuf9l5Hj")

# S3 prefix where embeddings zips are stored (from run_embeddings_pipeline.py)
EMB_S3_PREFIX = "Embeddings_testing/Embeddings_12102026/District"

# ══════════════════════════════════════════════════════════════════════
# PARALLEL JOBS  – how many district/mode jobs run concurrently
# ══════════════════════════════════════════════════════════════════════
PARALLEL_JOBS = 2

# ══════════════════════════════════════════════════════════════════════
# THRESHOLDS  – each value produces a separate threshold_X/ subfolder
#               in prediction mode (steps 5 + 6 run once per value)
# ══════════════════════════════════════════════════════════════════════
THRESHOLDS = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75]

# ══════════════════════════════════════════════════════════════════════
# BUND AGGREGATION CONFIG
# ══════════════════════════════════════════════════════════════════════
BUND_FILTER_THRESHOLDS = [0.30, 0.35, 0.40, 0.45, 0.50]
BUNDS_PREFIX           = "Embeddings_testing/district_wise_all_bunds"

# ══════════════════════════════════════════════════════════════════════
# BASE CONFIG  – shared classification settings; any key can be
#                overridden inside a DISTRICT_JOBS entry.
# ══════════════════════════════════════════════════════════════════════

BASE_CONFIG = dict(
    # Maharashtra-wide agri mask – clipped per district at run time
    MH_AGRI_MASK         = "/home/jovyan/data/deployment/MH_Agri.tif",

    CROP_CLASS_VALUE     = 2,
    NON_CROP_CLASS_VALUE = 1,
    TRAIN_MODELS         = ("rf", "xgb", "ensemble"),
    INFER_MODEL          = "ensemble",
    BATCH_SIZE           = 10_000,
    MAX_PIXELS_PER_TILE  = 10_000,
    MAX_TOTAL_PIXELS     = 400_000,
    TEST_SIZE            = 0.2,
    MERGE_MODE           = "max",
    AGRI_KEEP_VALUE      = 1,
    CLIP_RESAMPLING      = "bilinear",
    AREA_CRS             = "EPSG:32644",
    WINDOW_SIZE          = 2048,
    OVERWRITE            = False,

    # Sieve filter – removes isolated patches smaller than SIEVE_THRESHOLD pixels
    # from the binary threshold raster.  Applied after step 5 per threshold.
    SIEVE_THRESHOLD   = 100,   # minimum patch area in pixels to keep
    SIEVE_CONNECTIVITY = 4,    # pixel connectivity: 4 (edge) or 8 (edge+corner)
)

# ══════════════════════════════════════════════════════════════════════
# DISTRICT JOBS
#
# Required keys per job (all modes):
#   mode             – "training" or "prediction"
#   district         – district name (must match the shapefile column value)
#   crop_name        – e.g. "Cotton"
#   embeddings_zip   – path to the .zip from run_embeddings_pipeline.py
#   output_base      – root output dir; all outputs go under output_base/district/
#   shp_path         – path to district shapefile (.shp / .gpkg / .geojson)
#   district_column  – column in shapefile holding the district name
#
# training mode keys:
#   gt_mask_tif        – ground-truth label raster (required for training)
#                        after training, prediction runs automatically using
#                        the just-trained models — no training_model_dir needed.
#
# prediction-only mode keys:
#   training_model_dir – path to the {crop}_{period}_models/ folder
#                        produced by an earlier training job (required when
#                        mode="prediction" to skip training and go straight
#                        to inference)
#
# The agri mask is clipped automatically from BASE_CONFIG["MH_AGRI_MASK"]
# using shp_path + district_column and saved to:
#   output_base/{district}/agri_mask/{district}_agri_mask.tif
#
# Optional:
#   emb_district     – base district name used ONLY for embeddings zip
#                      lookup (S3 key + zip filename) and shapefile/agri-
#                      mask clipping. Output files are still stored under
#                      `district`. Use when the output folder name differs
#                      from the shapefile district name, e.g.:
#                        district     = "Jalna_UUIC"
#                        emb_district = "Jalna"
#                      → embeddings fetched from Emb/Jalna_Emb_*.zip
#                        prediction stored under output_base/Jalna_UUIC/
#
#   Any BASE_CONFIG key can also be added to override it for that job.
# ══════════════════════════════════════════════════════════════════════

DISTRICT_JOBS = [
    dict(
        # Embeddings
        emb_district    = "Parbhani",
        district        = "Parbhani_UUIC",
        shp_path        = "/home/jovyan/data/deployment/MH_District_shape_files/Parbhani.shp",
        district_column = "dtname",
        start_month     = "2024-05",
        n_months        = 7,
        # Classification
        mode            = "training",
        crop_name       = "Soybean",
        run_tag         = "Using_NDVI_GT_2024_25112026",
        gt_mask_tif     = "/home/jovyan/data/deployment/cropClassification/NDVI_GT_Mask/Parbhani_NDVI_Soybean_2024_May15_2024_Jan31_2025_Sieved_clusters_25112026.tif",
    ),

    dict(
        # Embeddings
        district        = "Parbhani",
        shp_path        = "/home/jovyan/data/deployment/MH_District_shape_files/Parbhani.shp",
        district_column = "dtname",
        start_month     = "2024-05",
        n_months        = 7,
        # Classification
        mode            = "training",
        crop_name       = "Soybean",
        run_tag         = "Using_NDVI_GT_2024_UUIC",
        gt_mask_tif     = "/home/jovyan/data/deployment/cropClassification/NDVI_GT_Mask/Parbhani_NDVI_Soybean_2024_May15_2024_Jan31_2025_Sieved_clusters.tif",
    )
]


# ══════════════════════════════════════════════════════════════════════
# LOGGING
# ══════════════════════════════════════════════════════════════════════

def _ist_now() -> str:
    """Current time in IST (UTC+5:30) as YYYYMMDD_HHMMSS."""
    ist = _dt.timezone(_dt.timedelta(hours=5, minutes=30))
    return _dt.datetime.now(ist).strftime("%Y%m%d_%H%M%S")


def setup_logger(output_base: str) -> logging.Logger:
    """Create output_base/logs/ and return a logger writing to classification_<IST>.log."""
    log_dir = Path(output_base) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"classification_{_ist_now()}.log"
    logger = logging.getLogger("classification_pipeline")
    logger.setLevel(logging.INFO)
    logger.propagate = False   # prevent duplicate lines via root logger
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s",
                                datefmt="%Y-%m-%d %H:%M:%S")
        fh = logging.FileHandler(log_file)
        fh.setFormatter(fmt)
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(sh)
    logger.info(f"Log file: {log_file}")
    return logger



# ── S3 client ────────────────────────────────────────────────────────

def _make_s3_client():
    """Return a boto3 S3 client configured for the project endpoint."""
    return boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT,
        aws_access_key_id=S3_ACCESS_KEY,
        aws_secret_access_key=S3_SECRET_KEY,
        config=BotoCfg(signature_version="s3v4"),
    )


# Helper functions
def _extract_period_tag(zip_path: str) -> str:
    """Parse period tag from zip name.
    'Parbhani_Emb_2026-06_2026-10.zip'  ->  '2026-06_2026-10'
    """
    stem = Path(zip_path).stem
    if "_Emb_" in stem:
        return stem.split("_Emb_", 1)[1]
    parts = stem.split("_")
    return f"{parts[-2]}_{parts[-1]}"


def resolve_embeddings_dir(zip_path_str: str, district: str,
                           logger: logging.Logger) -> Path:
    """Locate, download-if-missing, extract, and return the embeddings directory.

    1. If the local zip does not exist, downloads it from S3:
         s3://{S3_BUCKET}/{EMB_S3_PREFIX}/{district}/Emb/<zip_name>
    2. Extracts the zip into a sibling folder (same name, no extension).
    3. Deletes the local zip to free disk space.
    """
    zip_path = Path(zip_path_str)
    unzip_dir = zip_path.parent / zip_path.stem

    # ── Already extracted, nothing to do ─────────────────────────────
    if unzip_dir.exists():
        logger.info(f"[zip] Already extracted: {unzip_dir}")
        return unzip_dir

    # ── Download from S3 if zip is missing locally ────────────────────
    if not zip_path.exists():
        s3_key = f"{EMB_S3_PREFIX}/{district}/Emb/{zip_path.name}"
        logger.info(f"[zip] Not found locally; downloading from "
                    f"s3://{S3_BUCKET}/{s3_key} ...")
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        s3 = _make_s3_client()
        try:
            tc = TransferConfig(multipart_threshold=50 * 1024 * 1024,
                                multipart_chunksize=50 * 1024 * 1024)
            s3.download_file(S3_BUCKET, s3_key, str(zip_path), Config=tc)
            logger.info(f"[zip] Downloaded -> {zip_path}")
        except Exception as e:
            raise FileNotFoundError(
                f"Embeddings zip not found locally and S3 download failed: "
                f"s3://{S3_BUCKET}/{s3_key} — {e}"
            )

    # ── Extract ───────────────────────────────────────────────────────
    logger.info(f"[zip] Extracting {zip_path.name} ...")
    unzip_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(unzip_dir)
    logger.info(f"[zip] Extracted -> {unzip_dir}")

    # ── Remove quality tiles (_q.tif) – not used in training/prediction ──
    q_files = list(unzip_dir.rglob("*_q.tif"))
    for f in q_files:
        f.unlink()
    logger.info(f"[zip] Removed {len(q_files)} quality tile(s) (_q.tif)")

    # ── Delete zip to free local disk space ───────────────────────────
    zip_path.unlink()
    logger.info(f"[zip] Deleted local zip: {zip_path.name}")

    return unzip_dir


def resolve_training_models_dir(model_dir_str: str, district: str,
                                logger: logging.Logger) -> Path:
    """Ensure training models exist locally, downloading from S3 if needed.

    Checks whether model_dir_str contains model_ensemble.joblib.
    If the directory is missing or incomplete, downloads every file from:
      s3://{S3_BUCKET}/{S3_PREFIX}/{district}/training/{models_folder_name}/
    """
    model_dir = Path(model_dir_str)
    sentinel  = model_dir / "model_ensemble.joblib"

    if sentinel.exists():
        logger.info(f"[models] Found locally: {model_dir}")
        return model_dir

    s3_prefix = f"{S3_PREFIX}/{district}/training/{model_dir.name}"
    logger.info(f"[models] Not found locally; downloading from "
                f"s3://{S3_BUCKET}/{s3_prefix}/ ...")

    model_dir.mkdir(parents=True, exist_ok=True)
    s3 = _make_s3_client()
    tc = TransferConfig(multipart_threshold=50 * 1024 * 1024,
                        multipart_chunksize=50 * 1024 * 1024)

    paginator = s3.get_paginator("list_objects_v2")
    files_downloaded = 0
    for page in paginator.paginate(Bucket=S3_BUCKET, Prefix=s3_prefix + "/"):
        for obj in page.get("Contents", []):
            key      = obj["Key"]
            rel_name = key[len(s3_prefix) + 1:]   # strip prefix + leading /
            if not rel_name:
                continue
            local_file = model_dir / rel_name
            local_file.parent.mkdir(parents=True, exist_ok=True)
            logger.info(f"[models] Downloading {rel_name} ...")
            s3.download_file(S3_BUCKET, key, str(local_file), Config=tc)
            files_downloaded += 1

    if files_downloaded == 0:
        raise FileNotFoundError(
            f"No model files found at s3://{S3_BUCKET}/{s3_prefix}/ — "
            f"ensure training has been run and uploaded for {district}."
        )
    if not sentinel.exists():
        raise FileNotFoundError(
            f"Downloaded {files_downloaded} file(s) but model_ensemble.joblib "
            f"is still missing in {model_dir}."
        )

    logger.info(f"[models] Downloaded {files_downloaded} file(s) -> {model_dir}")
    return model_dir


def _clip_agri_mask(mh_agri_tif: str, shp_path: str, district_col: str,
                    district_name: str, out_dir: Path,
                    logger: logging.Logger) -> Path:
    """Clip the Maharashtra-wide agri mask TIF to the district boundary.

    Result is saved to out_dir/{district_name}_agri_mask.tif.
    If that file already exists it is reused without re-clipping.

    Requires: geopandas, rasterio
    """
    import geopandas as gpd
    import rasterio
    from rasterio.mask import mask as rio_mask
    from shapely.geometry import mapping

    out_tif = out_dir / f"{district_name}_agri_mask.tif"
    if out_tif.exists():
        logger.info(f"[agri-clip] Reusing existing: {out_tif}")
        return out_tif

    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"[agri-clip] Clipping {Path(mh_agri_tif).name} -> '{district_name}' ...")

    gdf = gpd.read_file(shp_path)
    matches = gdf[gdf[district_col].str.strip().str.lower() == district_name.strip().lower()]
    if matches.empty:
        avail = sorted(gdf[district_col].dropna().unique().tolist())
        raise ValueError(
            f"District '{district_name}' not found in column '{district_col}' "
            f"of {shp_path}. Available values: {avail}"
        )

    with rasterio.open(mh_agri_tif) as src:
        district_gdf = matches.to_crs(src.crs)
        geoms = [mapping(g) for g in district_gdf.geometry]
        out_image, out_transform = rio_mask(src, geoms, crop=True)
        out_meta = src.meta.copy()
        out_meta.update({
            "height":    out_image.shape[1],
            "width":     out_image.shape[2],
            "transform": out_transform,
        })

    with rasterio.open(out_tif, "w", **out_meta) as dst:
        dst.write(out_image)

    logger.info(f"[agri-clip] Saved -> {out_tif}")
    return out_tif


def _make_cfg(job: dict, emb_dir: Path, period_tag: str,
              agri_mask_path: str) -> SimpleNamespace:
    """Build the SimpleNamespace cfg expected by Crop_Classification step functions."""
    bc = dict(BASE_CONFIG)
    _job_only = {"mode", "district", "crop_name", "embeddings_zip",
                 "output_base", "shp_path", "district_column",
                 "gt_mask_tif", "training_model_dir", "run_tag"}
    for k, v in job.items():
        if k not in _job_only:
            bc[k] = v

    district = job["district"]
    crop     = job["crop_name"]
    run_name = f"{district}_{crop}_{period_tag}"

    return SimpleNamespace(
        emb_dir              = str(emb_dir),
        out_dir              = str(Path(job.get("output_base", ".")) / district),
        agri_mask            = agri_mask_path,
        label_tif            = job.get("gt_mask_tif", ""),
        crop_name            = crop,
        run_name             = run_name,
        crop_class_value     = bc["CROP_CLASS_VALUE"],
        non_crop_class_value = bc["NON_CROP_CLASS_VALUE"],
        train_models         = list(bc["TRAIN_MODELS"]),
        infer_model          = bc["INFER_MODEL"],
        max_pixels_per_tile  = bc["MAX_PIXELS_PER_TILE"],
        max_total_pixels     = bc["MAX_TOTAL_PIXELS"],
        test_size            = bc["TEST_SIZE"],
        batch_size           = bc["BATCH_SIZE"],
        merge_mode           = bc["MERGE_MODE"],
        agri_keep_value      = bc["AGRI_KEEP_VALUE"],
        clip_resampling      = bc["CLIP_RESAMPLING"],
        threshold            = THRESHOLDS[0],
        area_crs             = bc["AREA_CRS"],
        window_size          = bc["WINDOW_SIZE"],
        start_step           = 1,
        end_step             = 6,
        overwrite            = bc["OVERWRITE"],
        nodata_prob          = -1.0,
    )


def _build_training_P(job: dict, period_tag: str) -> dict:
    """Return paths dict for step 1 (training only)."""
    run_tag = job.get("run_tag", "")
    suffix  = f"_{run_tag}" if run_tag else ""
    models_dir = (Path(job.get("output_base", ".")) / job["district"]
                  / "training" / f"{job['crop_name']}_{period_tag}_models{suffix}")
    models_dir.mkdir(parents=True, exist_ok=True)
    return {"train_dir": models_dir}


def _build_prediction_P(job: dict, period_tag: str) -> dict:
    """Return base paths dict for prediction steps 2-4 (thr/area keys added per threshold)."""
    district = job["district"]
    crop     = job["crop_name"]
    run_name = f"{district}_{crop}_{period_tag}"
    run_tag  = job.get("run_tag", "")
    suffix   = f"_{run_tag}" if run_tag else ""
    ensemble_dir = (Path(job.get("output_base", ".")) / district
                    / "prediction" / f"{crop}_{period_tag}_output{suffix}" / "ensemble")
    chips_dir = ensemble_dir / "chips"
    chips_dir.mkdir(parents=True, exist_ok=True)
    return {
        "train_dir":   Path(job["training_model_dir"]),
        "infer_dir":   chips_dir,
        "mosaic_tif":  ensemble_dir / f"{run_name}_mosaic.tif",
        "clipped_tif": ensemble_dir / f"{run_name}_agri_clipped.tif",
    }


def _run_step(cfg, P, step_num: int):
    """Execute a single numbered step from cc.STEPS."""
    for num, _name, fn in cc.STEPS:
        if num == step_num:
            fn(cfg, P)
            return
    raise ValueError(f"Step {step_num} not found in cc.STEPS")


def _save_training_info(models_dir: Path, job: dict, period_tag: str):
    info = {
        "district":   job["district"],
        "crop_name":  job["crop_name"],
        "period":     period_tag,
        "model_dir":  str(models_dir),
        "trained_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "models": {
            k: str(models_dir / f"model_{k}.joblib")
            for k in BASE_CONFIG["TRAIN_MODELS"]
        },
    }
    out = models_dir / f"training_info_{job['crop_name']}_{period_tag}.json"
    with open(out, "w") as f:
        json.dump(info, f, indent=2)


def _upload_folder_to_s3(folder: Path, s3_prefix: str, logger: logging.Logger):
    """Upload every file inside folder to S3, mirroring the local path under s3_prefix."""
    if not S3_ACCESS_KEY or not S3_SECRET_KEY:
        raise RuntimeError("S3 credentials not set. Export S3_ACCESS_KEY and S3_SECRET_KEY.")
    s3 = _make_s3_client()
    tc = TransferConfig(multipart_threshold=50 * 1024 * 1024,
                        multipart_chunksize=50 * 1024 * 1024)
    files = sorted(f for f in folder.rglob("*") if f.is_file())
    logger.info(f"  Uploading {len(files)} file(s) to s3://{S3_BUCKET}/{s3_prefix}/")
    for f in files:
        rel    = f.relative_to(folder)          # path inside the output folder
        s3_key = f"{s3_prefix}/{rel}"
        s3.upload_file(str(f), S3_BUCKET, s3_key, Config=tc)
        logger.info(f"  -> s3://{S3_BUCKET}/{s3_key}")


def _copy_log_to_dir(target_dir: Path, logger: logging.Logger):
    """Flush the file handler and copy the current log file into target_dir/logs/."""
    for h in logger.handlers:
        if isinstance(h, logging.FileHandler):
            h.flush()
            log_src = Path(h.baseFilename)
            if log_src.exists():
                log_dst_dir = target_dir / "logs"
                log_dst_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(str(log_src), str(log_dst_dir / log_src.name))
            break


# Sieve filter

def _sieve_tif(src_path: Path, dst_path: Path,
               threshold: int, connectivity: int,
               logger: logging.Logger) -> bool:
    """Apply GDAL sieve filter to remove small patches from a binary raster.

    Reads *src_path*, writes a sieved copy to *dst_path*, and returns True on
    success.  On failure logs a warning and returns False (non-fatal — the
    original threshold raster is already saved).

    Parameters
    ----------
    src_path     : input binary classification raster (1 band, int/byte)
    dst_path     : output path for the sieved raster
    threshold    : patches with fewer pixels than this are removed
    connectivity : 4 (edge neighbours) or 8 (edge + diagonal neighbours)
    """
    try:
        from osgeo import gdal
        gdal.UseExceptions()
    except ImportError:
        logger.warning("[sieve] osgeo/gdal not available — skipping sieve step.")
        return False

    try:
        src_ds = gdal.Open(str(src_path), gdal.GA_ReadOnly)
        if src_ds is None:
            raise RuntimeError(f"GDAL could not open {src_path}")

        src_band = src_ds.GetRasterBand(1)

        driver = gdal.GetDriverByName("GTiff")
        dst_ds = driver.Create(
            str(dst_path),
            src_ds.RasterXSize,
            src_ds.RasterYSize,
            1,
            src_band.DataType,
            options=["COMPRESS=LZW", "TILED=YES", "BLOCKXSIZE=512", "BLOCKYSIZE=512"],
        )
        dst_ds.SetGeoTransform(src_ds.GetGeoTransform())
        dst_ds.SetProjection(src_ds.GetProjection())
        dst_band = dst_ds.GetRasterBand(1)

        nd = src_band.GetNoDataValue()
        if nd is not None:
            dst_band.SetNoDataValue(nd)

        # Copy raster data into dst, then sieve filter in place on dst_band
        data = src_band.ReadRaster(0, 0, src_ds.RasterXSize, src_ds.RasterYSize)
        dst_band.WriteRaster(0, 0, src_ds.RasterXSize, src_ds.RasterYSize, data)
        dst_band.FlushCache()

        gdal.SieveFilter(
            srcBand        = src_band,
            maskBand       = None,
            dstBand        = dst_band,
            threshold      = threshold,
            connectedness  = connectivity,
        )

        dst_band.FlushCache()
        dst_ds = None
        src_ds = None

        logger.info(f"[sieve] threshold={threshold} px, connectivity={connectivity} "
                    f"-> {dst_path.name}")
        return True

    except Exception as e:
        logger.warning(f"[sieve] Failed for {src_path.name}: {e}")
        if dst_path.exists():
            dst_path.unlink()
        return False


# Confusion Matrix

def _compute_confusion_matrix(thr_tif: Path, gt_mask_tif: str,
                               out_json: Path, logger: logging.Logger):
    """Compare predicted class raster vs GT mask; save confusion matrix JSON.

    Non-fatal: logs a warning on any error instead of raising.
    GT mask and prediction raster are aligned by reprojecting GT to match prediction.
    Metrics (accuracy/precision/recall/f1) are computed for the crop class (value=2).
    """
    try:
        import numpy as np
        import rasterio
        from rasterio.enums import Resampling
        from rasterio.warp import reproject
        from sklearn.metrics import confusion_matrix

        with rasterio.open(str(thr_tif)) as pred_src:
            pred_data   = pred_src.read(1)
            pred_nodata = int(pred_src.nodata) if pred_src.nodata is not None else 0
            pred_crs    = pred_src.crs
            pred_tf     = pred_src.transform
            pred_shape  = (pred_src.height, pred_src.width)

        gt_data = np.zeros(pred_shape, dtype=np.uint8)
        with rasterio.open(gt_mask_tif) as gt_src:
            reproject(
                source      = rasterio.band(gt_src, 1),
                destination = gt_data,
                src_transform = gt_src.transform,
                src_crs       = gt_src.crs,
                dst_transform = pred_tf,
                dst_crs       = pred_crs,
                resampling    = Resampling.nearest,
                src_nodata    = gt_src.nodata,
                dst_nodata    = 0,
            )

        valid  = (pred_data != pred_nodata) & (gt_data != 0)
        pred_v = pred_data[valid].astype(int)
        gt_v   = gt_data[valid].astype(int)

        if len(pred_v) == 0:
            logger.warning(f"[CM] No valid pixels — skipping {thr_tif.name}")
            return

        cm = confusion_matrix(gt_v, pred_v, labels=[1, 2])
        tn, fp, fn, tp = cm.ravel()
        total = tp + fp + tn + fn

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1        = (2 * precision * recall / (precision + recall)
                     if (precision + recall) > 0 else 0.0)
        accuracy  = (tp + tn) / total if total > 0 else 0.0

        result = {
            "predicted_tif":    thr_tif.name,
            "gt_mask_tif":      Path(gt_mask_tif).name,
            "classes":          {"1": "non_crop", "2": "crop"},
            "confusion_matrix": {"TP": int(tp), "FP": int(fp),
                                 "TN": int(tn), "FN": int(fn)},
            "metrics": {
                "accuracy":  round(accuracy * 100, 2),
                "precision": round(precision * 100, 2),
                "recall":    round(recall * 100, 2),
                "f1_score":  round(f1 * 100, 2),
            },
        }
        out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(out_json, "w") as f:
            json.dump(result, f, indent=2)

        logger.info(f"[CM] {out_json.name}: "
                    f"Acc={accuracy*100:.2f}%  Prec={precision*100:.2f}%  "
                    f"Rec={recall*100:.2f}%  F1={f1*100:.2f}%")

    except Exception as e:
        logger.warning(f"[CM] Confusion matrix failed for {thr_tif.name}: {e}")


# Training Pipeline

def _run_training(job: dict, cfg, period_tag: str, label: str,
                  logger: logging.Logger) -> str | None:
    if not job.get("gt_mask_tif"):
        logger.error("[FAIL] 'gt_mask_tif' (ground-truth label raster) is required for training mode.")
        return label

    P          = _build_training_P(job, period_tag)
    models_dir = P["train_dir"]

    logger.info(f"[1/1] Training  |  models -> {models_dir}")
    logger.info(f"  GT mask   : {job['gt_mask_tif']}")
    cfg.label_tif = job["gt_mask_tif"]

    try:
        t0 = time.time()
        _run_step(cfg, P, 1)
        logger.info(f"  Step 1 done in {time.time() - t0:.1f}s")
    except Exception as e:
        logger.error(f"[FAIL] Training failed: {e}")
        return label

    _save_training_info(models_dir, job, period_tag)

    # ── Copy log into models_dir/logs/ so it is included in the S3 upload
    _copy_log_to_dir(models_dir, logger)

    # ── S3 upload: mirror training models folder
    s3_prefix = f"{S3_PREFIX}/{job['district']}/training/{models_dir.name}"
    logger.info(f"[S3] Uploading training output -> s3://{S3_BUCKET}/{s3_prefix}/")
    try:
        _upload_folder_to_s3(models_dir, s3_prefix, logger)
    except Exception as e:
        logger.error(f"[FAIL] S3 upload of training output failed: {e}")
        return label

    logger.info(f"Done (training). s3://{S3_BUCKET}/{s3_prefix}/")
    return None


# Run Pipeline
def _run_prediction(job: dict, cfg, period_tag: str, label: str,
                    logger: logging.Logger) -> str | None:
    if not job.get("training_model_dir"):
        logger.error("[FAIL] 'training_model_dir' is required for prediction mode.")
        return label

    district = job["district"]
    crop     = job["crop_name"]
    run_name = f"{district}_{crop}_{period_tag}"

    P            = _build_prediction_P(job, period_tag)
    ensemble_dir = P["infer_dir"].parent   # .../ensemble/

    # Steps 2-4: run once
    for step_num, step_name in [(2, "Inference (chips)"),
                                (3, "Mosaic"),
                                (4, "Agri-clip")]:
        logger.info(f"[{step_num}/6] {step_name}")
        try:
            t0 = time.time()
            _run_step(cfg, P, step_num)
            logger.info(f"  Step {step_num} done in {time.time() - t0:.1f}s")
        except Exception as e:
            logger.error(f"[FAIL] Step {step_num} ({step_name}) failed: {e}")
            return label

    # Steps 5-6: run once per threshold; then apply sieve and run step 6 again
    for t in THRESHOLDS:
        thr_str = str(t).replace(".", "_")
        thr_dir = ensemble_dir / f"threshold_{t}"
        thr_dir.mkdir(parents=True, exist_ok=True)

        thr_tif = thr_dir / f"{run_name}_{thr_str}.tif"
        P["thr_tif"]   = thr_tif
        P["area_json"] = thr_dir / f"{run_name}_{thr_str}.json"
        cfg.threshold  = t

        logger.info(f"[5-6] Threshold {t}")
        try:
            t0 = time.time()
            _run_step(cfg, P, 5)   # → thr_tif (original threshold raster)
            _run_step(cfg, P, 6)   # → area_json for original
            logger.info(f"  Threshold {t} done in {time.time() - t0:.1f}s")
        except Exception as e:
            logger.error(f"[FAIL] Threshold {t} (steps 5-6) failed: {e}")
            return label

        # ── Confusion matrix for original threshold raster ────────────
        gt_mask = job.get("gt_mask_tif", "")
        if gt_mask:
            _compute_confusion_matrix(
                thr_tif     = thr_tif,
                gt_mask_tif = gt_mask,
                out_json    = thr_dir / f"{run_name}_{thr_str}_confusion_matrix.json",
                logger      = logger,
            )

        # ── Sieve filter (post-processing, non-fatal) ─────────────────
        sieved_tif = thr_dir / f"{run_name}_{thr_str}_sieved.tif"
        sieve_ok = _sieve_tif(
            src_path     = thr_tif,
            dst_path     = sieved_tif,
            threshold    = BASE_CONFIG["SIEVE_THRESHOLD"],
            connectivity = BASE_CONFIG["SIEVE_CONNECTIVITY"],
            logger       = logger,
        )
        if sieve_ok:
            # Run step 6 (area stats) on the sieved raster as well
            P["thr_tif"]   = sieved_tif
            P["area_json"] = thr_dir / f"{run_name}_{thr_str}_sieved.json"
            try:
                _run_step(cfg, P, 6)
                logger.info(f"  Sieved area stats saved for threshold {t}")
            except Exception as e:
                logger.warning(f"[sieve] Area stats for sieved raster failed (threshold {t}): {e}")
            # ── Confusion matrix for sieved raster ────────────────────
            if gt_mask:
                _compute_confusion_matrix(
                    thr_tif     = sieved_tif,
                    gt_mask_tif = gt_mask,
                    out_json    = thr_dir / f"{run_name}_{thr_str}_sieved_confusion_matrix.json",
                    logger      = logger,
                )
            # Restore P paths so any subsequent code sees the originals
            P["thr_tif"]   = thr_tif
            P["area_json"] = thr_dir / f"{run_name}_{thr_str}.json"

    # ── S3 upload: mirror full output folder ─────────────────────────
    # pred_output_dir = .../prediction/{crop}_{period}_output/
    pred_output_dir = ensemble_dir.parent
    s3_prefix = (f"{S3_PREFIX}/{district}/prediction/{pred_output_dir.name}")

    # ── Copy log into pred_output_dir/logs/ so it is included in the S3 upload
    _copy_log_to_dir(pred_output_dir, logger)

    logger.info(f"[S3] Uploading -> s3://{S3_BUCKET}/{s3_prefix}/")
    try:
        _upload_folder_to_s3(pred_output_dir, s3_prefix, logger)
    except Exception as e:
        logger.error(f"[FAIL] S3 upload failed: {e}")
        return label

    logger.info(f"Done (prediction). s3://{S3_BUCKET}/{s3_prefix}/")
    return None


# Bund Aggregation

def _run_bund_aggregation(job: dict, period_tag: str, label: str,
                          logger: logging.Logger) -> str | None:
    """Run bund-level aggregation for a district after prediction completes."""
    district = job["district"]

    logger.info(f"[bund] Starting bund aggregation for {district}")
    try:
        result = bap.process_district(
            district, logger,
            crop                  = job["crop_name"],
            period                = period_tag,
            run_tag               = job.get("run_tag", ""),
            bund_filter_thresholds= job.get("bund_filter_thresholds", BUND_FILTER_THRESHOLDS),
            classification_prefix = S3_PREFIX,
            bunds_prefix          = BUNDS_PREFIX,
            s3_bucket             = S3_BUCKET,
            s3_endpoint           = S3_ENDPOINT,
            s3_access_key         = S3_ACCESS_KEY,
            s3_secret_key         = S3_SECRET_KEY,
        )
    except Exception as e:
        logger.error(f"[FAIL] Bund aggregation raised: {e}")
        return label
    if result is not None:
        logger.error(f"[FAIL] Bund aggregation failed for {district}")
        return label
    logger.info(f"[bund] Done: {district}")
    return None


# Job Dispatcher

def process_job(job: dict, logger: logging.Logger) -> str | None:
    """Dispatch one job (training or prediction). Returns None on success, label on failure."""
    mode         = job.get("mode", "").strip().lower()
    district     = job["district"]
    emb_district = job.get("emb_district", district)
    crop         = job["crop_name"]

    # Support both job formats:
    #   (a) embeddings_zip  – explicit path to the zip file
    #   (b) start_month + n_months – compute period_tag and derive zip path
    if "embeddings_zip" in job:
        emb_zip    = job["embeddings_zip"]
        period_tag = _extract_period_tag(emb_zip)
    else:
        start_month = job["start_month"]
        n_months    = job["n_months"]
        y, m  = (int(v) for v in start_month.split("-"))
        total = y * 12 + (m - 1) + (n_months - 1)
        end_month  = f"{total // 12}-{total % 12 + 1:02d}"
        period_tag = f"{start_month}_{end_month}"
        out_base   = job.get("output_base", ".")
        emb_zip    = str(Path(out_base) / district / "Emb"
                         / f"{emb_district}_Emb_{period_tag}.zip")

    label = f"{district}/{crop}/{mode} ({period_tag})"

    logger.info(f"{'=' * 70}")
    logger.info(f"  Mode     : {mode.upper()}")
    logger.info(f"  District : {district}  |  Crop: {crop}  |  Period: {period_tag}")
    logger.info(f"{'=' * 70}")

    # Unzip embeddings (downloads from S3 automatically if zip is missing locally)
    try:
        emb_dir = resolve_embeddings_dir(emb_zip, emb_district, logger)
    except Exception as e:
        logger.error(f"[FAIL] Embeddings extraction failed: {e}")
        return label

    # Clip agri mask to district boundary
    agri_mask_dir = Path(job.get("output_base", ".")) / district / "agri_mask"
    agri_mask_path = None
    try:
        agri_mask_path = _clip_agri_mask(
            mh_agri_tif    = BASE_CONFIG["MH_AGRI_MASK"],
            shp_path       = job["shp_path"],
            district_col   = job["district_column"],
            district_name  = emb_district,
            out_dir        = agri_mask_dir,
            logger         = logger,
        )
        logger.info(f"[agri-mask] STATUS: APPLIED  -> {agri_mask_path}")
    except Exception as e:
        logger.error(f"[agri-mask] STATUS: NOT APPLIED  (clipping failed: {e})")
        return label

    cfg = _make_cfg(job, emb_dir, period_tag, str(agri_mask_path))

    if mode == "training":
        result = _run_training(job, cfg, period_tag, label, logger)
        if result is None:
            # Training succeeded — run prediction automatically using the
            # just-trained models (no training_model_dir needed in the job)
            run_tag    = job.get("run_tag", "")
            suffix     = f"_{run_tag}" if run_tag else ""
            models_dir = (Path(job.get("output_base", ".")) / district
                          / "training" / f"{crop}_{period_tag}_models{suffix}")
            logger.info(f"[training->prediction] Starting prediction with {models_dir.name}")
            job_pred = {**job, "training_model_dir": str(models_dir)}
            result = _run_prediction(job_pred, cfg, period_tag, label, logger)
    elif mode == "prediction":
        # Download training models from S3 if not present locally
        try:
            resolve_training_models_dir(job["training_model_dir"], district, logger)
        except Exception as e:
            logger.error(f"[FAIL] Could not resolve training models: {e}")
            result = label
        else:
            result = _run_prediction(job, cfg, period_tag, label, logger)
    else:
        logger.error(f"[FAIL] Unknown mode: {mode!r}. Must be 'training' or 'prediction'.")
        result = label

    # Bund aggregation — runs after successful prediction
    if result is None:
        result = _run_bund_aggregation(job, period_tag, label, logger)

    # Delete extracted embeddings folder to free local disk space
    if emb_dir.exists():
        shutil.rmtree(emb_dir)
        logger.info(f"[cleanup] Deleted extracted embeddings: {emb_dir.name}")

    return result


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════

def main():
    output_base = DISTRICT_JOBS[0].get("output_base", ".") if DISTRICT_JOBS else "."
    logger = setup_logger(output_base)
    logger.info(f"Jobs       : {len(DISTRICT_JOBS)}")
    logger.info(f"Parallel   : {PARALLEL_JOBS}")
    logger.info(f"Thresholds : {THRESHOLDS}")
    logger.info(f"S3         : {S3_ENDPOINT}  bucket={S3_BUCKET}")
    logger.info(f"S3 Prefix  : {S3_PREFIX}")

    failed = []

    with ThreadPoolExecutor(max_workers=PARALLEL_JOBS) as pool:
        futures = {pool.submit(process_job, job, logger): job for job in DISTRICT_JOBS}
        for fut in as_completed(futures):
            job = futures[fut]
            try:
                result = fut.result()
            except Exception as exc:
                lbl = f"{job['district']}/{job['crop_name']}/{job.get('mode','?')}"
                logger.error(f"[FAIL] Unexpected error for {lbl}: {exc}")
                failed.append(lbl)
                continue
            if result is not None:
                failed.append(result)

    ok = len(DISTRICT_JOBS) - len(failed)
    logger.info(f"{'=' * 70}")
    logger.info(f"Finished: {ok}/{len(DISTRICT_JOBS)} job(s) successful.")
    if failed:
        logger.error(f"Failed : {failed}")

    # Upload main logs folder to S3
    log_dir = Path(output_base) / "logs"
    if log_dir.exists():
        for h in logger.handlers:
            if isinstance(h, logging.FileHandler):
                h.flush()
        try:
            _upload_folder_to_s3(log_dir, f"{S3_PREFIX}/logs", logger)
        except Exception as e:
            logger.error(f"[logs] S3 upload of main logs failed: {e}")

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()

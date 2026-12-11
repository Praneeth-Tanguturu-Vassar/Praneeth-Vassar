#!/usr/bin/env python3
"""
run_pipeline.py
===============
Merged pipeline — Embeddings Generation → Crop Classification.

For each district job:

  Phase 1 – Embeddings Generation
    [1/6] Generate embedding tiles  (Embeddings_Generation)
    [2/6] Zip output
    [3/6] Upload zip to S3

  Phase 2 – Crop Classification  (uses Phase 1 embeddings directly)
    [4/6] Clip agri mask to district boundary
    [5/6] Training mode  : train models  → inference → mosaic → clip → threshold → area
          Prediction mode: load models   → inference → mosaic → clip → threshold → area
    [6/6] Upload classification output to S3

  Phase 3 – Cleanup
    Delete local embeddings dir and zip

S3 layout
---------
  {S3_PREFIX}/{district}/Emb/
      {district}_Emb_{period}.zip
  {S3_PREFIX}/{district}/training/
      {crop}_{period}_models[_{run_tag}]/
  {S3_PREFIX}/{district}/prediction/
      {crop}_{period}_output[_{run_tag}]/ensemble/
        chips/  *_mosaic.tif  *_agri_clipped.tif
        threshold_0.6/  threshold_0.65/  threshold_0.7/  threshold_0.75/

How to run
----------
    python3 run_pipeline.py

Requires: boto3 geopandas numpy rasterio scikit-learn xgboost joblib tqdm
          All packages required by Embeddings_Generation.py
"""

import datetime as _dt
import json
import logging
import os
import shutil
import sys
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace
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

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE / "Embeddings"))
sys.path.insert(0, str(_HERE / "Crop_Classification"))
sys.path.insert(0, str(_HERE / "Bund_Aggregation"))

import Embeddings_Generation as emb_gen   # noqa: E402
import Crop_Classification as cc          # noqa: E402
import bund_aggregation_pipeline as bap   # noqa: E402


# ══════════════════════════════════════════════════════════════════════
# S3 CONFIG
# ══════════════════════════════════════════════════════════════════════

S3_ENDPOINT   = "https://s3.object.webwerksvmx.com"
S3_BUCKET     = "vaassarlabs"
S3_PREFIX     = "Embeddings_testing/Embeddings_12102026/District"
S3_ACCESS_KEY = "K-B1UOFELh9FPLDWWNxvv911xvZDwHEI"
S3_SECRET_KEY = "fEYnYAMZywE7TQq6ePr6XEWimuf9l5Hj"

# ══════════════════════════════════════════════════════════════════════
# MLFLOW CONFIG  (model weights download)
# ══════════════════════════════════════════════════════════════════════

MLFLOW_TRACKING_URI  = "https://artifacts.vassarlabs.com/api/v4/projects/60/ml/mlflow"
MLFLOW_MODEL_NAME    = "Embeddings"
MLFLOW_MODEL_VERSION = "1.0.1"
WEIGHTS_DOWNLOAD_DIR = "/home/jovyan/data/deployment/Embeddings_12102026/Weights/"

# ══════════════════════════════════════════════════════════════════════
# PARALLEL JOBS
# ══════════════════════════════════════════════════════════════════════

PARALLEL_JOBS = 2

# ══════════════════════════════════════════════════════════════════════
# THRESHOLDS  – each value produces a separate threshold_X/ subfolder
# ══════════════════════════════════════════════════════════════════════

THRESHOLDS = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8]

# ══════════════════════════════════════════════════════════════════════
# BUND AGGREGATION CONFIG
# ══════════════════════════════════════════════════════════════════════
BUND_FILTER_THRESHOLDS = [0.30, 0.35, 0.40, 0.45, 0.50]
BUNDS_PREFIX           = "Embeddings_testing/district_wise_all_bunds"

# ══════════════════════════════════════════════════════════════════════
# EMBEDDINGS BASE CONFIG
# ══════════════════════════════════════════════════════════════════════

EMB_BASE_CONFIG = dict(
    MASK_TO_DISTRICT = True,

    ACTIVE_MODALITIES = dict(
        S1            = True,
        S2            = True,
        ERA5          = True,
        SRTM          = True,
        DYNAMIC_WORLD = False,
    ),

    WEIGHTS     = "/home/jovyan/data/deployment/Embeddings_12102026/Weights/best.pt",
    GEE_PROJECT = "mh-classification-embeddings",

    OUTPUT_DIR  = "/home/jovyan/data/deployment/Embeddings_12102026/District/",
    DTYPE       = "int16",
    WRITE_VRT   = True,

    TILE_PX             = 512,
    WORKERS             = 12,
    PREFETCH            = 4,
    DEVICE              = "auto",
    ATTENTION_BUDGET_GB = 16.0,
    CS_THRESHOLD        = 0.6,

    DRY_RUN     = False,
    LIMIT_TILES = 0,
    SELF_TEST   = False,
)

# ══════════════════════════════════════════════════════════════════════
# CLASSIFICATION BASE CONFIG
# ══════════════════════════════════════════════════════════════════════

CLS_BASE_CONFIG = dict(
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

    SIEVE_THRESHOLD    = 100,
    SIEVE_CONNECTIVITY = 4,
)

# ══════════════════════════════════════════════════════════════════════
# DISTRICT JOBS
#
# Required keys (all modes):
#   district         – district name (must match shapefile column)
#   shp_path         – path to district shapefile
#   district_column  – column holding the district name
#   start_month      – "YYYY-MM"
#   n_months         – number of months
#   mode             – "training" or "prediction"
#   crop_name        – e.g. "Soybean"
#
# Training mode:
#   gt_mask_tif      – ground-truth label raster or folder with one .tif
#
# Prediction mode:
#   training_model_dir – path to existing models folder
#                        (downloaded from S3 automatically if missing)
#
# Optional:
#   run_tag          – appended to training/prediction folder names to
#                      avoid overwriting runs with different GT masks.
#                      e.g. "GT_2026"  ->  Soybean_..._models_GT_2026/
#   emb_district     – base district name used ONLY for embeddings zip
#                      lookup (S3 key + zip filename) and shapefile/agri-
#                      mask clipping. Output files are still stored under
#                      `district`. Use this when the output folder should
#                      differ from the shapefile district name, e.g.:
#                        district     = "Jalna_UUIC"
#                        emb_district = "Jalna"
#                      → embeddings fetched from Emb/Jalna_Emb_*.zip
#                        prediction stored under District/Jalna_UUIC/
# ══════════════════════════════════════════════════════════════════════

DISTRICT_JOBS = [
    dict(
        # Embeddings
        district        = "Parbhani",
        shp_path        = "/home/jovyan/data/deployment/MH_District_shape_files/Parbhani.shp",
        district_column = "dtname",
        start_month     = "2025-07",
        n_months        = 4,

        mode            = "training",
        crop_name       = "Soybean",
        run_tag         = "Using_GT_Final_2025",
        gt_mask_tif     = "/home/jovyan/data/deployment/cropClassification/GT_Mask_Soybean_Crop/Parbhani_Soybean_Balanced_GT_2025.tif",
    )
]


# ══════════════════════════════════════════════════════════════════════
# LOGGING
# ══════════════════════════════════════════════════════════════════════

def _ist_now() -> str:
    ist = _dt.timezone(_dt.timedelta(hours=5, minutes=30))
    return _dt.datetime.now(ist).strftime("%Y%m%d_%H%M%S")


def setup_logger(output_dir: str):
    """Create OUTPUT_DIR/logs/ and return (logger, log_file_path)."""
    log_dir = Path(output_dir) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"pipeline_{_ist_now()}IST.log"
    logger = logging.getLogger("run_pipeline")
    logger.setLevel(logging.INFO)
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
    return logger, log_file


# ══════════════════════════════════════════════════════════════════════
# S3 HELPERS
# ══════════════════════════════════════════════════════════════════════

_TC = TransferConfig(multipart_threshold=50 * 1024 * 1024,
                     multipart_chunksize=50 * 1024 * 1024)


def _s3():
    return boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT,
        aws_access_key_id=S3_ACCESS_KEY,
        aws_secret_access_key=S3_SECRET_KEY,
        config=BotoCfg(signature_version="s3v4"),
    )


def _upload_file(local_path: Path, s3_key: str, logger: logging.Logger):
    logger.info(f"  [S3↑] {local_path.name} -> s3://{S3_BUCKET}/{s3_key}")
    _s3().upload_file(str(local_path), S3_BUCKET, s3_key, Config=_TC)


def _upload_folder(folder: Path, s3_prefix: str, logger: logging.Logger):
    files = sorted(f for f in folder.rglob("*") if f.is_file())
    logger.info(f"  [S3↑] {len(files)} file(s) -> s3://{S3_BUCKET}/{s3_prefix}/")
    s3 = _s3()
    for f in files:
        s3_key = f"{s3_prefix}/{f.relative_to(folder)}"
        s3.upload_file(str(f), S3_BUCKET, s3_key, Config=_TC)
        logger.info(f"       -> s3://{S3_BUCKET}/{s3_key}")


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


def _s3_key_exists(s3_key: str) -> bool:
    """Return True if the given key already exists in S3_BUCKET."""
    try:
        _s3().head_object(Bucket=S3_BUCKET, Key=s3_key)
        return True
    except Exception:
        return False


def _download_folder(s3_prefix: str, local_dir: Path, logger: logging.Logger) -> int:
    """Download all objects under s3_prefix into local_dir. Returns file count."""
    s3  = _s3()
    pag = s3.get_paginator("list_objects_v2")
    n   = 0
    for page in pag.paginate(Bucket=S3_BUCKET, Prefix=s3_prefix + "/"):
        for obj in page.get("Contents", []):
            key      = obj["Key"]
            rel_name = key[len(s3_prefix) + 1:]
            if not rel_name:
                continue
            local_file = local_dir / rel_name
            local_file.parent.mkdir(parents=True, exist_ok=True)
            logger.info(f"  [S3↓] {rel_name}")
            s3.download_file(S3_BUCKET, key, str(local_file), Config=_TC)
            n += 1
    return n


# ══════════════════════════════════════════════════════════════════════
# PHASE 1 – EMBEDDINGS HELPERS
# ══════════════════════════════════════════════════════════════════════

def compute_end_month(start_month: str, n_months: int) -> str:
    y, m  = (int(v) for v in start_month.split("-"))
    total = y * 12 + (m - 1) + (n_months - 1)
    return f"{total // 12}-{total % 12 + 1:02d}"


def _build_emb_cfg(job: dict) -> dict:
    cfg = dict(EMB_BASE_CONFIG)
    cfg["SHP_PATH"]        = job["shp_path"]
    cfg["DISTRICT_COLUMN"] = job["district_column"]
    cfg["START_MONTH"]     = job["start_month"]
    cfg["N_MONTHS"]        = job["n_months"]
    emb_district           = job.get("emb_district", job["district"])
    cfg["DISTRICTS"]       = [emb_district]
    # Route output into  OUTPUT_DIR/{district}/
    district_dir      = Path(EMB_BASE_CONFIG["OUTPUT_DIR"]) / job["district"]
    cfg["OUTPUT_DIR"] = str(district_dir)
    return cfg


def get_emb_output_root(cfg: dict, district: str) -> Path:
    slots   = emb_gen.plan_period(cfg["START_MONTH"], cfg["N_MONTHS"])
    aois    = emb_gen.load_aois(cfg["SHP_PATH"], cfg["DISTRICT_COLUMN"], [district])
    wd      = emb_gen.file_digest(cfg["WEIGHTS"])
    name, _ = emb_gen.run_key(cfg, slots, wd, list(aois))
    return Path(cfg["OUTPUT_DIR"]) / name


def zip_directory(src_dir: Path, zip_path: Path) -> float:
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
        for f in sorted(src_dir.rglob("*")):
            if f.is_file():
                zf.write(f, f.relative_to(src_dir.parent))
    return zip_path.stat().st_size / 1_000_000


# ══════════════════════════════════════════════════════════════════════
# PHASE 2 – CLASSIFICATION HELPERS
# ══════════════════════════════════════════════════════════════════════

def _clip_agri_mask(mh_agri_tif: str, shp_path: str, district_col: str,
                    district_name: str, out_dir: Path,
                    logger: logging.Logger) -> Path:
    import geopandas as gpd
    from rasterio.mask import mask as rio_mask
    from shapely.geometry import mapping

    out_tif = out_dir / f"{district_name}_agri_mask.tif"
    if out_tif.exists():
        logger.info(f"  [agri-mask] Reusing: {out_tif.name}")
        return out_tif

    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"  [agri-mask] Clipping to '{district_name}' ...")
    gdf     = gpd.read_file(shp_path)
    matches = gdf[gdf[district_col].str.strip().str.lower() == district_name.strip().lower()]
    if matches.empty:
        avail = sorted(gdf[district_col].dropna().unique().tolist())
        raise ValueError(f"District '{district_name}' not found in '{district_col}'. "
                         f"Available: {avail}")

    with rasterio.open(mh_agri_tif) as src:
        district_gdf = matches.to_crs(src.crs)
        geoms        = [mapping(g) for g in district_gdf.geometry]
        out_img, out_tf = rio_mask(src, geoms, crop=True)
        meta = src.meta.copy()
        meta.update({"height": out_img.shape[1], "width": out_img.shape[2],
                     "transform": out_tf})
    with rasterio.open(out_tif, "w", **meta) as dst:
        dst.write(out_img)

    logger.info(f"  [agri-mask] Saved -> {out_tif.name}")
    return out_tif


def _make_cls_cfg(job: dict, emb_dir: Path, period_tag: str,
                  agri_mask_path: str) -> SimpleNamespace:
    bc = dict(CLS_BASE_CONFIG)
    _job_only = {"mode", "district", "crop_name", "shp_path", "district_column",
                 "start_month", "n_months", "embeddings_zip", "output_base",
                 "gt_mask_tif", "training_model_dir", "run_tag"}
    for k, v in job.items():
        if k not in _job_only:
            bc[k] = v

    district = job["district"]
    crop     = job["crop_name"]
    run_name = f"{district}_{crop}_{period_tag}"
    out_dir  = Path(EMB_BASE_CONFIG["OUTPUT_DIR"]) / district

    return SimpleNamespace(
        emb_dir              = str(emb_dir),
        out_dir              = str(out_dir),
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
    tag        = f"_{job['run_tag']}" if job.get("run_tag") else ""
    folder     = f"{job['crop_name']}_{period_tag}_models{tag}"
    models_dir = (Path(EMB_BASE_CONFIG["OUTPUT_DIR"]) / job["district"]
                  / "training" / folder)
    models_dir.mkdir(parents=True, exist_ok=True)
    return {"train_dir": models_dir}


def _build_prediction_P(job: dict, period_tag: str) -> dict:
    district     = job["district"]
    crop         = job["crop_name"]
    run_name     = f"{district}_{crop}_{period_tag}"
    tag          = f"_{job['run_tag']}" if job.get("run_tag") else ""
    ensemble_dir = (Path(EMB_BASE_CONFIG["OUTPUT_DIR"]) / district
                    / "prediction" / f"{crop}_{period_tag}_output{tag}" / "ensemble")
    chips_dir = ensemble_dir / "chips"
    chips_dir.mkdir(parents=True, exist_ok=True)
    return {
        "train_dir":   Path(job["training_model_dir"]),
        "infer_dir":   chips_dir,
        "mosaic_tif":  ensemble_dir / f"{run_name}_mosaic.tif",
        "clipped_tif": ensemble_dir / f"{run_name}_agri_clipped.tif",
    }


def _run_step(cfg, P, step_num: int):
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
        "models": {k: str(models_dir / f"model_{k}.joblib")
                   for k in CLS_BASE_CONFIG["TRAIN_MODELS"]},
    }
    out = models_dir / f"training_info_{job['crop_name']}_{period_tag}.json"
    with open(out, "w") as f:
        json.dump(info, f, indent=2)


def _resolve_training_models_dir(model_dir_str: str, district: str,
                                  logger: logging.Logger) -> Path:
    model_dir = Path(model_dir_str)
    sentinel  = model_dir / "model_ensemble.joblib"
    if sentinel.exists():
        logger.info(f"  [models] Found locally: {model_dir}")
        return model_dir

    s3_prefix = f"{S3_PREFIX}/{district}/training/{model_dir.name}"
    logger.info(f"  [models] Downloading from s3://{S3_BUCKET}/{s3_prefix}/ ...")
    model_dir.mkdir(parents=True, exist_ok=True)
    n = _download_folder(s3_prefix, model_dir, logger)
    if n == 0:
        raise FileNotFoundError(f"No model files at s3://{S3_BUCKET}/{s3_prefix}/")
    if not sentinel.exists():
        raise FileNotFoundError(f"model_ensemble.joblib missing after download in {model_dir}")
    logger.info(f"  [models] Downloaded {n} file(s) -> {model_dir}")
    return model_dir


def _sieve_tif(src_path: Path, dst_path: Path, logger: logging.Logger) -> bool:
    try:
        from osgeo import gdal
        gdal.UseExceptions()
    except ImportError:
        logger.warning("[sieve] osgeo/gdal not available — skipping.")
        return False
    try:
        src_ds   = gdal.Open(str(src_path), gdal.GA_ReadOnly)
        src_band = src_ds.GetRasterBand(1)
        driver   = gdal.GetDriverByName("GTiff")
        dst_ds   = driver.Create(str(dst_path), src_ds.RasterXSize, src_ds.RasterYSize,
                                 1, src_band.DataType,
                                 options=["COMPRESS=LZW", "TILED=YES",
                                          "BLOCKXSIZE=512", "BLOCKYSIZE=512"])
        dst_ds.SetGeoTransform(src_ds.GetGeoTransform())
        dst_ds.SetProjection(src_ds.GetProjection())
        dst_band = dst_ds.GetRasterBand(1)
        nd = src_band.GetNoDataValue()
        if nd is not None:
            dst_band.SetNoDataValue(nd)
        data = src_band.ReadRaster(0, 0, src_ds.RasterXSize, src_ds.RasterYSize)
        dst_band.WriteRaster(0, 0, src_ds.RasterXSize, src_ds.RasterYSize, data)
        dst_band.FlushCache()
        gdal.SieveFilter(srcBand=src_band, maskBand=None, dstBand=dst_band,
                         threshold=CLS_BASE_CONFIG["SIEVE_THRESHOLD"],
                         connectedness=CLS_BASE_CONFIG["SIEVE_CONNECTIVITY"])
        dst_band.FlushCache()
        dst_ds = src_ds = None
        logger.info(f"  [sieve] threshold={CLS_BASE_CONFIG['SIEVE_THRESHOLD']} px, "
                    f"connectivity={CLS_BASE_CONFIG['SIEVE_CONNECTIVITY']} -> {dst_path.name}")
        return True
    except Exception as e:
        logger.warning(f"  [sieve] Failed for {src_path.name}: {e}")
        if dst_path.exists():
            dst_path.unlink()
        return False


def _compute_confusion_matrix(thr_tif: Path, gt_mask_tif: str,
                               out_json: Path, logger: logging.Logger):
    """Compare predicted class raster vs GT mask; save confusion matrix JSON.

    Non-fatal: logs a warning on any error instead of raising.
    GT mask is reprojected to match prediction raster before comparison.
    Metrics are computed for the crop class (value=2).
    """
    try:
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
                source        = rasterio.band(gt_src, 1),
                destination   = gt_data,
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
            logger.warning(f"  [CM] No valid pixels — skipping {thr_tif.name}")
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

        logger.info(f"  [CM] {out_json.name}: "
                    f"Acc={accuracy*100:.2f}%  Prec={precision*100:.2f}%  "
                    f"Rec={recall*100:.2f}%  F1={f1*100:.2f}%")

    except Exception as e:
        logger.warning(f"  [CM] Confusion matrix failed for {thr_tif.name}: {e}")


def _run_training(job: dict, cfg, period_tag: str, label: str,
                  logger: logging.Logger) -> Optional[str]:
    if not job.get("gt_mask_tif"):
        logger.error("[FAIL] 'gt_mask_tif' is required for training mode.")
        return label

    P          = _build_training_P(job, period_tag)
    models_dir = P["train_dir"]
    cfg.label_tif = job["gt_mask_tif"]

    logger.info(f"  [5a/6] Training  -> {models_dir.name}")
    try:
        t0 = time.time()
        _run_step(cfg, P, 1)
        logger.info(f"  Training done in {time.time() - t0:.1f}s")
    except Exception as e:
        logger.error(f"[FAIL] Training step failed: {e}")
        return label

    _save_training_info(models_dir, job, period_tag)

    _copy_log_to_dir(models_dir, logger)

    s3_prefix = f"{S3_PREFIX}/{job['district']}/training/{models_dir.name}"
    logger.info(f"  [S3] Uploading training models -> s3://{S3_BUCKET}/{s3_prefix}/")
    try:
        _upload_folder(models_dir, s3_prefix, logger)
    except Exception as e:
        logger.error(f"[FAIL] S3 upload of training models failed: {e}")
        return label

    # Auto-chain prediction using the just-trained models
    tag        = f"_{job['run_tag']}" if job.get("run_tag") else ""
    job_pred   = {**job, "training_model_dir": str(models_dir)}
    return _run_prediction(job_pred, cfg, period_tag, label, logger)


def _run_prediction(job: dict, cfg, period_tag: str, label: str,
                    logger: logging.Logger) -> Optional[str]:
    if not job.get("training_model_dir"):
        logger.error("[FAIL] 'training_model_dir' is required for prediction mode.")
        return label

    district = job["district"]
    crop     = job["crop_name"]
    run_name = f"{district}_{crop}_{period_tag}"

    # Resolve models (download from S3 if not local)
    try:
        _resolve_training_models_dir(job["training_model_dir"], district, logger)
    except Exception as e:
        logger.error(f"[FAIL] Could not resolve training models: {e}")
        return label

    P            = _build_prediction_P(job, period_tag)
    ensemble_dir = P["infer_dir"].parent   # .../ensemble/

    # Steps 2-4: inference → mosaic → agri-clip
    for step_num, step_name in [(2, "Inference (chips)"), (3, "Mosaic"), (4, "Agri-clip")]:
        logger.info(f"  [5b/6] Step {step_num}: {step_name}")
        try:
            t0 = time.time()
            _run_step(cfg, P, step_num)
            logger.info(f"  Step {step_num} done in {time.time() - t0:.1f}s")
        except Exception as e:
            logger.error(f"[FAIL] Step {step_num} ({step_name}) failed: {e}")
            return label

    # Steps 5-6: threshold + area (once per threshold) + sieve
    for t in THRESHOLDS:
        thr_str = str(t).replace(".", "_")
        thr_dir = ensemble_dir / f"threshold_{t}"
        thr_dir.mkdir(parents=True, exist_ok=True)

        thr_tif   = thr_dir / f"{run_name}_{thr_str}.tif"
        P["thr_tif"]   = thr_tif
        P["area_json"] = thr_dir / f"{run_name}_{thr_str}.json"
        cfg.threshold  = t

        logger.info(f"  Threshold {t}")
        try:
            _run_step(cfg, P, 5)
            _run_step(cfg, P, 6)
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

        sieved_tif = thr_dir / f"{run_name}_{thr_str}_sieved.tif"
        sieve_ok   = _sieve_tif(thr_tif, sieved_tif, logger)
        if sieve_ok:
            P["thr_tif"]   = sieved_tif
            P["area_json"] = thr_dir / f"{run_name}_{thr_str}_sieved.json"
            try:
                _run_step(cfg, P, 6)
            except Exception as e:
                logger.warning(f"  [sieve] Area stats failed (threshold {t}): {e}")
            # ── Confusion matrix for sieved raster ────────────────────
            if gt_mask:
                _compute_confusion_matrix(
                    thr_tif     = sieved_tif,
                    gt_mask_tif = gt_mask,
                    out_json    = thr_dir / f"{run_name}_{thr_str}_sieved_confusion_matrix.json",
                    logger      = logger,
                )
            P["thr_tif"]   = thr_tif
            P["area_json"] = thr_dir / f"{run_name}_{thr_str}.json"

    # Upload full prediction output folder to S3
    pred_output_dir = ensemble_dir.parent   # .../prediction/{crop}_{period}_output{tag}/
    s3_prefix = f"{S3_PREFIX}/{district}/prediction/{pred_output_dir.name}"

    _copy_log_to_dir(pred_output_dir, logger)

    logger.info(f"  [6/6] Uploading prediction -> s3://{S3_BUCKET}/{s3_prefix}/")
    try:
        _upload_folder(pred_output_dir, s3_prefix, logger)
    except Exception as e:
        logger.error(f"[FAIL] S3 upload of prediction output failed: {e}")
        return label

    logger.info(f"  Prediction done. s3://{S3_BUCKET}/{s3_prefix}/")
    return None


# Bund Aggregation

def _run_bund_aggregation(job: dict, period_tag: str, label: str,
                          logger: logging.Logger) -> Optional[str]:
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


# ══════════════════════════════════════════════════════════════════════
# MLFLOW WEIGHTS DOWNLOAD
# ══════════════════════════════════════════════════════════════════════

def _load_dotenv():
    """Load KEY=value pairs from .env in the script directory into os.environ."""
    env_file = _HERE / ".env"
    if not env_file.exists():
        return
    with open(env_file) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip()
            if key and key not in os.environ:
                os.environ[key] = value


def _download_weights(logger: logging.Logger) -> Path:
    """Download best.pt from GitLab MLflow model registry. Returns the local path."""
    _load_dotenv()
    try:
        import mlflow
    except ImportError:
        raise RuntimeError("mlflow not installed. Run: pip install mlflow")

    token = os.environ.get("MLFLOW_TRACKING_TOKEN")
    if not token:
        raise RuntimeError(
            "MLFLOW_TRACKING_TOKEN is not set.\n"
            "Create a personal access token (api scope) in your GitLab profile and:\n"
            "  export MLFLOW_TRACKING_TOKEN='<your-token>'"
        )

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    weights_dir = Path(WEIGHTS_DOWNLOAD_DIR)
    weights_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"[weights] Downloading '{MLFLOW_MODEL_NAME}' v{MLFLOW_MODEL_VERSION} "
                f"from {MLFLOW_TRACKING_URI}")

    local_path = mlflow.artifacts.download_artifacts(
        artifact_uri=f"models:/{MLFLOW_MODEL_NAME}/{MLFLOW_MODEL_VERSION}",
        dst_path=str(weights_dir),
    )

    local_path = Path(local_path)
    if local_path.is_file() and local_path.name == "best.pt":
        weights_file = local_path
    else:
        candidates = list(local_path.rglob("best.pt")) if local_path.is_dir() else []
        if not candidates:
            raise FileNotFoundError(
                f"best.pt not found in downloaded artifacts at {local_path}"
            )
        weights_file = candidates[0]

    logger.info(f"[weights] Ready: {weights_file}  "
                f"({weights_file.stat().st_size / 1e6:.1f} MB)")
    return weights_file


# ══════════════════════════════════════════════════════════════════════
# PER-JOB ORCHESTRATION
# ══════════════════════════════════════════════════════════════════════

def process_job(job: dict, logger: logging.Logger) -> Optional[str]:
    district     = job["district"]
    emb_district = job.get("emb_district", district)
    start_month  = job["start_month"]
    n_months    = job["n_months"]
    end_month   = compute_end_month(start_month, n_months)
    period_tag  = f"{start_month}_{end_month}"
    mode        = job.get("mode", "prediction").strip().lower()
    crop        = job["crop_name"]
    label       = f"{district}/{crop}/{mode} ({period_tag})"
    t_start     = time.time()

    logger.info("=" * 70)
    logger.info(f"  District : {district}  |  Crop: {crop}  |  Mode: {mode.upper()}")
    logger.info(f"  Period   : {start_month} -> {end_month}")
    logger.info("=" * 70)

    # ── PHASE 1: Embeddings Generation ───────────────────────────────
    emb_cfg = _build_emb_cfg(job)

    # Resolve output root path (before running)
    try:
        emb_root = get_emb_output_root(emb_cfg, emb_district)
    except SystemExit as e:
        logger.error(f"[FAIL] Could not resolve embeddings output path: {e}")
        return label

    district_dir = Path(EMB_BASE_CONFIG["OUTPUT_DIR"]) / district
    emb_dir_s3   = district_dir / "Emb"
    log_dir      = district_dir / "log"
    emb_dir_s3.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    zip_name = f"{emb_district}_Emb_{period_tag}.zip"
    zip_path = emb_dir_s3 / zip_name
    s3_emb_key = f"{S3_PREFIX}/{emb_district}/Emb/{zip_name}"

    # ── Check if embeddings zip already exists locally or on S3 ──────
    zip_on_s3     = _s3_key_exists(s3_emb_key)
    need_generate = True

    if emb_root.exists():
        logger.info(f"[1/6] Embeddings dir exists locally ({emb_root.name}) — skipping generation")
        need_generate = False
    elif zip_path.exists():
        logger.info(f"[1/6] Local zip found ({zip_name}) — skipping generation, extracting")
        need_generate = False
        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(Path(emb_cfg["OUTPUT_DIR"]))
        except Exception as e:
            logger.error(f"[FAIL] Extract local zip failed: {e}")
            return label
    elif zip_on_s3:
        logger.info(f"[1/6] Zip on S3 ({zip_name}) — downloading + extracting, skipping generation")
        need_generate = False
        try:
            _s3().download_file(S3_BUCKET, s3_emb_key, str(zip_path), Config=_TC)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(Path(emb_cfg["OUTPUT_DIR"]))
        except Exception as e:
            logger.error(f"[FAIL] S3 download/extract failed: {e}")
            return label

    if need_generate:
        logger.info(f"[1/6] Generating embeddings  ({district})")
        try:
            emb_gen.run(emb_cfg)
        except SystemExit as e:
            logger.error(f"[FAIL] emb_gen.run() exited: {e}")
            return label
        except Exception as e:
            logger.error(f"[FAIL] emb_gen.run() raised: {e}")
            return label

        if not emb_root.exists():
            logger.error(f"[FAIL] Expected embeddings dir not found: {emb_root}")
            return label

        # Move logs/manifest into log/
        for src_name, dst_name in [("errors.log",    f"{district}_errors_{period_tag}.log"),
                                    ("manifest.json", f"{district}_manifest_{period_tag}.json")]:
            src = emb_root / src_name
            if src.exists():
                src.rename(log_dir / dst_name)
                logger.info(f"  Moved {src_name} -> log/{dst_name}")

    # Remove quality tiles (_q.tif) before classification
    q_files = list(emb_root.rglob("*_q.tif"))
    for f in q_files:
        f.unlink()
    if q_files:
        logger.info(f"  Removed {len(q_files)} quality tile(s) (_q.tif)")

    if not zip_on_s3:
        logger.info(f"[2/6] Zipping  ({zip_name})")
        if not zip_path.exists():
            try:
                size_mb = zip_directory(emb_root, zip_path)
                logger.info(f"  Zip size: {size_mb:.1f} MB")
            except Exception as e:
                logger.error(f"[FAIL] Zip failed: {e}")
                return label
        else:
            logger.info(f"  Using existing local zip")

        logger.info(f"[3/6] Uploading embeddings zip to S3")
        try:
            _upload_file(zip_path, s3_emb_key, logger)
        except Exception as e:
            logger.error(f"[FAIL] S3 upload of zip failed: {e}")
            return label

        # Copy log into emb_dir_s3/logs/ and upload to S3
        _copy_log_to_dir(emb_dir_s3, logger)
        try:
            _upload_folder(emb_dir_s3 / "logs", f"{S3_PREFIX}/{district}/Emb/logs", logger)
        except Exception as e:
            logger.warning(f"[emb-logs] S3 upload of emb logs failed: {e}")
    else:
        logger.info(f"[2/6] Skipping zip — already on S3")
        logger.info(f"[3/6] Skipping S3 upload — already on S3")

    # ── PHASE 2: Crop Classification ──────────────────────────────────
    logger.info(f"[4/6] Clipping agri mask")
    agri_mask_dir = district_dir / "agri_mask"
    try:
        agri_mask_path = _clip_agri_mask(
            mh_agri_tif   = CLS_BASE_CONFIG["MH_AGRI_MASK"],
            shp_path      = job["shp_path"],
            district_col  = job["district_column"],
            district_name = emb_district,
            out_dir       = agri_mask_dir,
            logger        = logger,
        )
    except Exception as e:
        logger.error(f"[FAIL] Agri mask clipping failed: {e}")
        return label

    # emb_root is already extracted — pass directly to classification
    cls_cfg = _make_cls_cfg(job, emb_root, period_tag, str(agri_mask_path))

    if mode == "training":
        result = _run_training(job, cls_cfg, period_tag, label, logger)
    elif mode == "prediction":
        result = _run_prediction(job, cls_cfg, period_tag, label, logger)
    else:
        logger.error(f"[FAIL] Unknown mode: {mode!r}. Must be 'training' or 'prediction'.")
        result = label

    # Bund aggregation — runs after successful prediction
    if result is None:
        result = _run_bund_aggregation(job, period_tag, label, logger)

    # ── PHASE 3: Cleanup
    logger.info(f"[cleanup] Removing local embeddings files")
    if emb_root.exists():
        shutil.rmtree(emb_root)
        logger.info(f"  Deleted: {emb_root.name}")
    if zip_path.exists():
        zip_path.unlink()
        logger.info(f"  Deleted: {zip_path.name}")

    elapsed = time.time() - t_start
    if result is None:
        logger.info(f"Done: {label}  ({elapsed:.1f}s)")
    return result


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════

def main():
    logger, log_file = setup_logger(EMB_BASE_CONFIG["OUTPUT_DIR"])
    logger.info(f"Jobs       : {len(DISTRICT_JOBS)}")
    logger.info(f"Parallel   : {PARALLEL_JOBS}")
    logger.info(f"Thresholds : {THRESHOLDS}")
    logger.info(f"S3         : {S3_ENDPOINT}  bucket={S3_BUCKET}")
    logger.info(f"S3 Prefix  : {S3_PREFIX}")

    # ── Download model weights from GitLab MLflow ──────────────────────
    try:
        weights_path = _download_weights(logger)
    except Exception as e:
        logger.error(f"[FAIL] Could not download model weights: {e}")
        sys.exit(1)
    EMB_BASE_CONFIG["WEIGHTS"] = str(weights_path)

    failed = []
    with ThreadPoolExecutor(max_workers=PARALLEL_JOBS) as pool:
        futures = {pool.submit(process_job, job, logger): job for job in DISTRICT_JOBS}
        for fut in as_completed(futures):
            job = futures[fut]
            try:
                result = fut.result()
            except Exception as exc:
                lbl = f"{job['district']}/{job.get('crop_name','?')}/{job.get('mode','?')}"
                logger.error(f"[FAIL] Unexpected error for {lbl}: {exc}")
                failed.append(lbl)
                continue
            if result is not None:
                failed.append(result)

    ok = len(DISTRICT_JOBS) - len(failed)
    logger.info("=" * 70)
    logger.info(f"Finished: {ok}/{len(DISTRICT_JOBS)} job(s) successful.")
    if failed:
        logger.error(f"Failed: {failed}")
    else:
        logger.info("All done.")

    # ── Delete downloaded weights ──────────────────────────────────────
    logger.info("[weights] Removing downloaded weights file")
    if weights_path.exists():
        weights_path.unlink()
        logger.info(f"  Deleted: {weights_path}")

    # Upload main logs folder to S3
    log_dir = Path(EMB_BASE_CONFIG["OUTPUT_DIR"]) / "logs"
    if log_dir.exists():
        for h in logger.handlers:
            if isinstance(h, logging.FileHandler):
                h.flush()
        try:
            _upload_folder(log_dir, f"{S3_PREFIX}/logs", logger)
        except Exception as e:
            logger.error(f"[logs] S3 upload of main logs failed: {e}")

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()

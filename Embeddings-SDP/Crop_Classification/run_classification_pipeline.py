#!/usr/bin/env python3
"""
Crop_Classification/run_classification_pipeline.py
===================================================
Multi-job crop classification orchestrator — all data stays local (no S3).

Usage
-----
    python Crop_Classification/run_classification_pipeline.py                    # config_classification.json
    python Crop_Classification/run_classification_pipeline.py my_cls_config.json

How it works
------------
1.  Reads a JSON config (see config_classification_example.json).
2.  Merges "base_config" with each entry in "jobs" (job-level keys override base).
3.  Runs all jobs in parallel (up to "parallel_jobs" at a time).
4.  For each job (mode="training"):
      a. Step 1 — train RF, XGBoost, ensemble models
      b. Steps 2-6 — inference → mosaic → agri-clip → threshold → area
5.  For each job (mode="prediction"):
      a. Steps 2-6 — load existing models → inference → mosaic → clip → threshold → area
6.  Steps 5+6 repeat for every value in "thresholds".
7.  Sieve filter + confusion matrix (if gt_mask_tif provided) run after each threshold.

Output layout (per job)
-----------------------
    <cls_output_dir>/
        01_training/        model_rf.joblib, model_xgb.joblib, model_ensemble.joblib
                            train_meta.joblib, metrics.json
        02_inference/<model>/   per-tile probability TIFs
        03_mosaic/          <name>_mosaic.tif
        04_agri_clip/       <name>_mosaic_clipped.tif
        05_threshold/       <name>_clipped_thr_0_7.tif
                            <name>_clipped_thr_0_7_sieved.tif
        06_area/            <name>_area_thr_0_7.json
                            <name>_area_thr_0_7_sieved.json
        logs/               classification_<IST>.log

Config keys
-----------
Top-level:
    parallel_jobs        (int, default 1)
    job_timeout_seconds  (int, default 7200)

base_config (shared; job-level keys override):
    thresholds           (list, default [0.5, 0.6, 0.7])
    train_models         (list, default ["rf","xgb","ensemble"])
    infer_model          (str,  default "ensemble")
    batch_size           (int,  default 10000)
    max_pixels_per_tile  (int,  default 10000)
    max_total_pixels     (int,  default 400000)
    test_size            (float,default 0.2)
    merge_mode           (str,  default "max")
    agri_keep_value      (int,  default 1)
    clip_resampling      (str,  default "bilinear")
    area_crs             (str,  default None → auto-UTM)
    window_size          (int,  default 2048)
    overwrite            (bool, default false)
    sieve_threshold      (int,  default 100; 0=disabled)
    sieve_connectivity   (int,  default 4)

jobs list (required per job):
    mode                 (str)  : "training" or "prediction"
    crop_name            (str)  : e.g. "Cotton"
    embeddings_dir       (str)  : path to folder with *_emb.tif tiles
    cls_output_dir       (str)  : root for all classification outputs
    agri_mask_tif        (str/null) : agri mask raster; null → step 4 passthrough
    gt_mask_tif          (str/null) : ground-truth label raster (required for training)
    training_model_dir   (str/null) : for prediction mode — path to <crop>_models/
    run_tag              (str)  : optional suffix for output folder names
    name                 (str)  : human-readable job label for logs
"""
from __future__ import annotations

import concurrent.futures
import datetime as _dt
import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rasterio.errors

import Crop_Classification as cc

# step number → P-dict key of its primary output file
_STEP_OUTPUT_KEY = {3: "mosaic_tif", 4: "clipped_tif", 5: "thr_tif", 6: "area_json"}
# reverse: P-dict key → step that produced it
_KEY_PRODUCER    = {v: k for k, v in _STEP_OUTPUT_KEY.items()}


# ============================================================ logger
def _ist_now() -> str:
    ist = _dt.timezone(_dt.timedelta(hours=5, minutes=30))
    return _dt.datetime.now(ist).strftime("%Y%m%d_%H%M%S")


def setup_logger(log_dir: Path) -> tuple:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"classification_{_ist_now()}IST.log"
    logger   = logging.getLogger("cls_pipeline")
    logger.setLevel(logging.INFO)
    logger.propagate = False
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


# ============================================================ config helpers
_BASE_DEFAULTS = dict(
    thresholds           = [0.5, 0.6, 0.7],
    train_models         = ["rf", "xgb", "ensemble"],
    infer_model          = "ensemble",
    batch_size           = 10_000,
    max_pixels_per_tile  = 10_000,
    max_total_pixels     = 400_000,
    test_size            = 0.2,
    merge_mode           = "max",
    agri_keep_value      = 1,
    clip_resampling      = "bilinear",
    area_crs             = None,
    window_size          = 2048,
    overwrite            = False,
    sieve_threshold      = 100,
    sieve_connectivity   = 4,
)


def _build_job_config(base: dict, job: dict) -> dict:
    cfg = {**_BASE_DEFAULTS, **base, **job}
    return cfg


def _job_to_cc_cfg(d: dict) -> SimpleNamespace:
    """Build the SimpleNamespace expected by Crop_Classification step functions."""
    return cc.build_config(d)


# ============================================================ sieve
def _sieve_tif(src_path: Path, dst_path: Path,
               threshold: int, connectivity: int,
               logger: logging.Logger) -> bool:
    if threshold <= 0:
        return False
    try:
        from osgeo import gdal
        gdal.UseExceptions()
    except ImportError:
        logger.warning("[sieve] osgeo/gdal not available — skipping sieve step.")
        return False
    try:
        src_ds   = gdal.Open(str(src_path), gdal.GA_ReadOnly)
        src_band = src_ds.GetRasterBand(1)
        driver   = gdal.GetDriverByName("GTiff")
        dst_ds   = driver.Create(
            str(dst_path), src_ds.RasterXSize, src_ds.RasterYSize, 1,
            src_band.DataType,
            options=["COMPRESS=LZW", "TILED=YES", "BLOCKXSIZE=512", "BLOCKYSIZE=512"])
        dst_ds.SetGeoTransform(src_ds.GetGeoTransform())
        dst_ds.SetProjection(src_ds.GetProjection())
        dst_band = dst_ds.GetRasterBand(1)
        nd = src_band.GetNoDataValue()
        if nd is not None:
            dst_band.SetNoDataValue(nd)
        data = src_band.ReadRaster(0, 0, src_ds.RasterXSize, src_ds.RasterYSize)
        dst_band.WriteRaster(0, 0, src_ds.RasterXSize, src_ds.RasterYSize, data)
        dst_band.FlushCache()
        gdal.SieveFilter(src_band, None, dst_band, threshold, connectivity)
        dst_band.FlushCache()
        dst_ds = src_ds = None
        logger.info(f"[sieve] threshold={threshold} px -> {dst_path.name}")
        return True
    except Exception as e:
        logger.warning(f"[sieve] Failed for {src_path.name}: {e}")
        if dst_path.exists():
            dst_path.unlink()
        return False


# ============================================================ confusion matrix
def _compute_confusion_matrix(thr_tif: Path, gt_mask_tif: str,
                               out_json: Path, logger: logging.Logger):
    try:
        import numpy as np
        import rasterio
        from rasterio.enums import Resampling
        from rasterio.warp import reproject
        from sklearn.metrics import confusion_matrix

        with rasterio.open(str(thr_tif)) as ps:
            pred      = ps.read(1)
            pred_nd   = int(ps.nodata) if ps.nodata is not None else 0
            pred_crs  = ps.crs
            pred_tf   = ps.transform
            pred_sh   = (ps.height, ps.width)

        gt_data = np.zeros(pred_sh, dtype=np.uint8)
        with rasterio.open(gt_mask_tif) as gs:
            reproject(source=rasterio.band(gs, 1), destination=gt_data,
                      src_transform=gs.transform, src_crs=gs.crs,
                      dst_transform=pred_tf, dst_crs=pred_crs,
                      resampling=Resampling.nearest,
                      src_nodata=gs.nodata, dst_nodata=0)

        valid  = (pred != pred_nd) & (gt_data != 0)
        pred_v = pred[valid].astype(int)
        gt_v   = gt_data[valid].astype(int)
        if len(pred_v) == 0:
            logger.warning(f"[CM] No valid pixels — skipping {thr_tif.name}")
            return

        cm = confusion_matrix(gt_v, pred_v, labels=[1, 2])
        tn, fp, fn, tp = cm.ravel()
        total     = tp + fp + tn + fn
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        accuracy  = (tp + tn) / total if total > 0 else 0.0

        result = {
            "predicted_tif":    thr_tif.name,
            "gt_mask_tif":      Path(gt_mask_tif).name,
            "confusion_matrix": {"TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn)},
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
        logger.info(f"[CM] Acc={accuracy*100:.2f}%  P={precision*100:.2f}%  "
                    f"R={recall*100:.2f}%  F1={f1*100:.2f}%  → {out_json.name}")
    except Exception as e:
        logger.warning(f"[CM] Failed for {thr_tif.name}: {e}")


# ============================================================ paths helpers
def _build_training_P(d: dict, cfg) -> dict:
    run_tag = d.get("run_tag", "")
    suffix  = f"_{run_tag}" if run_tag else ""
    models_dir = Path(cfg.out_dir) / "01_training"
    models_dir.mkdir(parents=True, exist_ok=True)
    return {"train_dir": models_dir}


def _build_prediction_P(d: dict, cfg) -> dict:
    mosaic_tif = Path(cfg.out_dir) / "03_mosaic" / f"{cfg.run_name}_mosaic.tif"
    return {
        "train_dir":   Path(d["training_model_dir"]),
        "infer_dir":   Path(cfg.out_dir) / "02_inference" / cfg.infer_model,
        "mosaic_tif":  mosaic_tif,
        "clipped_tif": (Path(cfg.out_dir) / "04_agri_clip" / f"{cfg.run_name}_mosaic_clipped.tif"
                        if getattr(cfg, "agri_mask", None) else mosaic_tif),
        "thr_tif":     None,
        "area_json":   None,
    }


def _find_step_fn(step_num: int):
    for num, _name, fn in cc.STEPS:
        if num == step_num:
            return fn
    raise ValueError(f"Step {step_num} not found")


def _delete_if_exists(path) -> bool:
    p = Path(str(path))
    if p.exists():
        p.unlink()
        return True
    return False


def _run_step(cfg, P: dict, step_num: int, logger: logging.Logger | None = None):
    fn = _find_step_fn(step_num)
    try:
        fn(cfg, P)
    except rasterio.errors.RasterioIOError as exc:
        if logger is None:
            raise
        logger.warning(f"[step {step_num}] RasterioIOError — attempting recovery: {exc}")

        # Try to identify the corrupted file from the error message.
        # Rasterio formats errors as: "... /abs/path/to/file.tif, band N: ..."
        import re
        bad_path = None
        m = re.search(r'(/[^\s,]+\.tif)', str(exc), re.IGNORECASE)
        if m:
            candidate = Path(m.group(1).strip())
            if candidate.exists():
                bad_path = candidate

        producer = step_num  # assume current step's output is bad
        if bad_path:
            for key, snum in _KEY_PRODUCER.items():
                p_val = P.get(key)
                if p_val and Path(str(p_val)).resolve() == bad_path.resolve():
                    producer = snum
                    break
            if _delete_if_exists(bad_path):
                logger.warning(f"[step {step_num}] Deleted corrupted file: {bad_path}")

        # Also delete the current step's own output so it re-runs cleanly
        cur_out = P.get(_STEP_OUTPUT_KEY.get(step_num))
        if cur_out:
            _delete_if_exists(cur_out)

        old_overwrite, cfg.overwrite = cfg.overwrite, True
        try:
            if producer != step_num:
                logger.info(f"[step {step_num}] Re-running step {producer} to regenerate input…")
                _find_step_fn(producer)(cfg, P)
            logger.info(f"[step {step_num}] Retrying step {step_num}…")
            fn(cfg, P)
        finally:
            cfg.overwrite = old_overwrite


def _run_thr_steps(cfg, P: dict, thresholds: list,
                   gt_mask: str, sieve_thr: int, sieve_conn: int,
                   logger: logging.Logger):
    """Run steps 5+6 per threshold, then sieve + optional CM."""
    for t in thresholds:
        thr_str = str(t).replace(".", "_")
        thr_dir = Path(cfg.out_dir) / "05_threshold"
        thr_dir.mkdir(parents=True, exist_ok=True)

        thr_tif   = thr_dir / f"{cfg.run_name}_clipped_thr_{thr_str}.tif"
        area_json = Path(cfg.out_dir) / "06_area" / f"{cfg.run_name}_area_thr_{thr_str}.json"

        cfg.threshold = t
        P["thr_tif"]   = thr_tif
        P["area_json"] = area_json

        logger.info(f"[5-6] threshold={t}")
        t0 = time.time()
        _run_step(cfg, P, 5, logger)
        _run_step(cfg, P, 6, logger)
        logger.info(f"  threshold {t} done in {time.time()-t0:.1f}s")

        if gt_mask:
            _compute_confusion_matrix(
                thr_tif, gt_mask,
                thr_dir / f"{cfg.run_name}_clipped_thr_{thr_str}_confusion_matrix.json",
                logger)

        # Sieve
        if sieve_thr > 0:
            sieved = thr_dir / f"{cfg.run_name}_clipped_thr_{thr_str}_sieved.tif"
            ok = _sieve_tif(thr_tif, sieved, sieve_thr, sieve_conn, logger)
            if ok:
                P["thr_tif"]   = sieved
                P["area_json"] = thr_dir / f"{cfg.run_name}_area_thr_{thr_str}_sieved.json"
                _run_step(cfg, P, 6, logger)
                if gt_mask:
                    _compute_confusion_matrix(
                        sieved, gt_mask,
                        thr_dir / f"{cfg.run_name}_clipped_thr_{thr_str}_sieved_confusion_matrix.json",
                        logger)
                # restore
                P["thr_tif"]   = thr_tif
                P["area_json"] = area_json


# ============================================================ per-job
def process_job(d: dict, logger: logging.Logger):
    """Run one classification job (called in a worker thread). Raises on failure."""
    name   = d.get("name", d.get("cls_output_dir", "?"))
    mode   = d.get("mode", "").strip().lower()
    t0     = time.time()

    logger.info(f"[{name}] ── START ───────────────────────────────")
    logger.info(f"[{name}]   mode          : {mode}")
    logger.info(f"[{name}]   crop          : {d.get('crop_name')}")
    logger.info(f"[{name}]   embeddings_dir: {d.get('embeddings_dir')}")
    logger.info(f"[{name}]   cls_output_dir: {d.get('cls_output_dir')}")

    cfg        = _job_to_cc_cfg(d)
    thresholds = d.get("thresholds", [cfg.threshold])
    gt_mask    = d.get("gt_mask_tif", "") or ""
    sieve_thr  = int(d.get("sieve_threshold", 100))
    sieve_conn = int(d.get("sieve_connectivity", 4))

    if mode == "training":
        if not d.get("gt_mask_tif"):
            raise ValueError(f"[{name}] gt_mask_tif is required for training mode")

        P = _build_training_P(d, cfg)
        logger.info(f"[{name}] STEP 1: Training models")
        _run_step(cfg, P, 1, logger)

        # After training, automatically run prediction
        mosaic_tif = Path(cfg.out_dir) / "03_mosaic" / f"{cfg.run_name}_mosaic.tif"
        P_pred = {
            "train_dir":   P["train_dir"],
            "infer_dir":   Path(cfg.out_dir) / "02_inference" / cfg.infer_model,
            "mosaic_tif":  mosaic_tif,
            # When no agri mask, use mosaic directly — avoids large file copy
            "clipped_tif": (Path(cfg.out_dir) / "04_agri_clip" / f"{cfg.run_name}_mosaic_clipped.tif"
                            if getattr(cfg, "agri_mask", None) else mosaic_tif),
            "thr_tif":     None,
            "area_json":   None,
        }
        for step_num, step_name in [(2, "Inference"), (3, "Mosaic"), (4, "Agri-clip")]:
            logger.info(f"[{name}] STEP {step_num}: {step_name}")
            _run_step(cfg, P_pred, step_num, logger)

        _run_thr_steps(cfg, P_pred, thresholds, gt_mask, sieve_thr, sieve_conn, logger)

    elif mode == "prediction":
        if not d.get("training_model_dir"):
            raise ValueError(f"[{name}] training_model_dir is required for prediction mode")
        P = _build_prediction_P(d, cfg)
        for step_num, step_name in [(2, "Inference"), (3, "Mosaic"), (4, "Agri-clip")]:
            logger.info(f"[{name}] STEP {step_num}: {step_name}")
            _run_step(cfg, P, step_num, logger)
        _run_thr_steps(cfg, P, thresholds, gt_mask, sieve_thr, sieve_conn, logger)

    else:
        raise ValueError(f"Unknown mode: {mode!r}. Must be 'training' or 'prediction'.")

    logger.info(f"[{name}] ── SUCCESS  ({time.time()-t0:.0f}s) ─────────────────")


# ============================================================ main
def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]

    config_path = Path(argv[0]) if argv else Path("config_classification.json")
    if not config_path.exists():
        print(f"ERROR: config not found: {config_path}", file=sys.stderr)
        sys.exit(1)

    with open(config_path) as f:
        top = json.load(f)

    base_config   = top.get("base_config", {})
    jobs          = top.get("jobs", [])
    parallel_jobs = int(top.get("parallel_jobs", 1))
    job_timeout   = int(top.get("job_timeout_seconds", 7200))

    if not jobs:
        print("ERROR: 'jobs' list is empty in config", file=sys.stderr)
        sys.exit(1)

    # Logging: use the first job's output dir as root
    log_root = Path(base_config.get(
        "log_dir",
        str(Path(jobs[0].get("cls_output_dir", ".")) / "logs")
    ))
    logger, _lf = setup_logger(log_root)

    logger.info("=" * 70)
    logger.info("Crop Classification Pipeline")
    logger.info("=" * 70)
    logger.info(f"Config        : {config_path.resolve()}")
    logger.info(f"Jobs          : {len(jobs)}")
    logger.info(f"Parallel jobs : {parallel_jobs}")
    logger.info(f"Job timeout   : {job_timeout}s")
    logger.info("=" * 70)

    # Build + validate job configs
    job_configs = []
    for idx, job in enumerate(jobs):
        d    = _build_job_config(base_config, job)
        name = d.get("name", f"job_{idx}")
        required = ["mode", "crop_name", "embeddings_dir", "cls_output_dir"]
        missing  = [k for k in required if not d.get(k)]
        if missing:
            logger.error(f"Job '{name}' missing required keys: {missing}  — SKIPPED")
            continue
        emb_dir = Path(d["embeddings_dir"])
        if not emb_dir.exists():
            logger.error(f"Job '{name}': embeddings_dir not found: {emb_dir}  — SKIPPED")
            continue
        job_configs.append(d)

    if not job_configs:
        logger.error("No valid jobs to run. Exiting.")
        sys.exit(1)

    logger.info(f"Valid jobs queued: {len(job_configs)}")
    failed: list[str] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=parallel_jobs) as pool:
        future_to_cfg = {pool.submit(process_job, d, logger): d for d in job_configs}
        submit_time   = {fut: time.time() for fut in future_to_cfg}
        pending       = set(future_to_cfg.keys())

        while pending:
            done, pending = concurrent.futures.wait(
                pending, timeout=30,
                return_when=concurrent.futures.FIRST_COMPLETED)

            for fut in done:
                d    = future_to_cfg[fut]
                name = d.get("name", d.get("cls_output_dir", "?"))
                try:
                    fut.result()
                    logger.info(f"[{name}] SUCCESS")
                except Exception as exc:
                    logger.error(f"[{name}] FAILED: {exc}", exc_info=True)
                    failed.append(name)

            now = time.time()
            for fut in list(pending):
                elapsed = now - submit_time[fut]
                if elapsed > job_timeout:
                    d    = future_to_cfg[fut]
                    name = d.get("name", "?")
                    logger.error(f"[{name}] TIMED OUT after {elapsed:.0f}s — moving on")
                    failed.append(name)
                    fut.cancel()
                    pending.discard(fut)

    ok = len(job_configs) - len(failed)
    logger.info("=" * 70)
    logger.info(f"Finished: {ok}/{len(job_configs)} job(s) successful")
    if failed:
        logger.error(f"Failed  : {failed}")
    logger.info("=" * 70)
    sys.exit(0 if not failed else 1)


if __name__ == "__main__":
    main()

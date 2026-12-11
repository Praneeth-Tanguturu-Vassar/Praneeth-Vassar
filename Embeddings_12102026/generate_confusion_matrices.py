#!/usr/bin/env python3
"""
generate_confusion_matrices.py
===============================
Backfill script: for each district job × threshold, finds the existing
threshold TIF files (unsieved + sieved), computes confusion matrix against
the GT mask, and saves *_confusion_matrix.json files locally + uploads to S3.

Use this for runs that completed before confusion matrix generation was added
to the pipeline.

S3 TIF paths it looks for:
  {S3_PREFIX}/{district}/prediction/{crop}_{period}_output_{run_tag}/
    ensemble/threshold_{t}/
      {run_name}_{thr_str}.tif           <- unsieved
      {run_name}_{thr_str}_sieved.tif    <- sieved

Output JSON files saved alongside the TIFs:
      {run_name}_{thr_str}_confusion_matrix.json
      {run_name}_{thr_str}_sieved_confusion_matrix.json

How to run:
  python3 generate_confusion_matrices.py

Edit DISTRICT_JOBS at the bottom of this file, then run.
"""

import json
import os
import tempfile
from pathlib import Path

import boto3
import numpy as np
import rasterio
from botocore.client import Config as BotoCfg
from boto3.s3.transfer import TransferConfig
from rasterio.enums import Resampling
from rasterio.warp import reproject
from sklearn.metrics import confusion_matrix


# ══════════════════════════════════════════════════════════════════════
# S3 CONFIG
# ══════════════════════════════════════════════════════════════════════

S3_ENDPOINT   = "https://s3.object.webwerksvmx.com"
S3_BUCKET     = "vaassarlabs"
S3_PREFIX     = "Embeddings_testing/Embeddings_12102026/District"
S3_ACCESS_KEY = os.environ.get("S3_ACCESS_KEY", "K-B1UOFELh9FPLDWWNxvv911xvZDwHEI")
S3_SECRET_KEY = os.environ.get("S3_SECRET_KEY", "fEYnYAMZywE7TQq6ePr6XEWimuf9l5Hj")

# ══════════════════════════════════════════════════════════════════════
# THRESHOLDS
# ══════════════════════════════════════════════════════════════════════

THRESHOLDS = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8]

# ══════════════════════════════════════════════════════════════════════
# DISTRICT JOBS  — same format as run_pipeline.py
#
# Required keys:
#   district        – district name
#   start_month     – "YYYY-MM"
#   n_months        – number of months
#   crop_name       – e.g. "Soybean"
#   gt_mask_tif     – local path to ground-truth label raster
#   run_tag         – tag used in the prediction folder name
#
# Optional:
#   output_base     – local root to save JSON files before uploading
#                     defaults to a system temp dir if not provided
# ══════════════════════════════════════════════════════════════════════

DISTRICT_JOBS = [
    dict(
        district    = "Akola",
        start_month = "2025-07",
        n_months    = 4,
        crop_name   = "Soybean",
        run_tag     = "Using_GT_2025_Final",
        gt_mask_tif = "/home/jovyan/data/deployment/cropClassification/GT_Mask_Soybean_Crop/Akola_Soybean_Balanced_GT_2025.tif",
    ),
]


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


def _s3_key_exists(s3_key: str) -> bool:
    try:
        _s3().head_object(Bucket=S3_BUCKET, Key=s3_key)
        return True
    except Exception:
        return False


def _download(s3_key: str, local_path: Path):
    local_path.parent.mkdir(parents=True, exist_ok=True)
    _s3().download_file(S3_BUCKET, s3_key, str(local_path), Config=_TC)


def _upload(local_path: Path, s3_key: str):
    _s3().upload_file(str(local_path), S3_BUCKET, s3_key, Config=_TC)
    print(f"    [S3↑] s3://{S3_BUCKET}/{s3_key}")


# ══════════════════════════════════════════════════════════════════════
# PERIOD HELPERS
# ══════════════════════════════════════════════════════════════════════

def _compute_end_month(start_month: str, n_months: int) -> str:
    y, m  = (int(v) for v in start_month.split("-"))
    total = y * 12 + (m - 1) + (n_months - 1)
    return f"{total // 12}-{total % 12 + 1:02d}"


def _thr_str(t: float) -> str:
    return str(t).replace(".", "_")


# ══════════════════════════════════════════════════════════════════════
# CONFUSION MATRIX COMPUTATION
# ══════════════════════════════════════════════════════════════════════

def compute_confusion_matrix_json(thr_tif_path: Path,
                                   gt_mask_tif: str) -> dict | None:
    """Compute confusion matrix between predicted TIF and GT mask.

    Returns a dict ready to be written as JSON, or None on failure.
    """
    try:
        with rasterio.open(str(thr_tif_path)) as pred_src:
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
            print(f"    [WARN] No valid overlapping pixels — skipping {thr_tif_path.name}")
            return None

        cm = confusion_matrix(gt_v, pred_v, labels=[1, 2])
        tn, fp, fn, tp = cm.ravel()
        total = tp + fp + tn + fn

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1        = (2 * precision * recall / (precision + recall)
                     if (precision + recall) > 0 else 0.0)
        accuracy  = (tp + tn) / total if total > 0 else 0.0

        return {
            "predicted_tif":    thr_tif_path.name,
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

    except Exception as e:
        print(f"    [ERROR] Failed for {thr_tif_path.name}: {e}")
        return None


# ══════════════════════════════════════════════════════════════════════
# PER-THRESHOLD PROCESSOR
# ══════════════════════════════════════════════════════════════════════

def process_threshold(district: str, run_name: str, period_tag: str,
                      crop: str, run_tag: str, threshold: float,
                      gt_mask_tif: str, work_dir: Path):
    """Download TIFs, compute CM, save JSON, upload to S3."""
    tag      = f"_{run_tag}" if run_tag else ""
    thr_s    = _thr_str(threshold)
    s3_dir   = (f"{S3_PREFIX}/{district}/prediction"
                f"/{crop}_{period_tag}_output{tag}/ensemble/threshold_{threshold}")
    local_dir = work_dir / "tifs"
    local_dir.mkdir(parents=True, exist_ok=True)

    for sieved in (False, True):
        suffix     = "_sieved" if sieved else ""
        tif_name   = f"{run_name}_{thr_s}{suffix}.tif"
        json_name  = f"{run_name}_{thr_s}{suffix}_confusion_matrix.json"
        s3_tif_key = f"{s3_dir}/{tif_name}"
        s3_json_key= f"{s3_dir}/{json_name}"
        local_tif  = local_dir / tif_name
        local_json = work_dir / "json" / json_name

        label = f"threshold={threshold}{'  sieved' if sieved else ''}"
        print(f"  [{label}]", end="  ", flush=True)

        # ── Skip if CM JSON already on S3 ────────────────────────────
        if _s3_key_exists(s3_json_key):
            print(f"CM JSON already on S3 — skipping")
            continue

        # ── Download TIF if not local ─────────────────────────────────
        if not local_tif.exists():
            if not _s3_key_exists(s3_tif_key):
                print(f"TIF not found on S3 — skipping")
                continue
            print(f"downloading TIF ...", end="  ", flush=True)
            try:
                _download(s3_tif_key, local_tif)
            except Exception as e:
                print(f"download failed: {e}")
                continue
        else:
            print(f"TIF local", end="  ", flush=True)

        # ── Compute confusion matrix ──────────────────────────────────
        print(f"computing CM ...", end="  ", flush=True)
        result = compute_confusion_matrix_json(local_tif, gt_mask_tif)
        if result is None:
            continue

        m = result["metrics"]
        print(f"Acc={m['accuracy']}%  Prec={m['precision']}%  "
              f"Rec={m['recall']}%  F1={m['f1_score']}%", end="  ", flush=True)

        # ── Save JSON locally ─────────────────────────────────────────
        local_json.parent.mkdir(parents=True, exist_ok=True)
        with open(local_json, "w") as f:
            json.dump(result, f, indent=2)

        # ── Upload JSON to S3 ─────────────────────────────────────────
        try:
            _upload(local_json, s3_json_key)
        except Exception as e:
            print(f"\n    [ERROR] S3 upload failed: {e}")

        # ── Clean up downloaded TIF to save disk space ────────────────
        if local_tif.exists():
            local_tif.unlink()


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════

def main():
    print("=" * 65)
    print(f"  Districts  : {[j['district'] for j in DISTRICT_JOBS]}")
    print(f"  Thresholds : {THRESHOLDS}")
    print(f"  S3 bucket  : {S3_BUCKET}")
    print("=" * 65)

    with tempfile.TemporaryDirectory(prefix="cm_backfill_") as tmp_root:
        for job in DISTRICT_JOBS:
            district    = job["district"]
            crop        = job["crop_name"]
            start_month = job["start_month"]
            n_months    = job["n_months"]
            run_tag     = job.get("run_tag", "")
            gt_mask_tif = job["gt_mask_tif"]
            end_month   = _compute_end_month(start_month, n_months)
            period_tag  = f"{start_month}_{end_month}"
            run_name    = f"{district}_{crop}_{period_tag}"

            if not Path(gt_mask_tif).exists():
                print(f"\n[{district}] ERROR: gt_mask_tif not found: {gt_mask_tif}")
                continue

            print(f"\n[{district}]  period={period_tag}  run_tag={run_tag}")

            work_dir = Path(tmp_root) / district
            work_dir.mkdir(parents=True, exist_ok=True)

            for t in THRESHOLDS:
                process_threshold(
                    district    = district,
                    run_name    = run_name,
                    period_tag  = period_tag,
                    crop        = crop,
                    run_tag     = run_tag,
                    threshold   = t,
                    gt_mask_tif = gt_mask_tif,
                    work_dir    = work_dir,
                )

    print("\n" + "=" * 65)
    print("Done.")


if __name__ == "__main__":
    main()

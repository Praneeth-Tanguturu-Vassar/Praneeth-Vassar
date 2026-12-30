#!/usr/bin/env python3
"""
Crop_Classification/Crop_Classification.py
==========================================
Crop classification pipeline — 6 sequential steps.

    STEP 1  Training            -> 01_training/
    STEP 2  Inference           -> 02_inference/<model>/
    STEP 3  Mosaic              -> 03_mosaic/
    STEP 4  Agri-mask clipping  -> 04_agri_clip/
    STEP 5  Threshold           -> 05_threshold/
    STEP 6  Area calculation    -> 06_area/

Pixel values through the pipeline
    step 2/3/4 : float32 crop probability [0, 1]  — nodata = -1
    step 5/6   : uint8 class raster
                     0 = nodata (outside agri mask / no prediction)
                     1 = non-crop  (probability <= threshold)
                     2 = crop      (probability >  threshold)

Entry points
-----------
  run_classification(config: dict)
      Programmatic use. config keys mirror the JSON config (see below).

  main()   / python Crop_Classification.py config.json
      Command-line use — reads a JSON config file.

Standalone config JSON keys
---------------------------
Required:
    embeddings_dir   (str) : directory with *_emb.tif tiles
    cls_output_dir   (str) : root directory for all classification output
Optional:
    agri_mask_tif    (str) : path to agri mask raster; None → step 4 skipped
    gt_mask_tif      (str) : ground-truth label raster (required for training)
    crop_name        (str) : default "crop"
    run_name         (str) : used in output file names; default "<agri_stem>_<crop_name>"
    crop_class_value       (int)   default 2
    non_crop_class_value   (int)   default 1
    train_models     (list) : ["rf","xgb","ensemble"]
    infer_model      (str)  : "ensemble"
    max_pixels_per_tile    (int)   default 10000
    max_total_pixels       (int)   default 400000
    test_size              (float) default 0.2
    batch_size             (int)   default 10000
    merge_mode       (str)  : "max" | "min" | "last" | "mean"
    agri_keep_value        (int)   default 1
    clip_resampling  (str)  : "bilinear" | "nearest" | "cubic"
    threshold              (float) default 0.7
    area_crs         (str)  : e.g. "EPSG:32644" (None = auto UTM)
    window_size            (int)   default 2048
    start_step             (int)   1–6
    end_step               (int)   1–6
    overwrite              (bool)  default False
    sieve_threshold        (int)   default 100 (pixels; 0 = disabled)
    sieve_connectivity     (int)   4 or 8

Requires: numpy rasterio scikit-learn xgboost joblib tqdm
"""

from __future__ import annotations

import datetime as _dt
import gc
import glob
import json
import math
import os
import sys
import time
import logging
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import from_origin, rowcol
from rasterio.warp import calculate_default_transform, reproject, transform_bounds
from rasterio.windows import Window
from rasterio.windows import from_bounds as window_from_bounds
from rasterio.windows import transform as window_transform
from tqdm import tqdm

import joblib
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("crop_pipeline")

# ── constants ──────────────────────────────────────────────────────────
NODATA_PROB                = -1.0
OUT_NODATA, OUT_NONCROP, OUT_CROP = 0, 1, 2


# ══════════════════════════════════════════════════════════════════════
# LOGGING HELPER
# ══════════════════════════════════════════════════════════════════════

def _attach_file_log(logger: logging.Logger, output_dir: str, prefix: str):
    """Create OUTPUT_DIR/logs/ and attach a timestamped FileHandler."""
    ist = _dt.timezone(_dt.timedelta(hours=5, minutes=30))
    ts   = _dt.datetime.now(ist).strftime("%Y%m%d_%H%M%S")
    log_dir  = Path(output_dir) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{prefix}_{ts}IST.log"
    fh = logging.FileHandler(log_file)
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s",
                                      datefmt="%Y-%m-%d %H:%M:%S"))
    logger.addHandler(fh)
    logger.info(f"Log file: {log_file}")


# ══════════════════════════════════════════════════════════════════════
# OUTPUT LAYOUT  (deterministic so any step can be re-run on its own)
# ══════════════════════════════════════════════════════════════════════

def build_paths(cfg) -> dict:
    out      = Path(cfg.out_dir)
    name     = cfg.run_name
    thr_tag  = f"{cfg.threshold:g}".replace(".", "_")
    mosaic   = out / "03_mosaic" / f"{name}_mosaic.tif"
    # When no agri mask, skip the copy step and read mosaic directly in step 5/6
    clipped  = (out / "04_agri_clip" / f"{name}_mosaic_clipped.tif"
                if getattr(cfg, "agri_mask", None) else mosaic)
    return {
        "train_dir":   out / "01_training",
        "infer_dir":   out / "02_inference" / cfg.infer_model,
        "mosaic_tif":  mosaic,
        "clipped_tif": clipped,
        "thr_tif":     out / "05_threshold" / f"{name}_clipped_thr_{thr_tag}.tif",
        "area_json":   out / "06_area" / f"{name}_area_thr_{thr_tag}.json",
    }


def windows_for(width: int, height: int, size: int):
    for r in range(0, height, size):
        for c in range(0, width, size):
            yield Window(c, r, min(size, width - c), min(size, height - r))


def float_profile(width, height, crs, transform, nodata=NODATA_PROB) -> dict:
    return {
        "driver": "GTiff", "dtype": "float32", "nodata": nodata, "count": 1,
        "width": width, "height": height, "crs": crs, "transform": transform,
        "compress": "lzw", "predictor": 3,
        "tiled": True, "blockxsize": 256, "blockysize": 256,
        "BIGTIFF": "IF_SAFER",
    }


def tmp_of(path) -> str:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    return f"{path}.tmp"


def must_exist(path, what: str):
    if not Path(path).exists():
        raise FileNotFoundError(f"{what} not found: {path}  (run the previous step first)")


# ══════════════════════════════════════════════════════════════════════
# STEP 1 - TRAINING
# ══════════════════════════════════════════════════════════════════════

def read_tile(path: str):
    with rasterio.open(path) as src:
        data = src.read()
    C, H, W = data.shape
    feats = data.transpose(1, 2, 0).reshape(-1, C).astype(np.float32, copy=False)
    return feats, H, W


def find_label_file(label_path: str) -> str:
    p = Path(label_path)
    if p.is_file() and p.suffix.lower() in (".tif", ".tiff"):
        return str(p)
    tifs = glob.glob(str(p / "*.tif")) + glob.glob(str(p / "*.tiff"))
    if len(tifs) == 1:
        return tifs[0]
    if len(tifs) > 1:
        raise RuntimeError(f"Multiple .tif files in {label_path}. Give the exact file path.")
    raise FileNotFoundError(f"No label .tif found at {label_path}")


def read_labels_for_tile(label_src, tile_path: str) -> np.ndarray:
    with rasterio.open(tile_path) as t:
        bounds, tile_h, tile_w = t.bounds, t.height, t.width
    window = window_from_bounds(bounds.left, bounds.bottom, bounds.right, bounds.top,
                                transform=label_src.transform)
    crop = label_src.read(1, window=window, out_shape=(tile_h, tile_w),
                          resampling=Resampling.nearest, boundless=True, fill_value=0)
    return crop.ravel()


def load_dataset(embed_dir, label_path, crop_val, noncrop_val, max_pixels_per_tile):
    tiles = sorted(glob.glob(os.path.join(embed_dir, "*_emb.tif")))
    if not tiles:
        raise FileNotFoundError(f"No .tif files found in {embed_dir}")
    log.info(f"Found {len(tiles)} embedding tiles.")

    label_file = find_label_file(label_path)
    log.info(f"Label raster: {label_file}")

    all_X, all_y, skipped = [], [], []
    with rasterio.open(label_file) as lab:
        for i, tp in enumerate(tiles, 1):
            log.info(f"  [{i}/{len(tiles)}] {Path(tp).name}")
            try:
                feats, _, _ = read_tile(tp)
                labels = read_labels_for_tile(lab, tp)
            except (rasterio.errors.RasterioError, OSError, ValueError) as e:
                log.warning(f"    Corrupt/unreadable tile, skipping ({e})")
                skipped.append(tp)
                continue

            if labels.size != feats.shape[0]:
                log.warning("    Size mismatch between tile and labels. Skipping.")
                continue

            valid = (labels == noncrop_val) | (labels == crop_val)
            Xt = feats[valid]
            yt = (labels[valid] == crop_val).astype(np.uint8)
            if Xt.shape[0] == 0:
                continue

            finite = np.isfinite(Xt).all(axis=1)
            Xt, yt = Xt[finite], yt[finite]
            if Xt.shape[0] > max_pixels_per_tile:
                idx = np.random.choice(Xt.shape[0], max_pixels_per_tile, replace=False)
                Xt, yt = Xt[idx], yt[idx]

            all_X.append(np.ascontiguousarray(Xt, dtype=np.float32))
            all_y.append(np.ascontiguousarray(yt, dtype=np.uint8))
            log.info(f"    crop={int(yt.sum()):,}  non-crop={int((yt == 0).sum()):,}")

    if skipped:
        log.warning(f"Skipped {len(skipped)} unreadable tiles.")
    if not all_X:
        raise RuntimeError(
            "No labelled pixels collected. Check label CRS/extent vs tiles "
            "and crop_class_value / non_crop_class_value."
        )

    X = np.ascontiguousarray(np.vstack(all_X), dtype=np.float32)
    y = np.ascontiguousarray(np.concatenate(all_y), dtype=np.uint8).ravel()
    log.info(f"Dataset: {X.shape[0]:,} px × {X.shape[1]} feats | "
             f"crop={int(y.sum()):,} ({100 * y.mean():.1f}%)  "
             f"non-crop={int((y == 0).sum()):,} ({100 * (y == 0).mean():.1f}%)")
    return X, y


def subsample_dataset(X, y, max_total_pixels, random_state=42,
                      balance_ratio=2.5):
    """Keep all crop pixels; sample non-crop = n_crop * balance_ratio (1:2.5).
    Falls back to max_total_pixels cap if the balanced set would exceed it."""
    rng = np.random.RandomState(random_state)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)

    n_pos = pos.size
    n_neg = min(int(round(n_pos * balance_ratio)), neg.size)

    # Safety cap so we never exceed max_total_pixels
    if n_pos + n_neg > max_total_pixels:
        n_pos = min(int(round(max_total_pixels / (1 + balance_ratio))), pos.size)
        n_neg = min(max_total_pixels - n_pos, neg.size)

    sel = np.concatenate([
        rng.choice(pos, n_pos, replace=False) if n_pos < pos.size else pos,
        rng.choice(neg, n_neg, replace=False),
    ])
    rng.shuffle(sel)
    log.info(f"Balanced dataset: {X.shape[0]:,} -> {sel.size:,} px  "
             f"(crop={n_pos:,}, non-crop={n_neg:,}, ratio=1:{balance_ratio})")
    return np.ascontiguousarray(X[sel], dtype=np.float32), np.ascontiguousarray(y[sel], dtype=np.uint8)


def make_rf(n_jobs=1, random_state=42):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=300, max_depth=None, min_samples_leaf=5, max_features="sqrt",
            class_weight="balanced", oob_score=True, n_jobs=n_jobs, random_state=random_state)),
    ])


def make_xgb(scale_pos_weight=1.0, n_jobs=-1, random_state=42):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", xgb.XGBClassifier(
            n_estimators=500, learning_rate=0.05, max_depth=6, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=scale_pos_weight, eval_metric="logloss",
            tree_method="hist", n_jobs=n_jobs, random_state=random_state)),
    ])


def make_ensemble(scale_pos_weight=1.0, n_jobs=1, random_state=42):
    rf_clf = RandomForestClassifier(
        n_estimators=300, min_samples_leaf=5, max_features="sqrt",
        class_weight="balanced", n_jobs=1, random_state=random_state)
    xgb_clf = xgb.XGBClassifier(
        n_estimators=500, learning_rate=0.05, max_depth=6, subsample=0.8,
        colsample_bytree=0.8, scale_pos_weight=scale_pos_weight, eval_metric="logloss",
        tree_method="hist", n_jobs=n_jobs, random_state=random_state)
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", VotingClassifier(estimators=[("rf", rf_clf), ("xgb", xgb_clf)],
                                 voting="soft", n_jobs=1)),
    ])


def evaluate(model, X_val, y_val, name) -> dict:
    y_prob = model.predict_proba(X_val)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    names  = ["non-crop", "crop"]
    log.info(f"\n-- Validation: {name} --\n"
             f"{classification_report(y_val, y_pred, target_names=names)}")
    auc = float(roc_auc_score(y_val, y_prob))
    log.info(f"  AUC: {auc:.4f}")
    rep = classification_report(y_val, y_pred, target_names=names, output_dict=True)
    rep["auc"] = auc
    return rep


def step1_train(cfg, P):
    out_dir = P["train_dir"]
    files   = {k: out_dir / f"model_{k}.joblib" for k in cfg.train_models}
    if all(f.exists() for f in files.values()) and not cfg.overwrite:
        log.info(f"[1] Models already exist in {out_dir} — skipping (set overwrite=true to retrain).")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(42)

    X, y = load_dataset(cfg.emb_dir, cfg.label_tif, cfg.crop_class_value,
                        cfg.non_crop_class_value, cfg.max_pixels_per_tile)
    X, y = subsample_dataset(X, y, cfg.max_total_pixels)
    gc.collect()

    spw = float((y == 0).sum()) / max(float(y.sum()), 1.0)
    log.info(f"XGBoost scale_pos_weight = {spw:.2f}")

    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=cfg.test_size, stratify=y, random_state=42)
    log.info(f"Train: {len(y_tr):,}  Val: {len(y_val):,}")

    factories = {
        "rf":       lambda: make_rf(),
        "xgb":      lambda: make_xgb(spw),
        "ensemble": lambda: make_ensemble(spw),
    }
    metrics = {}
    for key in cfg.train_models:
        log.info(f"Fitting {key} ...")
        t0 = time.time()
        model = factories[key]()
        model.fit(X_tr, y_tr)
        metrics[key] = evaluate(model, X_val, y_val, key)
        metrics[key]["fit_seconds"] = round(time.time() - t0, 1)
        if key == "rf":
            metrics[key]["oob_score"] = float(model.named_steps["clf"].oob_score_)
        joblib.dump(model, files[key], compress=3)
        log.info(f"  Saved: {files[key]}")

    joblib.dump({
        "n_features":          int(X.shape[1]),
        "n_pos":               int(y.sum()),
        "n_neg":               int((y == 0).sum()),
        "crop_class_value":    int(cfg.crop_class_value),
        "non_crop_class_value": int(cfg.non_crop_class_value),
    }, out_dir / "train_meta.joblib", compress=3)

    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    log.info(f"[1] Training done. Models + metrics.json in {out_dir}")


# ══════════════════════════════════════════════════════════════════════
# STEP 2 - INFERENCE
# ══════════════════════════════════════════════════════════════════════

def read_tile_with_meta(path):
    with rasterio.open(path) as src:
        data    = src.read()
        profile = src.profile.copy()
    C, H, W = data.shape
    feats   = data.transpose(1, 2, 0).reshape(-1, C).astype(np.float32)
    return feats, np.isfinite(feats).all(axis=1), profile, H, W


def predict_in_batches(model, X, batch_size):
    probs = np.empty(X.shape[0], dtype=np.float32)
    for s in range(0, X.shape[0], batch_size):
        e = min(s + batch_size, X.shape[0])
        probs[s:e] = model.predict_proba(X[s:e])[:, 1]
    return probs


def save_prob_tif(prob_flat, H, W, src_profile, out_path):
    prof = float_profile(W, H, src_profile["crs"], src_profile["transform"])
    tmp  = tmp_of(out_path)
    with rasterio.open(tmp, "w", **prof) as dst:
        dst.write(prob_flat.reshape(H, W).astype(np.float32), 1)
    os.replace(tmp, out_path)


def step2_inference(cfg, P):
    model_path = P["train_dir"] / f"model_{cfg.infer_model}.joblib"
    must_exist(model_path, f"Model '{cfg.infer_model}'")
    model = joblib.load(model_path)

    expected  = None
    meta_path = P["train_dir"] / "train_meta.joblib"
    if meta_path.exists():
        expected = joblib.load(meta_path)["n_features"]

    tiles = sorted(glob.glob(os.path.join(cfg.emb_dir, "*_emb.tif")))
    if not tiles:
        raise FileNotFoundError(f"No .tif tiles found in {cfg.emb_dir}")
    out_root   = P["infer_dir"]
    embed_root = Path(cfg.emb_dir).resolve()
    log.info(f"[2] {len(tiles)} tiles -> {out_root}")

    skipped, done = [], 0
    for i, tp in enumerate(tiles, 1):
        rel      = Path(tp).resolve().relative_to(embed_root)
        out_path = out_root / rel
        if out_path.exists() and not cfg.overwrite:
            done += 1
            continue
        log.info(f"[{i}/{len(tiles)}] {rel}")
        try:
            feats, valid, profile, H, W = read_tile_with_meta(tp)
        except (rasterio.errors.RasterioError, OSError, ValueError) as e:
            log.warning(f"  Corrupt/unreadable tile, skipping ({e})")
            skipped.append(tp)
            continue
        if expected is not None and feats.shape[1] != expected:
            log.error(f"  Feature mismatch (tile={feats.shape[1]}, model={expected}). Skipping.")
            skipped.append(tp)
            continue

        prob = np.full(H * W, NODATA_PROB, dtype=np.float32)
        Xv   = feats[valid]
        if Xv.shape[0]:
            prob[valid] = predict_in_batches(model, Xv, cfg.batch_size)
        save_prob_tif(prob, H, W, profile, str(out_path))
        done += 1

    log.info(f"[2] Inference done: {done}/{len(tiles)} tiles in {out_root}")
    if skipped:
        log.warning(f"Skipped {len(skipped)} tiles.")
    if done == 0:
        raise RuntimeError("Inference produced no output tiles.")


# ══════════════════════════════════════════════════════════════════════
# STEP 3 - MOSAIC
# ══════════════════════════════════════════════════════════════════════

def step3_mosaic(cfg, P):
    in_dir, out_tif = P["infer_dir"], str(P["mosaic_tif"])
    if Path(out_tif).exists() and not cfg.overwrite:
        log.info(f"[3] {out_tif} exists — skipping.")
        return
    files = sorted(glob.glob(os.path.join(in_dir, "**", "*.tif"), recursive=True))
    if not files:
        raise FileNotFoundError(f"No inference tiles in {in_dir}  (run step 2 first)")
    log.info(f"[3] Mosaicking {len(files)} tiles")

    with rasterio.open(files[0]) as ref:
        target_crs = ref.crs
        res_x, res_y = ref.res
        dtype  = ref.dtypes[0]
        nodata = ref.nodata if ref.nodata is not None else NODATA_PROB

    minx = miny = float("inf")
    maxx = maxy = float("-inf")
    good = []
    for f in tqdm(files, desc="Scanning extents"):
        try:
            with rasterio.open(f) as s:
                b = (transform_bounds(s.crs, target_crs, *s.bounds)
                     if s.crs != target_crs else s.bounds)
        except rasterio.errors.RasterioError as e:
            log.warning(f"Unreadable tile skipped: {f} ({e})")
            continue
        good.append(f)
        minx, miny = min(minx, b[0]), min(miny, b[1])
        maxx, maxy = max(maxx, b[2]), max(maxy, b[3])

    minx = math.floor(minx / res_x) * res_x
    maxy = math.ceil(maxy / res_y) * res_y
    maxx = math.ceil((maxx - minx) / res_x) * res_x + minx
    miny = maxy - math.ceil((maxy - miny) / res_y) * res_y
    width  = int(round((maxx - minx) / res_x))
    height = int(round((maxy - miny) / res_y))
    out_transform = from_origin(minx, maxy, res_x, res_y)
    log.info(f"Output size: {width} x {height} px")

    prof = float_profile(width, height, target_crs, out_transform, nodata)
    prof["dtype"] = dtype
    if not np.issubdtype(np.dtype(dtype), np.floating):
        prof.pop("predictor")

    tmp = tmp_of(out_tif)
    with rasterio.open(tmp, "w", **prof) as dst:
        block = np.full((1024, width), nodata, dtype=dtype)
        for r in tqdm(range(0, height, 1024), desc="Initializing"):
            n = min(1024, height - r)
            dst.write(block[:n], 1, window=Window(0, r, width, n))

    with rasterio.open(tmp, "r+") as dst:
        for f in tqdm(good, desc="Merging tiles"):
            try:
                src = rasterio.open(f)
            except rasterio.errors.RasterioError:
                continue
            with src:
                b = (transform_bounds(src.crs, target_crs, *src.bounds)
                     if src.crs != target_crs else src.bounds)
                r0, c0 = rowcol(out_transform, b[0], b[3], op=math.floor)
                r1, c1 = rowcol(out_transform, b[2], b[1], op=math.ceil)
                col_off, row_off = max(0, c0), max(0, r0)
                ww = min(width, c1) - col_off
                wh = min(height, r1) - row_off
                if ww <= 0 or wh <= 0:
                    continue
                win  = Window(col_off, row_off, ww, wh)
                dest = np.full((wh, ww), nodata, dtype=dtype)
                reproject(
                    source=rasterio.band(src, 1), destination=dest,
                    src_transform=src.transform, src_crs=src.crs,
                    dst_transform=window_transform(win, out_transform), dst_crs=target_crs,
                    resampling=Resampling.nearest,
                    src_nodata=src.nodata, dst_nodata=nodata)

            old = dst.read(1, window=win)
            vn, vo = dest != nodata, old != nodata
            if cfg.merge_mode == "max":
                merged = np.where(vn & vo, np.maximum(old, dest), np.where(vn, dest, old))
            elif cfg.merge_mode == "min":
                merged = np.where(vn & vo, np.minimum(old, dest), np.where(vn, dest, old))
            elif cfg.merge_mode == "last":
                merged = np.where(vn, dest, old)
            elif cfg.merge_mode == "mean":
                merged = np.where(vn & vo, (old.astype("float64") + dest.astype("float64")) / 2,
                                  np.where(vn, dest, old)).astype(dtype)
            else:
                raise ValueError(f"Unknown merge_mode: {cfg.merge_mode}")
            dst.write(merged.astype(dtype), 1, window=win)

    os.replace(tmp, out_tif)
    log.info(f"[3] Mosaic written: {out_tif}")


# ══════════════════════════════════════════════════════════════════════
# STEP 4 - AGRI CLIP
# ══════════════════════════════════════════════════════════════════════

def step4_clip(cfg, P):
    in_tif, out_tif = str(P["mosaic_tif"]), str(P["clipped_tif"])
    must_exist(in_tif, "Mosaic")

    # If no agri mask provided, copy mosaic → clipped_tif (step passes through)
    if not cfg.agri_mask:
        log.info("[4] No agri_mask_tif configured — copying mosaic as clipped raster.")
        if Path(out_tif).exists() and not cfg.overwrite:
            log.info(f"[4] {out_tif} exists — skipping.")
            return
        import shutil
        Path(out_tif).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(in_tif, out_tif)
        return

    must_exist(cfg.agri_mask, "Agri mask")
    if Path(out_tif).exists() and not cfg.overwrite:
        log.info(f"[4] {out_tif} exists — skipping.")
        return
    resampling = getattr(Resampling, cfg.clip_resampling)

    with rasterio.open(cfg.agri_mask) as m, rasterio.open(in_tif) as src:
        prof = float_profile(m.width, m.height, m.crs, m.transform)
        wins = list(windows_for(m.width, m.height, cfg.window_size))
        tmp  = tmp_of(out_tif)
        log.info(f"[4] Aligning mosaic to agri-mask grid ({m.width} x {m.height}) and clipping")
        with rasterio.open(tmp, "w", **prof) as dst:
            for win in tqdm(wins, desc="Clipping", unit="blk"):
                keep  = m.read(1, window=win) == cfg.agri_keep_value
                block = np.full((int(win.height), int(win.width)), NODATA_PROB, dtype=np.float32)
                if keep.any():
                    reproject(
                        source=rasterio.band(src, 1), destination=block,
                        src_transform=src.transform, src_crs=src.crs,
                        dst_transform=window_transform(win, m.transform), dst_crs=m.crs,
                        resampling=resampling,
                        src_nodata=src.nodata if src.nodata is not None else NODATA_PROB,
                        dst_nodata=NODATA_PROB)
                    block[~keep] = NODATA_PROB
                dst.write(block, 1, window=win)
    os.replace(tmp, out_tif)
    log.info(f"[4] Clipped raster written: {out_tif}")


# ══════════════════════════════════════════════════════════════════════
# STEP 5 - THRESHOLD
# ══════════════════════════════════════════════════════════════════════

def step5_threshold(cfg, P):
    in_tif, out_tif = str(P["clipped_tif"]), str(P["thr_tif"])
    must_exist(in_tif, "Clipped raster")
    if Path(out_tif).exists() and not cfg.overwrite:
        log.info(f"[5] {out_tif} exists — skipping.")
        return

    with rasterio.open(in_tif) as src:
        prof = {
            "driver": "GTiff", "dtype": "uint8", "nodata": OUT_NODATA, "count": 1,
            "width": src.width, "height": src.height, "crs": src.crs,
            "transform": src.transform, "compress": "lzw",
            "tiled": True, "blockxsize": 256, "blockysize": 256, "BIGTIFF": "IF_SAFER",
        }
        wins = list(windows_for(src.width, src.height, cfg.window_size))
        tmp  = tmp_of(out_tif)
        log.info(f"[5] Threshold > {cfg.threshold}  (2=crop, 1=non-crop, 0=nodata)")
        with rasterio.open(tmp, "w", **prof) as dst:
            for win in tqdm(wins, desc="Thresholding", unit="blk"):
                prob    = src.read(1, window=win)
                invalid = ~np.isfinite(prob) | (prob < 0)
                if src.nodata is not None:
                    invalid |= prob == src.nodata
                out = np.where(prob > cfg.threshold, OUT_CROP, OUT_NONCROP).astype(np.uint8)
                out[invalid] = OUT_NODATA
                dst.write(out, 1, window=win)
    os.replace(tmp, out_tif)
    log.info(f"[5] Class raster written: {out_tif}")


# ══════════════════════════════════════════════════════════════════════
# STEP 6 - AREA
# ══════════════════════════════════════════════════════════════════════

def utm_crs_for(src) -> CRS:
    l, b, r, t = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
    lon, lat = (l + r) / 2, (b + t) / 2
    zone = int((lon + 180) / 6) + 1
    return CRS.from_epsg((32600 if lat >= 0 else 32700) + zone)


def step6_area(cfg, P):
    in_tif     = str(P["thr_tif"])
    must_exist(in_tif, "Threshold raster")
    class_names = {OUT_NONCROP: "non_crop", OUT_CROP: f"crop_{cfg.crop_name}"}
    area_ha     = defaultdict(float)
    counts      = defaultdict(int)

    with rasterio.open(in_tif) as src:
        if src.crs is None:
            raise ValueError("Class raster has no CRS — cannot compute area.")
        if cfg.area_crs:
            dst_crs = CRS.from_user_input(cfg.area_crs)
        elif src.crs.is_projected:
            dst_crs = src.crs
        else:
            dst_crs = utm_crs_for(src)

        if src.crs != dst_crs:
            dst_tf, dw, dh = calculate_default_transform(
                src.crs, dst_crs, src.width, src.height, *src.bounds)
            reproj = True
        else:
            dst_tf, dw, dh, reproj = src.transform, src.width, src.height, False

        pixel_ha = abs(dst_tf.a * dst_tf.e) / 10_000.0
        log.info(f"[6] Area in {dst_crs.to_string()}  | pixel = {pixel_ha * 10000:.2f} m²")

        for win in tqdm(list(windows_for(dw, dh, cfg.window_size)), desc="Area", unit="blk"):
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

    rows  = [{"class_value": k, "class_name": class_names.get(k, f"class_{k}"),
               "pixels": counts[k], "area_ha": round(area_ha[k], 2),
               "area_km2": round(area_ha[k] / 100, 4)} for k in sorted(area_ha)]
    total = round(sum(area_ha.values()), 2)

    P["area_json"].parent.mkdir(parents=True, exist_ok=True)
    with open(P["area_json"], "w") as f:
        json.dump({"input": in_tif, "area_crs": dst_crs.to_string(),
                   "threshold": cfg.threshold, "classes": rows, "total_ha": total}, f, indent=2)

    print("\nClass-wise area (ha):")
    for r in rows:
        print(f"  Class {r['class_value']} ({r['class_name']}): {r['area_ha']:,.2f} ha")
    print(f"  Total: {total:,.2f} ha")
    log.info(f"[6] Area report: {P['area_json']}")


# ══════════════════════════════════════════════════════════════════════
# STEPS REGISTRY
# ══════════════════════════════════════════════════════════════════════

STEPS = [
    (1, "Training",           step1_train),
    (2, "Inference",          step2_inference),
    (3, "Mosaic",             step3_mosaic),
    (4, "Agri clipping",      step4_clip),
    (5, "Threshold",          step5_threshold),
    (6, "Area calculation",   step6_area),
]


# ══════════════════════════════════════════════════════════════════════
# CONFIG BUILDER  (dict → SimpleNamespace)
# ══════════════════════════════════════════════════════════════════════

_DEFAULTS = dict(
    crop_name            = "crop",
    run_name             = None,
    crop_class_value     = 2,
    non_crop_class_value = 1,
    train_models         = ["rf", "xgb", "ensemble"],
    infer_model          = "ensemble",
    max_pixels_per_tile  = 10_000,
    max_total_pixels     = 400_000,
    test_size            = 0.2,
    batch_size           = 10_000,
    merge_mode           = "max",
    agri_mask            = None,
    agri_keep_value      = 1,
    clip_resampling      = "bilinear",
    threshold            = 0.7,
    area_crs             = None,
    window_size          = 2048,
    start_step           = 1,
    end_step             = 6,
    overwrite            = False,
    sieve_threshold      = 100,
    sieve_connectivity   = 4,
    label_tif            = "",
)


def build_config(d: dict) -> SimpleNamespace:
    """Build a SimpleNamespace cfg from a config dict (with defaults)."""
    cfg = SimpleNamespace(**{**_DEFAULTS, **d})

    # Normalise key aliases
    if hasattr(cfg, "embeddings_dir"):
        cfg.emb_dir = cfg.embeddings_dir
    if hasattr(cfg, "cls_output_dir"):
        cfg.out_dir = cfg.cls_output_dir
    if hasattr(cfg, "gt_mask_tif"):
        cfg.label_tif = cfg.gt_mask_tif or ""
    if hasattr(cfg, "agri_mask_tif"):
        cfg.agri_mask = cfg.agri_mask_tif

    if not cfg.run_name:
        mask_stem = Path(cfg.agri_mask).stem if cfg.agri_mask else "run"
        cfg.run_name = f"{mask_stem}_{cfg.crop_name}"

    for k in list(cfg.train_models):
        if k not in ("rf", "xgb", "ensemble"):
            raise ValueError(f"Unknown model in train_models: {k}")
    if cfg.clip_resampling not in ("nearest", "bilinear", "cubic"):
        raise ValueError("clip_resampling must be nearest, bilinear or cubic")

    return cfg


# ══════════════════════════════════════════════════════════════════════
# PROGRAMMATIC ENTRY POINT
# ══════════════════════════════════════════════════════════════════════

def run_classification(config: dict, thresholds: list | None = None) -> Path:
    """
    Run the full (or partial) crop-classification pipeline.

    Parameters
    ----------
    config     : dict — see module docstring for keys.
    thresholds : list of float — if provided, runs steps 5+6 for each threshold
                 value.  Overrides config["threshold"].

    Returns
    -------
    Path — cls_output_dir
    """
    cfg = build_config(config)
    Path(cfg.out_dir).mkdir(parents=True, exist_ok=True)
    _attach_file_log(log, cfg.out_dir, "classification")

    log.info(f"Run: {cfg.run_name} | steps {cfg.start_step}–{cfg.end_step} | out: {cfg.out_dir}")
    thresholds = thresholds or [cfg.threshold]
    P = build_paths(cfg)
    _run_steps_simple(cfg, P, thresholds)
    return Path(cfg.out_dir)


# ══════════════════════════════════════════════════════════════════════
# STANDALONE DRIVER (python Crop_Classification.py config.json)
# ══════════════════════════════════════════════════════════════════════

def _run_steps_simple(cfg, P, thresholds):
    """Execute STEPS with per-threshold handling for steps 5 & 6."""
    t_all = time.time()
    # Steps 1-4
    for num, name, fn in STEPS:
        if not (cfg.start_step <= num <= cfg.end_step):
            continue
        if num >= 5:
            break
        log.info(f"\n{'=' * 70}\nSTEP {num}: {name}\n{'=' * 70}")
        t0 = time.time()
        fn(cfg, P)
        log.info(f"STEP {num} finished in {time.time() - t0:.1f}s")

    # Steps 5-6 per threshold
    if cfg.start_step <= 5 <= cfg.end_step:
        for t in thresholds:
            cfg.threshold = t
            thr_tag = f"{t:g}".replace(".", "_")
            P["thr_tif"]   = Path(cfg.out_dir) / "05_threshold" / f"{cfg.run_name}_clipped_thr_{thr_tag}.tif"
            P["area_json"] = Path(cfg.out_dir) / "06_area"      / f"{cfg.run_name}_area_thr_{thr_tag}.json"
            if cfg.start_step <= 5:
                log.info(f"\n{'=' * 70}\nSTEP 5: Threshold (thr={t})\n{'=' * 70}")
                step5_threshold(cfg, P)
            if 6 <= cfg.end_step:
                log.info(f"\n{'=' * 70}\nSTEP 6: Area (thr={t})\n{'=' * 70}")
                step6_area(cfg, P)
    log.info(f"\nPipeline finished in {time.time() - t_all:.1f}s.  Outputs in {cfg.out_dir}")


def main():
    argv = sys.argv[1:]
    if not argv:
        print(__doc__)
        sys.exit(0)

    config_path = Path(argv[0])
    if not config_path.exists():
        print(f"ERROR: config file not found: {config_path}", file=sys.stderr)
        sys.exit(1)

    with open(config_path) as f:
        config = json.load(f)

    cfg        = build_config(config)
    thresholds = config.get("thresholds", [cfg.threshold])
    P          = build_paths(cfg)

    Path(cfg.out_dir).mkdir(parents=True, exist_ok=True)
    _attach_file_log(log, cfg.out_dir, "classification")
    log.info(f"Config: {config_path.resolve()}")
    log.info(f"Run: {cfg.run_name}  steps {cfg.start_step}–{cfg.end_step}")
    log.info(f"Embeddings dir: {cfg.emb_dir}")
    log.info(f"Output dir: {cfg.out_dir}")

    _run_steps_simple(cfg, P, thresholds)


if __name__ == "__main__":
    main()

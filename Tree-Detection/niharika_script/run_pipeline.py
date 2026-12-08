"""
Full pipeline:
  Stage 0 — Data Preparation
            Tile the input RGB GeoTIFF(s) into 640×640 patches and convert
            Tree_samples_added.shp annotations → YOLO bounding-box label files.
            Produces a ready-to-train dataset folder + data.yaml.

  Stage 1 — Model Retraining
            Fine-tune the Niharika base model (Yolo_mclpc.pt) on the prepared
            dataset.

  Stage 2 — Inference
            Run the village satellite-tile download + YOLO detection pipeline
            (from yolo_inference_stand_dec5.py) using the freshly trained
            best.pt weights and save results with the suffix
            _using_niharika_model_retrained.

Usage
-----
    python run_pipeline.py

Edit the SETTINGS block below, then run on the ML training server.

Requires:   ultralytics  geopandas  rasterio  requests  pillow  numpy
            torch  torchvision  pyproj  shapely  scikit-learn
"""

import argparse
import concurrent.futures
import csv
import difflib
import gc
import io
import itertools
import math
import os
import re
import shutil
import sys
import textwrap
import time
import warnings

# conda's old proj.db can clash with rasterio's: point GDAL/PROJ at pyproj's
# data dir BEFORE rasterio is imported
try:
    import pyproj
    os.environ["PROJ_DATA"] = os.environ["PROJ_LIB"] = pyproj.datadir.get_data_dir()
except Exception:
    pass

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
import torch
from PIL import Image
from rasterio.transform import from_origin
from rasterio.windows import Window
from rasterio.windows import transform as win_transform
from requests.adapters import HTTPAdapter
from shapely.geometry import Polygon, box as sbox
from torchvision.ops import nms
from ultralytics import YOLO

warnings.filterwarnings("ignore")
Image.MAX_IMAGE_PIXELS = None

# ======================================================================= SETTINGS: EDIT THESE

# ---------------------------------------------------------------------------
# Stage 0 — Data preparation inputs
# ---------------------------------------------------------------------------

# Ground-truth shapefile with tree annotations (polygons or points)
GT_SHP = "/home/praneeth/data/deployment/Assam-POC/Tree_detection/GT_mask_for_Tree_Detection_08122026/Tree_samples_added.shp"

# One or more RGB GeoTIFFs that the shapefile was digitised on.
# Can be a single path string OR a list of paths OR a directory of .tif files.
RGB_INPUT = "/home/praneeth/data/deployment/Assam-POC/Tree_detection/sivraj/RGB_NIR/AssamLR_15HD_RGBN_BBA_24Q1_R078C089.tif"

# Where the prepared YOLO dataset will be written  ← Stage 0 OUTPUT / Stage 1 INPUT
#   <DATASET_DIR>/images/train/   <DATASET_DIR>/images/val/
#   <DATASET_DIR>/labels/train/   <DATASET_DIR>/labels/val/
#   <DATASET_DIR>/data.yaml
# This folder is created automatically; choose any path with enough disk space.
DATASET_DIR = "/home/praneeth/data/deployment/Assam-POC/Tree_detection/GT_mask_for_Tree_Detection_08122026/yolo_dataset"

# Tile size in pixels (must match IMGSZ used for training)
TILE_SIZE   = 640
# Overlap fraction between adjacent tiles (0.0–0.5; 0.2 gives 20 % overlap)
TILE_OVERLAP = 0.2
# Fraction of tiles held out for validation (0.2 = 20 %)
VAL_SPLIT   = 0.2
# Minimum fraction of a tree bounding box that must fall inside a tile to be
# kept as a label (0.3 = at least 30 % of the box area must be visible)
MIN_VISIBILITY = 0.3
# For point annotations: half-side of the synthetic bounding box in pixels
#   (only used when GT_SHP contains Point geometries)
POINT_BOX_PX = 15
# Image format for the saved tiles ("PNG" is lossless; "JPEG" is smaller)
TILE_FORMAT = "PNG"
# Random seed for the train/val split
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Stage 1 — Training
# ---------------------------------------------------------------------------

# Starting weights (the Niharika pre-trained model)
YOLO_MCLPC_PT = "/home/praneeth/data/deployment/Assam-POC/Tree_detection/niharika-model/Yolo_mclpc.pt"
# Where to save the training run (best.pt, last.pt, charts …)
TRAIN_PROJECT = "/home/praneeth/data/deployment/Assam-POC/Tree_detection/niharika-model"
TRAIN_NAME    = "retrain_using_niharika_model_retrained"
EPOCHS        = 60
IMGSZ         = 640      # must equal TILE_SIZE
BATCH         = 8
LR0           = 0.002    # gentle LR so existing knowledge is not forgotten
PATIENCE      = 20
RESUME        = False    # True = resume an interrupted run (point YOLO_MCLPC_PT to last.pt)
TRAIN_DEVICE  = None     # e.g. 0 or "cpu"; None = auto

# ---------------------------------------------------------------------------
# Stage 2 — Inference
# ---------------------------------------------------------------------------

# Village / area selection (same as in yolo_inference_stand_dec5.py)
VILLAGE_SHP    = "/media/vassarml/HDD/TREE_DETECTION/28_district_mandal_village_boundary_shapefile/AP_Village/AP_Village.shp"
DISTRICT_SHP   = None
MANDAL_SHP     = None
DISTRICT_FIELD = None
MANDAL_FIELD   = None
VILLAGE_FIELD  = None

SELECT_DISTRICTS = ["Eluru"]
SELECT_MANDALS   = ["Pedavegi"]
SELECT_VILLAGES  = ["RAMASINGAVARAM"]   # [] = all villages of the chosen mandal(s)
LIST             = None   # "districts" | "mandals" | "villages" to list names then stop

# Output directory for inference results
OUTPUT_DIR    = "/home/praneeth/data/deployment/Assam-POC/Tree_detection/niharika-model"
SCRATCH_DIR   = None     # None = <OUTPUT_DIR>/_scratch
SAVE_FORMAT   = "shp"    # "shp" or "geojson"
OUTPUT_CRS    = None     # None = keep imagery CRS (EPSG:3857)

# Suffix appended to every output file name
OUTPUT_SUFFIX  = "_using_niharika_model_retrained"

DELETE_RGB     = False
PREFETCH       = 1
DRY_RUN        = False
LIMIT_VILLAGES = 0

# Download settings
SOURCE     = "Satellite"
ZOOM       = 20
RES        = 0.14928
DL_THREADS = 32
DL_JPEG    = False
RETRIES    = 3

# Inference settings
TILE          = 640
OVERLAP       = 0.4
CONF          = 0.25
TILE_NMS_IOU  = 0.5
MERGE_IOU     = 0.35
EDGE_BUFFER   = 40
SHRINK        = 0.0
INF_BATCH     = 8
MAX_DET       = 3000
AUGMENT       = False
HALF          = True
INF_DEVICE    = None     # None = auto

# =============================================================================


# ---------------------------------------------------------------------------
# Constants shared by both tile-downloader and inference stages
# ---------------------------------------------------------------------------
TILE_URLS = {
    "SATELLITE":     "https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
    "HYBRID":        "https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}",
    "ROADMAP":       "https://mt1.google.com/vt/lyrs=m&x={x}&y={y}&z={z}",
    "TERRAIN":       "https://mt1.google.com/vt/lyrs=p&x={x}&y={y}&z={z}",
    "OPENSTREETMAP": "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
}
EARTH_R = 6378137.0
TS      = 256
WKT_3857 = (
    'PROJCS["WGS 84 / Pseudo-Mercator",GEOGCS["WGS 84",DATUM["WGS_1984",'
    'SPHEROID["WGS 84",6378137,298.257223563]],'
    'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],'
    'PROJECTION["Mercator_1SP"],PARAMETER["central_meridian",0],'
    'PARAMETER["scale_factor",1],PARAMETER["false_easting",0],'
    'PARAMETER["false_northing",0],UNIT["metre",1],'
    'AXIS["Easting",EAST],AXIS["Northing",NORTH],'
    'EXTENSION["PROJ4","+proj=merc +a=6378137 +b=6378137 +lat_ts=0 '
    '+lon_0=0 +x_0=0 +y_0=0 +k=1 +units=m +nadgrids=@null +wktext +no_defs"]]'
)

MANDAL_PATTERNS   = [r"^block_name$", r"mandal.*nam", r"^mandal$",
                     r"block.*nam", r"block", r"mandal|mndl|mand"]
DISTRICT_PATTERNS = [r"^district_n", r"dist.*nam", r"^district$", r"district|dist"]
VILLAGE_PATTERNS  = [r"^village_na", r"village.*nam", r"^village$", r"vill"]
SKIP_COLS         = re.compile(r"uu|uid|code|_id$|^id$|cod$", re.I)


# =============================================================================
# STAGE 0 — DATA PREPARATION
# =============================================================================

def _collect_rgb_files(rgb_input) -> list:
    """Return a sorted list of GeoTIFF paths from a path string, list, or directory."""
    if isinstance(rgb_input, (list, tuple)):
        paths = list(rgb_input)
    elif os.path.isdir(rgb_input):
        paths = sorted(
            os.path.join(rgb_input, f)
            for f in os.listdir(rgb_input)
            if f.lower().endswith((".tif", ".tiff"))
        )
        if not paths:
            sys.exit(f"[PREP] ERROR: no .tif/.tiff files found in '{rgb_input}'")
    elif os.path.isfile(rgb_input):
        paths = [rgb_input]
    else:
        sys.exit(f"[PREP] ERROR: RGB_INPUT not found: '{rgb_input}'")
    return paths


def _geom_to_pixel_bbox(geom, transform, img_w, img_h, is_point, point_box_px):
    """
    Convert a Shapely geometry (in image CRS) to a pixel bounding box
    (col_min, row_min, col_max, row_max), clipped to image bounds.
    Returns None if the geometry has no overlap with the image.
    """
    if is_point:
        cx, cy = geom.x, geom.y
        col, row = ~transform * (cx, cy)
        col, row = int(round(col)), int(round(row))
        return (max(0, col - point_box_px), max(0, row - point_box_px),
                min(img_w - 1, col + point_box_px), min(img_h - 1, row + point_box_px))
    else:
        minx, miny, maxx, maxy = geom.bounds
        c0, r1 = ~transform * (minx, miny)   # miny → lower → larger row
        c1, r0 = ~transform * (maxx, maxy)
        col_min, col_max = int(math.floor(min(c0, c1))), int(math.ceil(max(c0, c1)))
        row_min, row_max = int(math.floor(min(r0, r1))), int(math.ceil(max(r0, r1)))
        col_min = max(0, col_min); row_min = max(0, row_min)
        col_max = min(img_w - 1, col_max); row_max = min(img_h - 1, row_max)
        if col_max <= col_min or row_max <= row_min:
            return None
        return col_min, row_min, col_max, row_max


def _bbox_to_yolo(col_min, row_min, col_max, row_max, tile_w, tile_h):
    """Convert pixel bbox (relative to tile) to YOLO normalised format."""
    cx = (col_min + col_max) / 2.0 / tile_w
    cy = (row_min + row_max) / 2.0 / tile_h
    bw = (col_max - col_min) / tile_w
    bh = (row_max - row_min) / tile_h
    return cx, cy, bw, bh


def _tile_one_raster(src_path: str, annotations: gpd.GeoDataFrame,
                     img_out_dir: str, lbl_out_dir: str,
                     tile_size: int, overlap: float,
                     min_vis: float, point_box_px: int,
                     tile_fmt: str, prefix: str) -> int:
    """
    Tile a single GeoTIFF and produce image + label files.
    Returns the number of tiles written (with at least one annotation).
    """
    ext = ".png" if tile_fmt.upper() == "PNG" else ".jpg"
    written = 0

    with rasterio.open(src_path) as src:
        # Reproject annotations to match the raster CRS
        ann = annotations.to_crs(src.crs)

        # Detect geometry type
        geom_types = ann.geometry.geom_type.unique()
        is_point   = all(gt in ("Point", "MultiPoint") for gt in geom_types)

        # Pre-filter: keep only annotations that intersect the raster extent
        raster_box = sbox(*src.bounds)
        ann = ann[ann.geometry.intersects(raster_box)].copy()
        if ann.empty:
            print(f"  [PREP] No annotations overlap {os.path.basename(src_path)} — skipping")
            return 0

        step = max(1, int(tile_size * (1 - overlap)))
        h, w = src.height, src.width

        col_starts = list(range(0, max(w - tile_size, 0) + 1, step))
        if col_starts and col_starts[-1] + tile_size < w:
            col_starts.append(w - tile_size)
        if not col_starts:
            col_starts = [0]

        row_starts = list(range(0, max(h - tile_size, 0) + 1, step))
        if row_starts and row_starts[-1] + tile_size < h:
            row_starts.append(h - tile_size)
        if not row_starts:
            row_starts = [0]

        tile_idx = 0
        for row_off in row_starts:
            for col_off in col_starts:
                tile_w = min(tile_size, w - col_off)
                tile_h = min(tile_size, h - row_off)
                win    = Window(col_off, row_off, tile_w, tile_h)
                t      = win_transform(win, src.transform)

                # Read RGB patch
                data = src.read(window=win)
                if data.shape[0] > 3:
                    data = data[:3]
                elif data.shape[0] < 3:
                    pad  = np.zeros((3 - data.shape[0], tile_h, tile_w), data.dtype)
                    data = np.concatenate([data, pad], axis=0)
                if data.dtype != np.uint8:
                    mx = float(data.max())
                    data = (data.astype(np.float32) * 255.0 / mx).astype(np.uint8) if mx > 0 \
                           else data.astype(np.uint8)

                # Skip tiles that are mostly black / nodata
                if (data == 0).mean() > 0.90:
                    tile_idx += 1
                    continue

                # Tile bounding box in map coordinates
                tile_box = sbox(
                    min(t * (0, 0))[0], min(t * (0, 0))[1],
                    max(t * (tile_w, tile_h))[0], max(t * (tile_w, tile_h))[1],
                )
                # Cleaner: use rasterio bounds
                from rasterio.transform import array_bounds
                rb = array_bounds(tile_h, tile_w, t)
                tile_box = sbox(*rb)

                # Find annotations intersecting this tile
                cands = ann[ann.geometry.intersects(tile_box)]
                yolo_lines = []
                for _, row in cands.iterrows():
                    geom  = row.geometry
                    # For multi-geometries, explode to parts
                    parts = [geom] if geom.geom_type not in ("MultiPolygon", "MultiPoint") \
                            else list(geom.geoms)
                    for part in parts:
                        bbox = _geom_to_pixel_bbox(
                            part, t, tile_w, tile_h, is_point, point_box_px
                        )
                        if bbox is None:
                            continue
                        c0, r0, c1, r1 = bbox
                        # Clip to tile
                        c0 = max(0, c0 - col_off) if False else max(0, c0)
                        # bbox is already in tile-local pixels from _geom_to_pixel_bbox
                        # (it uses ~t which maps map→pixel-within-tile)
                        box_area = (c1 - c0) * (r1 - r0)
                        if box_area <= 0:
                            continue
                        # Visibility check for polygons
                        if not is_point:
                            full_bbox = _geom_to_pixel_bbox(
                                part, src.transform, w, h, False, point_box_px
                            )
                            if full_bbox is not None:
                                fc0, fr0, fc1, fr1 = full_bbox
                                full_area = max(1, (fc1 - fc0) * (fr1 - fr0))
                                if box_area / full_area < min_vis:
                                    continue
                        cx, cy, bw, bh = _bbox_to_yolo(c0, r0, c1, r1, tile_w, tile_h)
                        # Clamp
                        cx  = min(max(cx, 0.0), 1.0)
                        cy  = min(max(cy, 0.0), 1.0)
                        bw  = min(max(bw, 0.001), 1.0)
                        bh  = min(max(bh, 0.001), 1.0)
                        yolo_lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

                # Only write tiles that have at least one valid annotation
                if not yolo_lines:
                    tile_idx += 1
                    continue

                stem = f"{prefix}_{tile_idx:05d}"

                # Pad to square if needed
                if tile_w < tile_size or tile_h < tile_size:
                    full = np.zeros((3, tile_size, tile_size), np.uint8)
                    full[:, :tile_h, :tile_w] = data
                    data = full

                img_arr = np.transpose(data, (1, 2, 0))
                img_pil = Image.fromarray(img_arr)
                img_pil.save(os.path.join(img_out_dir, stem + ext))

                with open(os.path.join(lbl_out_dir, stem + ".txt"), "w") as fh:
                    fh.write("\n".join(yolo_lines) + "\n")

                written += 1
                tile_idx += 1

    return written


def prepare_dataset() -> str:
    """
    Convert RGB GeoTIFF(s) + GT_SHP → YOLO dataset folder.
    Returns path to the generated data.yaml.
    """
    print("\n" + "=" * 70)
    print("STAGE 0 — DATA PREPARATION")
    print(f"  GT shapefile : {GT_SHP}")
    print(f"  RGB input    : {RGB_INPUT}")
    print(f"  Dataset dir  : {DATASET_DIR}")
    print("=" * 70)

    if not os.path.exists(GT_SHP):
        sys.exit(f"[PREP] ERROR: GT shapefile not found: {GT_SHP}")

    rgb_files = _collect_rgb_files(RGB_INPUT)
    print(f"[PREP] Found {len(rgb_files)} RGB file(s):")
    for p in rgb_files:
        print(f"  {p}")

    # Load annotations
    annotations = gpd.read_file(GT_SHP)
    if annotations.crs is None:
        sys.exit("[PREP] ERROR: GT shapefile has no CRS defined. "
                 "Please set a CRS (e.g. EPSG:4326 or the raster CRS).")
    annotations = annotations[
        annotations.geometry.notna() & ~annotations.geometry.is_empty
    ].copy()
    print(f"[PREP] Loaded {len(annotations)} annotation(s) from shapefile.")

    geom_types = annotations.geometry.geom_type.unique()
    print(f"[PREP] Geometry types: {geom_types}")

    # Build output directory structure
    for split in ("train", "val"):
        os.makedirs(os.path.join(DATASET_DIR, "images", split), exist_ok=True)
        os.makedirs(os.path.join(DATASET_DIR, "labels", split), exist_ok=True)

    # Tile each RGB file → dump into a temporary 'all' pool
    all_img_dir = os.path.join(DATASET_DIR, "_all_images")
    all_lbl_dir = os.path.join(DATASET_DIR, "_all_labels")
    os.makedirs(all_img_dir, exist_ok=True)
    os.makedirs(all_lbl_dir, exist_ok=True)

    total_written = 0
    for idx, rgb_path in enumerate(rgb_files):
        prefix = f"raster{idx:03d}"
        print(f"[PREP] Tiling {os.path.basename(rgb_path)} …")
        n = _tile_one_raster(
            rgb_path, annotations,
            all_img_dir, all_lbl_dir,
            TILE_SIZE, TILE_OVERLAP,
            MIN_VISIBILITY, POINT_BOX_PX,
            TILE_FORMAT, prefix,
        )
        print(f"  → {n} annotated tile(s) written")
        total_written += n

    if total_written == 0:
        sys.exit(
            "[PREP] ERROR: no annotated tiles were produced.\n"
            "  Check that GT_SHP and RGB_INPUT overlap spatially and "
            "that the shapefile CRS is correct."
        )
    print(f"[PREP] Total annotated tiles: {total_written}")

    # Train / val split
    import random
    random.seed(RANDOM_SEED)
    stems = sorted(
        os.path.splitext(f)[0]
        for f in os.listdir(all_img_dir)
        if not f.startswith(".")
    )
    random.shuffle(stems)
    n_val   = max(1, int(len(stems) * VAL_SPLIT))
    val_set = set(stems[:n_val])
    ext_img = ".png" if TILE_FORMAT.upper() == "PNG" else ".jpg"

    for stem in stems:
        split = "val" if stem in val_set else "train"
        for src_dir, dst_dir, file_ext in (
            (all_img_dir, os.path.join(DATASET_DIR, "images", split), ext_img),
            (all_lbl_dir, os.path.join(DATASET_DIR, "labels", split), ".txt"),
        ):
            src = os.path.join(src_dir, stem + file_ext)
            dst = os.path.join(dst_dir, stem + file_ext)
            if os.path.exists(src):
                shutil.copy2(src, dst)

    # Clean up temp pool
    shutil.rmtree(all_img_dir, ignore_errors=True)
    shutil.rmtree(all_lbl_dir, ignore_errors=True)

    n_train = len(stems) - len(val_set)
    print(f"[PREP] Split: {n_train} train  /  {len(val_set)} val")

    # Write data.yaml
    yaml_path = os.path.join(DATASET_DIR, "data.yaml")
    with open(yaml_path, "w") as fh:
        fh.write(textwrap.dedent(f"""\
            # Auto-generated by run_pipeline.py
            path: {DATASET_DIR}
            train: images/train
            val:   images/val
            nc: 1
            names: ['Tree']
        """))
    print(f"[PREP] data.yaml written: {yaml_path}")
    print(f"[PREP] Stage 0 complete.\n")
    return yaml_path


# =============================================================================
# STAGE 1 — TRAINING
# =============================================================================

def run_training(data_yaml: str) -> str:
    """
    Fine-tune the Niharika model on the prepared dataset.
    Returns the path to best.pt.
    """
    print("\n" + "=" * 70)
    print("STAGE 1 — MODEL RETRAINING")
    print("=" * 70)

    if not os.path.exists(YOLO_MCLPC_PT):
        sys.exit(f"[TRAIN] ERROR: base weights not found: {YOLO_MCLPC_PT}")

    device = TRAIN_DEVICE if TRAIN_DEVICE is not None else (
        0 if torch.cuda.is_available() else "cpu"
    )
    print(f"[TRAIN] Starting from : {YOLO_MCLPC_PT}")
    print(f"[TRAIN] Data          : {data_yaml}")
    print(f"[TRAIN] Project       : {TRAIN_PROJECT}/{TRAIN_NAME}")
    print(f"[TRAIN] Epochs/Batch  : {EPOCHS} / {BATCH}   LR0={LR0}   device={device}")

    model = YOLO(YOLO_MCLPC_PT)

    if RESUME:
        model.train(resume=True)
    else:
        model.train(
            data=data_yaml,
            epochs=EPOCHS,
            imgsz=IMGSZ,
            batch=BATCH,
            optimizer="SGD",
            lr0=LR0,
            patience=PATIENCE,
            project=TRAIN_PROJECT,
            name=TRAIN_NAME,
            device=device,
            # aerial imagery — rotate and flip freely
            degrees=90.0,
            flipud=0.5,
            fliplr=0.5,
            mosaic=1.0,
            scale=0.5,
            # stronger colour / brightness jitter for shadowed/dense canopy
            hsv_h=0.02,
            hsv_s=0.7,
            hsv_v=0.5,
            close_mosaic=10,
            max_det=3000,
            exist_ok=True,
        )

    best_pt = os.path.join(TRAIN_PROJECT, TRAIN_NAME, "weights", "best.pt")
    if not os.path.exists(best_pt):
        sys.exit(f"[TRAIN] ERROR: expected best.pt not found at {best_pt}")
    print(f"[TRAIN] Training complete. Best weights: {best_pt}\n")
    return best_pt


# =============================================================================
# STAGE 2 — INFERENCE  (adapted from yolo_inference_stand_dec5.py)
# =============================================================================

# -- tile downloader helpers --

def clean_name(name):
    return re.sub(r"[()\s.\-/\\]+", "", str(name)) or "AOI"


def union_all(gdf):
    return (gdf.geometry.union_all()
            if hasattr(gdf.geometry, "union_all")
            else gdf.geometry.unary_union)


def tile_is_ok(path):
    if not os.path.exists(path):
        return False
    try:
        with rasterio.open(path) as s:
            if s.width <= 0 or s.height <= 0 or s.count < 3:
                return False
            s.read(1, window=Window(
                s.width // 2, s.height // 2,
                min(64, s.width // 2), min(64, s.height // 2),
            ))
        return True
    except Exception:
        return False


def overlap_grid(bounds, size, frac):
    xmin, ymin, xmax, ymax = bounds
    o    = size * frac
    cols = list(np.arange(xmin, xmax + size + o, size))
    rows = list(np.arange(ymin, ymax + size + o, size))
    polys = [
        Polygon([(x - o/2, y - o/2), (x + size + o/2, y - o/2),
                 (x + size + o/2, y + size + o/2), (x - o/2, y + size + o/2)])
        for x in cols[:-1] for y in rows[:-1]
    ]
    return gpd.GeoDataFrame({"geometry": polys}, crs="EPSG:3857")


def build_jobs(a, gdf):
    jobs = []
    for aoi, g in sorted(gdf.groupby("aoi_name"), key=lambda kv: kv[0]):
        area_ha = g.geometry.area.sum() / 10_000
        folder  = os.path.join(a.out, aoi)
        if area_ha > a.large_aoi_ha:
            geom = union_all(g)
            grid = overlap_grid(list(g.total_bounds), a.grid, a.overlap)
            grid = grid[grid.geometry.intersects(geom)].to_crs(4326)
            for n, row in enumerate(grid.itertuples(), start=1):
                jobs.append({
                    "aoi": aoi, "bbox": list(row.geometry.bounds), "ha": area_ha,
                    "final": os.path.join(folder, f"{aoi}_{n}_{a.zoom}_{a.res}m.tif"),
                })
        else:
            jobs.append({
                "aoi": aoi, "bbox": list(g.to_crs(4326).total_bounds), "ha": area_ha,
                "final": os.path.join(folder, f"{aoi}_{a.zoom}_{a.res}m.tif"),
            })
    return jobs


def make_session(threads):
    s  = requests.Session()
    ad = HTTPAdapter(pool_connections=threads, pool_maxsize=threads * 2)
    s.mount("https://", ad)
    s.mount("http://", ad)
    s.headers.update({
        "Accept": "*/*",
        "Accept-Encoding": "gzip, deflate",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; rv:91.0) Firefox/91.0",
    })
    return s


def url_template(source):
    if source.upper() in TILE_URLS:
        return TILE_URLS[source.upper()]
    if source.startswith("http"):
        return source
    sys.exit(f"ERROR: unknown source '{source}'")


def deg2num(lat, lon, zoom):
    n     = 2 ** zoom
    lat_r = math.radians(lat)
    return (
        (lon + 180) / 360 * n,
        (1 - math.log(math.tan(lat_r) + 1 / math.cos(lat_r)) / math.pi) / 2 * n,
    )


def to3857(lat, lon):
    return (
        math.radians(lon) * EARTH_R,
        math.log(math.tan(math.radians(45 + lat / 2.0))) * EARTH_R,
    )


def fetch_piece(session, url, retries=5):
    last = None
    for k in range(retries):
        try:
            r = session.get(url, timeout=60)
            if r.status_code == 404 or not r.content:
                return None
            if r.status_code in (429, 500, 502, 503, 504):
                raise RuntimeError(f"HTTP {r.status_code}")
            r.raise_for_status()
            with Image.open(io.BytesIO(r.content)) as im:
                return np.asarray(im.convert("RGB"))
        except Exception as e:
            last = e
            time.sleep(min(0.5 * 2 ** k, 8))
    raise RuntimeError(f"piece failed: {url} ({last})")


def fetch_mosaic(session, template, bbox, zoom, threads):
    west, south, east, north = bbox
    x0, y0 = deg2num(south, west, zoom)
    x1, y1 = deg2num(north, east, zoom)
    x0, x1 = sorted([x0, x1])
    y0, y1 = sorted([y0, y1])
    tx0, ty0 = math.floor(x0), math.floor(y0)
    tx1, ty1 = math.ceil(x1),  math.ceil(y1)
    corners  = list(itertools.product(range(tx0, tx1), range(ty0, ty1)))
    big = np.zeros(((ty1 - ty0) * TS, (tx1 - tx0) * TS, 3), dtype=np.uint8)
    done, step = 0, max(1, len(corners) // 10)
    with concurrent.futures.ThreadPoolExecutor(threads) as ex:
        futs = {
            ex.submit(fetch_piece, session, template.format(z=zoom, x=x, y=y)): (x, y)
            for x, y in corners
        }
        try:
            for fut in concurrent.futures.as_completed(futs):
                x, y = futs[fut]
                arr  = fut.result()
                if arr is not None:
                    h, w = arr.shape[:2]
                    big[(y - ty0)*TS:(y - ty0)*TS + h,
                        (x - tx0)*TS:(x - tx0)*TS + w] = arr
                done += 1
                if done % step == 0 or done == len(corners):
                    print(f"  pieces {done}/{len(corners)}", flush=True)
        except BaseException:
            for f in futs:
                f.cancel()
            raise
    cx = round(TS * (x0 - tx0));  cy = round(TS * (y0 - ty0))
    cw = round(TS * (x1 - x0));   ch = round(TS * (y1 - y0))
    img       = big[cy:cy + ch, cx:cx + cw]
    xp0, yp0  = to3857(south, west)
    xp1, yp1  = to3857(north, east)
    transform = from_origin(min(xp0, xp1), max(yp0, yp1),
                            abs(xp1 - xp0) / cw, abs(yp1 - yp0) / ch)
    return img, transform


def download_once(a, session, template, bbox, final):
    part = final + ".part"
    try:
        if os.path.exists(part):
            os.remove(part)
        t0 = time.time()
        img, transform = fetch_mosaic(session, template, bbox, a.zoom, a.threads)
        h, w = img.shape[:2]
        print(f"  downloaded in {time.time() - t0:.1f}s", flush=True)
        s = img[::32, ::32]
        if h <= 0 or w <= 0 or s.min() == s.max():
            raise RuntimeError("empty / constant image (no imagery for this area?)")
        tw = max(1, int(round(w * transform.a / a.res)))
        th = max(1, int(round(h * abs(transform.e) / a.res)))
        if abs(tw - w) > max(2, 0.001 * w) or abs(th - h) > max(2, 0.001 * h):
            img       = np.asarray(Image.fromarray(img).resize((tw, th), Image.BILINEAR))
            transform = transform * transform.scale(w / tw, h / th)
            h, w      = th, tw
        prof = dict(driver="GTiff", height=h, width=w, count=3, dtype="uint8",
                    crs="EPSG:3857", transform=transform, tiled=True,
                    blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER",
                    NUM_THREADS="ALL_CPUS")
        if a.jpeg:
            prof.update(compress="JPEG", photometric="YCBCR", jpeg_quality=a.jpeg_quality)
        elif a.codec == "ZSTD":
            prof.update(compress="ZSTD", predictor=2, zstd_level=9)
        else:
            prof.update(compress="DEFLATE", predictor=2, zlevel=6)
        try:
            from rasterio.crs import CRS
            CRS.from_epsg(3857)
        except Exception:
            prof["crs"] = WKT_3857
        os.makedirs(os.path.dirname(final), exist_ok=True)
        with rasterio.open(part, "w", **prof) as dst:
            dst.update_tags(ZOOM_LEVEL=str(a.zoom), RESOLUTION_M=str(a.res))
            for r in range(0, h, 512):
                rows = min(512, h - r)
                dst.write(np.moveaxis(img[r:r + rows], 2, 0),
                          window=Window(0, r, w, rows))
        del img
        with rasterio.open(part) as chk:
            if (chk.width, chk.height, chk.count) != (w, h, 3):
                raise RuntimeError("written raster has the wrong shape")
        os.replace(part, final)
        return os.path.getsize(final), f"{w}x{h}"
    finally:
        if os.path.exists(part):
            try:
                os.remove(part)
            except OSError:
                pass


# -- YOLO inference on a single image tile --

def _inf_starts(n, tile, step):
    s = list(range(0, max(n - tile, 0) + 1, step))
    if s[-1] + tile < n:
        s.append(n - tile)
    return s


def read_inf_tile(src, i, j):
    h, w = min(TILE, src.height - i), min(TILE, src.width - j)
    a = src.read(window=Window(j, i, w, h))
    if   a.shape[0] > 3: a = a[:3]
    elif a.shape[0] < 3:
        a = np.concatenate([a, np.zeros((3 - a.shape[0],) + a.shape[1:], a.dtype)], 0)
    if a.dtype != np.uint8:
        m = float(a.max())
        a = (a.astype(np.float32) * (255.0 / m)).astype(np.uint8) if m > 0 \
            else a.astype(np.uint8)
    out = np.zeros((TILE, TILE, 3), np.uint8)
    out[:h, :w] = np.transpose(a, (1, 2, 0))
    return out


def detect_image(model, path, out_path, aoi, device, half):
    t0 = time.time()
    with rasterio.open(path) as src:
        aoi_geom = None
        if aoi is not None:
            g        = aoi.to_crs(src.crs)
            aoi_geom = (g.geometry.union_all()
                        if hasattr(g.geometry, "union_all")
                        else g.geometry.unary_union)
        step = max(int(TILE * (1 - OVERLAP)), 1)
        rows = _inf_starts(src.height, TILE, step)
        cols = _inf_starts(src.width,  TILE, step)

        jobs = []
        for i in rows:
            for j in cols:
                if aoi_geom is not None:
                    t  = win_transform(Window(j, i, TILE, TILE), src.transform)
                    x0, y0 = t * (0, 0)
                    x1, y1 = t * (TILE, TILE)
                    if not aoi_geom.intersects(
                            sbox(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))):
                        continue
                jobs.append((i, j))
        print(f"{os.path.basename(path)}: {src.width}x{src.height} px, "
              f"{len(jobs)} tiles to run", flush=True)

        dets = []
        for b in range(0, len(jobs), INF_BATCH):
            chunk  = jobs[b:b + INF_BATCH]
            tiles  = [read_inf_tile(src, i, j) for i, j in chunk]
            keep   = [k for k, t in enumerate(tiles) if (t.sum(2) == 0).mean() < 0.95]
            if not keep:
                continue
            results = model.predict(
                [tiles[k] for k in keep],
                conf=CONF, iou=TILE_NMS_IOU, imgsz=TILE, device=device,
                half=half, augment=AUGMENT, max_det=MAX_DET, verbose=False,
            )
            for k, r in zip(keep, results):
                if r.boxes is None or len(r.boxes) == 0:
                    continue
                i, j = chunk[k]
                t    = win_transform(Window(j, i, TILE, TILE), src.transform)
                xyxy, sc = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
                for (bx0, by0, bx1, by1), s in zip(xyxy, sc):
                    if EDGE_BUFFER:
                        cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
                        if ((j > 0              and cx < EDGE_BUFFER) or
                            (j + TILE < src.width  and cx > TILE - EDGE_BUFFER) or
                            (i > 0              and cy < EDGE_BUFFER) or
                            (i + TILE < src.height and cy > TILE - EDGE_BUFFER)):
                            continue
                    wx0, wy0 = t * (bx0, by0)
                    wx1, wy1 = t * (bx1, by1)
                    dets.append((min(wx0, wx1), min(wy0, wy1),
                                 max(wx0, wx1), max(wy0, wy1), float(s)))
            if (b // INF_BATCH) % 25 == 0:
                print(f"  {min(b + INF_BATCH, len(jobs))}/{len(jobs)} tiles, "
                      f"{len(dets)} raw detections", flush=True)

        n_raw = len(dets)
        if dets:
            arr  = np.array(dets, dtype=np.float64)
            keep = nms(torch.tensor(arr[:, :4], dtype=torch.float32),
                       torch.tensor(arr[:, 4],  dtype=torch.float32), MERGE_IOU)
            arr  = arr[keep.numpy()]
        else:
            arr = np.zeros((0, 5))

        geoms, scores = [], []
        for x0, y0, x1, y1, s in arr:
            if SHRINK:
                bw, bh = (x1 - x0) * (1 - SHRINK), (y1 - y0) * (1 - SHRINK)
                cx, cy = (x0 + x1) / 2,              (y0 + y1) / 2
                x0, y0, x1, y1 = cx - bw/2, cy - bh/2, cx + bw/2, cy + bh/2
            g = sbox(x0, y0, x1, y1)
            if aoi_geom is not None and not aoi_geom.contains(g.centroid):
                continue
            geoms.append(g)
            scores.append(s)

        gdf = gpd.GeoDataFrame(
            {"class": ["Tree"] * len(geoms), "score": scores},
            geometry=geoms, crs=src.crs,
        )

    if gdf.empty:
        print(f"{os.path.basename(path)}: no trees found "
              f"(try a lower CONF); nothing written", flush=True)
    else:
        gdf.to_file(out_path, driver="GeoJSON")
        print(f"{os.path.basename(path)}: {n_raw} raw -> {len(gdf)} trees, "
              f"{time.time() - t0:.0f}s -> {out_path}", flush=True)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# -- village selection helpers --

def norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def pick_field(gdf, override, patterns, what):
    if override:
        if override not in gdf.columns:
            sys.exit(f"ERROR: {what} field '{override}' not in the file. "
                     f"Columns: {list(gdf.columns)}")
        return override
    cols = [c for c in gdf.columns if c != "geometry" and not SKIP_COLS.search(c)]
    for p in patterns:
        for c in cols:
            if re.search(p, c, re.I):
                return c
    sys.exit(f"ERROR: could not find the {what} name column. "
             f"Set {what.upper()}_FIELD. Columns: {list(gdf.columns)}")


def read_layer(path, what):
    if not path or "/path/to" in str(path) or not os.path.exists(path):
        sys.exit(f"ERROR: {what} shapefile not found: {path}")
    g = gpd.read_file(path)
    if g.crs is None:
        sys.exit(f"ERROR: {path} has no CRS")
    g = g[g.geometry.notna() & ~g.geometry.is_empty].copy()
    g["geometry"] = g.geometry.buffer(0)
    return g.to_crs(4326).reset_index(drop=True)


def match_names(series, wanted, what):
    key = {norm(v): v for v in series.dropna().unique()}
    hit = []
    for w in wanted:
        if norm(w) in key:
            hit.append(key[norm(w)])
        else:
            sug = [key[k] for k in
                   difflib.get_close_matches(norm(w), list(key), n=5, cutoff=0.6)]
            sys.exit(f"ERROR: {what} '{w}' not found. "
                     f"Closest names: {sug or 'none'}  "
                     f"(set LIST to see all names)")
    return hit


def _union(geoms):
    return geoms.union_all() if hasattr(geoms, "union_all") else geoms.unary_union


def select_areas_from_village_layer():
    vill = read_layer(VILLAGE_SHP, "village")
    fd   = pick_field(vill, DISTRICT_FIELD, DISTRICT_PATTERNS, "district")
    fm   = pick_field(vill, MANDAL_FIELD,   MANDAL_PATTERNS,   "mandal")
    fv   = pick_field(vill, VILLAGE_FIELD,  VILLAGE_PATTERNS,  "village")
    print(f"name columns: district '{fd}', mandal '{fm}', village '{fv}'")
    if LIST == "districts":
        print("\n".join(sorted(map(str, vill[fd].dropna().unique()))))
        raise SystemExit(0)
    if not SELECT_DISTRICTS:
        sys.exit("ERROR: set SELECT_DISTRICTS")
    v_in = vill[vill[fd].isin(match_names(vill[fd], SELECT_DISTRICTS, "district"))]
    if LIST == "mandals":
        print("\n".join(sorted(map(str, v_in[fm].dropna().unique()))))
        raise SystemExit(0)
    if SELECT_MANDALS:
        v_in = v_in[v_in[fm].isin(match_names(v_in[fm], SELECT_MANDALS, "mandal"))]
    if LIST == "villages":
        print("\n".join(sorted(map(str, v_in[fv].dropna().unique()))))
        raise SystemExit(0)
    v_sel = (v_in[v_in[fv].isin(match_names(v_in[fv], SELECT_VILLAGES, "village"))].copy()
             if SELECT_VILLAGES else v_in.copy())
    if v_sel.empty:
        sys.exit("ERROR: no villages found for this selection")
    v_sel["district"] = v_sel[fd].astype(str)
    v_sel["mandal"]   = v_sel[fm].astype(str)
    v_sel["village"]  = v_sel[fv].astype(str)
    names, seen = [], {}
    for d, m, v in zip(v_sel["district"], v_sel["mandal"], v_sel["village"]):
        n = clean_name(f"{d}_{m}_{v}")
        seen[n] = seen.get(n, 0) + 1
        names.append(n if seen[n] == 1 else f"{n}_{seen[n]}")
    v_sel["aoi_name"] = names
    out = v_sel[["aoi_name", "district", "mandal", "village", "geometry"]
               ].to_crs(3857).reset_index(drop=True)
    if LIMIT_VILLAGES:
        out = out.iloc[:LIMIT_VILLAGES].copy()
    return out


def _given(p):
    return bool(p) and "/path/to" not in str(p)


def select_areas():
    if not (_given(DISTRICT_SHP) and _given(MANDAL_SHP)):
        return select_areas_from_village_layer()
    dist = read_layer(DISTRICT_SHP, "district")
    mand = read_layer(MANDAL_SHP,   "mandal")
    vill = read_layer(VILLAGE_SHP,  "village")
    fd   = pick_field(dist, DISTRICT_FIELD, DISTRICT_PATTERNS, "district")
    fm   = pick_field(mand, MANDAL_FIELD,   MANDAL_PATTERNS,   "mandal")
    fv   = pick_field(vill, VILLAGE_FIELD,  VILLAGE_PATTERNS,  "village")
    if not SELECT_DISTRICTS:
        sys.exit("ERROR: set SELECT_DISTRICTS")
    d_sel   = dist[dist[fd].isin(match_names(dist[fd], SELECT_DISTRICTS, "district"))]
    d_union = _union(d_sel.geometry)
    m_in    = mand[mand.geometry.representative_point().within(d_union)]
    m_sel   = (m_in[m_in[fm].isin(match_names(m_in[fm], SELECT_MANDALS, "mandal"))]
               if SELECT_MANDALS else m_in)
    m_union = _union(m_sel.geometry)
    v_in    = vill[vill.geometry.representative_point().within(m_union)].copy()
    v_sel   = (v_in[v_in[fv].isin(match_names(v_in[fv], SELECT_VILLAGES, "village"))].copy()
               if SELECT_VILLAGES else v_in)
    if v_sel.empty:
        sys.exit("ERROR: no villages found for this selection")
    pts = v_sel.geometry.representative_point()
    v_sel["mandal"], v_sel["district"] = "", ""
    for _, r in m_sel.iterrows():
        v_sel.loc[pts.within(r.geometry), "mandal"] = str(r[fm])
    for _, r in d_sel.iterrows():
        v_sel.loc[pts.within(r.geometry), "district"] = str(r[fd])
    v_sel["village"] = v_sel[fv].astype(str)
    names, seen = [], {}
    for d, m, v in zip(v_sel["district"], v_sel["mandal"], v_sel["village"]):
        n = clean_name(f"{d}_{m}_{v}")
        seen[n] = seen.get(n, 0) + 1
        names.append(n if seen[n] == 1 else f"{n}_{seen[n]}")
    v_sel["aoi_name"] = names
    out = v_sel[["aoi_name", "district", "mandal", "village", "geometry"]
               ].to_crs(3857).reset_index(drop=True)
    if LIMIT_VILLAGES:
        out = out.iloc[:LIMIT_VILLAGES].copy()
    return out


def merge_trees(parts):
    g = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=parts[0].crs)
    if len(g) > 1:
        b    = g.geometry.bounds.values
        keep = nms(torch.tensor(b,                 dtype=torch.float32),
                   torch.tensor(g["score"].values, dtype=torch.float32), MERGE_IOU)
        g    = g.iloc[sorted(keep.tolist())].reset_index(drop=True)
    return g


def run_inference(weights_path: str):
    """
    Download satellite tiles for selected villages and run YOLO inference.
    All output files are saved to OUTPUT_DIR with OUTPUT_SUFFIX appended.
    """
    print("\n" + "=" * 70)
    print("STAGE 2 — INFERENCE WITH RETRAINED MODEL")
    print(f"  weights : {weights_path}")
    print(f"  out dir : {OUTPUT_DIR}")
    print(f"  suffix  : {OUTPUT_SUFFIX}")
    print("=" * 70)

    villages = select_areas()

    a = argparse.Namespace(
        out=SCRATCH_DIR or os.path.join(OUTPUT_DIR, "_scratch"),
        zoom=ZOOM, res=RES, source=SOURCE, grid=2000.0,
        overlap=0.01, large_aoi_ha=100.0, threads=DL_THREADS,
        jpeg=DL_JPEG, jpeg_quality=95, codec="DEFLATE", retries=RETRIES,
    )
    work     = os.path.join(OUTPUT_DIR, "_work")
    done_dir = os.path.join(OUTPUT_DIR, "_done")
    ext      = "shp" if SAVE_FORMAT == "shp" else "geojson"

    jobs       = build_jobs(a, villages)
    by_village = {}
    for j in jobs:
        by_village.setdefault(j["aoi"], []).append(j)
    vrow = {r.aoi_name: r for r in villages.itertuples()}
    todo = [v for v in villages["aoi_name"]
            if not os.path.exists(os.path.join(done_dir, f"{v}.txt"))]

    n_tiles = sum(len(by_village[v]) for v in todo)
    big     = max((len(by_village[v]) for v in by_village), default=0)
    print(f"{len(villages)} village(s), {len(todo)} to run, {n_tiles} tile(s), "
          f"largest: {big} tile(s)")
    if DRY_RUN:
        for v in todo[:50]:
            r = vrow[v]
            print(f"  {v:<55} {len(by_village[v]):>3} tile(s)  "
                  f"({r.district} / {r.mandal} / {r.village})")
        print("\ndry run: nothing downloaded")
        return

    for d in (OUTPUT_DIR, work, done_dir, a.out):
        os.makedirs(d, exist_ok=True)

    pending = [
        j for v in todo for j in by_village[v]
        if not os.path.exists(
            os.path.join(work, os.path.splitext(os.path.basename(j["final"]))[0] + ".done")
        )
    ]

    device  = INF_DEVICE if INF_DEVICE is not None else (
        0 if torch.cuda.is_available() else "cpu"
    )
    half    = HALF and torch.cuda.is_available()
    model   = YOLO(weights_path)
    session  = make_session(DL_THREADS)
    template = url_template(SOURCE)

    def fetch(job):
        if tile_is_ok(job["final"]):
            return None
        err = None
        for attempt in range(1, RETRIES + 1):
            try:
                download_once(a, session, template, job["bbox"], job["final"])
                return None
            except Exception as e:
                err = e
                if attempt < RETRIES:
                    time.sleep(20 * attempt)
        return err

    def finish_village(v, started):
        parts = []
        for j in by_village[v]:
            stem = os.path.splitext(os.path.basename(j["final"]))[0]
            fp   = os.path.join(work, stem + "_trees.geojson")
            if os.path.exists(fp):
                parts.append(gpd.read_file(fp))
        n = 0
        if parts:
            g = merge_trees(parts)
            if OUTPUT_CRS:
                g = g.to_crs(OUTPUT_CRS)
            n = len(g)
            if n:
                out_name = f"{v}_trees{OUTPUT_SUFFIX}.{ext}"
                g.to_file(
                    os.path.join(OUTPUT_DIR, out_name),
                    driver="ESRI Shapefile" if ext == "shp" else "GeoJSON",
                )
                print(f"  Saved → {out_name}", flush=True)
        for j in by_village[v]:
            stem = os.path.splitext(os.path.basename(j["final"]))[0]
            for sfx in ("_trees.geojson", ".done"):
                fp = os.path.join(work, stem + sfx)
                if os.path.exists(fp):
                    os.remove(fp)
        secs = round(time.time() - started[v])
        r    = vrow[v]
        with open(os.path.join(done_dir, f"{v}.txt"), "w") as f:
            f.write(f"{n}\n")
        new = not os.path.exists(os.path.join(OUTPUT_DIR, "summary.csv"))
        with open(os.path.join(OUTPUT_DIR, "summary.csv"), "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["village_file", "district", "mandal", "village",
                            "tiles", "trees", "seconds", "model_suffix"])
            w.writerow([v, r.district, r.mandal, r.village,
                        len(by_village[v]), n, secs, OUTPUT_SUFFIX])
        print(f"  VILLAGE DONE {v}: {n} trees, "
              f"{len(by_village[v])} tile(s), {secs} s", flush=True)

    ex = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    futs, failed, started = {}, [], {}
    try:
        for i, job in enumerate(pending):
            for k in range(i, min(i + PREFETCH + 1, len(pending))):
                if k not in futs:
                    futs[k] = ex.submit(fetch, pending[k])
            v    = job["aoi"]
            started.setdefault(v, time.time())
            tif  = job["final"]
            stem = os.path.splitext(os.path.basename(tif))[0]
            print(f"[{i + 1}/{len(pending)}] {os.path.basename(tif)}", flush=True)
            err  = futs.pop(i).result()
            if err is not None:
                print(f"  DOWNLOAD FAILED: {err}", flush=True)
                failed.append(tif)
                continue
            try:
                g = villages[villages["aoi_name"] == v]
                detect_image(model, tif,
                             os.path.join(work, stem + "_trees.geojson"),
                             g, device, half)
                open(os.path.join(work, stem + ".done"), "w").close()
            except Exception as e:
                print(f"  INFERENCE FAILED: {e}  (tile kept for retry)", flush=True)
                failed.append(tif)
                continue
            if DELETE_RGB and os.path.exists(tif):
                os.remove(tif)
            if all(
                os.path.exists(os.path.join(
                    work,
                    os.path.splitext(os.path.basename(x["final"]))[0] + ".done",
                ))
                for x in by_village[v]
            ):
                finish_village(v, started)
    except KeyboardInterrupt:
        print("\nInterrupted — run again to continue.")
    finally:
        ex.shutdown(wait=False, cancel_futures=True)

    print("\n" + "=" * 70)
    left = [v for v in todo
            if not os.path.exists(os.path.join(done_dir, f"{v}.txt"))]
    print(f"villages finished: {len(todo) - len(left)} / {len(todo)} | "
          f"failed tiles: {len(failed)}")
    for f in failed:
        print("  FAILED:", f)
    if left:
        print("Run the same command again to continue / retry.")
    print("=" * 70)


# =============================================================================
# MAIN
# =============================================================================

def main():
    # Stage 0 — build YOLO dataset from RGB + shapefile
    data_yaml = prepare_dataset()

    # Stage 1 — retrain the Niharika model on the prepared dataset
    best_pt = run_training(data_yaml)

    # Stage 2 — inference with the retrained weights
    run_inference(best_pt)

    print("\n" + "=" * 70)
    print("Pipeline complete.")
    print(f"  Dataset        : {DATASET_DIR}")
    print(f"  Retrained model: {best_pt}")
    print(f"  Inference out  : {OUTPUT_DIR}  (suffix: {OUTPUT_SUFFIX})")
    print("=" * 70)


if __name__ == "__main__":
    main()

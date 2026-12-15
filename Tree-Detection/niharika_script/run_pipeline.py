"""
Direct GeoTIFF inference pipeline.

Runs YOLO tree detection on an existing RGB/RGBN GeoTIFF at three confidence
thresholds (0.30, 0.50, 0.70) and writes one shapefile per threshold:

    <OUTPUT_DIR>/ALL_trees_conf30.shp
    <OUTPUT_DIR>/ALL_trees_conf50.shp
    <OUTPUT_DIR>/ALL_trees_conf70.shp

Each shapefile contains a  conf_score  attribute — click any bounding box in
QGIS (Identify Features) to see that detection's confidence score.

Usage
-----
    python run_pipeline.py

Requires:  ultralytics  geopandas  rasterio  numpy  torch  torchvision  pyproj
"""

import gc
import os
import sys
import time
import warnings

try:
    import pyproj
    os.environ["PROJ_DATA"] = os.environ["PROJ_LIB"] = pyproj.datadir.get_data_dir()
except Exception:
    pass

import geopandas as gpd
import numpy as np
import rasterio
import torch
from rasterio.windows import Window
from rasterio.windows import transform as win_transform
from shapely.geometry import box as sbox
from torchvision.ops import nms
from ultralytics import YOLO

warnings.filterwarnings("ignore")

# =============================================================================
# SETTINGS — edit these
# =============================================================================

# True  = train first, then predict with the newly trained model
# False = skip training, predict using WEIGHTS below
RUN_TRAINING = True

# Starting weights for training (used only when RUN_TRAINING = True)
TRAIN_WEIGHTS = (
    "/home/praneeth/data/deployment/Assam-POC/Tree_detection/"
    "niharika-model/retrain_using_niharika_model_retrained/weights/best.pt"
)

# Weights used for prediction when RUN_TRAINING = False
WEIGHTS = (
    "/home/praneeth/data/deployment/Assam-POC/Tree_detection/"
    "niharika-model/retrain_using_niharika_model_retrained/weights/best.pt"
)

# Folder containing all input GeoTIFFs (all .tif files will be processed)
RGB_DIR = (
    "/home/praneeth/data/deployment/Assam-POC/Tree_detection/"
    "sivraj/RGB_NIR"
)

# Output folder — created automatically
OUTPUT_DIR = (
    "/home/praneeth/data/deployment/Assam-POC/Tree_detection/"
    "sivraj/RGB_NIR/tree-count-08122026_even"
)

# Three confidence thresholds — one output shapefile each
CONF_THRESHOLDS = [0.30, 0.50, 0.70]

# Output CRS  (None = keep the raster's CRS)
OUTPUT_CRS = None

# Sliding-window inference settings
TILE         = 640      # patch size (px); must match the training imgsz
OVERLAP      = 0.4      # fraction of overlap between adjacent patches
TILE_NMS_IOU = 0.5      # NMS IOU inside a single patch
MERGE_IOU    = 0.35     # NMS IOU when merging detections across patches
EDGE_BUFFER  = 40       # px — ignore detections too close to a patch edge
SHRINK       = 0.0      # shrink each box by this fraction (0 = no shrink)
BATCH        = 8        # patches per GPU call
MAX_DET      = 3000     # max detections per patch
AUGMENT      = False
HALF         = True     # FP16 (faster on GPU); auto-disabled on CPU
DEVICE       = 0        # GPU 0

# =============================================================================


def run_training() -> str:
    """Train YOLO and return the path to the best weights."""
    device_info = f"GPU {DEVICE}" if isinstance(DEVICE, int) else ("CPU" if DEVICE == "cpu" else ("GPU" if torch.cuda.is_available() else "CPU"))
    print("=" * 65)
    print("Starting Training...")
    print(f"  starting weights : {TRAIN_WEIGHTS}")
    print(f"  device           : {device_info}")
    print("=" * 65)
    model = YOLO(TRAIN_WEIGHTS)
    result = model.train(
        data="/media/vassarml/HDD/TREE_DETECTION/mixed_MCLPC/data.yaml",
        epochs=60,
        imgsz=640,
        batch=8,
        optimizer="SGD",
        lr0=0.002,
        patience=20,
        project="/media/vassarml/HDD/TREE_DETECTION/yolo_runs_dec_5",
        name="tree_coconut_palm_goalpara_dec5",
        device=DEVICE,
        degrees=90.0,
        flipud=0.5,
        fliplr=0.5,
        mosaic=1.0,
        scale=0.5,
        hsv_h=0.02,
        hsv_s=0.7,
        hsv_v=0.5,
        close_mosaic=10,
        max_det=3000,
        exist_ok=True,
    )
    best_pt = str(result.save_dir / "weights" / "best.pt")
    print(f"\nTraining done. Best weights: {best_pt}")
    return best_pt


def _starts(n: int, tile: int, step: int) -> list:
    """Row / column start positions for the sliding window."""
    s = list(range(0, max(n - tile, 0) + 1, step))
    if not s:
        s = [0]
    if s[-1] + tile < n:
        s.append(n - tile)
    return s


def _read_patch(src, row: int, col: int) -> np.ndarray:
    """Return a uint8 (TILE, TILE, 3) patch, zero-padded at edges."""
    h = min(TILE, src.height - row)
    w = min(TILE, src.width  - col)
    a = src.read(window=Window(col, row, w, h))
    # Keep only RGB bands
    if   a.shape[0] > 3: a = a[:3]
    elif a.shape[0] < 3:
        a = np.concatenate(
            [a, np.zeros((3 - a.shape[0],) + a.shape[1:], a.dtype)], axis=0
        )
    if a.dtype != np.uint8:
        mx = float(a.max())
        a  = (a.astype(np.float32) * 255.0 / mx).astype(np.uint8) if mx > 0 \
             else a.astype(np.uint8)
    out = np.zeros((3, TILE, TILE), np.uint8)
    out[:, :h, :w] = a
    return np.transpose(out, (1, 2, 0))   # → (H, W, 3)


def _infer_one_tif(model, tif_path: str, conf: float, device, half) -> list:
    """
    Run sliding-window inference on a single GeoTIFF.
    Returns a list of (x0, y0, x1, y1, score) in the raster's CRS.
    """
    dets = []
    with rasterio.open(tif_path) as src:
        step = max(int(TILE * (1 - OVERLAP)), 1)
        rows = _starts(src.height, TILE, step)
        cols = _starts(src.width,  TILE, step)
        jobs = [(r, c) for r in rows for c in cols]
        print(f"  {os.path.basename(tif_path)}: "
              f"{src.width}x{src.height} px | {len(jobs)} patches", flush=True)

        for b in range(0, len(jobs), BATCH):
            chunk   = jobs[b : b + BATCH]
            patches = [_read_patch(src, r, c) for r, c in chunk]
            valid   = [k for k, p in enumerate(patches)
                       if (p.sum(axis=2) == 0).mean() < 0.95]
            if not valid:
                continue

            results = model.predict(
                [patches[k] for k in valid],
                conf=conf, iou=TILE_NMS_IOU, imgsz=TILE,
                device=device, half=half,
                augment=AUGMENT, max_det=MAX_DET, verbose=False,
            )

            for k, res in zip(valid, results):
                if res.boxes is None or len(res.boxes) == 0:
                    continue
                row, col = chunk[k]
                t    = win_transform(Window(col, row, TILE, TILE), src.transform)
                xyxy = res.boxes.xyxy.cpu().numpy()
                sc   = res.boxes.conf.cpu().numpy()

                for (bx0, by0, bx1, by1), s in zip(xyxy, sc):
                    if EDGE_BUFFER:
                        cx, cy    = (bx0 + bx1) / 2, (by0 + by1) / 2
                        at_left   = col == 0
                        at_right  = col + TILE >= src.width
                        at_top    = row == 0
                        at_bottom = row + TILE >= src.height
                        if ((not at_left   and cx < EDGE_BUFFER) or
                            (not at_right  and cx > TILE - EDGE_BUFFER) or
                            (not at_top    and cy < EDGE_BUFFER) or
                            (not at_bottom and cy > TILE - EDGE_BUFFER)):
                            continue
                    wx0, wy0 = t * (bx0, by0)
                    wx1, wy1 = t * (bx1, by1)
                    dets.append((min(wx0, wx1), min(wy0, wy1),
                                 max(wx0, wx1), max(wy0, wy1), float(s)))

            done = min(b + BATCH, len(jobs))
            if done % (BATCH * 25) == 0 or done == len(jobs):
                print(f"    {done}/{len(jobs)} patches | "
                      f"{len(dets)} raw dets so far", flush=True)

    return dets


def run_all_tifs(weights_path: str, tif_paths: list,
                 conf: float, conf_label: str, ref_crs) -> str:
    """
    Infer on every tif in tif_paths, merge all detections, apply cross-tile
    NMS, and save as ALL_trees_<conf_label>.shp.
    """
    out_path = os.path.join(OUTPUT_DIR, f"ALL_trees_{conf_label}.shp")
    print(f"\n{'=' * 65}")
    print(f"conf={conf}  ({conf_label})  —  {len(tif_paths)} tile(s)")
    print(f"{'=' * 65}")

    device = DEVICE if DEVICE is not None else (
        0 if torch.cuda.is_available() else "cpu"
    )
    half  = HALF and torch.cuda.is_available()
    model = YOLO(weights_path)
    t0    = time.time()

    all_dets = []
    for tif in tif_paths:
        dets = _infer_one_tif(model, tif, conf, device, half)
        all_dets.extend(dets)
        print(f"  → {len(dets)} detections from this tile "
              f"| running total: {len(all_dets)}", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\nTotal raw detections across all tiles: {len(all_dets)}")

    # Cross-tile NMS — removes duplicates at tile seams
    if all_dets:
        arr  = np.array(all_dets, dtype=np.float64)
        keep = nms(
            torch.tensor(arr[:, :4], dtype=torch.float32),
            torch.tensor(arr[:, 4],  dtype=torch.float32),
            MERGE_IOU,
        )
        arr = arr[keep.numpy()]
    else:
        arr = np.zeros((0, 5))

    geoms, scores = [], []
    for x0, y0, x1, y1, s in arr:
        if SHRINK:
            bw = (x1 - x0) * (1 - SHRINK)
            bh = (y1 - y0) * (1 - SHRINK)
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            x0, y0, x1, y1 = cx - bw/2, cy - bh/2, cx + bw/2, cy + bh/2
        geoms.append(sbox(x0, y0, x1, y1))
        scores.append(round(s, 4))

    gdf = gpd.GeoDataFrame(
        {"class": ["Tree"] * len(geoms), "conf_score": scores},
        geometry=geoms,
        crs=ref_crs,
    )

    if OUTPUT_CRS:
        gdf = gdf.to_crs(OUTPUT_CRS)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if gdf.empty:
        print(f"  No trees found at conf={conf}.")
    else:
        gdf.to_file(out_path, driver="ESRI Shapefile")
        print(f"  Saved {len(gdf)} trees → {out_path}")

    print(f"  Time: {(time.time() - t0)/60:.1f} min")
    return out_path


def main():
    global WEIGHTS

    if RUN_TRAINING:
        if not os.path.exists(TRAIN_WEIGHTS):
            sys.exit(f"ERROR: TRAIN_WEIGHTS not found:\n  {TRAIN_WEIGHTS}")
        WEIGHTS = run_training()

    if not os.path.exists(WEIGHTS):
        sys.exit(f"ERROR: WEIGHTS not found:\n  {WEIGHTS}")
    if not os.path.isdir(RGB_DIR):
        sys.exit(f"ERROR: RGB_DIR not found:\n  {RGB_DIR}")

    # Collect all .tif files in the folder (skip the output folder itself)
    tif_paths = sorted(
        os.path.join(RGB_DIR, f)
        for f in os.listdir(RGB_DIR)
        if f.lower().endswith((".tif", ".tiff"))
        and os.path.isfile(os.path.join(RGB_DIR, f))
    )
    if not tif_paths:
        sys.exit(f"ERROR: no .tif files found in {RGB_DIR}")

    # Read CRS from the first tile (all tiles assumed to share the same CRS)
    with rasterio.open(tif_paths[0]) as src:
        ref_crs = src.crs

    device_info = f"GPU {DEVICE}" if isinstance(DEVICE, int) else ("CPU" if DEVICE == "cpu" else ("GPU" if torch.cuda.is_available() else "CPU"))
    print("=" * 65)
    print("Tree Detection — Multi-Tile GeoTIFF Inference")
    print(f"  model      : {WEIGHTS}")
    print(f"  device     : {device_info}")
    print(f"  input dir  : {RGB_DIR}")
    print(f"  tiles found: {len(tif_paths)}")
    for p in tif_paths:
        print(f"    {os.path.basename(p)}")
    print(f"  output dir : {OUTPUT_DIR}")
    print(f"  thresholds : {CONF_THRESHOLDS}")
    print("=" * 65)

    outputs = []
    for conf in CONF_THRESHOLDS:
        conf_label = f"conf{int(conf * 100):02d}"   # 0.30 → "conf30"
        out = run_all_tifs(WEIGHTS, tif_paths, conf, conf_label, ref_crs)
        outputs.append((conf, out))

    print("\n" + "=" * 65)
    print("Done. Output files:")
    for conf, out in outputs:
        print(f"  conf={conf}  →  {os.path.basename(out)}")
    print("\nIn QGIS: Identify Features → click any box → see conf_score")
    print("=" * 65)


if __name__ == "__main__":
    main()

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

# Retrained model weights
WEIGHTS = (
    "/home/praneeth/data/deployment/Assam-POC/Tree_detection/"
    "niharika-model/retrain_using_niharika_model_retrained/weights/best.pt"
)

# Input RGB / RGBN GeoTIFF  (only first 3 bands are used)
RGB_TIF = (
    "/home/praneeth/data/deployment/Assam-POC/Tree_detection/"
    "sivraj/RGB_NIR/AssamLR_15HD_RGBN_BBA_24Q1_R078C089.tif"
)

# Output folder — created automatically
OUTPUT_DIR = (
    "/home/praneeth/data/deployment/Assam-POC/Tree_detection/"
    "sivraj/RGB_NIR/tree-count-08122026"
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
DEVICE       = None     # None = auto (GPU 0 if available, else CPU)

# =============================================================================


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


def run_inference_on_tif(weights_path: str, tif_path: str,
                          conf: float, conf_label: str) -> str:
    """
    Run sliding-window YOLO inference on tif_path at the given confidence.
    Saves  ALL_trees_<conf_label>.shp  inside OUTPUT_DIR.
    Returns the path to the saved shapefile.
    """
    out_path = os.path.join(OUTPUT_DIR, f"ALL_trees_{conf_label}.shp")
    print(f"\n{'=' * 65}")
    print(f"  conf={conf}  ({conf_label})")
    print(f"  model  : {weights_path}")
    print(f"  input  : {tif_path}")
    print(f"  output : {out_path}")
    print(f"{'=' * 65}")

    device = DEVICE if DEVICE is not None else (
        0 if torch.cuda.is_available() else "cpu"
    )
    half  = HALF and torch.cuda.is_available()
    model = YOLO(weights_path)
    t0    = time.time()

    with rasterio.open(tif_path) as src:
        print(f"  raster : {src.width} x {src.height} px  |  CRS: {src.crs}")

        step = max(int(TILE * (1 - OVERLAP)), 1)
        rows = _starts(src.height, TILE, step)
        cols = _starts(src.width,  TILE, step)
        jobs = [(r, c) for r in rows for c in cols]
        print(f"  patches: {len(jobs)}")

        dets = []   # (x0, y0, x1, y1, score) in map coordinates

        for b in range(0, len(jobs), BATCH):
            chunk   = jobs[b : b + BATCH]
            patches = [_read_patch(src, r, c) for r, c in chunk]

            # Skip patches that are ≥95 % black (nodata)
            valid = [k for k, p in enumerate(patches)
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
                t = win_transform(Window(col, row, TILE, TILE), src.transform)
                xyxy = res.boxes.xyxy.cpu().numpy()
                sc   = res.boxes.conf.cpu().numpy()

                for (bx0, by0, bx1, by1), s in zip(xyxy, sc):
                    if EDGE_BUFFER:
                        cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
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
                print(f"  {done}/{len(jobs)} patches  |  {len(dets)} raw detections",
                      flush=True)

        print(f"  raw detections : {len(dets)}")

        # Cross-patch NMS to remove duplicate detections
        if dets:
            arr  = np.array(dets, dtype=np.float64)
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
                x0, y0 = cx - bw / 2, cy - bh / 2
                x1, y1 = cx + bw / 2, cy + bh / 2
            geoms.append(sbox(x0, y0, x1, y1))
            scores.append(round(s, 4))

        gdf = gpd.GeoDataFrame(
            {
                "class":      ["Tree"] * len(geoms),
                "conf_score": scores,          # ← visible when clicking in QGIS
            },
            geometry=geoms,
            crs=src.crs,
        )

    if OUTPUT_CRS:
        gdf = gdf.to_crs(OUTPUT_CRS)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if gdf.empty:
        print(f"  No trees found at conf={conf}. Nothing written.")
    else:
        gdf.to_file(out_path, driver="ESRI Shapefile")
        print(f"  Trees saved : {len(gdf)}  →  {out_path}")

    elapsed = time.time() - t0
    print(f"  Time : {elapsed/60:.1f} min")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return out_path


def main():
    # Validate inputs
    for label, path in [("WEIGHTS", WEIGHTS), ("RGB_TIF", RGB_TIF)]:
        if not os.path.exists(path):
            sys.exit(f"ERROR: {label} not found:\n  {path}")

    print("=" * 65)
    print("Tree Detection — Direct GeoTIFF Inference")
    print(f"  model      : {WEIGHTS}")
    print(f"  input tif  : {RGB_TIF}")
    print(f"  output dir : {OUTPUT_DIR}")
    print(f"  thresholds : {CONF_THRESHOLDS}")
    print("=" * 65)

    results = []
    for conf in CONF_THRESHOLDS:
        conf_label = f"conf{int(conf * 100):02d}"   # 0.30 → "conf30"
        out = run_inference_on_tif(WEIGHTS, RGB_TIF, conf, conf_label)
        results.append((conf, conf_label, out))

    print("\n" + "=" * 65)
    print("Done. Output files:")
    for conf, conf_label, out in results:
        print(f"  conf={conf}  →  {os.path.basename(out)}")
    print(f"\nOpen in QGIS and use 'Identify Features' to click any")
    print(f"bounding box — the  conf_score  attribute shows its confidence.")
    print("=" * 65)


if __name__ == "__main__":
    main()

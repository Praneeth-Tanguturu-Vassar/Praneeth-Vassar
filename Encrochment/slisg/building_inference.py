#!/usr/bin/env python3
"""
Building Inference Pipeline
============================
Calls functions from:
  - ensemble_triton_predictor_waterbody.py  (EnsemblePredictor class)
  - ensemble_triton_with_waterbody.py       (vectorize_buildings)

What this script adds (preprocessing only):
  - Band reorder : BGRN → RGBN  (your file has Blue=B1, Green=B2, Red=B3, NIR=B4)
  - Runs inference TWICE per file and stores results separately:
      1. with_downsampling/    → band reorder + resample 0.15m → 0.5m
      2. without_downsampling/ → band reorder only, keeps original 0.15m resolution

Accepts a folder of TIF files as input.

Output folder structure:
  output_dir/
  ├── with_downsampling/
  │   ├── <tile>_RGBN_0.5m.tif        ← preprocessed raster
  │   ├── <tile>_buildings.tif         ← binary building mask
  │   └── <tile>_buildings.shp         ← building polygons
  └── without_downsampling/
      ├── <tile>_RGBN_0.15m.tif        ← preprocessed raster (band reorder only)
      ├── <tile>_buildings.tif         ← binary building mask
      └── <tile>_buildings.shp         ← building polygons

─────────────────────────────────────────────────────────────────────
START TRITON SERVER BEFORE RUNNING (in a separate terminal):
─────────────────────────────────────────────────────────────────────
  docker run --gpus=1 --rm \\
    -p 8000:8000 -p 8001:8001 -p 8002:8002 \\
    -v /media/vassarml/combined/luis/modelDeployement/models:/models \\
    nvcr.io/nvidia/tritonserver:24.01-py3 \\
    tritonserver --model-repository=/models

Verify model loaded:
  curl http://localhost:8000/v2/models/UNET_SENET154/ready

─────────────────────────────────────────────────────────────────────
RUN:
─────────────────────────────────────────────────────────────────────
  python building_inference.py \\
      --input_dir  /path/to/folder/with/tif/files \\
      --output_dir /path/to/output \\
      --config     /home/vassarlabs/Documents/vs-code/GeoAI/Assam-POC/slisg/buildings/config.yaml
"""

import os
import sys
import glob
import argparse
import subprocess
import time
import numpy as np
import cv2
import rasterio
from rasterio.merge import merge as rasterio_merge
from osgeo import gdal    # for band reorder (gdal.Translate) + exact resampling (gdal.Warp)
import tritonclient.http as triton_client
from tqdm import tqdm

# Tell GDAL to raise Python exceptions instead of silent failures
gdal.UseExceptions()

# ── Import from existing files ──────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ensemble_triton_predictor_waterbody import EnsemblePredictor   # predictor class
from ensemble_triton_with_waterbody import vectorize_buildings       # raster → shapefile


def _is_valid_tif(path):
    """Return True if file exists and can be opened without error."""
    if not os.path.exists(path):
        return False
    try:
        with rasterio.open(path) as src:
            src.read(1)
        return True
    except Exception:
        return False


def mosaic_tifs(tif_paths, mosaic_path):
    """Merge a list of TIF files into a single mosaic GeoTIFF."""
    valid = [p for p in tif_paths if _is_valid_tif(p)]
    if not valid:
        print("[mosaic] no valid files to mosaic")
        return
    datasets = [rasterio.open(p) for p in valid]
    mosaic, transform = rasterio_merge(datasets)
    profile = datasets[0].profile.copy()
    profile.update(height=mosaic.shape[1], width=mosaic.shape[2], transform=transform)
    for ds in datasets:
        ds.close()
    with rasterio.open(mosaic_path, "w", **profile) as dst:
        dst.write(mosaic)
    print(f"[mosaic] saved -> {mosaic_path}")

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
TARGET_RES = 0.5    # metres — model training resolution

# Source band indices (1-indexed, rasterio convention)
# Input file is BGRN:  Band1=Blue  Band2=Green  Band3=Red  Band4=NIR
SRC_RED   = 3
SRC_GREEN = 2
SRC_BLUE  = 1
SRC_NIR   = 4

# ── Triton server settings ────────────────────────────────────────────────────
TRITON_URL        = "localhost:8000"
TRITON_IMAGE      = "nvcr.io/nvidia/tritonserver:24.01-py3"
MODEL_REPO_PATH   = "/media/vassarml/combined/luis/modelDeployement/models"
TRITON_STARTUP_TIMEOUT = 120   # seconds to wait for server to come up

# Models that must be ready before inference starts
REQUIRED_MODELS   = [
    "UNET_SENET154",        # Buildings
    "UNET_Combined_Veg",    # Vegetation
]

# Resampling methods to run when downsampling is ON
# Format: (folder_name, gdal_alg_name)
# GDAL "near" = nearest neighbor — fastest, picks the single closest input pixel
RESAMPLE_METHODS  = [
    ("nearest",  "near"),
]


# ─────────────────────────────────────────────────────────────────────────────
# Triton server — auto start if not running
# ─────────────────────────────────────────────────────────────────────────────
def ensure_triton_running():
    """
    Step 1 : Check if Triton is already running at TRITON_URL.
    Step 2 : If not, start it automatically using Docker.
    Step 3 : Poll until the server and all REQUIRED_MODELS are ready.

    The Docker command run internally is equivalent to:
      docker run --gpus=1 --rm \\
        -p 8000:8000 -p 8001:8001 -p 8002:8002 \\
        -v <MODEL_REPO_PATH>:/models \\
        <TRITON_IMAGE> \\
        tritonserver --model-repository=/models
    """

    def server_ready():
        try:
            c = triton_client.InferenceServerClient(url=TRITON_URL)
            return c.is_server_ready()
        except Exception:
            return False

    def model_ready(model_name):
        try:
            c = triton_client.InferenceServerClient(url=TRITON_URL)
            return c.is_model_ready(model_name)
        except Exception:
            return False

    # ── Check if already running ──────────────────────────────────────────────
    if server_ready():
        print(f"[Triton] Server already running at {TRITON_URL}")
        all_ready = True
        for model in REQUIRED_MODELS:
            if model_ready(model):
                print(f"[Triton] Model '{model}' ✓ ready")
            else:
                print(f"[Triton] Model '{model}' ✗ not ready — will wait...")
                all_ready = False

        if all_ready:
            return   # nothing to do — server and models are up

    else:
        # ── Start Docker container ────────────────────────────────────────────
        print(f"[Triton] Server not running. Starting Docker container...")
        print(f"[Triton] Model repo : {MODEL_REPO_PATH}")
        print(f"[Triton] Image      : {TRITON_IMAGE}")

        docker_cmd = [
            "docker", "run",
            "--gpus=1",
            "--rm",
            "-d",                                   # -d = detached (background)
            "-p", "8000:8000",
            "-p", "8001:8001",
            "-p", "8002:8002",
            "-v", f"{MODEL_REPO_PATH}:/models",
            TRITON_IMAGE,
            "tritonserver",
            "--model-repository=/models"
        ]

        result = subprocess.run(docker_cmd, capture_output=True, text=True)

        if result.returncode != 0:
            raise RuntimeError(
                f"Failed to start Triton Docker container.\n"
                f"Error: {result.stderr.strip()}\n"
                f"Make sure Docker is installed and you have GPU access."
            )

        container_id = result.stdout.strip()
        print(f"[Triton] Container started  (ID: {container_id[:12]})")

    # ── Poll until server is ready ────────────────────────────────────────────
    print(f"[Triton] Waiting for server to be ready (timeout={TRITON_STARTUP_TIMEOUT}s)...")
    deadline = time.time() + TRITON_STARTUP_TIMEOUT

    while time.time() < deadline:
        if server_ready():
            print(f"[Triton] Server is up!")
            break
        time.sleep(3)
    else:
        raise RuntimeError(
            f"[Triton] Server did not become ready within {TRITON_STARTUP_TIMEOUT}s. "
            f"Check Docker logs: docker logs <container_id>"
        )

    # ── Poll until all required models are ready ──────────────────────────────
    for model in REQUIRED_MODELS:
        print(f"[Triton] Waiting for model '{model}'...")
        while time.time() < deadline:
            if model_ready(model):
                print(f"[Triton] Model '{model}' ✓ ready")
                break
            time.sleep(3)
        else:
            raise RuntimeError(
                f"[Triton] Model '{model}' did not become ready within "
                f"{TRITON_STARTUP_TIMEOUT}s."
            )

    print(f"[Triton] All models ready. Proceeding with inference.\n")


# ─────────────────────────────────────────────────────────────────────────────
# Preprocessing — band reorder (always) + optional resample
# ─────────────────────────────────────────────────────────────────────────────
def preprocess_raster(input_path, output_path, downsample=True, resample_alg="average", band_order="BGRN"):
    """
    Reorder/pad bands to RGBN and optionally resample to exactly 0.5m.

    Supported band_order values:
      'BGRN' (default) : 4-band input, B=1 G=2 R=3 N=4 → reordered to RGBN
      'RGBN'           : 4-band input, already RGBN → no reorder
      'RGB'            : 3-band input, R=1 G=2 B=3  → R band duplicated as dummy NIR (band 4)
      'BGR'            : 3-band input, B=1 G=2 R=3  → reordered to RGB + R as dummy NIR

    Why 4 bands in output?
      EnsemblePredictor._create_tile_generator() reads exactly 4 bands.
      normalize_tile() processes bands 0,1,2 (R,G,B) and skips band 3 (NIR),
      so the dummy NIR band does not affect building detection results.
    """
    ds_in   = gdal.Open(input_path)
    src_res = ds_in.GetGeoTransform()[1]   # pixel width in map units (metres)
    src_w   = ds_in.RasterXSize
    src_h   = ds_in.RasterYSize
    n_bands = ds_in.RasterCount
    ds_in   = None                         # close dataset

    print(f"  Input  : {src_w} × {src_h} px  |  {src_res:.4f} m/px  |  {n_bands} bands  |  band order {band_order}")

    # ── Step 1: Band reorder / pad to 4 bands ────────────────────────────────
    mem_path = "/vsimem/temp_rgbn.tif"

    if band_order == "BGRN":
        # 4-band: B=1 G=2 R=3 N=4 → RGBN
        band_list = [SRC_RED, SRC_GREEN, SRC_BLUE, SRC_NIR]  # 3,2,1,4
    elif band_order == "RGBN":
        # 4-band: already RGBN, no reorder
        band_list = [1, 2, 3, 4]
    elif band_order == "RGB":
        # 3-band: R=1 G=2 B=3 → keep order, duplicate R as dummy NIR
        band_list = [1, 2, 3, 1]
    elif band_order == "BGR":
        # 3-band: B=1 G=2 R=3 → reorder to RGB, duplicate R as dummy NIR
        band_list = [3, 2, 1, 3]
    else:
        raise ValueError(f"Unknown band_order '{band_order}'. "
                         "Choose from: BGRN, RGBN, RGB, BGR")

    gdal.Translate(
        mem_path,
        input_path,
        bandList        = band_list,
        format          = "GTiff",
    )

    # ── Step 2: Resample to exactly TARGET_RES using gdal.Warp ───────────────
    if downsample:
        gdal.Warp(
            output_path,
            mem_path,
            xRes            = TARGET_RES,       # exactly 0.5m in map units
            yRes            = TARGET_RES,       # exactly 0.5m in map units
            resampleAlg     = resample_alg,     # "average" / "bilinear" / "near"
            format          = "GTiff",
            creationOptions = ["COMPRESS=LZW"],
        )
        # Verify actual output pixel size
        ds_out  = gdal.Open(output_path)
        out_res = ds_out.GetGeoTransform()[1]
        out_w   = ds_out.RasterXSize
        out_h   = ds_out.RasterYSize
        ds_out  = None
        print(f"  Output : {out_w} × {out_h} px  |  {out_res:.4f} m/px  |  band order RGBN")

    else:
        # No resampling — just save the band-reordered file at original resolution
        gdal.Translate(
            output_path,
            mem_path,
            format          = "GTiff",
            creationOptions = ["COMPRESS=LZW"],
        )
        print(f"  Output : {src_w} × {src_h} px  |  {src_res:.4f} m/px  |  band order RGBN")

    # Clean up the in-memory file
    gdal.Unlink(mem_path)

    print(f"  Saved  : {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Inference — calls EnsemblePredictor methods from existing file
# ─────────────────────────────────────────────────────────────────────────────
def run_inference(preprocessed_path, output_tif_path, config_path, model_key='building'):
    """
    Uses these methods from EnsemblePredictor (ensemble_triton_predictor_waterbody.py):
      - __init__                      : sets tile_size=256, overlap=32, Triton client
      - load_models()                 : registers all models + thresholds
      - _create_tile_generator()      : reads 4-band tiles, skips nodata, pads edges
      - normalize_tile()              : percentile normalization per band (matches training)
      - apply_augmentation()          : 10 TTA variants per tile
      - merge_augmented_predictions() : reverses & averages the 10 TTA predictions
      - merge_predictions()           : stitches tile predictions into full image

    model_key: 'building', 'vegetation', or 'water'
    Threshold is taken from predictor.thresholds[model_key] (set in load_models).
    Saves binary raster (1=detected class, 0=background).
    """
    predictor = EnsemblePredictor(config_path=config_path)
    predictor.load_models({
        'building'  : ("UNET_SENET154",     0.39,  "input",   "sigmoid"),
        'vegetation': ("UNET_Combined_Veg", 0.25,  "input_1", "conv2d_41"),
        'water'     : ("UNET_New_WB",       0.75,  "input_1", "conv2d_41"),
    })

    with rasterio.open(preprocessed_path) as src:
        original_shape = (src.height, src.width)
        out_profile    = src.profile.copy()

    stride      = predictor.tile_size - predictor.overlap
    n_h         = int(np.ceil(original_shape[0] / stride))
    n_w         = int(np.ceil(original_shape[1] / stride))
    total_tiles = n_h * n_w
    model_info  = predictor.models[model_key]
    threshold   = predictor.thresholds[model_key]

    # For vegetation: compute scene-level global stats before tiling.
    # preprocess_tile_for_vegetation_5ch() needs these so that per-tile
    # normalization is consistent across the whole image (avoids spurious
    # vegetation detections over flat/water tiles).
    global_stats = None
    if model_key == 'vegetation':
        with rasterio.open(preprocessed_path) as src:
            full_image = src.read()                              # (4, H, W)
            full_image = np.transpose(full_image, (1, 2, 0))    # (H, W, 4)
        valid_mask   = np.any(full_image > 0, axis=-1)          # (H, W)
        global_stats = predictor.compute_global_stats(full_image, valid_mask)
        del full_image                                           # free memory

    print(f"  Image  : {original_shape[1]} × {original_shape[0]} px")
    print(f"  Tiles  : ~{total_tiles}  ({n_h} rows × {n_w} cols, "
          f"tile={predictor.tile_size}, overlap={predictor.overlap})")

    all_preds     = []
    all_positions = []

    # _create_tile_generator() from ensemble_triton_predictor_waterbody.py
    tile_gen = predictor._create_tile_generator(preprocessed_path)

    for tile, position in tqdm(tile_gen, total=total_tiles, desc="  Predicting"):

        # Normalize tile according to model type:
        #   building   → normalize_tile()                    → (256, 256, 3) RGB
        #   vegetation → preprocess_tile_for_vegetation_5ch() → (256, 256, 5) RGB+NIR+NDVI
        if model_key == 'vegetation':
            norm_tile = predictor.preprocess_tile_for_vegetation_5ch(tile, global_stats)
        else:
            norm_tile = predictor.normalize_tile(tile)

        # apply_augmentation() — 10 TTA variants
        augmented = predictor.apply_augmentation(norm_tile)     # → (10, 256, 256, C)

        # Triton inference using predictor.client set up in __init__
        aug_preds = []
        for start in range(0, 10, predictor.max_batch_size):
            end   = min(start + predictor.max_batch_size, 10)
            batch = augmented[start:end]                        # → (N, 256, 256, 3)

            inputs = [triton_client.InferInput(
                        model_info['input_name'], batch.shape, "FP32")]
            inputs[0].set_data_from_numpy(batch)

            outputs  = [triton_client.InferRequestedOutput(model_info['output_name'])]
            response = predictor.client.infer(
                        model_info['model_name'], inputs, outputs=outputs)

            aug_preds.extend(response.as_numpy(model_info['output_name']))
            # each element shape: (256, 256, 1)

        # merge_augmented_predictions() — reverse augmentations and average
        merged_pred = predictor.merge_augmented_predictions(aug_preds)  # → (256, 256, 1)
        all_preds.append(merged_pred)
        all_positions.append(position)

    print(f"  Merging {len(all_preds)} tile predictions...")

    # merge_predictions() — stitch tiles into full confidence map → (H, W, 1)
    confidence_map = predictor.merge_predictions(
                        all_preds, all_positions, original_shape)
    confidence_map = confidence_map[:, :, 0]                   # → (H, W)

    # Apply threshold → binary mask
    mask = (confidence_map > threshold).astype(np.uint8)
    print(f"  {model_key.capitalize()} coverage : {mask.mean() * 100:.2f}%")

    # Save output raster
    out_profile.update({
        'count'  : 1,
        'dtype'  : 'uint8',
        'nodata' : 0,
        'compress': 'lzw',
    })
    for key in ['jpegquality', 'jpegtablesmode', 'photometric']:
        out_profile.pop(key, None)

    with rasterio.open(output_tif_path, 'w', **out_profile) as dst:
        dst.write(mask, 1)
        dst.update_tags(
            MODEL     = model_info['model_name'],
            THRESHOLD = str(threshold),
            CLASSES   = f"0=Background, 1={model_key.capitalize()}"
        )

    print(f"  Raster saved : {output_tif_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Merge building + vegetation binary masks into one multi-class TIF
# ─────────────────────────────────────────────────────────────────────────────
def merge_class_masks(building_tif, vegetation_tif, output_tif):
    """
    Combines two binary masks into a single classified TIF:
      0 = background
      1 = building    (buildings take priority over vegetation on overlap)
      2 = vegetation

    Args:
        building_tif   : path to binary building raster  (1=building,   0=bg)
        vegetation_tif : path to binary vegetation raster (1=vegetation, 0=bg)
        output_tif     : path to write the combined class raster
    """
    with rasterio.open(building_tif) as src:
        bld   = src.read(1)          # (H, W)  uint8
        profile = src.profile.copy()

    with rasterio.open(vegetation_tif) as src:
        veg = src.read(1)            # (H, W)  uint8

    combined = np.zeros_like(bld, dtype=np.uint8)   # 0 = background
    combined[veg == 1] = 2                           # vegetation
    combined[bld == 1] = 1                           # building (wins on overlap)

    profile.update({
        'count'  : 1,
        'dtype'  : 'uint8',
        'nodata' : 255,
        'compress': 'lzw',
    })
    for key in ['jpegquality', 'jpegtablesmode', 'photometric']:
        profile.pop(key, None)

    with rasterio.open(output_tif, 'w', **profile) as dst:
        dst.write(combined, 1)
        dst.update_tags(CLASSES="0=Background, 1=Building, 2=Vegetation")

    print(f"  Combined raster saved : {output_tif}")


# ─────────────────────────────────────────────────────────────────────────────
# Sieve — remove small connected components, replace with majority neighbor
# ─────────────────────────────────────────────────────────────────────────────
SIEVE_MIN_SIZE   = 30   # pixels — components smaller than this are removed
SIEVE_CONNECTIVITY = 4  # 4 or 8 pixel connectivity

def _majority_neighbor(original_crop, component_mask, class_value, nodata):
    kernel  = np.ones((3, 3), dtype=np.uint8)
    dilated = cv2.dilate(component_mask.astype(np.uint8), kernel, iterations=1).astype(bool)
    boundary = dilated & ~component_mask
    boundary &= (original_crop != class_value)
    if nodata is not None:
        boundary &= (original_crop != nodata)
    neighbors = original_crop[boundary]
    if neighbors.size == 0:
        return None
    vals, counts = np.unique(neighbors, return_counts=True)
    return vals[np.argmax(counts)]


def sieve_combined(input_tif, output_tif,
                   min_size=SIEVE_MIN_SIZE,
                   connectivity=SIEVE_CONNECTIVITY):
    """
    Connected-component sieve on a classified raster.
    Components smaller than min_size pixels are replaced by the
    majority neighboring class. Saves result to output_tif.
    """
    with rasterio.open(input_tif) as src:
        original = src.read(1).astype(np.int16)
        profile  = src.profile.copy()
        nodata   = src.nodata

    output      = original.copy()
    class_values = np.unique(original)
    if nodata is not None:
        class_values = class_values[class_values != int(nodata)]

    removed = 0
    for cls in class_values:
        class_mask = (original == cls).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            class_mask, connectivity=connectivity
        )
        for cid in range(1, num_labels):
            if stats[cid, cv2.CC_STAT_AREA] >= min_size:
                continue
            x  = stats[cid, cv2.CC_STAT_LEFT]
            y  = stats[cid, cv2.CC_STAT_TOP]
            w  = stats[cid, cv2.CC_STAT_WIDTH]
            h  = stats[cid, cv2.CC_STAT_HEIGHT]
            x0 = max(0, x - 1);  y0 = max(0, y - 1)
            x1 = min(original.shape[1], x + w + 1)
            y1 = min(original.shape[0], y + h + 1)
            comp_crop = (labels[y0:y1, x0:x1] == cid)
            repl = _majority_neighbor(original[y0:y1, x0:x1], comp_crop, cls, nodata)
            if repl is not None:
                output[y0:y1, x0:x1][comp_crop] = repl
                removed += 1

    profile.update({'dtype': 'uint8', 'compress': 'lzw'})
    for key in ['jpegquality', 'jpegtablesmode', 'photometric']:
        profile.pop(key, None)

    with rasterio.open(output_tif, 'w', **profile) as dst:
        dst.write(output.astype(np.uint8), 1)
        dst.update_tags(CLASSES="0=Background, 1=Building, 2=Vegetation",
                        SIEVE_MIN_SIZE=str(min_size),
                        SIEVE_CONNECTIVITY=str(connectivity))

    print(f"  Sieved raster saved  : {output_tif}  "
          f"(components removed: {removed})")


# ─────────────────────────────────────────────────────────────────────────────
# Mode 1 — WITH downsampling (resample 0.15m → 0.5m, then infer)
# ─────────────────────────────────────────────────────────────────────────────
def process_with_downsampling(input_tif, dir_with_ds, config_path, band_order="BGRN"):
    """
    For one TIF: preprocess to 0.5m, run building + vegetation inference,
    merge into combined TIF. Called for ALL files before without_downsampling.
    band_order: 'BGRN' reorders to RGBN; 'RGBN' skips reorder (already correct).
    """
    base = os.path.splitext(os.path.basename(input_tif))[0]
    result = {'file': base}

    for folder_name, gdal_alg in RESAMPLE_METHODS:

        print(f"\n{'─' * 60}")
        print(f"[{base}]  WITH DOWNSAMPLING  |  resample = {folder_name.upper()}")
        print(f"{'─' * 60}")

        method_dir = os.path.join(dir_with_ds, folder_name)
        os.makedirs(method_dir, exist_ok=True)

        pre      = os.path.join(method_dir, f"{base}_RGBN_0.5m_{folder_name}.tif")
        tif      = os.path.join(method_dir, f"{base}_buildings.tif")
        veg_tif  = os.path.join(method_dir, f"{base}_vegetation.tif")
        combined = os.path.join(method_dir, f"{base}_combined.tif")
        sieved   = os.path.join(method_dir, f"{base}_combined_sieved.tif")
        shp      = os.path.join(method_dir, f"{base}_buildings.shp")

        if _is_valid_tif(combined):
            print(f"\n  [skip] combined output already exists and is valid: {combined}")
            result[f"ds_{folder_name}"] = combined
            continue
        if os.path.exists(combined):
            print(f"\n  [retry] combined output is corrupted, re-running: {combined}")

        print(f"\n  -- Preprocess  (resampleAlg='{gdal_alg}', band_order={band_order}) --")
        preprocess_raster(input_tif, pre, downsample=True, resample_alg=gdal_alg, band_order=band_order)

        print(f"\n  -- Inference (Buildings) --")
        run_inference(pre, tif, config_path, model_key='building')

        print(f"\n  -- Inference (Vegetation) --")
        run_inference(pre, veg_tif, config_path, model_key='vegetation')

        print(f"\n  -- Merge (Buildings + Vegetation) --")
        merge_class_masks(tif, veg_tif, combined)

        print(f"\n  -- Sieve --")
        sieve_combined(combined, sieved)

        print(f"\n  -- Vectorize Buildings --")
        n_buildings = vectorize_buildings(sieved, shp, building_class=1, min_area=0)
        print(f"  Buildings vectorized : {n_buildings}  →  {shp}")

        result[f"ds_{folder_name}_rgbn"]     = pre
        result[f"ds_{folder_name}_combined"] = combined
        result[f"ds_{folder_name}_sieved"]   = sieved
        result[f"ds_{folder_name}_shp"]      = shp

    return result


# ─────────────────────────────────────────────────────────────────────────────
# Mode 2 — WITHOUT downsampling (band reorder only, keep 0.15m, then infer)
# ─────────────────────────────────────────────────────────────────────────────
def process_without_downsampling(input_tif, dir_without_ds, config_path, band_order="BGRN"):
    """
    For one TIF: band reorder only (keep 0.15m), run building + vegetation
    inference, merge into combined TIF. Called for ALL files after with_downsampling.
    band_order: 'BGRN' reorders to RGBN; 'RGBN' skips reorder (already correct).
    """
    base = os.path.splitext(os.path.basename(input_tif))[0]

    print(f"\n{'─' * 60}")
    print(f"[{base}]  WITHOUT DOWNSAMPLING  (keep 0.15m, band reorder only)")
    print(f"{'─' * 60}")

    pre_nods      = os.path.join(dir_without_ds, f"{base}_RGBN_0.15m.tif")
    tif_nods      = os.path.join(dir_without_ds, f"{base}_buildings.tif")
    veg_tif_nods  = os.path.join(dir_without_ds, f"{base}_vegetation.tif")
    combined_nods = os.path.join(dir_without_ds, f"{base}_combined.tif")

    if _is_valid_tif(combined_nods):
        print(f"\n  [skip] combined output already exists and is valid: {combined_nods}")
        return {'without_ds_combined': combined_nods}
    if os.path.exists(combined_nods):
        print(f"\n  [retry] combined output is corrupted, re-running: {combined_nods}")

    print(f"\n  -- Preprocess  (band_order={band_order}) --")
    preprocess_raster(input_tif, pre_nods, downsample=False, band_order=band_order)

    print(f"\n  -- Inference (Buildings) --")
    run_inference(pre_nods, tif_nods, config_path, model_key='building')

    print(f"\n  -- Inference (Vegetation) --")
    run_inference(pre_nods, veg_tif_nods, config_path, model_key='vegetation')

    print(f"\n  -- Merge (Buildings + Vegetation) --")
    merge_class_masks(tif_nods, veg_tif_nods, combined_nods)

    return {'without_ds_combined': combined_nods}


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Building detection from folder of BGRN 0.15m TIFs — with and without downsampling"
    )
    parser.add_argument(
        '--input_dir',
        default="/media/vassarml/combined/Praneeth/IN/Assam/No_1__bhathipara/google_imagery_data/BEKELI",
        help='Folder containing input TIF files'
    )
    parser.add_argument(
        '--output_dir',
        default="/media/vassarml/combined/Praneeth/IN/Assam/No_1__bhathipara/building_detection_using_slesgi_model",
        help='Root output folder — subfolders with_downsampling/ and without_downsampling/ will be created inside'
    )
    parser.add_argument(
        '--config',
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.yaml'),
        help='Path to config.yaml (default: same folder as this script)'
    )
    parser.add_argument(
        '--band_order',
        choices=['BGRN', 'RGBN', 'RGB', 'BGR'],
        default='BGRN',
        help=(
            'Input band order: '
            'BGRN (default, 4-band, reorders to RGBN) | '
            'RGBN (4-band, already correct) | '
            'RGB (3-band, R=1 G=2 B=3, dummy NIR added) | '
            'BGR (3-band, B=1 G=2 R=3, reordered + dummy NIR added)'
        )
    )
    args = parser.parse_args()

    # ── Validate inputs ───────────────────────────────────────────────────────
    if not os.path.isdir(args.input_dir):
        print(f"ERROR: Input folder not found: {args.input_dir}")
        sys.exit(1)

    if not os.path.exists(args.config):
        print(f"ERROR: Config file not found: {args.config}")
        sys.exit(1)

    # ── Find all TIF files in the input folder ────────────────────────────────
    tif_files = sorted(
        glob.glob(os.path.join(args.input_dir, "*.tif")) +
        glob.glob(os.path.join(args.input_dir, "*.TIF"))
    )

    if not tif_files:
        print(f"ERROR: No TIF files found in: {args.input_dir}")
        sys.exit(1)

    print(f"\nFound {len(tif_files)} TIF file(s) in: {args.input_dir}")
    for f in tif_files:
        print(f"  {os.path.basename(f)}")

    # ── Create output subfolders ──────────────────────────────────────────────
    dir_with_ds = os.path.join(args.output_dir, "with_downsampling")
    os.makedirs(dir_with_ds, exist_ok=True)

    print(f"\nOutput folders:")
    print(f"  with_downsampling/    → {dir_with_ds}")
    print(f"  without_downsampling/ → DISABLED")

    # ── Ensure Triton server is running before touching any TIF ───────────────
    print(f"\n{'=' * 60}")
    print("TRITON SERVER CHECK")
    print(f"{'=' * 60}")
    ensure_triton_running()

    # ── PASS 1 : All files — WITH downsampling ───────────────────────────────
    print(f"\n{'=' * 60}")
    print("PASS 1 — WITH DOWNSAMPLING  (all files)")
    print(f"{'=' * 60}")

    all_results = []
    for idx, tif_path in enumerate(tif_files, 1):
        print(f"\n{'=' * 60}")
        print(f"FILE {idx}/{len(tif_files)} : {os.path.basename(tif_path)}")
        print(f"{'=' * 60}")
        result = process_with_downsampling(
            input_tif   = tif_path,
            dir_with_ds = dir_with_ds,
            config_path = args.config,
            band_order  = args.band_order,
        )
        all_results.append(result)

    # PASS 2 (without downsampling) is disabled — enable when needed

    # ── Mosaic all combined TIFs ──────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print("MOSAIC — merging all combined TIFs into single files")
    print(f"{'=' * 60}")

    nearest_dir = os.path.join(dir_with_ds, "nearest")

    rgbn_paths = [r['ds_nearest_rgbn'] for r in all_results if 'ds_nearest_rgbn' in r]
    if rgbn_paths:
        mosaic_tifs(rgbn_paths, os.path.join(nearest_dir, "mosaic_RGBN_0.5m.tif"))

    combined_paths = [r['ds_nearest_combined'] for r in all_results if 'ds_nearest_combined' in r]
    if combined_paths:
        mosaic_tifs(combined_paths, os.path.join(nearest_dir, "mosaic_combined.tif"))

    sieved_paths = [r['ds_nearest_sieved'] for r in all_results if 'ds_nearest_sieved' in r]
    if sieved_paths:
        mosaic_tifs(sieved_paths, os.path.join(nearest_dir, "mosaic_combined_sieved.tif"))

    # ── Final summary ─────────────────────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print("SUMMARY  — combined TIF files written")
    print(f"{'=' * 70}")
    for r in all_results:
        print(f"\n  {r['file']}")
        if 'ds_nearest_combined' in r:
            print(f"    combined : {r['ds_nearest_combined']}")
        if 'ds_nearest_sieved' in r:
            print(f"    sieved   : {r['ds_nearest_sieved']}")
        if 'ds_nearest_shp' in r:
            print(f"    shapefile: {r['ds_nearest_shp']}")
    print(f"\nAll outputs saved under: {args.output_dir}")


if __name__ == "__main__":
    main()

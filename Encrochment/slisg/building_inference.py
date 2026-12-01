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
import numpy as np
import rasterio
from rasterio.enums import Resampling
import tritonclient.http as triton_client
from tqdm import tqdm

# ── Import from existing files ──────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ensemble_triton_predictor_waterbody import EnsemblePredictor   # predictor class
from ensemble_triton_with_waterbody import vectorize_buildings       # vectorize function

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


# ─────────────────────────────────────────────────────────────────────────────
# Preprocessing — band reorder (always) + optional resample
# ─────────────────────────────────────────────────────────────────────────────
def preprocess_raster(input_path, output_path, downsample=True):
    """
    Read BGRN TIF, reorder bands to RGBN, optionally resample to 0.5m.
    Saves a 4-band GeoTIFF.

    Args:
        input_path  : path to source BGRN TIF
        output_path : path to save the preprocessed TIF
        downsample  : True  → resample to TARGET_RES (0.5m)
                      False → keep original resolution (0.15m), only reorder bands

    Why 4 bands in output?
        EnsemblePredictor._create_tile_generator() reads exactly 4 bands.
        normalize_tile() then processes bands 0,1,2 (R,G,B) and skips band 3 (NIR).
        So the model receives Red, Green, Blue — which is what it was trained on.
    """
    with rasterio.open(input_path) as src:
        src_res = abs(src.transform.a)   # original pixel size in metres

        if downsample:
            scale = src_res / TARGET_RES                            # e.g. 0.15/0.5 = 0.30
            out_w = max(1, int(round(src.width  * scale)))
            out_h = max(1, int(round(src.height * scale)))
            out_res = TARGET_RES
        else:
            out_w   = src.width
            out_h   = src.height
            out_res = src_res                                        # keep original

        print(f"  Input  : {src.width} × {src.height} px  |  {src_res:.4f} m/px")
        print(f"  Output : {out_w} × {out_h} px  |  {out_res:.4f} m/px  |  band order RGBN")

        image = src.read(
            [SRC_RED, SRC_GREEN, SRC_BLUE, SRC_NIR],   # reorder: BGRN → RGBN
            out_shape  = (4, out_h, out_w),
            resampling = Resampling.average             # average is best for downsampling
        )
        # image shape: (4, out_h, out_w)

        new_transform = src.transform * src.transform.scale(
            src.width  / out_w,
            src.height / out_h
        )

        profile = src.profile.copy()
        profile.update({
            'count'    : 4,
            'width'    : out_w,
            'height'   : out_h,
            'transform': new_transform,
            'dtype'    : 'uint8',
            'compress' : 'lzw',
            'driver'   : 'GTiff',
        })
        for key in ['jpegquality', 'jpegtablesmode', 'photometric']:
            profile.pop(key, None)

        with rasterio.open(output_path, 'w', **profile) as dst:
            dst.write(image)

    print(f"  Saved  : {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Inference — calls EnsemblePredictor methods from existing file
# ─────────────────────────────────────────────────────────────────────────────
def run_inference(preprocessed_path, output_tif_path, config_path, threshold=0.39):
    """
    Uses these methods from EnsemblePredictor (ensemble_triton_predictor_waterbody.py):
      - __init__                      : sets tile_size=256, overlap=32, Triton client
      - load_models()                 : registers building model + threshold
      - _create_tile_generator()      : reads 4-band tiles, skips nodata, pads edges
      - normalize_tile()              : percentile normalization per band (matches training)
      - apply_augmentation()          : 10 TTA variants per tile
      - merge_augmented_predictions() : reverses & averages the 10 TTA predictions
      - merge_predictions()           : stitches tile predictions into full image

    Applies threshold → saves binary building raster (1=building, 0=background).
    """
    predictor = EnsemblePredictor(config_path=config_path)
    predictor.load_models({
        'building': ("UNET_SENET154", threshold, "input", "sigmoid")
    })

    with rasterio.open(preprocessed_path) as src:
        original_shape = (src.height, src.width)
        out_profile    = src.profile.copy()

    stride      = predictor.tile_size - predictor.overlap
    n_h         = int(np.ceil(original_shape[0] / stride))
    n_w         = int(np.ceil(original_shape[1] / stride))
    total_tiles = n_h * n_w
    model_info  = predictor.models['building']

    print(f"  Image  : {original_shape[1]} × {original_shape[0]} px")
    print(f"  Tiles  : ~{total_tiles}  ({n_h} rows × {n_w} cols, "
          f"tile={predictor.tile_size}, overlap={predictor.overlap})")

    all_preds     = []
    all_positions = []

    # _create_tile_generator() from ensemble_triton_predictor_waterbody.py
    tile_gen = predictor._create_tile_generator(preprocessed_path)

    for tile, position in tqdm(tile_gen, total=total_tiles, desc="  Predicting"):

        # normalize_tile() — percentile normalization, processes bands 0,1,2 (R,G,B)
        norm_tile = predictor.normalize_tile(tile)              # → (256, 256, 3)

        # apply_augmentation() — 10 TTA variants
        augmented = predictor.apply_augmentation(norm_tile)     # → (10, 256, 256, 3)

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
    building_mask = (confidence_map > threshold).astype(np.uint8)
    print(f"  Building coverage : {building_mask.mean() * 100:.2f}%")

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
        dst.write(building_mask, 1)
        dst.update_tags(
            MODEL     = "UNET_SENET154",
            THRESHOLD = str(threshold),
            CLASSES   = "0=Background, 1=Building"
        )

    print(f"  Raster saved : {output_tif_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Process one TIF file — runs both modes and stores results separately
# ─────────────────────────────────────────────────────────────────────────────
def process_one_file(input_tif, dir_with_ds, dir_without_ds,
                     config_path, threshold, min_area):
    """
    Runs the full pipeline on a single TIF file, twice:
      Mode 1 — with downsampling    → saves to dir_with_ds
      Mode 2 — without downsampling → saves to dir_without_ds
    """
    base = os.path.splitext(os.path.basename(input_tif))[0]

    # ── Mode 1 : With downsampling (0.15m → 0.5m) ────────────────────────────
    print(f"\n{'─' * 60}")
    print(f"[{base}]  MODE 1 : WITH DOWNSAMPLING  (0.15m → {TARGET_RES}m)")
    print(f"{'─' * 60}")

    pre_ds  = os.path.join(dir_with_ds, f"{base}_RGBN_0.5m.tif")
    tif_ds  = os.path.join(dir_with_ds, f"{base}_buildings.tif")
    shp_ds  = os.path.join(dir_with_ds, f"{base}_buildings.shp")

    print(f"\n  -- Preprocess --")
    preprocess_raster(input_tif, pre_ds, downsample=True)

    print(f"\n  -- Inference --")
    run_inference(pre_ds, tif_ds, config_path, threshold)

    print(f"\n  -- Vectorize (vectorize_buildings from ensemble_triton_with_waterbody.py) --")
    count_ds = vectorize_buildings(
        raster_path      = tif_ds,
        output_shapefile = shp_ds,
        building_class   = 1,
        min_area         = min_area
    )
    print(f"  Buildings detected : {count_ds}")

    # ── Mode 2 : Without downsampling (keep 0.15m, only band reorder) ─────────
    print(f"\n{'─' * 60}")
    print(f"[{base}]  MODE 2 : WITHOUT DOWNSAMPLING  (keep 0.15m)")
    print(f"{'─' * 60}")

    pre_nods = os.path.join(dir_without_ds, f"{base}_RGBN_0.15m.tif")
    tif_nods = os.path.join(dir_without_ds, f"{base}_buildings.tif")
    shp_nods = os.path.join(dir_without_ds, f"{base}_buildings.shp")

    print(f"\n  -- Preprocess --")
    preprocess_raster(input_tif, pre_nods, downsample=False)

    print(f"\n  -- Inference --")
    run_inference(pre_nods, tif_nods, config_path, threshold)

    print(f"\n  -- Vectorize (vectorize_buildings from ensemble_triton_with_waterbody.py) --")
    count_nods = vectorize_buildings(
        raster_path      = tif_nods,
        output_shapefile = shp_nods,
        building_class   = 1,
        min_area         = min_area
    )
    print(f"  Buildings detected : {count_nods}")

    return {
        'file'                   : base,
        'with_ds_buildings'      : count_ds,
        'without_ds_buildings'   : count_nods,
        'with_ds_raster'         : tif_ds,
        'without_ds_raster'      : tif_nods,
        'with_ds_shp'            : shp_ds,
        'without_ds_shp'         : shp_nods,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Building detection from folder of BGRN 0.15m TIFs — with and without downsampling"
    )
    parser.add_argument(
        '--input_dir',
        default="/home/vassarlabs/Documents/vs-code/GeoAI/Assam-POC/Copy of HRSI_15CM_KAMRUP(M)/HRSI_15CM_KAMRUP(M)/",
        help='Folder containing input BGRN TIF files'
    )
    parser.add_argument(
        '--output_dir',
        default="/home/vassarlabs/Documents/vs-code/GeoAI/Assam-POC/output",
        help='Root output folder — subfolders with_downsampling/ and without_downsampling/ will be created inside'
    )
    parser.add_argument(
        '--config',
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.yaml'),
        help='Path to config.yaml (default: same folder as this script)'
    )
    parser.add_argument(
        '--threshold',
        type=float,
        default=0.39,
        help='Building confidence threshold (default: 0.39)'
    )
    parser.add_argument(
        '--min_area',
        type=float,
        default=15.0,
        help='Min building polygon area in m² (default: 15.0)'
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
    dir_with_ds    = os.path.join(args.output_dir, "with_downsampling")
    dir_without_ds = os.path.join(args.output_dir, "without_downsampling")
    os.makedirs(dir_with_ds,    exist_ok=True)
    os.makedirs(dir_without_ds, exist_ok=True)

    print(f"\nOutput folders:")
    print(f"  with_downsampling/    → {dir_with_ds}")
    print(f"  without_downsampling/ → {dir_without_ds}")

    # ── Process each TIF file ─────────────────────────────────────────────────
    all_results = []
    for idx, tif_path in enumerate(tif_files, 1):
        print(f"\n{'=' * 60}")
        print(f"FILE {idx}/{len(tif_files)} : {os.path.basename(tif_path)}")
        print(f"{'=' * 60}")

        result = process_one_file(
            input_tif    = tif_path,
            dir_with_ds  = dir_with_ds,
            dir_without_ds = dir_without_ds,
            config_path  = args.config,
            threshold    = args.threshold,
            min_area     = args.min_area
        )
        all_results.append(result)

    # ── Final summary ─────────────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print(f"{'=' * 60}")
    print(f"{'File':<45}  {'With DS':>10}  {'Without DS':>12}")
    print(f"{'─' * 45}  {'─' * 10}  {'─' * 12}")
    for r in all_results:
        print(f"{r['file']:<45}  {r['with_ds_buildings']:>10}  {r['without_ds_buildings']:>12}")
    print(f"\n  Columns = number of building polygons detected")
    print(f"\nAll outputs saved under: {args.output_dir}")


if __name__ == "__main__":
    main()

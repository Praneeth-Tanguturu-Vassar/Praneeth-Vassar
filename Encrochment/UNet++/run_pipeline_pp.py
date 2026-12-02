"""
run_pipeline_pp.py
==================
Entry point for the UNet++ variant. Edit CONFIG below, then:

    # Step 1 - prepare tiles (only needed once; the tiles in data/ are shared
    #          with the U-Net pipeline, so skip this if data/ already exists)
    python run_pipeline_pp.py --mode prep

    # Step 2 - train UNet++
    python run_pipeline_pp.py --mode train

    # Step 3 - predict on a file or folder
    python run_pipeline_pp.py --mode predict --input scene.tif --output out/scene_lulc.tif
    python run_pipeline_pp.py --mode predict --input scenes_dir/ --output out_dir/

    # Train then predict in one shot
    python run_pipeline_pp.py --mode all

Any CONFIG value can be overridden from the command line (see --help).

Files used: ArchitecturePP.py, TrainingPP.py, InferencePP.py (UNet++),
and Preprocess.py (shared with the U-Net pipeline).

Sobel note
----------
A Sobel edge band is automatically derived from the RGB channels (luminance
= 0.299 R + 0.587 G + 0.114 B) inside the model at every forward pass.
You do NOT need to precompute or add it to the input files.
"""

import argparse

# ----------------------------------------------------------------------------
# Classes: the list index IS the pixel value written into the mask tiles
# by Preprocess.py (always 0-based). The raw mask has 1-indexed labels
# (1=Wasteland, 2=Agriculture, 3=Water, 4=Buildings, 5=Others, 6=Trees);
# Preprocess.py subtracts class_offset so they become 0-5 here.
# 255 = ignore / nodata.
# ----------------------------------------------------------------------------
CLASSES = [
    # (name,            RGB colour for the output map)
    ("wasteland",       (194, 178, 128)),   # 0  <- raw mask value 1
    ("agriculture",     (255, 215,   0)),   # 1  <- raw mask value 2
    ("water",           ( 30, 144, 255)),   # 2  <- raw mask value 3
    ("buildings",       (220,  20,  60)),   # 3  <- raw mask value 4
    ("others",          (160,  82,  45)),   # 4  <- raw mask value 5  (play area)
    ("trees",           ( 34, 139,  34)),   # 5  <- raw mask value 6
]

CONFIG = {
    # ---- Pre-processing (--mode prep) ----------------------------------------
    "train_masks_dir": "/home/praneeth/data/deployment/Enchrochment/IN/Assam/Train",
    "images_dir":      "/home/praneeth/data/deployment/Enchrochment/IN/Assam/RGB_NIR",
    # Raw mask pixel value of the FIRST class (1 because the mask is 1-indexed)
    "class_offset": 1,
    # Minimum fraction of labelled mask pixels required to keep a tile (0-1)
    "min_valid_mask": 0.05,

    # ---- Data ----------------------------------------------------------------
    "data_dir": "data",            # same tiles as the U-Net pipeline
    # Reflectance scale: 10000 for Sentinel-2 L2A, 255 for uint8, 65535 for uint16
    "max_val": 10000.0,

    # ---- Model ---------------------------------------------------------------
    # UNet++ is much heavier than U-Net at the same width, so base defaults to 32
    # (32-64-128-256-512). Try 64 only if memory allows (lower batch_size if needed).
    "base": 32,
    "dropout": 0.2,
    # Deep supervision: auxiliary heads on X[0][1..4] during training (loss averaged)
    "deep_supervision": True,
    "sobel_source": "luminance",

    # ---- Training ------------------------------------------------------------
    "epochs": 100,
    "batch_size": 8,               # lower to 4 if you hit CUDA out-of-memory
    "lr": 1e-3,
    "dice_weight": 0.5,
    "patience": 15,                # early-stop patience on val mIoU
    "workers": 4,
    "seed": 42,
    "checkpoint": "checkpoints/assam_encroachment_unetpp_best.pt",

    # ---- Inference -----------------------------------------------------------
    "predict_input":  "/home/praneeth/data/deployment/Enchrochment/Guwahati_clips",
    "predict_output": "/home/praneeth/data/deployment/Enchrochment/Guwahati_clips_output",
    "tile": 512,
    "overlap": 128,
    "tta": True,
    "save_confidence": False,
    "save_mosaic": True,
    "sieve_size": 30,          # remove connected components smaller than this (pixels)
    "sieve_connectivity": 4,   # 4 or 8 pixel connectivity
}


def parse_args():
    ap = argparse.ArgumentParser(description="4-band UNet++ LULC pipeline - Assam encroachment")
    ap.add_argument("--mode", choices=["prep", "train", "predict", "all"], required=True,
                    help="prep: tile data  |  train: train model  |  "
                         "predict: run inference  |  all: train then predict")
    # Prep args
    ap.add_argument("--masks",  dest="train_masks_dir",
                    help="Folder of ground-truth mask .tif files (overrides CONFIG train_masks_dir)")
    ap.add_argument("--images", dest="images_dir",
                    help="Folder of 4-band scene .tif files (overrides CONFIG images_dir)")
    ap.add_argument("--class_offset", type=int,
                    help="Pixel value of first class in the raw mask (default 1)")
    # Training args
    ap.add_argument("--data", dest="data_dir")
    ap.add_argument("--max_val", type=float)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch", dest="batch_size", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--base", type=int)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--checkpoint")
    ap.add_argument("--no_deep_supervision", action="store_true",
                    help="train with a single output head (X[0][4]) only")
    # Inference args
    ap.add_argument("--input", dest="predict_input")
    ap.add_argument("--output", dest="predict_output")
    ap.add_argument("--tile", type=int)
    ap.add_argument("--overlap", type=int)
    ap.add_argument("--no_tta", action="store_true")
    ap.add_argument("--confidence", action="store_true", help="also write a confidence map")
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = dict(CONFIG)
    for k, v in vars(args).items():
        if k in cfg and v is not None:
            cfg[k] = v
    if args.no_tta:
        cfg["tta"] = False
    if args.no_deep_supervision:
        cfg["deep_supervision"] = False
    if args.confidence:
        cfg["save_confidence"] = True
    cfg["classes"] = [name for name, _ in CLASSES]
    cfg["colors"]  = [color for _, color in CLASSES]

    # ---- Prep ----------------------------------------------------------------
    if args.mode == "prep":
        from Preprocess import tile_and_match
        tile_and_match(
            train_masks_dir=cfg["train_masks_dir"],
            images_dir=cfg["images_dir"],
            output_dir=cfg["data_dir"],
            tile_size=cfg["tile"],
            class_offset=cfg["class_offset"],
            num_classes=len(CLASSES),   # 6: wasteland, agriculture, water, buildings, others, trees
            min_valid_mask=cfg["min_valid_mask"],
            seed=cfg["seed"],
        )
        return

    # ---- Train ---------------------------------------------------------------
    if args.mode in ("train", "all"):
        from TrainingPP import train
        cfg["checkpoint"] = train(cfg)

    # ---- Predict -------------------------------------------------------------
    if args.mode in ("predict", "all"):
        from InferencePP import predict_path
        predict_path(cfg["checkpoint"], cfg["predict_input"], cfg["predict_output"],
                     tile=cfg["tile"], overlap=cfg["overlap"], tta=cfg["tta"],
                     save_confidence=cfg["save_confidence"], save_mosaic=cfg["save_mosaic"],
                     sieve_size=cfg["sieve_size"], sieve_connectivity=cfg["sieve_connectivity"])


if __name__ == "__main__":
    main()

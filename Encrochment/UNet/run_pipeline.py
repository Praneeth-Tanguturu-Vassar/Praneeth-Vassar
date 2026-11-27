"""
run_pipeline.py
===============
Entry point. Edit CONFIG below, then:

    python run_pipeline.py --mode train
    python run_pipeline.py --mode predict --input scene.tif --output out/scene_lulc.tif
    python run_pipeline.py --mode predict --input scenes_dir/ --output out_dir/
    python run_pipeline.py --mode all          # train, then predict on CONFIG["predict_input"]

Any CONFIG value can be overridden from the command line (see --help).
"""

import argparse

# ----------------------------------------------------------------------------
# Classes: the list index IS the pixel value in your mask tiles.
# Keep this order identical to how your masks were labelled. 255 = ignore.
# ----------------------------------------------------------------------------
CLASSES = [
    # (name,          RGB colour for the output map)
    ("buildings",     (220,  20,  60)),   # 0
    ("roads",         (128, 128, 128)),   # 1
    ("cropland",      (255, 215,   0)),   # 2  actively growing crop
    ("fallow",        (210, 180, 140)),   # 3  harvested / fallow agri land
    ("trees",         ( 34, 139,  34)),   # 4  forest, plantations, orchards
    ("water",         ( 30, 144, 255)),   # 5
    ("barren",        (160,  82,  45)),   # 6  open / rocky / bare land
]

CONFIG = {
    # Data
    "data_dir": "data",            # contains train/ and val/ with images/ and masks/
    "max_val": 10000.0,            # reflectance scale: 10000 (S2 L2A), 255 (uint8), 65535, ...

    # Model
    "base": 64,                    # U-Net width; 32 for a lighter model / small datasets
    "dropout": 0.2,
    "sobel_source": "luminance",   # Sobel edge band from "luminance" (RGB) or "nir"

    # Training
    "epochs": 100,
    "batch_size": 8,
    "lr": 1e-3,
    "dice_weight": 0.5,
    "patience": 15,                # early stopping on val mIoU
    "workers": 4,
    "seed": 42,
    "checkpoint": "checkpoints/lulc_unet_best.pt",

    # Inference
    "predict_input": "scenes",     # a .tif file or a folder of .tif files
    "predict_output": "predictions",
    "tile": 512,
    "overlap": 128,
    "tta": True,
    "save_confidence": False,
}


def parse_args():
    ap = argparse.ArgumentParser(description="4-band U-Net LULC pipeline")
    ap.add_argument("--mode", choices=["train", "predict", "all"], required=True)
    ap.add_argument("--data", dest="data_dir")
    ap.add_argument("--max_val", type=float)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch", dest="batch_size", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--base", type=int)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--checkpoint")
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
    if args.confidence:
        cfg["save_confidence"] = True
    cfg["classes"] = [name for name, _ in CLASSES]
    cfg["colors"] = [color for _, color in CLASSES]

    if args.mode in ("train", "all"):
        from Training import train
        cfg["checkpoint"] = train(cfg)

    if args.mode in ("predict", "all"):
        from Inference import predict_path
        predict_path(cfg["checkpoint"], cfg["predict_input"], cfg["predict_output"],
                     tile=cfg["tile"], overlap=cfg["overlap"], tta=cfg["tta"],
                     save_confidence=cfg["save_confidence"])


if __name__ == "__main__":
    main()

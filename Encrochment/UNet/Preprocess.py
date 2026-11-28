"""
Preprocess.py
=============
Matches ground-truth mask tiles (Train/) with their corresponding scene images
(RGB_NIR/) by tile ID, tiles them into fixed-size patches, and writes
train / val split pairs ready for Training.py.

Tile-ID matching rule
---------------------
  Mask  :  <TileID>_CLUSTER_CLIPPED.tif      e.g. R088C081_CLUSTER_CLIPPED.tif
  Image :  *<TileID>*.tif                     e.g. AssamLR_15HD_BGRN_BBA_24Q1_R088C081.tif

The TileID pattern used is:  R<digits>C<digits>  (extracted by regex)

Class remapping
---------------
  Raw mask  →  model index
     1       →     0   (trees)
     2       →     1   (agriculture)
     3       →     2   (water)
     4       →     3   (buildings)
     5       →     4   (others)
  0 / other  →   255   (ignore / nodata)

Usage
-----
    # Via run_pipeline.py (recommended):
    python run_pipeline.py --mode prep

    # Standalone:
    python Preprocess.py \\
        --masks  /home/praneeth/data/deployment/Enchrochment/IN/Assam/Train \\
        --images /home/praneeth/data/deployment/Enchrochment/IN/Assam/RGB_NIR \\
        --output data \\
        --tile 512 --overlap 64 --val_ratio 0.2 --class_offset 1 --num_classes 5

After running, data/ will look like:
    data/train/images/*.tif   (4-band: Blue, Green, Red, NIR)
    data/train/masks/*.tif    (1-band uint8: 0–4 = classes, 255 = ignore)
    data/val/images/*.tif
    data/val/masks/*.tif
"""

import argparse
import glob
import os
import random
import re

import numpy as np
import rasterio
from rasterio.windows import Window

NODATA = 255
TILE_ID_RE = re.compile(r'R\d+C\d+')   # matches R088C081, R012C003, …


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _window_starts(size: int, tile: int, stride: int) -> list:
    """Return starting pixel offsets for a 1-D sliding window."""
    if size <= tile:
        return [0]
    starts = list(range(0, size - tile + 1, stride))
    if starts[-1] + tile < size:
        starts.append(size - tile)
    return starts


def _extract_tile_id(path: str) -> str | None:
    """Return the first R<n>C<n> token found in the filename, or None."""
    m = TILE_ID_RE.search(os.path.basename(path))
    return m.group(0) if m else None


def _remap_classes(raw: np.ndarray, class_offset: int, num_classes: int) -> np.ndarray:
    """
    Map raw mask pixel values to 0-indexed class indices.
      class_offset          → 0
      class_offset + 1      → 1
      …
      class_offset + N - 1  → N - 1
      anything else         → NODATA (255)
    """
    out = np.full_like(raw, NODATA, dtype=np.uint8)
    for idx in range(num_classes):
        out[raw == idx + class_offset] = idx
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def tile_and_match(
    train_masks_dir: str,
    images_dir: str,
    output_dir: str,
    tile_size: int = 512,
    overlap: int = 64,
    val_ratio: float = 0.2,
    min_valid_img: float = 0.10,   # min fraction of non-zero image pixels
    min_valid_mask: float = 0.05,  # min fraction of labelled mask pixels
    class_offset: int = 1,
    num_classes: int = 5,
    seed: int = 42,
):
    """
    Scan Train/ for mask files, match each by tile ID to an image in RGB_NIR/,
    tile both into tile_size patches, remap class indices, and save to output_dir.
    """
    random.seed(seed)

    # -- Discover masks -------------------------------------------------------
    mask_files = sorted(glob.glob(os.path.join(train_masks_dir, "*.tif")))
    if not mask_files:
        raise FileNotFoundError(f"No .tif files found in: {train_masks_dir}")

    # -- Build tile-ID → image-path lookup ------------------------------------
    image_files = sorted(glob.glob(os.path.join(images_dir, "*.tif")))
    image_lookup: dict[str, str] = {}
    for img_path in image_files:
        tid = _extract_tile_id(img_path)
        if tid:
            image_lookup[tid] = img_path

    # -- Match masks to images ------------------------------------------------
    pairs = []   # (img_path, mask_path, tile_id)
    for mask_path in mask_files:
        tid = _extract_tile_id(mask_path)
        if tid is None:
            print(f"[warn] Cannot extract tile ID from {os.path.basename(mask_path)}, skipping")
            continue
        if tid not in image_lookup:
            print(f"[warn] No image found for tile ID '{tid}' "
                  f"({os.path.basename(mask_path)}), skipping")
            continue
        pairs.append((image_lookup[tid], mask_path, tid))

    if not pairs:
        raise RuntimeError(
            "No matching image/mask pairs found.\n"
            "Check that tile IDs (e.g. R088C081) appear in both Train/ and RGB_NIR/ filenames."
        )

    print(f"Matched {len(pairs)} image/mask pair(s):")
    for img, msk, tid in pairs:
        print(f"  {tid}:  {os.path.basename(img)}  <->  {os.path.basename(msk)}")

    # -- Create output dirs ---------------------------------------------------
    for split in ("train", "val"):
        os.makedirs(os.path.join(output_dir, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, split, "masks"),  exist_ok=True)

    stride = tile_size - overlap

    # -- Enumerate all candidate tile positions across all pairs --------------
    all_candidates = []   # (img_path, mask_path, tile_id, row_off, col_off)
    for img_path, mask_path, tid in pairs:
        with rasterio.open(img_path) as src:
            H, W = src.height, src.width
        for y in _window_starts(H, tile_size, stride):
            for x in _window_starts(W, tile_size, stride):
                all_candidates.append((img_path, mask_path, tid, y, x))

    random.shuffle(all_candidates)
    n_val = max(1, int(len(all_candidates) * val_ratio))
    print(f"\nTotal candidate tiles : {len(all_candidates)}")
    print(f"  → val  : {n_val}")
    print(f"  → train: {len(all_candidates) - n_val}")

    # -- Process tiles --------------------------------------------------------
    saved   = {"train": 0, "val": 0}
    skipped = 0

    for idx, (img_path, mask_path, tid, y0, x0) in enumerate(all_candidates):
        split = "val" if idx < n_val else "train"

        with rasterio.open(img_path) as img_src, \
             rasterio.open(mask_path) as mask_src:

            H, W = img_src.height, img_src.width
            h    = min(tile_size, H - y0)
            w    = min(tile_size, W - x0)
            win  = Window(x0, y0, w, h)
            win_transform = rasterio.windows.transform(win, img_src.transform)

            # Read image patch
            img_data = img_src.read(window=win)          # (bands, h, w)
            if h < tile_size or w < tile_size:           # pad at image edges
                img_data = np.pad(
                    img_data,
                    ((0, 0), (0, tile_size - h), (0, tile_size - w)),
                    mode="edge",
                )

            # Skip tiles that are mostly nodata
            if (img_data != 0).any(axis=0).mean() < min_valid_img:
                skipped += 1
                continue

            # Read mask patch (same window — they are spatially aligned)
            #mask_data = mask_src.read(1, window=win)     # (h, w)
            # Mask is a different extent on the same grid: map the image window
            # into mask pixel space; outside the mask -> 0 (becomes NODATA)
            mwin = from_bounds(*rasterio.windows.bounds(win, img_src.transform), transform=mask_src.transform)
            mwin = Window(round(mwin.col_off), round(mwin.row_off), w, h)
            mask_data = mask_src.read(1, window=mwin, boundless=True, fill_value=0)
            
            if h < tile_size or w < tile_size:
                mask_data = np.pad(
                    mask_data,
                    ((0, tile_size - h), (0, tile_size - w)),
                    mode="constant", constant_values=0,  # 0 → will become NODATA
                )

            # Remap raw 1–5 → 0–4; everything else → 255
            remapped = _remap_classes(mask_data, class_offset, num_classes)
            # Nodata image pixels → ignore in the mask too
            remapped[(img_data == 0).all(axis=0)] = NODATA

            # Skip tiles with almost no labelled pixels
            if (remapped != NODATA).mean() < min_valid_mask:
                skipped += 1
                continue

            name = f"{tid}_y{y0:05d}_x{x0:05d}"

            # Save image tile
            img_out     = os.path.join(output_dir, split, "images", f"{name}.tif")
            img_profile = img_src.profile.copy()
            img_profile.update(
                width=tile_size, height=tile_size,
                transform=win_transform,
                compress="deflate",
            )
            with rasterio.open(img_out, "w", **img_profile) as dst:
                dst.write(img_data)

            # Save mask tile
            mask_out     = os.path.join(output_dir, split, "masks", f"{name}.tif")
            mask_profile = {
                "driver": "GTiff", "dtype": "uint8",
                "width": tile_size, "height": tile_size, "count": 1,
                "crs": img_src.crs, "transform": win_transform,
                "nodata": NODATA, "compress": "deflate",
            }
            with rasterio.open(mask_out, "w", **mask_profile) as dst:
                dst.write(remapped, 1)

            saved[split] += 1

        total_so_far = saved["train"] + saved["val"]
        if total_so_far % 100 == 0 and total_so_far > 0:
            print(f"  saved train={saved['train']}  val={saved['val']}  "
                  f"skipped={skipped} …")

    total = saved["train"] + saved["val"]
    print(f"\nDone.  train={saved['train']}  val={saved['val']}  "
          f"skipped={skipped}  total_saved={total}")
    if total == 0:
        print(
            "[WARNING] No tiles were saved.\n"
            "  • Verify tile IDs match between Train/ and RGB_NIR/ filenames.\n"
            "  • Lower --min_valid_mask (currently {:.0f}%) if the mask is sparse.".format(
                min_valid_mask * 100)
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Tile scene images and clip matching mask tiles by tile ID"
    )
    ap.add_argument("--masks",  required=True,
                    help="Folder of ground-truth mask .tif files (Train/)")
    ap.add_argument("--images", required=True,
                    help="Folder of 4-band scene .tif files (RGB_NIR/)")
    ap.add_argument("--output", default="data",
                    help="Output root directory (default: data/)")
    ap.add_argument("--tile",         type=int,   default=512)
    ap.add_argument("--overlap",      type=int,   default=64)
    ap.add_argument("--val_ratio",    type=float, default=0.2)
    ap.add_argument("--class_offset", type=int,   default=1,
                    help="Raw mask pixel value for the first class (default: 1)")
    ap.add_argument("--num_classes",  type=int,   default=5)
    ap.add_argument("--min_valid_img",  type=float, default=0.10)
    ap.add_argument("--min_valid_mask", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    tile_and_match(
        train_masks_dir=args.masks,
        images_dir=args.images,
        output_dir=args.output,
        tile_size=args.tile,
        overlap=args.overlap,
        val_ratio=args.val_ratio,
        min_valid_img=args.min_valid_img,
        min_valid_mask=args.min_valid_mask,
        class_offset=args.class_offset,
        num_classes=args.num_classes,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

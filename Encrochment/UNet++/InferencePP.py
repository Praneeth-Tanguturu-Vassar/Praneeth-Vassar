"""
InferencePP.py
==============
UNet++ version of Inference.py. Sliding-window prediction on full 4-band
GeoTIFF scenes (1=Blue, 2=Green, 3=Red, 4=NIR). Writes a single-band class
GeoTIFF with the input's CRS and geotransform, an embedded colour table, and
prints the area per class.

In eval mode the UNet++ returns only the final head (X[0][4]), so the
prediction code is the same as for the plain U-Net.
"""

import glob
import os

import numpy as np
import rasterio
import torch
from rasterio.merge import merge
from rasterio.windows import Window

from ArchitecturePP import NUM_FEATURES, NUM_INPUT_BANDS, build_model

IGNORE_INDEX = 255


def load_model(checkpoint_path, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if ckpt.get("arch") != "unetpp":
        raise ValueError(f"{checkpoint_path} is not a UNet++ checkpoint "
                         f"(arch={ckpt.get('arch')!r}). Use Inference.py for the U-Net.")
    if ckpt["model"]["normalizer.mean"].numel() != NUM_FEATURES:
        raise ValueError(f"{checkpoint_path} was trained with "
                         f"{ckpt['model']['normalizer.mean'].numel()} features; this code uses "
                         f"{NUM_FEATURES} (B,G,R,NIR,NDVI,NDWI,Sobel). Retrain the model.")
    model = build_model(len(ckpt["classes"]), base=ckpt["base"], dropout=ckpt.get("dropout", 0.2),
                        sobel_source=ckpt.get("sobel_source", "luminance"),
                        deep_supervision=ckpt.get("deep_supervision", True))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    print(f"Loaded {checkpoint_path} (epoch {ckpt.get('epoch')}, "
          f"val mIoU {ckpt.get('val_miou', float('nan')):.3f})")
    return model, ckpt, device


def _window_starts(size, tile, stride):
    if size <= tile:
        return [0]
    starts = list(range(0, size - tile + 1, stride))
    if starts[-1] + tile < size:
        starts.append(size - tile)
    return starts


@torch.no_grad()
def predict_scene(model, ckpt, device, input_path, output_path,
                  tile=512, overlap=128, tta=True, save_confidence=False):
    classes = ckpt["classes"]
    num_classes = len(classes)
    max_val = ckpt["max_val"]
    stride = tile - overlap

    # Weight map so tile centres count more than edges -> no seams between tiles
    w1d = np.hanning(tile + 2)[1:-1].astype(np.float32)
    weight = torch.from_numpy(np.outer(w1d, w1d)).to(device)

    with rasterio.open(input_path) as src:
        if src.count < NUM_INPUT_BANDS:
            raise ValueError(f"{input_path}: expected {NUM_INPUT_BANDS} bands, found {src.count}")
        H, W = src.height, src.width
        probs = np.zeros((num_classes, H, W), dtype=np.float16)
        wsum = np.zeros((H, W), dtype=np.float32)
        nodata = np.zeros((H, W), dtype=bool)

        ys, xs = _window_starts(H, tile, stride), _window_starts(W, tile, stride)
        total, done = len(ys) * len(xs), 0
        for y in ys:
            for x in xs:
                h, w = min(tile, H - y), min(tile, W - x)
                win = Window(x, y, w, h)
                raw = src.read(list(range(1, NUM_INPUT_BANDS + 1)), window=win)
                valid = src.read_masks(1, window=win) > 0
                valid &= (raw != 0).any(axis=0)
                nodata[y:y + h, x:x + w] |= ~valid

                img = raw.astype(np.float32) / max_val
                if h < tile or w < tile:
                    # Edge padding (not zeros) so the Sobel band sees no false
                    # edge where the image ends
                    img = np.pad(img, ((0, 0), (0, tile - h), (0, tile - w)), mode="edge")
                t = torch.from_numpy(img)[None].to(device)

                p = model(t).softmax(1)
                if tta:  # average with horizontally and vertically flipped predictions
                    p = p + model(t.flip(-1)).softmax(1).flip(-1)
                    p = p + model(t.flip(-2)).softmax(1).flip(-2)
                    p = p / 3
                p = p[0] * weight
                probs[:, y:y + h, x:x + w] += p[:, :h, :w].cpu().numpy().astype(np.float16)
                wsum[y:y + h, x:x + w] += weight[:h, :w].cpu().numpy()

                done += 1
                if done % 50 == 0 or done == total:
                    print(f"  {done}/{total} windows")

        #probs /= np.maximum(wsum, 1e-6)
        #pred = probs.argmax(0).astype(np.uint8)
        pred = np.empty((H, W), dtype=np.uint8)
        for r in range(0, H, 1024):
            sl = slice(r, min(r + 1024, H))
            probs[:, sl] /= np.maximum(wsum[sl], 1e-6)
            pred[sl] = probs[:, sl].argmax(0)
        pred[nodata] = IGNORE_INDEX

        profile = src.profile.copy()
        profile.update(driver="GTiff", count=1, dtype="uint8", nodata=IGNORE_INDEX,
                       compress="deflate", tiled=True, blockxsize=256, blockysize=256)
        profile.pop("photometric", None)
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(pred, 1)
            colors = ckpt.get("colors")
            if colors:
                dst.write_colormap(1, {i: tuple(c) for i, c in enumerate(colors)})
            dst.update_tags(1, **{f"class_{i}": c for i, c in enumerate(classes)})

        if save_confidence:
            conf = (probs.max(0) * 100).astype(np.uint8)
            conf[nodata] = 0
            conf_path = os.path.splitext(output_path)[0] + "_confidence.tif"
            profile.update(nodata=0)
            with rasterio.open(conf_path, "w", **profile) as dst:
                dst.write(conf, 1)
            print(f"  confidence map: {conf_path}")

        # Area summary (uses pixel size from the geotransform; metres if CRS is projected)
        px_area = abs(src.transform.a * src.transform.e)
        crs_units = src.crs.linear_units if src.crs and src.crs.is_projected else None

    counts = np.bincount(pred[pred != IGNORE_INDEX].ravel(), minlength=num_classes)
    total_px = max(counts.sum(), 1)
    print(f"Saved {output_path}")
    for c, n in zip(classes, counts):
        area = f"{n * px_area / 10_000:10.2f} ha" if crs_units in ("metre", "meter") else ""
        print(f"  {c:>12}: {100 * n / total_px:5.1f}%  {area}")
    return output_path


def mosaic_tifs(output_paths, mosaic_path):
    """Merge a list of predicted TIF files into a single mosaic GeoTIFF."""
    valid = [p for p in output_paths if _is_valid_tif(p)]
    if not valid:
        print("[mosaic] no valid files to mosaic")
        return
    datasets = [rasterio.open(p) for p in valid]
    mosaic, transform = merge(datasets)
    profile = datasets[0].profile.copy()
    profile.update(height=mosaic.shape[1], width=mosaic.shape[2], transform=transform)
    try:
        colormap = datasets[0].colormap(1)
    except Exception:
        colormap = None
    for ds in datasets:
        ds.close()
    with rasterio.open(mosaic_path, "w", **profile) as dst:
        dst.write(mosaic)
        if colormap:
            dst.write_colormap(1, colormap)
    print(f"[mosaic] saved -> {mosaic_path}")


def _is_valid_tif(path):
    """Return True if the file exists and can be opened without error."""
    if not os.path.exists(path):
        return False
    try:
        with rasterio.open(path) as src:
            src.read(1)
        return True
    except Exception:
        return False


def predict_path(checkpoint_path, input_path, output_path, tile=512, overlap=128,
                 tta=True, save_confidence=False, save_mosaic=True):
    """input_path may be a single .tif or a folder of .tif files."""
    model, ckpt, device = load_model(checkpoint_path)
    if os.path.isdir(input_path):
        os.makedirs(output_path, exist_ok=True)
        files = sorted(glob.glob(os.path.join(input_path, "*.tif")))
        if not files:
            raise FileNotFoundError(f"No .tif files in {input_path}")
        outputs = []
        for f in files:
            out = os.path.join(output_path,
                               os.path.splitext(os.path.basename(f))[0] + "_lulc_unetpp.tif")
            if _is_valid_tif(out):
                print(f"\n[skip] {os.path.basename(f)} -> output already exists and is valid")
                outputs.append(out)
                continue
            if os.path.exists(out):
                print(f"\n[retry] {os.path.basename(f)} -> output exists but is corrupted, re-predicting")
            print(f"\n{f}")
            outputs.append(predict_scene(model, ckpt, device, f, out, tile, overlap,
                                         tta, save_confidence))
        if save_mosaic and outputs:
            mosaic_path = os.path.join(output_path, "mosaic_lulc_unetpp.tif")
            mosaic_tifs(outputs, mosaic_path)
        return outputs
    if os.path.isdir(output_path) or not output_path.lower().endswith((".tif", ".tiff")):
        os.makedirs(output_path, exist_ok=True)
        name = os.path.splitext(os.path.basename(input_path))[0] + "_lulc_unetpp.tif"
        output_path = os.path.join(output_path, name)
    if _is_valid_tif(output_path):
        print(f"[skip] output already exists and is valid: {output_path}")
        return [output_path]
    if os.path.exists(output_path):
        print(f"[retry] output exists but is corrupted, re-predicting: {output_path}")
    return [predict_scene(model, ckpt, device, input_path, output_path, tile, overlap,
                          tta, save_confidence)]

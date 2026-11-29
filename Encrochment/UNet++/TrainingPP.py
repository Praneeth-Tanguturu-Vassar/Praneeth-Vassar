"""
TrainingPP.py
=============
UNet++ version of Training.py: dataset, feature statistics, loss, metrics and
the training loop (with deep-supervision support).

Expected data layout (same tiles written by Preprocess.py, shared with the U-Net):
    data/
      train/images/*.tif   4 bands: 1=Blue, 2=Green, 3=Red, 4=NIR
      train/masks/*.tif    1 band : class ids 0..N-1, 255 = nodata/ignore
      val/images/*.tif
      val/masks/*.tif
"""

import csv
import glob
import os
import random

import numpy as np
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from ArchitecturePP import (FEATURE_NAMES, NUM_INPUT_BANDS, SpectralFeatures,
                            build_model, count_parameters)

IGNORE_INDEX = 255


# ----------------------------------------------------------------------------
# I/O
# ----------------------------------------------------------------------------
def read_image(path, max_val):
    """Read the 4 bands (B, G, R, NIR) as float32 scaled by max_val -> (4, H, W)."""
    with rasterio.open(path) as src:
        if src.count < NUM_INPUT_BANDS:
            raise ValueError(f"{path}: expected {NUM_INPUT_BANDS} bands, found {src.count}")
        img = src.read(list(range(1, NUM_INPUT_BANDS + 1))).astype(np.float32)
    return img / max_val


def read_mask(path, num_classes):
    with rasterio.open(path) as src:
        mask = src.read(1).astype(np.int64)
    # Anything outside 0..N-1 that isn't already 255 is treated as ignore
    mask[(mask < 0) | ((mask >= num_classes) & (mask != IGNORE_INDEX))] = IGNORE_INDEX
    return mask


def list_pairs(root, split):
    images = sorted(glob.glob(os.path.join(root, split, "images", "*.tif")))
    pairs = []
    for img in images:
        mask = os.path.join(root, split, "masks", os.path.basename(img))
        if os.path.exists(mask):
            pairs.append((img, mask))
        else:
            print(f"[warn] no mask for {img}, skipping")
    if not pairs:
        raise FileNotFoundError(f"No image/mask pairs in {root}/{split}")
    return pairs


# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------
class LULCDataset(Dataset):
    """Returns raw scaled reflectance (4,H,W) and the mask (H,W).
    NDVI/NDWI/Sobel and normalisation happen inside the model."""

    def __init__(self, pairs, num_classes, max_val, augment=False):
        self.pairs = pairs
        self.num_classes = num_classes
        self.max_val = max_val
        self.augment = augment

    def __len__(self):
        return len(self.pairs)

    @staticmethod
    def _augment(img, mask):
        # Geometric: overhead imagery has no fixed "up"
        if random.random() < 0.5:
            img, mask = img[:, :, ::-1], mask[:, ::-1]
        if random.random() < 0.5:
            img, mask = img[:, ::-1, :], mask[::-1, :]
        k = random.randint(0, 3)
        img, mask = np.rot90(img, k, axes=(1, 2)), np.rot90(mask, k)

        # Photometric: global gain + slight per-band gain (sun angle / sensor
        # differences). Multiplicative changes keep NDVI/NDWI physically sensible.
        if random.random() < 0.5:
            gain = np.random.uniform(0.9, 1.1)
            band_gain = np.random.uniform(0.97, 1.03, size=(img.shape[0], 1, 1))
            img = img * gain * band_gain
        return np.ascontiguousarray(img, dtype=np.float32), np.ascontiguousarray(mask)

    def __getitem__(self, idx):
        img_path, mask_path = self.pairs[idx]
        img = read_image(img_path, self.max_val)
        mask = read_mask(mask_path, self.num_classes)
        if img.shape[1:] != mask.shape:
            raise ValueError(f"Size mismatch: {img_path} {img.shape[1:]} vs mask {mask.shape}")
        # Pixels with all bands = 0 are nodata
        mask[(img == 0).all(axis=0)] = IGNORE_INDEX
        if self.augment:
            img, mask = self._augment(img, mask)
        return torch.from_numpy(img), torch.from_numpy(mask)


# ----------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------
@torch.no_grad()
def compute_feature_stats(pairs, max_val, sobel_source="luminance", max_files=300):
    """Mean/std of the 7 model features (B, G, R, NIR, NDVI, NDWI, Sobel) over valid pixels."""
    feats = SpectralFeatures(sobel_source=sobel_source)
    step = max(1, len(pairs) // max_files)
    s = torch.zeros(len(FEATURE_NAMES), dtype=torch.float64)
    sq = torch.zeros_like(s)
    n = 0
    for img_path, _ in pairs[::step]:
        img = torch.from_numpy(read_image(img_path, max_val))[None]
        f = feats(img)[0]                       # (7, H, W)
        valid = (img[0] != 0).any(dim=0)        # (H, W)
        v = f[:, valid].double()
        s += v.sum(dim=1)
        sq += (v ** 2).sum(dim=1)
        n += v.shape[1]
    mean = s / max(n, 1)
    std = (sq / max(n, 1) - mean ** 2).clamp(min=1e-12).sqrt()
    return mean.float(), std.float()


def compute_class_weights(pairs, num_classes, max_files=300):
    """Median-frequency balancing so minority classes (water, buildings) are not ignored."""
    step = max(1, len(pairs) // max_files)
    counts = np.zeros(num_classes, dtype=np.float64)
    for _, mask_path in pairs[::step]:
        m = read_mask(mask_path, num_classes)
        counts += np.bincount(m[m != IGNORE_INDEX].ravel(), minlength=num_classes)[:num_classes]
    missing = [i for i, c in enumerate(counts) if c == 0]
    if missing:
        print(f"[warn] class ids {missing} have no pixels in the sampled training masks")
    freq = counts / max(counts.sum(), 1)
    present = freq[freq > 0]
    weights = np.where(freq > 0, np.median(present) / np.clip(freq, 1e-8, None), 0.0)
    return torch.tensor(np.clip(weights, 0, 10), dtype=torch.float32), counts


# ----------------------------------------------------------------------------
# Loss and metrics
# ----------------------------------------------------------------------------
class DiceCELoss(nn.Module):
    """Weighted cross-entropy + soft Dice. Dice helps thin structures
    (canals, roads) and small objects (buildings, ponds)."""

    def __init__(self, class_weights=None, dice_weight=0.5, ignore_index=IGNORE_INDEX):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=class_weights, ignore_index=ignore_index)
        self.dice_weight = dice_weight
        self.ignore_index = ignore_index

    def forward(self, logits, target):
        ce = self.ce(logits, target)
        valid = (target != self.ignore_index).unsqueeze(1).float()
        probs = logits.float().softmax(dim=1) * valid
        tgt = target.clone()
        tgt[tgt == self.ignore_index] = 0
        onehot = F.one_hot(tgt, logits.shape[1]).permute(0, 3, 1, 2).float() * valid
        inter = (probs * onehot).sum(dim=(0, 2, 3))
        union = probs.sum(dim=(0, 2, 3)) + onehot.sum(dim=(0, 2, 3))
        present = onehot.sum(dim=(0, 2, 3)) > 0   # only average over classes in the batch
        dice = (2 * inter + 1) / (union + 1)
        dice_loss = 1 - (dice[present].mean() if present.any() else dice.mean())
        return ce + self.dice_weight * dice_loss


class SegMetrics:
    def __init__(self, num_classes):
        self.n = num_classes
        self.cm = torch.zeros(num_classes, num_classes, dtype=torch.int64)

    def update(self, logits, target):
        pred = logits.argmax(1).flatten().cpu()
        tgt = target.flatten().cpu()
        keep = tgt != IGNORE_INDEX
        idx = tgt[keep] * self.n + pred[keep]
        self.cm += torch.bincount(idx, minlength=self.n ** 2).reshape(self.n, self.n)

    def compute(self):
        cm = self.cm.double()
        tp = cm.diag()
        support = cm.sum(1)
        iou = tp / (cm.sum(0) + support - tp).clamp(min=1)
        present = support > 0
        miou = iou[present].mean().item() if present.any() else 0.0
        acc = (tp.sum() / cm.sum().clamp(min=1)).item()
        return {"iou": iou.tolist(), "miou": miou, "acc": acc, "cm": self.cm.clone()}


# ----------------------------------------------------------------------------
# Training loop
# ----------------------------------------------------------------------------
def run_epoch(model, loader, criterion, device, num_classes,
              optimizer=None, scheduler=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    metrics, total_loss = SegMetrics(num_classes), 0.0
    use_amp = scaler is not None

    for img, mask in loader:
        img = img.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        with torch.set_grad_enabled(training), \
                torch.autocast(device_type=device.type, enabled=use_amp):
            out = model(img)
            if isinstance(out, (list, tuple)):
                # Deep supervision (training mode): average the loss over all heads;
                # metrics use the last (deepest-nested, X[0][4]) head only.
                loss = sum(criterion(o, mask) for o in out) / len(out)
                logits = out[-1]
            else:
                logits = out
                loss = criterion(logits, mask)
        if training:
            optimizer.zero_grad(set_to_none=True)
            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()
        total_loss += loss.item() * img.size(0)
        metrics.update(logits.detach(), mask)

    return total_loss / max(len(loader.dataset), 1), metrics.compute()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train(cfg):
    """
    cfg keys: data_dir, classes (list of names), colors, max_val, epochs, batch_size,
              lr, base, dropout, deep_supervision, sobel_source, dice_weight, workers,
              patience, checkpoint, seed
    Returns the path of the best checkpoint.
    """
    set_seed(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = cfg["classes"]
    num_classes = len(classes)
    deep_supervision = cfg.get("deep_supervision", True)
    print(f"Device: {device} | classes: {classes} | UNet++ | deep supervision: {deep_supervision}")

    train_pairs = list_pairs(cfg["data_dir"], "train")
    val_pairs = list_pairs(cfg["data_dir"], "val")
    print(f"Train tiles: {len(train_pairs)} | Val tiles: {len(val_pairs)}")

    # Statistics
    sobel_source = cfg.get("sobel_source", "luminance")
    mean, std = compute_feature_stats(train_pairs, cfg["max_val"], sobel_source)
    for name, m, s in zip(FEATURE_NAMES, mean.tolist(), std.tolist()):
        print(f"  {name:>5}: mean={m:.4f} std={s:.4f}")
    weights, counts = compute_class_weights(train_pairs, num_classes)
    total = max(counts.sum(), 1)
    for c, cnt, w in zip(classes, counts, weights.tolist()):
        print(f"  {c:>12}: {100 * cnt / total:5.1f}% of pixels, weight {w:.2f}")

    # Data
    train_ds = LULCDataset(train_pairs, num_classes, cfg["max_val"], augment=True)
    val_ds = LULCDataset(val_pairs, num_classes, cfg["max_val"], augment=False)
    bs = cfg["batch_size"]
    train_dl = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=cfg["workers"],
                          pin_memory=device.type == "cuda", drop_last=len(train_ds) > bs)
    val_dl = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=cfg["workers"],
                        pin_memory=device.type == "cuda")

    # Model
    model = build_model(num_classes, base=cfg["base"], dropout=cfg["dropout"],
                        sobel_source=sobel_source, deep_supervision=deep_supervision)
    model.normalizer.set_stats(mean, std)
    model.to(device)
    print(f"Parameters: {count_parameters(model) / 1e6:.1f}M")

    criterion = DiceCELoss(weights.to(device), dice_weight=cfg["dice_weight"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=cfg["lr"], total_steps=cfg["epochs"] * len(train_dl), pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    ckpt_path = cfg["checkpoint"]
    os.makedirs(os.path.dirname(os.path.abspath(ckpt_path)), exist_ok=True)
    log_path = os.path.splitext(ckpt_path)[0] + "_log.csv"
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "train_miou", "val_loss",
                                "val_miou", "val_acc"] + [f"iou_{c}" for c in classes])

    best, bad_epochs = -1.0, 0
    for epoch in range(1, cfg["epochs"] + 1):
        tl, tm = run_epoch(model, train_dl, criterion, device, num_classes,
                           optimizer, scheduler, scaler)
        vl, vm = run_epoch(model, val_dl, criterion, device, num_classes)

        ious = " ".join(f"{c}={v:.3f}" for c, v in zip(classes, vm["iou"]))
        print(f"[{epoch:03d}] train loss {tl:.4f} mIoU {tm['miou']:.3f} | "
              f"val loss {vl:.4f} mIoU {vm['miou']:.3f} acc {vm['acc']:.3f} | {ious}")
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{tl:.5f}", f"{tm['miou']:.5f}", f"{vl:.5f}",
                                    f"{vm['miou']:.5f}", f"{vm['acc']:.5f}"]
                                   + [f"{v:.5f}" for v in vm["iou"]])

        if vm["miou"] > best:
            best, bad_epochs = vm["miou"], 0
            torch.save({
                "model": model.state_dict(),     # includes feature mean/std buffers
                "arch": "unetpp",
                "deep_supervision": deep_supervision,
                "classes": classes,
                "colors": cfg.get("colors"),
                "max_val": cfg["max_val"],
                "base": cfg["base"],
                "dropout": cfg["dropout"],
                "sobel_source": sobel_source,
                "epoch": epoch,
                "val_miou": best,
                "val_confusion": vm["cm"].tolist(),
            }, ckpt_path)
            print(f"  -> saved best checkpoint (val mIoU {best:.3f})")
        else:
            bad_epochs += 1
            if bad_epochs >= cfg["patience"]:
                print(f"Early stopping after {epoch} epochs.")
                break

    print(f"Best val mIoU: {best:.3f} | checkpoint: {ckpt_path} | log: {log_path}")
    return ckpt_path

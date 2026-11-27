"""
U-Net for RGB LULC segmentation: Land / Vegetation / Water
==========================================================

Expected data layout (tiles, e.g. 256x256 or 512x512):
    data/
      train/images/*.tif   (3-band RGB, uint8 or uint16)
      train/masks/*.tif    (1-band, values: 0=land, 1=vegetation, 2=water, 255=nodata)
      val/images/*.tif
      val/masks/*.tif
Image and mask tiles are matched by filename.

Usage:
    python unet_lulc.py train   --data data --epochs 50 --batch 8
    python unet_lulc.py predict --weights best_unet.pt --input scene.tif --output lulc.tif
"""

import argparse
import glob
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    import rasterio
    from rasterio.windows import Window
except ImportError:  # only needed for reading GeoTIFFs / predict
    rasterio = None

CLASSES = ["land", "vegetation", "water"]
NUM_CLASSES = len(CLASSES)
IGNORE_INDEX = 255


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
class DoubleConv(nn.Module):
    """(Conv3x3 -> BN -> ReLU) x 2"""

    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class Down(nn.Module):
    """MaxPool 2x2 -> DoubleConv"""

    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_ch, out_ch, dropout)

    def forward(self, x):
        return self.conv(self.pool(x))


class Up(nn.Module):
    """Upsample -> concat skip -> DoubleConv"""

    def __init__(self, in_ch, skip_ch, out_ch, bilinear=False):
        super().__init__()
        if bilinear:
            self.up = nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(in_ch, in_ch // 2, 1),
            )
        else:
            self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_ch // 2 + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        # Pad if input size isn't divisible by 16 (odd sizes after pooling)
        dy, dx = skip.size(2) - x.size(2), skip.size(3) - x.size(3)
        if dy or dx:
            x = F.pad(x, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        return self.conv(torch.cat([skip, x], dim=1))


class UNet(nn.Module):
    """
    Classic U-Net (Ronneberger et al., 2015) with BatchNorm.
    Encoder: 64 -> 128 -> 256 -> 512 -> 1024 (bottleneck), with base=64.
    """

    def __init__(self, in_channels=3, num_classes=NUM_CLASSES, base=64,
                 bilinear=False, dropout=0.2):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 16]

        self.inc = DoubleConv(in_channels, c[0])
        self.down1 = Down(c[0], c[1])
        self.down2 = Down(c[1], c[2])
        self.down3 = Down(c[2], c[3], dropout=dropout / 2)
        self.down4 = Down(c[3], c[4], dropout=dropout)  # bottleneck

        self.up1 = Up(c[4], c[3], c[3], bilinear)
        self.up2 = Up(c[3], c[2], c[2], bilinear)
        self.up3 = Up(c[2], c[1], c[1], bilinear)
        self.up4 = Up(c[1], c[0], c[0], bilinear)

        self.head = nn.Conv2d(c[0], num_classes, kernel_size=1)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.head(x)  # logits: (B, num_classes, H, W)


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def read_raster(path):
    """Returns (C, H, W) array."""
    if rasterio is not None:
        with rasterio.open(path) as src:
            return src.read()
    from PIL import Image  # fallback for PNG/JPG tiles
    arr = np.array(Image.open(path))
    return arr[None] if arr.ndim == 2 else arr.transpose(2, 0, 1)


def normalize(img, mean, std, max_val):
    img = img.astype(np.float32) / max_val
    return (img - mean[:, None, None]) / std[:, None, None]


class LULCDataset(Dataset):
    def __init__(self, root, split, mean, std, max_val=255.0, augment=False):
        self.images = sorted(glob.glob(os.path.join(root, split, "images", "*")))
        self.mask_dir = os.path.join(root, split, "masks")
        self.mean, self.std, self.max_val = mean, std, max_val
        self.augment = augment
        if not self.images:
            raise FileNotFoundError(f"No images in {root}/{split}/images")

    def __len__(self):
        return len(self.images)

    def _augment(self, img, mask):
        # Geometric: flips + 90° rotations (overhead imagery has no "up")
        if np.random.rand() < 0.5:
            img, mask = img[:, :, ::-1], mask[:, ::-1]
        if np.random.rand() < 0.5:
            img, mask = img[:, ::-1, :], mask[::-1, :]
        k = np.random.randint(4)
        img, mask = np.rot90(img, k, axes=(1, 2)), np.rot90(mask, k)
        # Photometric: brightness/contrast jitter (handles scene-to-scene variation)
        if np.random.rand() < 0.5:
            alpha = np.random.uniform(0.85, 1.15)
            beta = np.random.uniform(-0.1, 0.1)
            img = img * alpha + beta
        return np.ascontiguousarray(img), np.ascontiguousarray(mask)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        mask_path = os.path.join(self.mask_dir, os.path.basename(img_path))
        img = read_raster(img_path)[:3]
        mask = read_raster(mask_path)[0].astype(np.int64)

        img = normalize(img, self.mean, self.std, self.max_val)
        if self.augment:
            img, mask = self._augment(img, mask)
        return torch.from_numpy(img).float(), torch.from_numpy(mask).long()


def compute_mean_std(root, split="train", max_val=255.0, n=200):
    """Per-channel mean/std from a sample of training tiles."""
    paths = sorted(glob.glob(os.path.join(root, split, "images", "*")))
    paths = paths[:: max(1, len(paths) // n)]
    s, sq, cnt = np.zeros(3), np.zeros(3), 0
    for p in paths:
        x = read_raster(p)[:3].astype(np.float64) / max_val
        s += x.sum(axis=(1, 2))
        sq += (x ** 2).sum(axis=(1, 2))
        cnt += x.shape[1] * x.shape[2]
    mean = s / cnt
    std = np.sqrt(sq / cnt - mean ** 2)
    return mean.astype(np.float32), std.astype(np.float32)


def compute_class_weights(root, split="train", n=200):
    """Median-frequency balancing — water is usually the minority class."""
    paths = sorted(glob.glob(os.path.join(root, split, "masks", "*")))
    paths = paths[:: max(1, len(paths) // n)]
    counts = np.zeros(NUM_CLASSES)
    for p in paths:
        m = read_raster(p)[0]
        counts += np.bincount(m[m != IGNORE_INDEX].ravel(), minlength=NUM_CLASSES)[:NUM_CLASSES]
    freq = counts / counts.sum()
    weights = np.median(freq) / np.clip(freq, 1e-6, None)
    return torch.tensor(weights, dtype=torch.float32)


# ----------------------------------------------------------------------------
# Loss & metrics
# ----------------------------------------------------------------------------
class DiceCELoss(nn.Module):
    """CrossEntropy (pixel accuracy) + soft Dice (region overlap, helps thin rivers/canals)."""

    def __init__(self, class_weights=None, dice_weight=0.5, ignore_index=IGNORE_INDEX):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=class_weights, ignore_index=ignore_index)
        self.dice_weight = dice_weight
        self.ignore_index = ignore_index

    def forward(self, logits, target):
        ce = self.ce(logits, target)
        valid = (target != self.ignore_index).unsqueeze(1).float()
        probs = logits.softmax(dim=1) * valid
        tgt = target.clone()
        tgt[tgt == self.ignore_index] = 0
        onehot = F.one_hot(tgt, logits.shape[1]).permute(0, 3, 1, 2).float() * valid
        inter = (probs * onehot).sum(dim=(0, 2, 3))
        union = probs.sum(dim=(0, 2, 3)) + onehot.sum(dim=(0, 2, 3))
        dice = 1 - ((2 * inter + 1) / (union + 1)).mean()
        return ce + self.dice_weight * dice


class SegMetrics:
    def __init__(self, num_classes=NUM_CLASSES):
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
        iou = tp / (cm.sum(0) + cm.sum(1) - tp).clamp(min=1)
        acc = tp.sum() / cm.sum().clamp(min=1)
        return {"iou": iou.tolist(), "miou": iou.mean().item(), "acc": acc.item()}


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def run_epoch(model, loader, criterion, device, optimizer=None, scheduler=None, scaler=None):
    train = optimizer is not None
    model.train(train)
    metrics, total_loss = SegMetrics(), 0.0
    for img, mask in loader:
        img, mask = img.to(device, non_blocking=True), mask.to(device, non_blocking=True)
        with torch.set_grad_enabled(train), torch.autocast(device.type, enabled=scaler is not None):
            logits = model(img)
            loss = criterion(logits, mask)
        if train:
            optimizer.zero_grad(set_to_none=True)
            if scaler:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            scheduler.step()
        total_loss += loss.item() * img.size(0)
        metrics.update(logits.detach(), mask)
    return total_loss / len(loader.dataset), metrics.compute()


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mean, std = compute_mean_std(args.data, max_val=args.max_val)
    weights = compute_class_weights(args.data).to(device)
    print(f"mean={mean} std={std} class_weights={weights.tolist()}")

    train_ds = LULCDataset(args.data, "train", mean, std, args.max_val, augment=True)
    val_ds = LULCDataset(args.data, "val", mean, std, args.max_val)
    train_dl = DataLoader(train_ds, args.batch, shuffle=True, num_workers=args.workers,
                          pin_memory=True, drop_last=True)
    val_dl = DataLoader(val_ds, args.batch, num_workers=args.workers, pin_memory=True)

    model = UNet(base=args.base).to(device)
    print(f"Params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

    criterion = DiceCELoss(weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.epochs * len(train_dl))
    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None

    best, patience = 0.0, 0
    for epoch in range(1, args.epochs + 1):
        tl, tm = run_epoch(model, train_dl, criterion, device, optimizer, scheduler, scaler)
        vl, vm = run_epoch(model, val_dl, criterion, device)
        ious = " ".join(f"{c}={v:.3f}" for c, v in zip(CLASSES, vm["iou"]))
        print(f"[{epoch:03d}] train loss {tl:.4f} mIoU {tm['miou']:.3f} | "
              f"val loss {vl:.4f} mIoU {vm['miou']:.3f} acc {vm['acc']:.3f} | {ious}")
        if vm["miou"] > best:
            best, patience = vm["miou"], 0
            torch.save({"model": model.state_dict(), "mean": mean, "std": std,
                        "max_val": args.max_val, "base": args.base}, args.out)
            print(f"  ↳ saved best ({best:.3f})")
        else:
            patience += 1
            if patience >= args.patience:
                print("Early stopping.")
                break


# ----------------------------------------------------------------------------
# Inference on a full scene (sliding window with overlap blending)
# ----------------------------------------------------------------------------
@torch.no_grad()
def predict(args):
    assert rasterio is not None, "pip install rasterio"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.weights, map_location=device, weights_only=False)
    model = UNet(base=ckpt["base"]).to(device).eval()
    model.load_state_dict(ckpt["model"])
    mean, std, max_val = ckpt["mean"], ckpt["std"], ckpt["max_val"]

    tile, stride = args.tile, args.tile - args.overlap
    # Hann-like weight map so tile centers count more than edges (removes seams)
    w1d = np.hanning(tile + 2)[1:-1].astype(np.float32)
    weight = torch.from_numpy(np.outer(w1d, w1d)).to(device)

    with rasterio.open(args.input) as src:
        H, W = src.height, src.width
        probs = np.zeros((NUM_CLASSES, H, W), dtype=np.float32)
        wsum = np.zeros((H, W), dtype=np.float32)
        ys = list(range(0, max(H - tile, 0) + 1, stride))
        xs = list(range(0, max(W - tile, 0) + 1, stride))
        if ys[-1] + tile < H: ys.append(max(H - tile, 0))
        if xs[-1] + tile < W: xs.append(max(W - tile, 0))

        for y in ys:
            for x in xs:
                win = Window(x, y, min(tile, W - x), min(tile, H - y))
                img = src.read([1, 2, 3], window=win, boundless=True, fill_value=0)
                h, w = img.shape[1:]
                pad = np.zeros((3, tile, tile), dtype=img.dtype)
                pad[:, :h, :w] = img
                t = torch.from_numpy(normalize(pad, mean, std, max_val))[None].to(device)
                # Test-time augmentation: original + horizontal flip
                p = model(t).softmax(1) + model(t.flip(-1)).softmax(1).flip(-1)
                p = (p[0] / 2) * weight
                probs[:, y:y + h, x:x + w] += p[:, :h, :w].cpu().numpy()
                wsum[y:y + h, x:x + w] += weight[:h, :w].cpu().numpy()

        pred = (probs / np.maximum(wsum, 1e-6)).argmax(0).astype(np.uint8)
        nodata = (src.read_masks(1) == 0)
        pred[nodata] = IGNORE_INDEX

        profile = src.profile.copy()
        profile.update(count=1, dtype="uint8", nodata=IGNORE_INDEX, compress="deflate")
        with rasterio.open(args.output, "w", **profile) as dst:
            dst.write(pred, 1)
            dst.write_colormap(1, {0: (210, 180, 140), 1: (34, 139, 34), 2: (30, 144, 255)})

    areas = np.bincount(pred[pred != IGNORE_INDEX].ravel(), minlength=NUM_CLASSES)
    total = max(areas.sum(), 1)
    for c, a in zip(CLASSES, areas):
        print(f"{c:>10}: {100 * a / total:5.1f}%")
    print(f"Saved {args.output}")


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train")
    t.add_argument("--data", default="data")
    t.add_argument("--epochs", type=int, default=50)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--base", type=int, default=64, help="32 for a lighter model")
    t.add_argument("--max_val", type=float, default=255.0, help="65535/10000 for uint16")
    t.add_argument("--workers", type=int, default=4)
    t.add_argument("--patience", type=int, default=10)
    t.add_argument("--out", default="best_unet.pt")

    p = sub.add_parser("predict")
    p.add_argument("--weights", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--tile", type=int, default=512)
    p.add_argument("--overlap", type=int, default=128)

    args = ap.parse_args()
    train(args) if args.cmd == "train" else predict(args)

"""
Architecture.py
===============
Model definition for 4-band (Blue, Green, Red, NIR) LULC segmentation.

Input to the model : raw reflectance scaled to ~[0, 1]  -> (B, 4, H, W)
                     band order: 1=Red, 2=Green, 3=Blue, 4=NIR
Inside the model   : NDVI, NDWI and a Sobel edge band are
                     derived on the fly                    -> (B, 7, H, W)
                     then standardised with mean/std stored in the model
Output             : class logits                          -> (B, num_classes, H, W)

Computing the features inside the model guarantees training and inference
use exactly the same features, and the checkpoint carries its own
normalisation statistics.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# Position of each band in the input tensor (0-based). Raster band 1 = index 0.
# Imagery is RGB+NIR: band1=Red, band2=Green, band3=Blue, band4=NIR
BAND_ORDER = {"blue": 2, "green": 1, "red": 0, "nir": 3}
NUM_INPUT_BANDS = 4
FEATURE_NAMES = ["blue", "green", "red", "nir", "ndvi", "ndwi", "sobel"]
NUM_FEATURES = len(FEATURE_NAMES)


# ----------------------------------------------------------------------------
# Spectral features
# ----------------------------------------------------------------------------
class SpectralFeatures(nn.Module):
    """Appends NDVI, NDWI and a Sobel edge band to the raw bands:
    (B,4,H,W) -> (B,7,H,W).

    NDVI  = (NIR - Red)   / (NIR + Red)     vegetation vigour
    NDWI  = (Green - NIR) / (Green + NIR)   open water (McFeeters 1996)
    Sobel = sqrt(Gx^2 + Gy^2) of the edge source image
            sobel_source="luminance": 0.299R + 0.587G + 0.114B  (buildings, roads)
            sobel_source="nir"      : NIR band  (field boundaries, canopy edges)
    """

    def __init__(self, band_order=BAND_ORDER, sobel_source="luminance", eps=1e-6):
        super().__init__()
        if sobel_source not in ("luminance", "nir"):
            raise ValueError("sobel_source must be 'luminance' or 'nir'")
        self.blue = band_order["blue"]
        self.green = band_order["green"]
        self.red = band_order["red"]
        self.nir = band_order["nir"]
        self.sobel_source = sobel_source
        self.eps = eps

        gx = torch.tensor([[-1.0, 0.0, 1.0],
                           [-2.0, 0.0, 2.0],
                           [-1.0, 0.0, 1.0]]) / 8.0
        # (2, 1, 3, 3): horizontal and vertical kernels. Fixed, not trained,
        # and not saved in the checkpoint (persistent=False).
        self.register_buffer("sobel_kernels", torch.stack([gx, gx.t()]).unsqueeze(1),
                             persistent=False)

    def _norm_diff(self, a, b):
        # Clamp guards against tiny/negative denominators on nodata or dark pixels
        return ((a - b) / (a + b + self.eps)).clamp(-1.0, 1.0)

    def _sobel(self, img):
        """img: (B,1,H,W) -> gradient magnitude (B,1,H,W). Replicate padding
        avoids false edges along tile borders."""
        g = F.conv2d(F.pad(img, (1, 1, 1, 1), mode="replicate"),
                     self.sobel_kernels.to(img.dtype))
        return torch.sqrt(g.pow(2).sum(dim=1, keepdim=True) + 1e-12)

    def forward(self, x):
        blue = x[:, self.blue]
        green = x[:, self.green]
        red = x[:, self.red]
        nir = x[:, self.nir]
        ndvi = self._norm_diff(nir, red).unsqueeze(1)
        ndwi = self._norm_diff(green, nir).unsqueeze(1)
        if self.sobel_source == "luminance":
            edge_src = (0.299 * red + 0.587 * green + 0.114 * blue).unsqueeze(1)
        else:
            edge_src = nir.unsqueeze(1)
        sobel = self._sobel(edge_src)
        return torch.cat([x, ndvi, ndwi, sobel], dim=1)


class FeatureNormalizer(nn.Module):
    """Per-channel standardisation. mean/std are buffers, so they are saved
    in the checkpoint and moved to GPU together with the model."""

    def __init__(self, num_channels=NUM_FEATURES):
        super().__init__()
        self.register_buffer("mean", torch.zeros(num_channels))
        self.register_buffer("std", torch.ones(num_channels))

    @torch.no_grad()
    def set_stats(self, mean, std):
        self.mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.std.copy_(torch.as_tensor(std, dtype=torch.float32).clamp(min=1e-6))

    def forward(self, x):
        return (x - self.mean[None, :, None, None]) / self.std[None, :, None, None]


# ----------------------------------------------------------------------------
# U-Net building blocks
# ----------------------------------------------------------------------------
class DoubleConv(nn.Module):
    """(Conv3x3 -> BN -> ReLU) x 2, optional spatial dropout."""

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
    """Upsample x2 -> concat skip connection -> DoubleConv"""

    def __init__(self, in_ch, skip_ch, out_ch, bilinear=False):
        super().__init__()
        if bilinear:
            self.up = nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(in_ch, in_ch // 2, kernel_size=1),
            )
        else:
            self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_ch // 2 + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        # Pad when the input size is not divisible by 16
        dy = skip.size(2) - x.size(2)
        dx = skip.size(3) - x.size(3)
        if dy or dx:
            x = F.pad(x, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        return self.conv(torch.cat([skip, x], dim=1))


class UNet(nn.Module):
    """Classic U-Net (Ronneberger et al., 2015) with BatchNorm.
    Channels with base=64: 64 -> 128 -> 256 -> 512 -> 1024 (bottleneck)."""

    def __init__(self, in_channels, num_classes, base=64, bilinear=False, dropout=0.2):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 16]

        self.inc = DoubleConv(in_channels, c[0])
        self.down1 = Down(c[0], c[1])
        self.down2 = Down(c[1], c[2])
        self.down3 = Down(c[2], c[3], dropout=dropout / 2)
        self.down4 = Down(c[3], c[4], dropout=dropout)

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
        return self.head(x)


# ----------------------------------------------------------------------------
# Full model
# ----------------------------------------------------------------------------
class LULCNet(nn.Module):
    """Raw B,G,R,NIR -> [+NDVI, +NDWI, +Sobel] -> standardise -> U-Net -> logits"""

    def __init__(self, num_classes, base=64, bilinear=False, dropout=0.2,
                 band_order=BAND_ORDER, sobel_source="luminance"):
        super().__init__()
        self.features = SpectralFeatures(band_order, sobel_source=sobel_source)
        self.normalizer = FeatureNormalizer(NUM_FEATURES)
        self.unet = UNet(NUM_FEATURES, num_classes, base, bilinear, dropout)

    def forward(self, x):
        return self.unet(self.normalizer(self.features(x)))


def build_model(num_classes, base=64, bilinear=False, dropout=0.2, sobel_source="luminance"):
    return LULCNet(num_classes=num_classes, base=base, bilinear=bilinear, dropout=dropout,
                   sobel_source=sobel_source)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    m = build_model(num_classes=7)
    x = torch.rand(2, NUM_INPUT_BANDS, 256, 256)
    print("output:", tuple(m(x).shape), f"| params: {count_parameters(m) / 1e6:.1f}M")

"""
ArchitecturePP.py
=================
UNet++ model definition for 4-band (Blue, Green, Red, NIR) LULC segmentation.

Input to the model : raw reflectance scaled to ~[0, 1]  -> (B, 4, H, W)
                     band order: 1=Red, 2=Green, 3=Blue, 4=NIR
Inside the model   : NDVI, NDWI and a Sobel edge band are
                     derived on the fly                    -> (B, 7, H, W)
                     then standardised with mean/std stored in the model
Output             : class logits                          -> (B, num_classes, H, W)

UNet++ (Zhou et al., 2018) replaces the plain U-Net skip connections with
nested dense skip pathways. Node X[i][j] sits at depth i (resolution /2^i)
and receives:
    X[i][0..j-1]            (all earlier nodes on the same level, concatenated)
  + Up(X[i+1][j-1])         (upsampled node from the level below)

Deep supervision: when enabled, the model has a 1x1 head on each of
X[0][1], X[0][2], X[0][3], X[0][4]. In training mode forward() returns a list
of 4 logits tensors (the loss averages over them); in eval mode it returns
only the last (X[0][4]) logits, so inference code is unchanged.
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
DEPTH = 5   # number of resolution levels (encoder nodes X[0][0] .. X[4][0])


# ----------------------------------------------------------------------------
# Spectral features (identical to Architecture.py)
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
# UNet++ building blocks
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


def _match_size(x, ref):
    """Pad x so its H/W equal ref's (needed when the input is not divisible by 16)."""
    dy = ref.size(2) - x.size(2)
    dx = ref.size(3) - x.size(3)
    if dy or dx:
        x = F.pad(x, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
    return x


class UNetPlusPlus(nn.Module):
    """UNet++ with BatchNorm and optional deep supervision.
    Channels with base=32: 32 -> 64 -> 128 -> 256 -> 512.
    (base=64 roughly quadruples the memory/compute; use it only on a large GPU.)"""

    def __init__(self, in_channels, num_classes, base=32, dropout=0.2,
                 deep_supervision=True):
        super().__init__()
        self.deep_supervision = deep_supervision
        c = [base * 2 ** k for k in range(DEPTH)]
        self.pool = nn.MaxPool2d(2)

        # Encoder column X[i][0]
        self.enc = nn.ModuleList([
            DoubleConv(in_channels, c[0]),
            DoubleConv(c[0], c[1]),
            DoubleConv(c[1], c[2]),
            DoubleConv(c[2], c[3], dropout=dropout / 2),
            DoubleConv(c[3], c[4], dropout=dropout),
        ])

        # Nested nodes X[i][j], j >= 1, i + j <= DEPTH - 1
        self.ups = nn.ModuleDict()
        self.convs = nn.ModuleDict()
        for j in range(1, DEPTH):
            for i in range(DEPTH - j):
                key = f"{i}_{j}"
                self.ups[key] = nn.ConvTranspose2d(c[i + 1], c[i], kernel_size=2, stride=2)
                # j earlier nodes on level i (c[i] each) + 1 upsampled node (c[i])
                self.convs[key] = DoubleConv(c[i] * (j + 1), c[i])

        # Segmentation heads on the top row X[0][j]
        n_heads = DEPTH - 1 if deep_supervision else 1
        self.heads = nn.ModuleList([nn.Conv2d(c[0], num_classes, kernel_size=1)
                                    for _ in range(n_heads)])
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
        # nodes[i][j]
        nodes = [[None] * DEPTH for _ in range(DEPTH)]
        nodes[0][0] = self.enc[0](x)
        for i in range(1, DEPTH):
            nodes[i][0] = self.enc[i](self.pool(nodes[i - 1][0]))

        for j in range(1, DEPTH):
            for i in range(DEPTH - j):
                key = f"{i}_{j}"
                up = self.ups[key](nodes[i + 1][j - 1])
                up = _match_size(up, nodes[i][0])
                skips = [nodes[i][k] for k in range(j)]
                nodes[i][j] = self.convs[key](torch.cat(skips + [up], dim=1))

        if self.deep_supervision:
            outs = [head(nodes[0][j]) for j, head in enumerate(self.heads, start=1)]
            return outs if self.training else outs[-1]
        return self.heads[0](nodes[0][DEPTH - 1])


# ----------------------------------------------------------------------------
# Full model
# ----------------------------------------------------------------------------
class LULCNetPP(nn.Module):
    """Raw B,G,R,NIR -> [+NDVI, +NDWI, +Sobel] -> standardise -> UNet++ -> logits"""

    def __init__(self, num_classes, base=32, dropout=0.2, deep_supervision=True,
                 band_order=BAND_ORDER, sobel_source="luminance"):
        super().__init__()
        self.features = SpectralFeatures(band_order, sobel_source=sobel_source)
        self.normalizer = FeatureNormalizer(NUM_FEATURES)
        self.unetpp = UNetPlusPlus(NUM_FEATURES, num_classes, base, dropout, deep_supervision)

    def forward(self, x):
        return self.unetpp(self.normalizer(self.features(x)))


def build_model(num_classes, base=32, dropout=0.2, sobel_source="luminance",
                deep_supervision=True):
    return LULCNetPP(num_classes=num_classes, base=base, dropout=dropout,
                     deep_supervision=deep_supervision, sobel_source=sobel_source)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    m = build_model(num_classes=5)
    x = torch.rand(2, NUM_INPUT_BANDS, 256, 256)
    m.train()
    outs = m(x)
    print("train outputs:", [tuple(o.shape) for o in outs], f"| params: {count_parameters(m) / 1e6:.1f}M")
    m.eval()
    print("eval output:", tuple(m(x).shape))

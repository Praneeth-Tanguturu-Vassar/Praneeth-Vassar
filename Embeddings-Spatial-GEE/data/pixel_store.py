"""
pixel_store.py — Spatial window dataset for Swin spatial training.

Loads NPZ shards (produced by data_prep/prepare_sdp_geotiff.py) and
reshapes each shard from a flat pixel list into a (H, W) spatial grid,
giving one spatial window per shard.

NPZ shard format (from prepare_sdp_geotiff.py):
    x        (N, T, 17) float32   raw physical values  (NaN = missing)
    dw       (N, T)     int64     Dynamic World class  (9 = missing)
    latlon   (N, 2)     float32   (lat, lon) in degrees
    months   (N, T)     float32   fractional month-of-year in [0, 12)

where N = sub_tile_px^2  (e.g. 32×32 = 1024).

Pixels are stored row-major in the original tile, so reshaping N → (H, W)
exactly recovers the spatial grid.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from vge.constants import BAND_MEAN, BAND_STD


class SpatialWindowDataset(Dataset):
    """
    Each item is one NPZ shard reshaped into a (H, W) spatial grid.

    Returns a dict of normalized tensors ready for spatial Swin training.
    The band_mask (1 = missing) is derived from NaN positions in the raw data.
    """

    def __init__(self, sdp_data_dir: str, sub_tile_px: int = 64):
        self.H = self.W = sub_tile_px
        root = Path(sdp_data_dir)

        # Layout: {sdp_data_dir}/{district}/{year}/*.npz
        self.shards = sorted(root.glob("*/*/*.npz"))
        if not self.shards:
            # Fallback: flat structure or legacy sdp_shards layout
            self.shards = sorted(root.glob("**/*.npz"))
        if not self.shards:
            raise RuntimeError(f"No NPZ shards found under {sdp_data_dir}")

        print(f"SpatialWindowDataset: {len(self.shards)} shards  "
              f"window={sub_tile_px}×{sub_tile_px}  root={sdp_data_dir}")

    def __len__(self) -> int:
        return len(self.shards)

    def __getitem__(self, idx: int) -> dict:
        H, W = self.H, self.W
        N = H * W

        npz = np.load(self.shards[idx], allow_pickle=False)

        x_raw = npz["x"][:N].astype(np.float32)       # (N, T, 17)
        dw    = npz["dw"][:N].astype(np.int64)         # (N, T)
        ll    = npz["latlon"][:N].astype(np.float32)   # (N, 2)
        mo    = npz["months"][:N].astype(np.float32)   # (N, T)

        # band_mask: 1.0 where the original value is missing (NaN)
        band_mask = np.isnan(x_raw).astype(np.float32)   # (N, T, 17)

        # Normalize — NaN → 0 first, then z-score, then zero out masked bands
        x_norm = np.nan_to_num(x_raw, nan=0.0)
        x_norm = (x_norm - BAND_MEAN) / BAND_STD       # (N, T, 17)
        x_norm = x_norm * (1.0 - band_mask)            # masked bands stay 0

        return {
            "x":         torch.from_numpy(x_norm),       # (N, T, 17) normalized
            "dw":        torch.from_numpy(dw),            # (N, T)
            "band_mask": torch.from_numpy(band_mask),     # (N, T, 17)
            "latlon":    torch.from_numpy(ll),            # (N, 2)
            "months":    torch.from_numpy(mo),            # (N, T)
            "H":         H,
            "W":         W,
        }

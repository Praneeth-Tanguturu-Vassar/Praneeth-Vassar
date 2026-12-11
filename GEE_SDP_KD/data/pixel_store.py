"""
pixel_store.py — PyTorch Dataset for SDP NPZ training shards.

Loads a directory of .npz files, each containing pixel time-series data
extracted from the SDP satellite pipeline.

Expected NPZ shard keys:
    x          (N, T, 17)   float32   RAW physical values (not normalized)
    dw         (N, T)       int64     Dynamic World class (9 = missing)
    latlon     (N, 2)       float32   (lat, lon) in degrees
    months     (N, T)       float32   fractional month-of-year in [0, 12)
    crop_year              int        e.g. 2023
    district   (optional)  str        district name

The dataset applies:
    1. Normalization: (x - BAND_MEAN) / BAND_STD
    2. NaN band_mask: 1 where the value is missing or non-finite

Usage:
    from data.pixel_store import SDPPixelDataset
    dataset = SDPPixelDataset("data/sdp_shards/")
    loader  = DataLoader(dataset, batch_size=128, shuffle=True)
    batch   = next(iter(loader))
    # batch keys: 'x', 'dw', 'latlon', 'months', 'band_mask'
"""
from __future__ import annotations

import glob
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from vge.constants import BAND_MEAN, BAND_STD, DW_MISSING, normalize


# ===========================================================================
# Dataset
# ===========================================================================

class SDPPixelDataset(Dataset):
    """
    In-memory dataset of pixel time series loaded from NPZ shards.

    All shards in `data_dir` are concatenated into a single in-memory array.
    For large datasets (> ~10 M pixels), consider sub-sampling shards via
    `max_shards`.

    Args:
        data_dir    Path to folder containing *.npz shard files.
        max_shards  If set, only the first N shard files are loaded (for
                    quick smoke tests or limited RAM environments).
        verbose     If True, print per-shard loading progress.
    """

    def __init__(self, data_dir: str, max_shards: Optional[int] = None, verbose: bool = True):
        print(f"\n{'='*60}")
        print(f"[SDPPixelDataset] INITIALIZING DATA STORE")
        print(f"{'='*60}")
        print(f"  Scanning: {data_dir}")

        files = sorted(glob.glob(str(Path(data_dir) / "**" / "*.npz"), recursive=True))
        if max_shards is not None:
            files = files[:max_shards]
        if not files:
            raise FileNotFoundError(
                f"\n[SDPPixelDataset] ERROR: No .npz shards found under '{data_dir}'.\n"
                f"  Run prepare_sdp_data.py first to generate training shards from SDP tiles.\n"
                f"  See README.md → Section 3 (Data Preparation) for instructions."
            )

        print(f"  Found {len(files)} shard file(s)")

        # Collect arrays from every shard
        xs, dws, lls, mos = [], [], [], []
        T_ref = None
        n_total = 0

        for i, f in enumerate(files):
            if verbose:
                print(f"  Loading shard {i+1}/{len(files)}: {Path(f).name}", end="", flush=True)
            try:
                z = np.load(f, allow_pickle=False)
            except Exception as e:
                print(f"  [WARNING] Could not load {f}: {e} — skipping")
                continue

            if "x" not in z:
                print(f"  [WARNING] {f} has no 'x' key — skipping")
                continue

            n, T = z["x"].shape[:2]

            # Verify all shards have the same T
            if T_ref is None:
                T_ref = T
            elif T != T_ref:
                raise ValueError(
                    f"\n[SDPPixelDataset] ERROR: T mismatch in {Path(f).name}\n"
                    f"  Expected T={T_ref}, got T={T}.\n"
                    f"  All shards must have the same number of timesteps."
                )

            xs.append(z["x"].astype(np.float32))
            dws.append(z["dw"].astype(np.int64))
            lls.append(z["latlon"].astype(np.float32))

            # 'months' may be a 1-D array (same for all pixels) or 2-D (per pixel)
            mo = z["months"].astype(np.float32)
            if mo.ndim == 1:
                mo = np.broadcast_to(mo, (n, T)).copy()
            mos.append(mo)

            n_total += n
            if verbose:
                print(f"  — {n:,} pixels, T={T}")

        if not xs:
            raise FileNotFoundError(
                f"[SDPPixelDataset] ERROR: All {len(files)} shards were empty or unreadable."
            )

        print(f"\n[SDPPixelDataset] Concatenating {len(xs)} shard(s) ...")

        # Stack and normalize
        x_raw       = np.concatenate(xs, axis=0)   # (N_total, T, 17)
        self.dw     = np.concatenate(dws, axis=0)  # (N_total, T)
        self.latlon = np.concatenate(lls, axis=0)  # (N_total, 2)
        self.months = np.concatenate(mos, axis=0)  # (N_total, T)
        self.T      = T_ref

        # Compute band_mask BEFORE normalizing (NaN marks missing observations)
        band_mask_raw  = ~np.isfinite(x_raw)       # True where missing
        self.band_mask = band_mask_raw.astype(np.float32)  # 1 = hide

        # Normalize: (x - mean) / std, NaN → 0 (masked anyway)
        self.x = normalize(x_raw)                  # (N_total, T, 17)
        self.x = np.nan_to_num(self.x, nan=0.0).astype(np.float32)

        self.N = len(self.x)
        print(f"[SDPPixelDataset] ✓ Dataset ready")
        print(f"  Total pixels : {self.N:,}")
        print(f"  Timesteps (T): {self.T}")
        print(f"  Bands        : 17 (normalized)")
        print(f"  Missing obs  : {band_mask_raw.mean()*100:.1f}% of values are NaN → masked")
        print(f"{'='*60}\n")

    def __len__(self) -> int:
        return self.N

    def __getitem__(self, idx: int) -> dict:
        return {
            "x":         torch.from_numpy(self.x[idx]),          # (T, 17)
            "dw":        torch.from_numpy(self.dw[idx]),          # (T,)
            "latlon":    torch.from_numpy(self.latlon[idx]),      # (2,)
            "months":    torch.from_numpy(self.months[idx]),      # (T,)
            "band_mask": torch.from_numpy(self.band_mask[idx]),   # (T, 17)
        }


# ===========================================================================
# Collate function (pads to max T in batch if shards have variable T)
# ===========================================================================

def sdp_collate_fn(samples: list) -> dict:
    """
    Default collate: stack all fields along batch dimension.
    All samples must have the same T (enforced by SDPPixelDataset).
    """
    return {
        "x":         torch.stack([s["x"]         for s in samples]),   # (B, T, 17)
        "dw":        torch.stack([s["dw"]         for s in samples]),   # (B, T)
        "latlon":    torch.stack([s["latlon"]     for s in samples]),   # (B, 2)
        "months":    torch.stack([s["months"]     for s in samples]),   # (B, T)
        "band_mask": torch.stack([s["band_mask"]  for s in samples]),   # (B, T, 17)
    }


# ===========================================================================
# Quick sanity check (run this file directly)
# ===========================================================================

if __name__ == "__main__":
    import sys
    from torch.utils.data import DataLoader

    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data/sdp_shards"
    print(f"[pixel_store] Quick sanity check on '{data_dir}'")

    ds     = SDPPixelDataset(data_dir, max_shards=3)
    loader = DataLoader(ds, batch_size=16, shuffle=True, collate_fn=sdp_collate_fn)
    batch  = next(iter(loader))

    print("[pixel_store] Sample batch shapes:")
    for k, v in batch.items():
        print(f"  {k:12s}: {tuple(v.shape)}  dtype={v.dtype}")
    print("[pixel_store] ✓ pixel_store.py OK")

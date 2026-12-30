"""
sdp_dataset.py — SDP-only pixel dataset for Kharif seasonal SSL fine-tuning.

Loads from merged_shards directory (no GEE pairing — this is pure SSL
fine-tuning, not knowledge distillation).

The returned batch dict includes both 'x' and 'gee_x' keys so that
make_two_view_batch() (from GEE_SDP_KD/data/two_view.py) works unchanged.
Since there is no KD loss, the gee_* keys are copies of the SDP side and are
never passed to a teacher encoder.

Shard NPZ format (identical to GEE_SDP_KD student shards):
    x       (N, T, 17)  float32   raw physical values, NaN = missing
    dw      (N, T)      uint8     Dynamic World class (9 = missing for SDP)
    latlon  (N, 2)      float32   [lat, lon] per pixel
    months  (N, T)      float32   fractional month-of-year per timestep

Shard layout in merged_dir (after running merge_shards.py):
    {merged_dir}/{district}/sdp_shards/{stem}_{year}kh.npz

Usage (from finetune.py):
    from data.sdp_dataset import SdpOnlyDataset, sdp_collate_fn, scan_sdp_stems

    all_stems   = scan_sdp_stems(merged_dir, max_shards=2000)
    split       = int(0.7 * len(all_stems))
    train_stems = all_stems[:split]
    val_stems   = all_stems[split:]
    train_ds    = SdpOnlyDataset(merged_dir, train_stems)
    val_ds      = SdpOnlyDataset(merged_dir, val_stems)
    loader      = DataLoader(train_ds, batch_size=4, collate_fn=sdp_collate_fn)
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

# ---------------------------------------------------------------------------
# Bootstrap sys.path so vge.constants resolves from GEE_SDP_KD/
# ---------------------------------------------------------------------------
_SF_ROOT = Path(__file__).resolve().parent.parent   # Seasonal_Finetune/
_KD_ROOT = _SF_ROOT.parent / "GEE_SDP_KD"
if str(_KD_ROOT) not in sys.path:
    sys.path.insert(0, str(_KD_ROOT))
if str(_SF_ROOT) not in sys.path:
    sys.path.insert(0, str(_SF_ROOT))   # SF ahead of KD so utils.drives resolves locally

from vge.constants import normalize, DW_MISSING   # noqa: E402
from utils.drives import DriveManager              # noqa: E402  → Seasonal_Finetune/utils/drives.py


# ===========================================================================
# Stem scanner
# ===========================================================================

def scan_sdp_stems(merged_dir: str, max_shards: Optional[int] = None,
                   drives=None) -> List[str]:
    """
    Return a sorted list of NPZ shard stems present in merged_dir.

    Layout expected:
        {merged_dir}/{district}/sdp_shards/{stem}.npz

    Args:
        merged_dir  Root of the merged shard tree (paths.merged_dir in config).
        max_shards  Cap the returned list at this count (None = no cap).
        drives      DriveManager — when provided, searches both drives.

    Returns:
        Sorted list of shard stem strings (unique across all districts and years).
        A stem like "T43PGS__r0012_c0023_2024kh" uniquely identifies one
        spatial tile for one year.
    """
    root = Path(merged_dir)
    if drives is not None:
        files = drives.glob_all_drives(root, "*/sdp_shards/*.npz")
    else:
        files = sorted(root.glob("*/sdp_shards/*.npz"))
    stems = [f.stem for f in files]
    if max_shards is not None:
        stems = stems[:max_shards]
    return stems


# ===========================================================================
# Dataset
# ===========================================================================

class SdpOnlyDataset(Dataset):
    """
    SDP-only pixel dataset — loads one shard per __getitem__ call,
    normalizes bands, and returns ALL pixels in that shard as one batch.

    For compatibility with make_two_view_batch(), the returned dict includes
    'gee_x', 'gee_dw', 'gee_band_mask', 'gee_months' as COPIES of the SDP
    side. The fine-tuning script does not use a KD loss, so these copies
    are never forwarded through a teacher encoder.

    Args:
        merged_dir  Root of merged shard tree (paths.merged_dir in config).
        stems       List of shard stems to include (from scan_sdp_stems).
    """

    def __init__(self, merged_dir: str, stems: List[str], drives=None):
        self.root  = Path(merged_dir)
        self.stems = list(stems)

        # Build lookup: stem → npz path (search all district sub-directories on both drives)
        if drives is not None:
            _all_files = drives.glob_all_drives(self.root, "*/sdp_shards/*.npz")
        else:
            _all_files = self.root.glob("*/sdp_shards/*.npz")
        all_npz = {f.stem: f for f in _all_files}

        self._paths: dict = {}
        missing = []
        for s in self.stems:
            if s in all_npz:
                self._paths[s] = all_npz[s]
            else:
                missing.append(s)

        if missing:
            raise FileNotFoundError(
                f"SdpOnlyDataset: {len(missing)} stems not found in {merged_dir}.\n"
                f"First missing: {missing[:5]}\n"
                f"Run merge_shards.py first."
            )

    def __len__(self) -> int:
        return len(self.stems)

    def __getitem__(self, idx: int) -> dict:
        stem = self.stems[idx]
        npz  = np.load(self._paths[stem], allow_pickle=False)

        x_raw  = npz["x"].astype(np.float32)      # (N, T, 17)
        dw_raw = npz["dw"].astype(np.int64)        # (N, T)
        latlon = npz["latlon"].astype(np.float32)  # (N, 2)
        months = npz["months"].astype(np.float32)  # (N, T)

        # Normalize: z-score per band; NaN → 0 with band_mask=1
        x_norm    = normalize(x_raw)
        nan_mask  = np.isnan(x_norm)
        x_norm    = np.where(nan_mask, 0.0, x_norm).astype(np.float32)
        band_mask = nan_mask.astype(np.float32)   # 1 = missing

        # Clamp DW to valid range [0, DW_MISSING]
        dw_raw = np.where(
            (dw_raw < 0) | (dw_raw > DW_MISSING),
            DW_MISSING, dw_raw,
        )

        x_t  = torch.from_numpy(x_norm)       # (N, T, 17)
        bm_t = torch.from_numpy(band_mask)    # (N, T, 17)
        dw_t = torch.from_numpy(dw_raw)       # (N, T)
        ll_t = torch.from_numpy(latlon)       # (N, 2)
        mo_t = torch.from_numpy(months)       # (N, T)

        return {
            # SDP side — used for all SSL losses (MAE, Barlow Twins, Curve)
            "x":         x_t,
            "band_mask": bm_t,
            "dw":        dw_t,
            "latlon":    ll_t,
            "months":    mo_t,
            # GEE-side keys — COPIES of SDP so make_two_view_batch() works.
            # Not used in any loss function (no KD here).
            "gee_x":           x_t.clone(),
            "gee_band_mask":   bm_t.clone(),
            "gee_dw":          dw_t.clone(),
            "gee_months":      mo_t.clone(),
        }


def sdp_collate_fn(batch: list) -> dict:
    """
    Collate a list of per-shard dicts into one batched dict.
    Stacks all pixels from all shards along dimension 0.
    """
    keys = batch[0].keys()
    return {k: torch.cat([b[k] for b in batch], dim=0) for k in keys}

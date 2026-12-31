"""
ssl_heads.py — Self-supervised learning heads for the KD training pipeline.

Ported from agri_embed_finetune/agri_embed/ssl.py (Rajesh Katta).

Provides
--------
Projector          3-layer MLP projection head for Barlow Twins
CurveHead          embedding -> monthly (NDVI, VV, VH) curve predictor
barlow_twins()     cross-correlation collapse prevention loss
curve_loss()       smooth-L1 on monthly curve targets
mae_loss()         masked-autoencoder reconstruction loss

Masking utilities (used by data/two_view.py)
--------------------------------------------
observed_tokens_from_mask()   token-level obs mask from band_mask
tokens_to_band_mask()         token hide mask -> band mask + DW hide mask
structured_mask()             structured masking strategies (5 types)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .constants import BAND_GROUPS, DW_MISSING, NDVI_IDX

# ---------------------------------------------------------------------------
# Token group definitions — must match encoder token order
# ---------------------------------------------------------------------------
GROUPS      = list(BAND_GROUPS)                      # 9 groups (incl. SRTM)
TIME_GROUPS = [g for g in GROUPS if g != "SRTM"]    # 8 time-varying groups
OPTICAL     = ["S2_RGB", "S2_Red_Edge", "S2_NIR_10m", "S2_NIR_20m", "S2_SWIR", "NDVI"]
COLS        = TIME_GROUPS + ["DW", "SRTM"]           # 10 token columns per timestep
C_IDX       = {c: i for i, c in enumerate(COLS)}
N_COLS      = len(COLS)   # 10
STRATEGIES  = ["random", "channel_groups", "contiguous", "timesteps", "optical_blackout"]


# ===========================================================================
# Masking utilities
# ===========================================================================

def observed_tokens_from_mask(band_mask: np.ndarray, dw: np.ndarray) -> np.ndarray:
    """
    Compute which tokens have valid data, given the band_mask from SDPPixelDataset.

    Args:
        band_mask  (B, T, 17)  float32   1 = missing/masked, 0 = present
        dw         (B, T)      int64     DW class (DW_MISSING=9 means absent)

    Returns:
        obs (B, T, 10)  bool   True = this token has at least one valid band
    """
    B, T, _ = band_mask.shape
    obs     = np.zeros((B, T, N_COLS), bool)
    present = band_mask < 0.5   # True where data is present

    for g in TIME_GROUPS:
        obs[:, :, C_IDX[g]] = present[:, :, BAND_GROUPS[g]].all(-1)
    obs[:, :, C_IDX["DW"]]   = (dw != DW_MISSING)
    obs[:, :, C_IDX["SRTM"]] = present[:, :1, BAND_GROUPS["SRTM"]].all(-1)
    return obs


def tokens_to_band_mask(tok: np.ndarray) -> tuple:
    """
    Convert token-level hide mask back to per-band mask.

    Args:
        tok  (B, T, 10)  bool   True = hide this token

    Returns:
        bm       (B, T, 17)  bool   hide flag per band
        dw_hide  (B, T)      bool   hide flag for DW tokens
    """
    B, T, _ = tok.shape
    bm = np.zeros((B, T, 17), bool)
    for g in TIME_GROUPS:
        bm[:, :, BAND_GROUPS[g]] = tok[:, :, C_IDX[g]][:, :, None]
    # SRTM is static (1 token) — broadcast t=0 decision to all timesteps
    bm[:, :, BAND_GROUPS["SRTM"]] = tok[:, :1, C_IDX["SRTM"]][:, :, None]
    return bm, tok[:, :, C_IDX["DW"]]


def structured_mask(obs: np.ndarray, ratio: float,
                    probs, rng: np.random.Generator) -> np.ndarray:
    """
    Apply structured masking to observed tokens (5 strategies).

    Strategies
    ----------
    random          randomly sample ~ratio of observed tokens
    channel_groups  hide entire token-type columns
    contiguous      hide a contiguous span of timesteps (all band-groups)
    timesteps       hide random timesteps (all band-groups)
    optical_blackout hide a contiguous optical+DW span (S1/ERA5 kept)

    Args:
        obs    (B, T, 10)  bool   True = token has valid data
        ratio  float              fraction of observed tokens to hide (~0.75)
        probs  sequence[float]    probability for each of the 5 strategies
        rng    np.random.Generator

    Returns:
        hide (B, T, 10)  bool   True = hide; always a subset of obs
    """
    B, T, K = obs.shape
    hide  = np.zeros_like(obs)
    strat = rng.choice(len(STRATEGIES), size=B,
                       p=np.asarray(probs, float) / np.sum(probs))

    for b in range(B):
        o      = obs[b]
        n_obs  = int(o.sum())
        if n_obs <= 1:
            continue
        target = int(round(ratio * n_obs))
        h      = np.zeros((T, K), bool)
        s      = STRATEGIES[strat[b]]

        if s == "channel_groups":
            for c in rng.permutation(K):
                if (h & o).sum() >= target:
                    break
                h[:, c] = True
        elif s == "contiguous":
            span = max(1, int(round(ratio * T)))
            a    = rng.integers(0, max(1, T - span + 1))
            h[a:a + span, :C_IDX["SRTM"]] = True
        elif s == "timesteps":
            ts = rng.permutation(T)[:max(1, int(round(ratio * T)))]
            h[ts, :C_IDX["SRTM"]] = True
        elif s == "optical_blackout":
            span = max(1, int(round(ratio * T)))
            a    = rng.integers(0, max(1, T - span + 1))
            for g in OPTICAL + ["DW"]:
                h[a:a + span, C_IDX[g]] = True
        # "random" and top-up for all strategies

        h &= o   # only hide observed tokens
        short = target - int(h.sum())
        if short > 0:
            cand = np.flatnonzero((o & ~h).ravel())
            if len(cand):
                pick = rng.choice(cand, min(short, len(cand)), replace=False)
                h.ravel()[pick] = True
        # never hide all tokens — keep at least one visible
        if (o & ~h).sum() == 0:
            keep_idx = rng.choice(np.flatnonzero(o.ravel()))
            h.ravel()[keep_idx] = False
        hide[b] = h

    return hide


# ===========================================================================
# SSL Heads
# ===========================================================================

class Projector(nn.Module):
    """
    3-layer MLP + BatchNorm projection head for Barlow Twins.

    Projects 128-d embeddings into 512-d space where cross-correlation
    is easier to decorrelate.

    Input:  z  (B, 128)
    Output: z' (B, 512)
    """

    def __init__(self, d: int = 128, h: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(),
            nn.Linear(h, h), nn.BatchNorm1d(h), nn.ReLU(),
            nn.Linear(h, h),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class CurveHead(nn.Module):
    """
    Pooled embedding -> monthly (NDVI, VV, VH) for up to 12 months.

    Predicts crop phenology curves from the 128-d embedding.
    The ctx scalar tells the head how long the input window was.

    Input:   z   (B, 128)   pooled embedding
             ctx (B, 1)     window length fraction L / 12.0
    Output:  (B, 12, 3)     predicted monthly NDVI, VV, VH
    """

    def __init__(self, d: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d + 1, 256), nn.GELU(),
            nn.Linear(256, 12 * 3),
        )

    def forward(self, z: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z, ctx], dim=-1)).view(-1, 12, 3)


# ===========================================================================
# Loss functions
# ===========================================================================

def barlow_twins(za: torch.Tensor, zb: torch.Tensor,
                 lam: float = 5e-3) -> torch.Tensor:
    """
    Normalised Barlow Twins cross-correlation loss.

    Pushes cross-correlation matrix of view-A and view-B projections
    toward the identity matrix:
        on-diagonal  -> 1   (invariance between views)
        off-diagonal -> 0   (redundancy reduction / prevents collapse)

    Args:
        za, zb  (B, D)   projector outputs for view A and B
        lam     float    off-diagonal coefficient (default 5e-3)

    Returns:
        scalar loss
    """
    B, D = za.shape
    za = (za - za.mean(0)) / (za.std(0) + 1e-5)
    zb = (zb - zb.mean(0)) / (zb.std(0) + 1e-5)
    c   = (za.T @ zb) / B
    on  = ((torch.diagonal(c) - 1) ** 2).sum()
    off = (c ** 2).sum() - (torch.diagonal(c) ** 2).sum()
    return (on + lam * off) / D


def curve_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Smooth L1 loss on monthly NDVI / VV / VH curves.
    Months with no valid observation (NaN target) are skipped.

    Args:
        pred    (B, 12, 3)   CurveHead predictions
        target  (B, 12, 3)   actual monthly means (NaN where no data)

    Returns:
        scalar loss
    """
    ok = torch.isfinite(target)
    if not ok.any():
        return pred.sum() * 0.0
    return F.smooth_l1_loss(pred[ok], target[ok])


def mae_loss(pred: torch.Tensor,
             dw_logits: torch.Tensor,
             target: torch.Tensor,
             target_band_mask: torch.Tensor,
             target_dw: torch.Tensor,
             hide_tok: np.ndarray,
             lam: float = 2.0) -> tuple:
    """
    Masked AutoEncoder reconstruction loss.

    Computes:
        MSE on hidden band values   (continuous reconstruction)
        CE  on hidden DW classes    (discrete reconstruction, weighted by lam)

    Only tokens that were (1) hidden by structured mask AND
    (2) had valid original data are included.

    Args:
        pred             (B, T, 17)  float32  decoder band predictions
        dw_logits        (B, T, 9)   float32  decoder DW class logits
        target           (B, T, 17)  float32  normalized band values (0 where missing)
        target_band_mask (B, T, 17)  float32  1 = originally missing
        target_dw        (B, T)      int64    original DW classes
        hide_tok         (B, T, 10)  bool np  which tokens were hidden by MAE mask
        lam              float                DW cross-entropy weight

    Returns:
        (total_loss, mse_component.detach(), ce_component.detach())
    """
    hb, hdw = tokens_to_band_mask(hide_tok)   # numpy bool arrays

    hb  = torch.from_numpy(hb.astype(np.float32)).to(pred.device)   # (B, T, 17)
    hdw = torch.from_numpy(hdw).to(pred.device)                       # (B, T) bool

    # Reconstruct only where: MAE-hidden AND originally present
    present  = 1.0 - target_band_mask                    # (B, T, 17) float
    hb_valid = hb * present                              # (B, T, 17) float
    hdw_valid = hdw & (target_dw != DW_MISSING)          # (B, T) bool

    n_cont = hb_valid.sum().clamp_min(1.0)
    mse    = ((pred - target) ** 2 * hb_valid).sum() / n_cont

    if hdw_valid.any():
        ce    = F.cross_entropy(dw_logits[hdw_valid], target_dw[hdw_valid])
        n_cat = hdw_valid.sum()
        total = mse + lam * (n_cat / n_cont) * ce
        return total, mse.detach(), ce.detach()

    return mse, mse.detach(), torch.zeros((), device=pred.device)

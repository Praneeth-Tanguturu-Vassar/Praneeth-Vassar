"""
spatial_view.py — Two-view batch construction for spatial Swin training.

Same logic as data/two_view.make_two_view_batch but without the GEE side
(no teacher, no KD loss in this pipeline). Used by spatial_train.py.

For each call:
  1. Randomly pick a window length L from ssl_window.lengths (weighted).
  2. Per pixel, pick an independent random start month within the sequence.
  3. For each of two views (A and B):
       a. Drop a random fraction of optical and radar acquisitions.
       b. Apply structured MAE masking on the remaining visible tokens.
  4. Compute monthly NDVI / VV / VH curves (target for CurveHead).
"""
from __future__ import annotations

import numpy as np
import torch

from vge.constants import BAND_GROUPS, DW_MISSING, NDVI_IDX
from vge.ssl_heads import (
    C_IDX, OPTICAL,
    observed_tokens_from_mask,
    structured_mask,
    tokens_to_band_mask,
)

_OPTICAL_BANDS    = [i for g in OPTICAL for i in BAND_GROUPS[g]]
_RADAR_BANDS      = list(BAND_GROUPS["S1"])   # [0, 1]
_PASSES_PER_MONTH = 3                          # dekad compositing


def _drop_observations(band_mask_np: np.ndarray,
                        dw_np: np.ndarray,
                        keep_optical_range: tuple,
                        keep_radar_range: tuple,
                        rng: np.random.Generator,
                        p_view_no_dw: float = 0.0) -> tuple:
    """
    Randomly hide some observed optical and radar timesteps to simulate
    varying cloud cover between the two views.

    p_view_no_dw: fraction of pixels whose DW is completely blanked,
    independent of optical availability (Rajesh's design: forces the
    encoder to embed without DW — matches inference where DW is always=9).
    """
    B, T, _ = band_mask_np.shape
    keep_o  = rng.uniform(*keep_optical_range, size=(B, 1))
    keep_r  = rng.uniform(*keep_radar_range,   size=(B, 1))
    drop_o  = rng.random((B, T)) > keep_o
    drop_r  = rng.random((B, T)) > keep_r

    band_mask = band_mask_np.copy()
    band_mask[:, :, _OPTICAL_BANDS] = np.where(
        drop_o[:, :, None], 1.0, band_mask[:, :, _OPTICAL_BANDS]
    )
    band_mask[:, :, _RADAR_BANDS] = np.where(
        drop_r[:, :, None], 1.0, band_mask[:, :, _RADAR_BANDS]
    )
    dw = dw_np.copy()
    dw[drop_o] = DW_MISSING

    if p_view_no_dw > 0.0:
        no_dw = rng.random(B) < p_view_no_dw
        dw[no_dw] = DW_MISSING

    return band_mask, dw


def make_spatial_two_view(batch: dict,
                           cfg: dict,
                           rng: np.random.Generator) -> dict:
    """
    Build a two-view SSL batch from a SpatialWindowDataset item.

    Args:
        batch   dict from SpatialWindowDataset.__getitem__:
                    x, dw, band_mask, months   (N, T, *)
                    latlon                     (N, 2)
                    H, W                       int
        cfg     dict  the ssl_window section from spatial.yaml
        rng     np.random.Generator

    Returns dict with:
        a_x, a_band_mask, a_dw, a_mae_tok      view A
        b_x, b_band_mask, b_dw, b_mae_tok      view B
        full_x, full_band_mask, full_dw         full (unmasked) sequence
        months, latlon                          passed through
        curves   (N, 12, 3)                     monthly NDVI/VV/VH targets
        ctx      (N, 1)                         window length / 12.0
        H, W                                    spatial grid dimensions
    """
    x_np         = batch["x"].numpy()           # (N, T, 17)
    dw_np        = batch["dw"].numpy()           # (N, T)
    band_mask_np = batch["band_mask"].numpy()    # (N, T, 17)
    months_np    = batch["months"].numpy()       # (N, T)
    B, T, _      = x_np.shape

    keep_opt    = tuple(cfg.get("view_keep_optical", [0.4, 1.0]))
    keep_rad    = tuple(cfg.get("view_keep_radar",   [0.5, 1.0]))
    mask_ratio  = float(cfg.get("mask_ratio", 0.75))
    strat_probs = list(cfg.get("strategy_probs", [0.2, 0.2, 0.2, 0.2, 0.2]))
    p_no_dw     = float(cfg.get("p_view_no_dw", 0.0))

    # ------------------------------------------------------------------
    # Variable window length — same as Rajesh's ssl_ap.yaml design.
    # Sample one L per batch, then per-pixel independent start months.
    # ------------------------------------------------------------------
    P              = _PASSES_PER_MONTH
    n_months_total = T // P

    _lengths = cfg.get("lengths")
    if _lengths and len(_lengths) > 0:
        valid_L = [l for l in _lengths if l <= n_months_total]
        if not valid_L:
            valid_L = [n_months_total]
        _raw_w = cfg.get("weights")
        if _raw_w and len(_raw_w) == len(_lengths):
            valid_w = np.array(
                [_raw_w[i] for i, l in enumerate(_lengths) if l <= n_months_total],
                dtype=float,
            )
            valid_w /= valid_w.sum()
        else:
            valid_w = None
        L = int(rng.choice(valid_L, p=valid_w))
    else:
        L = n_months_total

    L_steps = L * P

    if L < n_months_total:
        max_start = n_months_total - L
        start_m   = rng.integers(0, max_start + 1, size=B)   # (B,) month indices
        start_d   = start_m * P                               # (B,) dekad indices
        rows      = np.arange(B)[:, None]
        cols      = start_d[:, None] + np.arange(L_steps)[None, :]

        x_np         = x_np[rows, cols]
        dw_np        = dw_np[np.arange(B)[:, None], cols]
        band_mask_np = band_mask_np[rows, cols]
        months_np    = months_np[np.arange(B)[:, None], cols]
        T = L_steps

    out = {
        "latlon":         batch["latlon"],
        "months":         torch.from_numpy(months_np),
        "full_x":         torch.from_numpy(x_np),
        "full_band_mask": torch.from_numpy(band_mask_np),
        "full_dw":        torch.from_numpy(dw_np.astype(np.int64)),
        "H":              batch["H"],
        "W":              batch["W"],
    }

    # ------------------------------------------------------------------
    # Build view A and view B
    # ------------------------------------------------------------------
    for view_name in ("a", "b"):
        bm_v, dw_v = _drop_observations(
            band_mask_np, dw_np, keep_opt, keep_rad, rng, p_no_dw
        )
        obs_v  = observed_tokens_from_mask(bm_v, dw_v)
        hide   = structured_mask(obs_v, mask_ratio, strat_probs, rng)
        hb, hdw = tokens_to_band_mask(hide)

        bm_final       = bm_v.copy()
        bm_final[hb]   = 1.0
        dw_final       = dw_v.copy()
        dw_final[hdw]  = DW_MISSING
        x_view         = x_np * (1.0 - bm_final)

        out[f"{view_name}_x"]         = torch.from_numpy(x_view.astype(np.float32))
        out[f"{view_name}_band_mask"] = torch.from_numpy(bm_final.astype(np.float32))
        out[f"{view_name}_dw"]        = torch.from_numpy(dw_final.astype(np.int64))
        out[f"{view_name}_mae_tok"]   = hide    # numpy bool (N, T, 10) — kept as np for mae_loss

    # ------------------------------------------------------------------
    # Monthly curves: NDVI / VV / VH from full (unmasked) sequence
    # Pad / truncate to 12 months (CurveHead always predicts 12 × 3).
    # ------------------------------------------------------------------
    n_months = T // P
    x_m      = x_np.reshape(B, n_months, P, 17)
    pres_m   = (1.0 - band_mask_np).reshape(B, n_months, P, 17)
    monthly  = (x_m * pres_m).sum(axis=2) / pres_m.sum(axis=2).clip(min=1e-6)

    ndvi_obs = pres_m[:, :, :, NDVI_IDX].sum(axis=2)
    vv_obs   = pres_m[:, :, :, 0].sum(axis=2)
    no_obs   = (ndvi_obs < 0.5) & (vv_obs < 0.5)

    ndvi_c, vv_c, vh_c = (monthly[:, :, NDVI_IDX].copy(),
                           monthly[:, :, 0].copy(),
                           monthly[:, :, 1].copy())
    ndvi_c[no_obs] = np.nan
    vv_c[no_obs]   = np.nan
    vh_c[no_obs]   = np.nan

    pad = np.full((B, 12, 3), np.nan, dtype=np.float32)
    pad[:, :min(n_months, 12)] = np.stack([ndvi_c, vv_c, vh_c], -1)[:, :12]
    out["curves"] = torch.from_numpy(pad)   # (N, 12, 3)
    out["ctx"]    = torch.from_numpy(
        np.full((B, 1), min(n_months, 12) / 12.0, dtype=np.float32)
    )                                        # (N, 1)

    return out

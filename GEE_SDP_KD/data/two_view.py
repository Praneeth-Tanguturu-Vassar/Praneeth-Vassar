"""
two_view.py — Two-view batch construction for the 4-loss SSL training.

Takes a standard SDPPixelDataset batch (one clean version of each pixel)
and returns two differently-masked views (A and B) plus the original full
sequence, all needed for the 4 losses:

    View A + View B  ->  MAE loss   (reconstruct hidden tokens)
    View A + View B  ->  Barlow Twins loss  (prevent collapse)
    Full sequence    ->  KD loss    (teacher embedding target)
    Full sequence    ->  Curve loss (monthly NDVI/VV/VH prediction)

How views are created
---------------------
For each view, we randomly DROP a fraction of the already-observed
optical (S2) and radar (S1) timesteps by setting their band_mask = 1.
This simulates the real-world situation where different acquisitions
are cloud-free on different days.

On top of that, we apply structured masking (MAE-style) to the remaining
visible tokens.  The masked-out positions are what the decoder must
reconstruct.
"""
from __future__ import annotations

import numpy as np
import torch

from vge.constants import BAND_GROUPS, DW_MISSING, NDVI_IDX
from vge.ssl_heads import (
    C_IDX, OPTICAL, TIME_GROUPS,
    observed_tokens_from_mask,
    structured_mask,
    tokens_to_band_mask,
)

# Band indices for optical (S2 + NDVI) and radar (S1)
_OPTICAL_BANDS = [i for g in OPTICAL for i in BAND_GROUPS[g]]
_RADAR_BANDS   = list(BAND_GROUPS["S1"])   # [0, 1]
_PASSES_PER_MONTH = 3   # dekad compositing: 3 dekads per month


def _drop_observations(band_mask_np: np.ndarray,
                        dw_np: np.ndarray,
                        keep_optical_range: tuple,
                        keep_radar_range: tuple,
                        rng: np.random.Generator,
                        p_view_no_dw: float = 0.0) -> tuple:
    """
    Randomly hide some observed optical and radar timesteps.

    For each pixel, draw a random keep-fraction from [min, max] and
    independently decide per-timestep whether to drop that observation.
    Dropped positions get band_mask=1 (hide) and dw=DW_MISSING.

    p_view_no_dw: fraction of pixels whose DW is completely blanked
    INDEPENDENT of optical availability (Rajesh's design: 0.5).
    Forces the encoder to embed without DW — matches inference (DW always=9).

    Returns updated (band_mask, dw) copies.
    """
    B, T, _ = band_mask_np.shape

    keep_o = rng.uniform(*keep_optical_range, size=(B, 1))  # (B, 1)
    keep_r = rng.uniform(*keep_radar_range,   size=(B, 1))  # (B, 1)

    drop_o = rng.random((B, T)) > keep_o   # True = drop this timestep's optical
    drop_r = rng.random((B, T)) > keep_r   # True = drop this timestep's radar

    band_mask = band_mask_np.copy()
    band_mask[:, :, _OPTICAL_BANDS] = np.where(
        drop_o[:, :, None], 1.0, band_mask[:, :, _OPTICAL_BANDS]
    )
    band_mask[:, :, _RADAR_BANDS] = np.where(
        drop_r[:, :, None], 1.0, band_mask[:, :, _RADAR_BANDS]
    )

    dw = dw_np.copy()
    dw[drop_o] = DW_MISSING   # DW tied to optical availability

    # Independent DW blanking: p_view_no_dw fraction of pixels lose ALL DW.
    # This is separate from optical drop — it fires even when optical is present.
    if p_view_no_dw > 0.0:
        no_dw = rng.random(B) < p_view_no_dw  # (B,) bool
        dw[no_dw] = DW_MISSING

    return band_mask, dw


def make_two_view_batch(batch: dict, cfg: dict,
                        rng: np.random.Generator) -> dict:
    """
    Transform a standard SDPPixelDataset batch into a two-view SSL batch.

    Variable window lengths (cfg.lengths + cfg.weights):
        Each call randomly picks L months from the lengths list (weighted).
        Per pixel, an independent random start month is drawn so different
        pixels in the same batch see different seasonal segments.
        Both SDP and GEE sides are sliced to the same window so the KD loss
        still compares matched temporal contexts.
        Matches Rajesh's teacher training (ssl_ap.yaml: lengths [1..12]).

    Args:
        batch   dict from paired_collate_fn:
                    x, dw, band_mask, months          SDP side (B, T, *)
                    gee_x, gee_dw, gee_band_mask,
                    gee_months                         GEE side (B, T, *)
                    latlon                             (B, 2)
        cfg     dict  the ssl_window section from kd_sdp.yaml
        rng     np.random.Generator

    Returns dict with keys
        a_x, a_band_mask, a_dw   (B,L*3,17 / B,L*3)  view A input tensors
        a_mae_tok                (B,L*3,10) bool np
        b_x, b_band_mask, b_dw                        view B input tensors
        b_mae_tok
        full_x, full_band_mask, full_dw               SDP (windowed, unmasked)
        gee_x, gee_band_mask, gee_dw, gee_months      GEE windowed (for KD loss)
        latlon   (B, 2)
        months   (B, L*3)   SDP months for the chosen window
        curves   (B, 12, 3)   monthly NDVI / VV / VH targets for CurveHead
        ctx      (B, 1)       window length / 12.0 for CurveHead
    """
    x_np         = batch["x"].numpy()             # (B, T, 17)
    dw_np        = batch["dw"].numpy()             # (B, T)
    band_mask_np = batch["band_mask"].numpy()      # (B, T, 17)
    months_np    = batch["months"].numpy()         # (B, T)
    gee_x_np     = batch["gee_x"].numpy()          # (B, T, 17)
    gee_dw_np    = batch["gee_dw"].numpy()         # (B, T)
    gee_bm_np    = batch["gee_band_mask"].numpy()  # (B, T, 17)
    gee_mo_np    = batch["gee_months"].numpy()     # (B, T)
    B, T, _      = x_np.shape

    keep_opt     = tuple(cfg.get("view_keep_optical", [0.4, 1.0]))
    keep_rad     = tuple(cfg.get("view_keep_radar",   [0.5, 1.0]))
    mask_ratio   = float(cfg.get("mask_ratio", 0.75))
    strat_probs  = list(cfg.get("strategy_probs", [0.2, 0.2, 0.2, 0.2, 0.2]))
    p_no_dw      = float(cfg.get("p_view_no_dw", 0.0))

    # ------------------------------------------------------------------
    # Variable window length — Rajesh's ssl_ap.yaml design.
    # Sample one L per batch, then per-pixel random start months.
    # Both SDP and GEE sides are sliced identically so the KD loss
    # still compares the same temporal segment.
    # ------------------------------------------------------------------
    P = _PASSES_PER_MONTH   # 3 dekads per month
    n_months_total = T // P  # e.g. 12 for a 12-month shard

    _lengths = cfg.get("lengths")
    if _lengths and len(_lengths) > 0:
        # Clamp requested lengths to available data
        valid_L = [l for l in _lengths if l <= n_months_total]
        if not valid_L:
            valid_L = [n_months_total]
        _raw_w = cfg.get("weights")
        if _raw_w and len(_raw_w) == len(_lengths):
            # Keep weights that correspond to valid_L entries
            valid_w = np.array([_raw_w[i] for i, l in enumerate(_lengths)
                                if l <= n_months_total], dtype=float)
            valid_w /= valid_w.sum()
        else:
            valid_w = None
        L = int(rng.choice(valid_L, p=valid_w))
    else:
        L = n_months_total  # no windowing — use full sequence

    L_steps = L * P  # number of dekad timesteps in this window

    if L < n_months_total:
        # Per-pixel independent start month in [0, n_months_total - L]
        max_start = n_months_total - L
        start_m   = rng.integers(0, max_start + 1, size=B)  # (B,) month indices
        start_d   = start_m * P                              # (B,) dekad indices

        # Advanced indexing: row (B,1) × col (B, L_steps) → (B, L_steps[, 17])
        rows   = np.arange(B)[:, None]           # (B, 1)
        cols   = start_d[:, None] + np.arange(L_steps)[None, :]  # (B, L_steps)

        x_np         = x_np[rows, cols]          # (B, L_steps, 17)
        dw_np        = dw_np[np.arange(B)[:, None], cols]         # (B, L_steps)
        band_mask_np = band_mask_np[rows, cols]  # (B, L_steps, 17)
        months_np    = months_np[np.arange(B)[:, None], cols]     # (B, L_steps)
        gee_x_np     = gee_x_np[rows, cols]      # (B, L_steps, 17)
        gee_dw_np    = gee_dw_np[np.arange(B)[:, None], cols]    # (B, L_steps)
        gee_bm_np    = gee_bm_np[rows, cols]     # (B, L_steps, 17)
        gee_mo_np    = gee_mo_np[np.arange(B)[:, None], cols]    # (B, L_steps)

        T = L_steps  # update working T to windowed length

    out = {
        "latlon":         batch["latlon"],
        "months":         torch.from_numpy(months_np),
        # full (windowed) SDP sequence — MAE reconstruction target
        "full_x":         torch.from_numpy(x_np),
        "full_band_mask": torch.from_numpy(band_mask_np),
        "full_dw":        torch.from_numpy(dw_np.astype(np.int64)),
        # windowed GEE side — passed to teacher in training loop
        "gee_x":          torch.from_numpy(gee_x_np),
        "gee_band_mask":  torch.from_numpy(gee_bm_np),
        "gee_dw":         torch.from_numpy(gee_dw_np.astype(np.int64)),
        "gee_months":     torch.from_numpy(gee_mo_np),
    }

    # ------------------------------------------------------------------
    # Build view A and view B
    # ------------------------------------------------------------------
    for view_name in ("a", "b"):
        # Step 1: randomly drop some optical/radar acquisitions
        # + independent DW blanking (p_view_no_dw fraction of pixels)
        bm_v, dw_v = _drop_observations(
            band_mask_np, dw_np, keep_opt, keep_rad, rng,
            p_view_no_dw=p_no_dw
        )

        # Step 2: compute which tokens are still observed after dropping
        obs_v = observed_tokens_from_mask(bm_v, dw_v)

        # Step 3: apply structured MAE mask on top
        hide = structured_mask(obs_v, mask_ratio, strat_probs, rng)

        # Step 4: apply MAE hide mask to band_mask and dw
        hb, hdw = tokens_to_band_mask(hide)
        bm_final  = bm_v.copy()
        bm_final[hb] = 1.0
        dw_final  = dw_v.copy()
        dw_final[hdw] = DW_MISSING

        # Step 5: zero out bands at hidden positions (consistency)
        x_view = x_np * (1.0 - bm_final)

        out[f"{view_name}_x"]         = torch.from_numpy(x_view.astype(np.float32))
        out[f"{view_name}_band_mask"] = torch.from_numpy(bm_final.astype(np.float32))
        out[f"{view_name}_dw"]        = torch.from_numpy(dw_final.astype(np.int64))
        out[f"{view_name}_mae_tok"]   = hide   # numpy bool (B, T, 10)

    # ------------------------------------------------------------------
    # Monthly curves: NDVI / VV / VH from full (unmasked) sequence
    #
    # T = n_months × PASSES_PER_MONTH  (e.g. 72 = 24 months × 3 dekads)
    # Reshape to (B, n_months, passes, 17), mean over present passes only.
    # ------------------------------------------------------------------
    P        = _PASSES_PER_MONTH
    n_months = T // P
    x_m      = x_np.reshape(B, n_months, P, 17)
    pres_m   = (1.0 - band_mask_np).reshape(B, n_months, P, 17)

    # Weighted mean (ignore masked positions)
    monthly  = x_m * pres_m
    n_pres   = pres_m.sum(axis=2).clip(min=1e-6)   # (B, n_months, 17)
    monthly  = monthly.sum(axis=2) / n_pres          # (B, n_months, 17)

    # Mark months with no valid NDVI or radar obs as NaN
    ndvi_obs = pres_m[:, :, :, NDVI_IDX].sum(axis=2)   # (B, n_months)
    vv_obs   = pres_m[:, :, :, 0].sum(axis=2)
    no_obs   = (ndvi_obs < 0.5) & (vv_obs < 0.5)

    ndvi_c = monthly[:, :, NDVI_IDX].copy()
    vv_c   = monthly[:, :, 0].copy()
    vh_c   = monthly[:, :, 1].copy()
    ndvi_c[no_obs] = np.nan
    vv_c[no_obs]   = np.nan
    vh_c[no_obs]   = np.nan

    curves_all = np.stack([ndvi_c, vv_c, vh_c], axis=-1)  # (B, n_months, 3)

    # Pad or truncate to 12 months (CurveHead always predicts 12 × 3)
    pad  = np.full((B, 12, 3), np.nan, dtype=np.float32)
    L12  = min(n_months, 12)
    pad[:, :L12] = curves_all[:, :L12]
    out["curves"] = torch.from_numpy(pad)   # (B, 12, 3)

    ctx_val = float(min(n_months, 12)) / 12.0
    out["ctx"] = torch.from_numpy(
        np.full((B, 1), ctx_val, dtype=np.float32)
    )   # (B, 1)

    return out

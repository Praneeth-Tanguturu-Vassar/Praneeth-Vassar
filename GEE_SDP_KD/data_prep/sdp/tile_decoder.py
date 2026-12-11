"""
tile_decoder.py — Decode SDP int16 tile stacks into model inputs.
SOURCE: Extracted from geo_emb_sdp_pipeline/Embeddings_v2/Embeddings/vge2_core.py

Purpose:
    The SDP satellite pipeline stores processed imagery as int16 raster tiles.
    TileDecoder converts these compact int16 stacks into the float32 arrays
    the VGE-2 encoder expects:
        x       (N, T, 17)   float32   with NaN where data is missing
        dw      (N, T)       int64     Dynamic World class (9 = missing)
        months  (N, T)       float32   fractional month-of-year per timestep
        quality (N, 3)       uint8     [n_optical_dates, n_radar_dates, flags]

This file is used by prepare_sdp_data.py to generate training NPZ shards.
It is NOT used during KD training itself (that uses pre-built NPZ shards).

Usage:
    from data.tile_decoder import TileDecoder, plan_slots
    slots   = plan_slots(2023, 6, n_months=6)   # Jun-Nov 2023, 6 months
    decoder = TileDecoder(slots)
    x, dw, months, quality = decoder(A)         # A: (N, n_bands) int16
"""
from __future__ import annotations

import calendar
import datetime as dt
import math
from collections import OrderedDict
from typing import List, Dict

import numpy as np

# ---------------------------------------------------------------------------
# Band layout constants (must match SDP tile band ordering)
# ---------------------------------------------------------------------------
S2_BANDS     = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
SLOT_SUFFIXES = ["VV", "VH"] + S2_BANDS + ["TP", "T2M", "DW", "DOY"]   # 16 per timestep
NS            = len(SLOT_SUFFIXES)   # 16
STATIC_BANDS  = ["ELEV", "SLOPE"]   # 2 static bands (appended after all timestep bands)

INT16_MISSING = -32768   # sentinel for missing values in int16 tiles

# Per-band physical scaling: int16 → physical unit
SCALE = {
    "VV":  100.0,     # dB × 100
    "VH":  100.0,     # dB × 100
    "TP":  10000.0,   # precipitation (m) × 10000
    "T2M": 100.0,     # temperature (K) × 100
    "DW":  1.0,       # class label (integer)
    "DOY": 1.0,       # day-of-year (integer)
    "ELEV": 1.0,      # elevation (m), already integer
    "SLOPE": 100.0,   # slope (°) × 100
    **{b: 1.0 for b in S2_BANDS},   # reflectance stored as integer (no additional scale)
}

# Quality flag bit values
F_NO_OPT   = 1    # no optical (S2) observations
F_NO_RADAR = 2    # no radar (S1) observations
F_NO_ERA5  = 4    # no ERA5 climate data
F_FAILED   = 8    # encoder produced NaN (after CPU fallback)
F_EMPTY    = 16   # completely empty pixel (no obs at all)


# ===========================================================================
# Slot planning: maps calendar periods to tile band indices
# ===========================================================================

def add_months(year: int, month: int, k: int):
    """Add k months to (year, month)."""
    m = month - 1 + k
    return year + m // 12, m % 12 + 1


def plan_slots(start_year: int, start_month: int, n_months: int) -> List[Dict]:
    """
    Plan dekad slots for an n-month window starting at (start_year, start_month).

    A dekad is a 10-day period: days 1-10, 11-20, 21-end. So n_months → n_months × 3 slots (timesteps T = n_months × 3).

    Args:
        start_year    e.g. 2023
        start_month   1-based month e.g. 6 for June
        n_months      1 to 12

    Returns:
        List of slot dicts with keys:
            t           timestep index (0-based)
            month_idx   month index within the window (0-based)
            year, month calendar year/month
            pass_idx    0, 1, or 2 (dekad within month)
            start, end  ISO date strings (exclusive end)
            date        midpoint ISO date string
    """
    if not 1 <= n_months <= 12:
        raise ValueError(f"n_months must be 1-12, got {n_months}")
    slots = []
    for k in range(n_months):
        y, m = add_months(start_year, start_month, k)
        last = calendar.monthrange(y, m)[1]
        for p, (a, b) in enumerate([(1, 10), (11, 20), (21, last)]):
            s = dt.date(y, m, a)
            e = dt.date(y, m, b) + dt.timedelta(days=1)
            slots.append(dict(
                t=len(slots), month_idx=k, year=y, month=m, pass_idx=p,
                start=s.isoformat(), end=e.isoformat(),
                date=(s + (e - s) / 2).isoformat(),
                s2_index="dekad",
            ))
    return slots


def band_names(n_slots: int) -> List[str]:
    """Return ordered band names for a tile stack with n_slots timestep slots."""
    return [f"t{t:02d}_{s}" for t in range(n_slots) for s in SLOT_SUFFIXES] + STATIC_BANDS


def month_frac(d) -> np.ndarray:
    """
    Convert date(s) to fractional month-of-year in [0, 12).

    e.g. 2023-06-15 → ~5.47 (June is month 5 in 0-based indexing)
    """
    d  = np.asarray(d, "datetime64[D]")
    m0 = d.astype("datetime64[M]")
    m1 = m0 + np.timedelta64(1, "M")
    return (m0.astype(int) % 12).astype(np.float32) + \
        (d - m0.astype("datetime64[D]")).astype(np.float32) / \
        (m1.astype("datetime64[D]") - m0.astype("datetime64[D]")).astype(np.float32)


# ===========================================================================
# TileDecoder
# ===========================================================================

class TileDecoder:
    """
    Decode an int16 pixel matrix from SDP tiles into VGE-2 model inputs.

    The SDP pipeline stores satellite data as int16 with:
        - INT16_MISSING (-32768) for missing values
        - Physical scaling factors per band (see SCALE dict above)
        - Band ordering: [t00_VV, t00_VH, t00_B2, ..., t00_DOY, t01_VV, ..., t01_DOY, ..., ELEV, SLOPE]

    Args:
        slots   List of slot dicts from plan_slots().

    Call:
        x, dw, months, quality = decoder(A)

    where:
        A       (N, n_total_bands)  int16   raw tile data for N pixels
        x       (N, T, 17)          float32  NaN where missing
        dw      (N, T)              int64    Dynamic World (9 = missing)
        months  (N, T)              float32  fractional month per timestep
        quality (N, 3)              uint8    [n_opt, n_rad, flags]
    """

    def __init__(self, slots: List[Dict]):
        print(f"[TileDecoder] Initializing for {len(slots)} timestep slots ...")
        self.T  = T  = len(slots)
        self.p0 = np.datetime64(slots[0]["start"], "D")
        order   = ["VV", "VH"] + S2_BANDS + ["TP", "T2M"]   # 16 bands per timestep

        # Pre-compute column indices and scale factors for each (timestep, band)
        # ch[t, c] = column in A for the c-th band at timestep t
        # sc[t, c] = scale to divide by
        self.ch = np.zeros((T, 16), np.int64)
        self.sc = np.ones((T, 16), np.float32)
        for t in range(T):
            for c, n in enumerate(order):
                self.ch[t, c] = t * NS + SLOT_SUFFIXES.index(n)
                self.sc[t, c] = SCALE[n]
            # Static bands: appended after all T*NS timestep bands
            self.ch[t, 14] = NS * T          # ELEV
            self.sc[t, 14] = SCALE["ELEV"]
            self.ch[t, 15] = NS * T + 1      # SLOPE
            self.sc[t, 15] = SCALE["SLOPE"]

        self.dw_col  = np.array([t * NS + SLOT_SUFFIXES.index("DW")  for t in range(T)])
        self.doy_col = np.array([t * NS + SLOT_SUFFIXES.index("DOY") for t in range(T)])
        self.s0      = np.array([(np.datetime64(s["start"], "D") - self.p0).astype(int) for s in slots])
        self.s1      = np.array([(np.datetime64(s["end"],   "D") - self.p0).astype(int) for s in slots])
        self.mid     = np.array([month_frac(np.datetime64(s["date"], "D")) for s in slots], np.float32)

        print(f"[TileDecoder] ✓ Ready  T={T} slots  {T*NS + len(STATIC_BANDS)} bands/pixel")

    def __call__(self, A: np.ndarray):
        """
        Decode one tile's pixel matrix.

        Args:
            A   (N, n_total_bands)  int16

        Returns:
            x       (N, T, 17)   float32  with NaN for missing
            dw      (N, T)       int64    Dynamic World
            months  (N, T)       float32  fractional month
            quality (N, 3)       uint8    [n_opt, n_rad, flags]
        """
        n, T  = A.shape[0], self.T
        raw   = A[:, self.ch]                              # (N, T, 16)

        # Bands 0-15: apply scale, missing → NaN
        x = np.empty((n, T, 17), np.float32)
        x[:, :, :16] = raw.astype(np.float32) / self.sc
        x[:, :, :16][raw == INT16_MISSING] = np.nan

        # S2 optical: mark entire timestep NaN if any band is NaN or all-zero
        s2      = x[:, :, 2:12]
        s2_bad  = np.isnan(s2).any(-1) | (s2 == 0).all(-1)
        x[:, :, 2:12][s2_bad] = np.nan

        # NDVI = (B8 - B4) / (B8 + B4), clipped to [-1, 1]
        b8, b4 = x[:, :, 8], x[:, :, 4]
        with np.errstate(invalid="ignore", divide="ignore"):
            x[:, :, 16] = np.clip(
                (b8 - b4) / np.where((b8 + b4) == 0, 1e-6, b8 + b4), -1, 1
            )
        x[:, :, 16][s2_bad] = np.nan

        # S1 / ERA5 / SRTM: propagate NaN if any sub-band is NaN
        s1_bad = np.isnan(x[:, :, 0:2]).any(-1)
        x[:, :, 0:2][s1_bad] = np.nan
        e5_bad = np.isnan(x[:, :, 12:14]).any(-1)
        x[:, :, 12:14][e5_bad] = np.nan
        x[:, :, 14:16][np.isnan(x[:, :, 14:16]).any(-1)] = np.nan

        # Dynamic World
        dw = A[:, self.dw_col].astype(np.int64)
        dw[(dw < 0) | (dw > 8) | s2_bad] = 9   # 9 = DW_MISSING

        # Months: use actual DOY from the tile if available, else dekad midpoint
        doy    = A[:, self.doy_col].astype(np.int64)
        ok     = (doy != INT16_MISSING) & (doy >= self.s0) & (doy < self.s1) & ~s2_bad
        months = np.broadcast_to(self.mid, (n, T)).copy()
        if ok.any():
            months[ok] = month_frac(self.p0 + doy[ok].astype("timedelta64[D]"))

        # Quality flags
        n_opt  = (~s2_bad).sum(1)
        n_rad  = (~s1_bad).sum(1)
        flags  = (
            (n_opt == 0).astype(np.uint8) * F_NO_OPT
            | (n_rad == 0).astype(np.uint8) * F_NO_RADAR
            | e5_bad.all(1).astype(np.uint8) * F_NO_ERA5
            | ((n_opt == 0) & (n_rad == 0)).astype(np.uint8) * F_EMPTY
        )
        quality = np.stack(
            [np.minimum(n_opt, 255), np.minimum(n_rad, 255), flags], axis=1
        ).astype(np.uint8)

        return x, dw, months, quality

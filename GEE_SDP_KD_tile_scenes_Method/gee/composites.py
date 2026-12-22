"""
gee/composites.py — Tile-independent dekad composites for GEE extraction.

SOURCE: Adapted from agri_embed_finetune/agri_embed/gee/composites.py

Why dekad compositing?
----------------------
The encoder is strictly per-pixel — nothing in the network looks at neighbouring pixels. A seam between two tiles can therefore only appear if a
pixel's input depends on which tile it was requested with. Chip-level scene ranking (median cloud score over the chip, top-3 scenes per month) does
exactly that: two adjacent chips choose different dates, so pixels on either side of the border see different observations.

Here every input is a function of (pixel location, period) only:

* Each month is split into three dekads (days 1-10, 11-20, 21-end).
* For every pixel and dekad, the clearest Sentinel-2 observation is chosen per pixel with qualityMosaic on Cloud Score+ (cs_cdf >= threshold), and
  that observation's acquisition day is kept as a band (DOY).
* Sentinel-1 is the median of all IW GRD scenes inside the dekad, 5x5 boxcar in linear power.
* Dynamic World is the per-pixel mode of the labels inside the dekad.
* ERA5-Land monthly aggregates (falls back to daily aggregates when the monthly product is not yet published), resampled bilinearly.
* SRTM elevation/slope resampled bilinearly (30 m -> 10 m without blocks).

Because nothing depends on a tile or a scene ranking, the same pixel gets bit-identical inputs whatever tile size, tile origin or AOI is used.
"""
from __future__ import annotations

import calendar
import datetime as dt
from typing import Dict, List, Sequence

# ---------------------------------------------------------------------------
# Band layout constants (must match TileDecoder / vge/constants.py exactly)
# ---------------------------------------------------------------------------
S2_BANDS      = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
SLOT_SUFFIXES = ["VV", "VH"] + S2_BANDS + ["TP", "T2M", "DW", "DOY"]   # 16 per timestep
STATIC_BANDS  = ["ELEV", "SLOPE"]

# int16 transport encoding (value * scale, missing = -32768)
INT16_MISSING = -32768
SCALE = {
    "VV": 100.0, "VH": 100.0,
    "TP": 10000.0, "T2M": 100.0,
    "DW": 1.0, "DOY": 1.0,
    "ELEV": 1.0, "SLOPE": 100.0,
    **{b: 1.0 for b in S2_BANDS},
}


def _ee():
    import ee
    return ee


# ---------------------------------------------------------------------------
# Period planning
# ---------------------------------------------------------------------------

def add_months(year: int, month: int, k: int):
    m = month - 1 + k
    return year + m // 12, m % 12 + 1

def plan_slots(start_year: int, start_month: int, n_months: int, passes: int = 3) -> List[Dict]:
    """
    Dekad slots for whole months.
    n_months x 3 dekads = T timesteps total.

    Args:
        start_year    e.g. 2023
        start_month   1-based, e.g. 6 for June
        n_months      1 to 12
        passes        always 3 (dekads per month)

    Returns:
        List of slot dicts with keys:
            t, month_idx, year, month, pass_idx, start, end, date, s2_index
    """
    if not 1 <= n_months <= 12:
        raise ValueError(f"n_months must be 1-12, got {n_months}")
    if passes != 3:
        raise ValueError("passes must be 3 (model was trained with 3 dekads per month)")
    slots = []
    for k in range(n_months):
        y, m = add_months(start_year, start_month, k)
        last = calendar.monthrange(y, m)[1]
        for p, (a, b) in enumerate([(1, 10), (11, 20), (21, last)]):
            s = dt.date(y, m, a)
            e = dt.date(y, m, b) + dt.timedelta(days=1)
            mid = s + (e - s) / 2
            slots.append(dict(
                t=len(slots), month_idx=k, year=y, month=m, pass_idx=p,
                start=s.isoformat(), end=e.isoformat(), date=mid.isoformat(),
                s2_index="dekad",
            ))
    return slots


def period_start(slots: Sequence[Dict]) -> dt.date:
    return dt.date.fromisoformat(slots[0]["start"])


def band_names(n_slots: int) -> List[str]:
    """Return ordered band names for a stack with n_slots timestep slots."""
    return [f"t{t:02d}_{s}" for t in range(n_slots) for s in SLOT_SUFFIXES] + STATIC_BANDS


# ---------------------------------------------------------------------------
# GEE image builder
# ---------------------------------------------------------------------------

def build_stack(slots: Sequence[Dict], cs_threshold: float = 0.6, region=None,
                era5_bilinear: bool = True, srtm_bilinear: bool = True):
    """
    Build an ee.Image with bands band_names(len(slots)), masked where missing.

    Cloud masking:
        S2: Cloud Score+ cs_cdf >= cs_threshold (default 0.6).
        Per-pixel qualityMosaic("Q") selects the clearest observation per dekad.
        This is tile-independent — same pixel always gets same input.

    S1:
        Median over the dekad window, 5x5 boxcar smoothing in linear power.

    ERA5:
        Monthly aggregate (TP, T2M), bilinear resampled.

    SRTM:
        Elevation + slope, bilinear resampled. Static (same for all timesteps).

    DW:
        Dynamic World label mode per dekad.

    Args:
        slots           List of slot dicts from plan_slots().
        cs_threshold    Cloud Score+ threshold (default 0.6 = <=40% cloud prob).
        region          Optional ee.Geometry to filter collections.
        era5_bilinear   Resample ERA5 bilinearly (avoids 11km block artefacts).
        srtm_bilinear   Resample SRTM bilinearly (avoids 30m block edges).

    Returns:
        ee.Image
    """
    ee = _ee()
    p0 = ee.Date(slots[0]["start"])
    p1 = ee.Date(slots[-1]["end"])

    # --- Collections ---
    cs  = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    s2  = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterDate(p0, p1)
    s1  = (ee.ImageCollection("COPERNICUS/S1_GRD")
             .filterDate(p0.advance(-1, "day"), p1)
             .filter(ee.Filter.eq("instrumentMode", "IW"))
             .filter(ee.Filter.eq("resolution_meters", 10))
             .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
             .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
             .select(["VV", "VH"]))
    dwc = ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1").filterDate(p0, p1).select("label")

    if region is not None:
        s2  = s2.filterBounds(region)
        s1  = s1.filterBounds(region)
        dwc = dwc.filterBounds(region)

    # Link Cloud Score+ to S2
    s2 = s2.linkCollection(cs, ["cs_cdf"])
    boxcar = ee.Kernel.square(radius=2, units="pixels", normalize=True)

    # --- Cloud masking: per-pixel cs_cdf >= threshold ---
    def prep_s2(img):
        clear = img.select("cs_cdf").gte(cs_threshold)
        days  = img.date().difference(p0, "day").floor()
        doy   = ee.Image.constant(days).toFloat().rename("DOY")
        return (img.select(S2_BANDS).toFloat()
                   .addBands(doy)
                   .addBands(img.select("cs_cdf").rename("Q"))
                   .updateMask(clear))

    s2p = s2.map(prep_s2)

    def empty(names):
        return ee.Image.constant([0] * len(names)).rename(names).toFloat().selfMask().updateMask(0)

    # --- Per-dekad slot builders ---
    def s2_slot(a, b):
        col  = s2p.filterDate(a, b)
        # qualityMosaic: per pixel, picks the observation with highest cs_cdf (Q band)
        best = col.qualityMosaic("Q").select(S2_BANDS + ["DOY"])
        return ee.Image(ee.Algorithms.If(col.size().gt(0), best, empty(S2_BANDS + ["DOY"])))

    def s1_slot(a, b):
        col = s1.filterDate(a, b)
        med = col.median()

        def sm(name):
            # dB → linear → 5x5 boxcar → back to dB
            lin = ee.Image(10.0).pow(med.select(name).divide(10.0))
            return lin.convolve(boxcar).log10().multiply(10.0).rename(name)

        return ee.Image(ee.Algorithms.If(
            col.size().gt(0),
            sm("VV").addBands(sm("VH")),
            empty(["VV", "VH"]),
        ))

    def dw_slot(a, b):
        col = dwc.filterDate(a, b)
        return ee.Image(ee.Algorithms.If(
            col.size().gt(0),
            col.mode().rename("DW").toFloat(),
            empty(["DW"]),
        ))

    era_cache = {}

    def era5_month(y, m):
        key = (y, m)
        if key in era_cache:
            return era_cache[key]
        a = dt.date(y, m, 1)
        b = dt.date(*add_months(y, m, 1), 1)
        days_in_month = (b - a).days
        monthly = (ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR")
                     .filterDate(a.isoformat(), b.isoformat())
                     .select(["total_precipitation_sum", "temperature_2m"]))
        daily = (ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR")
                   .filterDate(a.isoformat(), b.isoformat())
                   .select(["total_precipitation_sum", "temperature_2m"]))
        n = daily.size()
        from_daily = (daily.select("total_precipitation_sum").sum()
                           .multiply(days_in_month).divide(n)
                           .addBands(daily.select("temperature_2m").mean()))
        img = ee.Image(ee.Algorithms.If(
            monthly.size().gt(0), monthly.first(),
            ee.Algorithms.If(n.gt(0), from_daily,
                             empty(["total_precipitation_sum", "temperature_2m"]))))
        img = img.rename(["TP", "T2M"]).toFloat()
        if era5_bilinear:
            img = img.resample("bilinear")
        era_cache[key] = img
        return img

    # --- Assemble the full stack ---
    parts = []
    for s in slots:
        pre = f"t{s['t']:02d}_"
        a, b = s["start"], s["end"]
        s2i  = s2_slot(a, b)
        s1i  = s1_slot(a, b)
        dwi  = dw_slot(a, b)
        e5   = era5_month(s["year"], s["month"])
        parts.append(
            ee.Image.cat([s1i, s2i.select(S2_BANDS), e5, dwi, s2i.select("DOY")])
              .rename([pre + x for x in SLOT_SUFFIXES])
        )

    # SRTM static bands (appended once, same for all timesteps)
    dem  = ee.Image("USGS/SRTMGL1_003").select("elevation")
    srtm = dem.addBands(ee.Terrain.slope(dem)).toFloat().rename(STATIC_BANDS)
    if srtm_bilinear:
        srtm = srtm.resample("bilinear")
    parts.append(srtm)

    return ee.Image.cat(parts)


def encode_int16(image, bands: Sequence[str]):
    """Scale + cast selected bands to int16; missing values become -32768."""
    ee = _ee()
    scales = [SCALE[b.split("_", 1)[1] if b.startswith("t") and "_" in b else b] for b in bands]
    img = image.select(list(bands))
    return (img.multiply(ee.Image.constant(scales)).round()
               .clamp(-32767, 32767).unmask(INT16_MISSING).toInt16().rename(list(bands)))

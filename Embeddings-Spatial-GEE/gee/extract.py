"""
gee/extract.py — Download pixel-level time series from Google Earth Engine.

SOURCE: Adapted from agri_embed_finetune/agri_embed/gee/extract.py
        Reference: /home/vassarlabs/Downloads/extract.py

Changes from original:
  - Import from vge.constants instead of ..constants (package restructure)
  - with_worldcereal defaults to False (KD training is label-free)
  - Removed --points / run_points mode (not needed for KD)
  - Added section-level print statements

Per-timestep preprocessing (identical to original):
  * S2 SR harmonized + Cloud Score+ (cs_cdf), threshold 0.6, pixel-level masking.
  * S1 GRD IW 10 m, VV/VH, median over +-5 days around the S2 date,
    5x5 boxcar applied in linear power, back to dB.
  * Dynamic World label mosaic over +-5 days around the S2 date.
  * ERA5-Land monthly aggregates (TP, T2M), repeated for 3 passes of a month.
  * SRTM elevation + slope.
  * NDVI computed from raw B8/B4.

Missing values are written as NaN; nothing is filled.
Each tile becomes one .npz shard, so extraction is resumable.

Output NPZ keys (same format as prepare_sdp_data.py for SDPPixelDataset):
  x          (N, T, 17)   float32   raw physical values, NaN where missing
  dw         (N, T)       uint8     Dynamic World class (9 = missing)
  latlon     (N, 2)       float32   [lat, lon]
  months     (N, T)       float32   fractional month-of-year
  crop_year              int
  district               str
  dates      (T,)         str       acquisition date per timestep
  has_s2_scene (T,)       bool      whether a real S2 scene was used
"""
from __future__ import annotations

import calendar
import zlib
import datetime as dt
import json
import math
import random
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Import constants from our vge package (not from agri_embed)
# ---------------------------------------------------------------------------
from vge.constants import NUM_BANDS, S2_BAND_NAMES, WORLDCOVER_CODES

SENT             = -9999.0
PASSES_DEFAULT   = 3
DAYS_PER_MONTH   = 365.25 / 12


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class ExtractConfig:
    out_dir:                str
    gee_project:            str
    crop_years:             Sequence[int]       # first calendar year of each crop year
    start_month:            int   = 6           # 6 = June (Kharif start in AP)
    n_months:               int   = 12
    passes_per_month:       int   = PASSES_DEFAULT
    cs_threshold:           float = 0.6         # Cloud Score+ threshold
    s1_window_days:         int   = 5           # S1 window around S2 date (±days)
    dw_window_days:         int   = 5           # DW window around S2 date (±days)
    s1_fallback_dates:      bool  = True        # keep S1 even when S2 missing
    dedupe_same_day:        bool  = True        # skip duplicate S2 dates per month
    tile_deg:               float = 0.06        # tile size in degrees (~6.7 km)
    n_tiles:                int   = 300
    points_per_tile:        int   = 64
    class_points:           Optional[Dict[int, int]] = None  # WorldCover code -> n_points
    workers:                int   = 4
    seed:                   int   = 0
    scale:                  float = 10.0        # GEE sample scale in metres
    tile_scale:             int   = 4
    with_worldcereal:       bool  = False       # labels not needed for KD training
    same_points_across_years: bool = True       # same pixel locations across crop years
    compositing:            str   = "tile_scenes"   # or "dekad" (matches SDP side)
    era5_bilinear:          bool  = True
    srtm_bilinear:          bool  = True


def _ee():
    import ee
    return ee


def init_ee(project: str):
    """Initialize Earth Engine. Authenticates if credentials not cached."""
    ee = _ee()
    try:
        ee.Initialize(project=project)
    except Exception:
        print(f"  [GEE] No cached credentials — running ee.Authenticate() ...")
        ee.Authenticate()
        ee.Initialize(project=project)


# ---------------------------------------------------------------------------
# Date utilities
# ---------------------------------------------------------------------------

def add_months(year: int, month: int, k: int) -> Tuple[int, int]:
    m = month - 1 + k
    return year + m // 12, m % 12 + 1


def month_bounds(year: int, month: int) -> Tuple[str, str]:
    last = calendar.monthrange(year, month)[1]
    return f"{year}-{month:02d}-01", f"{year}-{month:02d}-{last:02d}"


def synthetic_dates(year: int, month: int, passes: int) -> List[str]:
    """Evenly spaced fallback dates when S2 scenes are missing."""
    days = calendar.monthrange(year, month)[1]
    step = days / (passes + 1)
    return [dt.date(year, month, min(int(round(p * step)), days)).isoformat()
            for p in range(1, passes + 1)]


def month_of_year(date_str: str) -> float:
    d = dt.date.fromisoformat(date_str)
    return (d.month - 1) + (d.day - 1) / calendar.monthrange(d.year, d.month)[1]


# ---------------------------------------------------------------------------
# Tile planning
# ---------------------------------------------------------------------------

def make_tiles(bbox: Sequence[float], tile_deg: float, aoi_geom=None) -> List[Tuple[str, Tuple]]:
    """Grid the bounding box into tile_deg x tile_deg tiles."""
    lon0, lat0, lon1, lat1 = bbox
    tiles = []
    nx = int(math.ceil((lon1 - lon0) / tile_deg))
    ny = int(math.ceil((lat1 - lat0) / tile_deg))
    for i in range(nx):
        for j in range(ny):
            b = (
                lon0 + i * tile_deg, lat0 + j * tile_deg,
                min(lon0 + (i + 1) * tile_deg, lon1),
                min(lat0 + (j + 1) * tile_deg, lat1),
            )
            if aoi_geom is not None:
                from shapely.geometry import box
                if not aoi_geom.intersects(box(*b)):
                    continue
            tiles.append((f"x{round(b[0] * 1000):+07d}_y{round(b[1] * 1000):+06d}", b))
    return tiles


def load_aoi(region: dict):
    """
    Load AOI from config region dict.

    region: {'bbox': [lon0, lat0, lon1, lat1]}
         or {'vector': path, 'filter': {col: value}}

    Returns:
        (bbox tuple, shapely geometry or None)
    """
    if "vector" in region:
        import geopandas as gpd
        gdf = gpd.read_file(region["vector"])
        gdf = (gdf.set_crs("EPSG:4326", allow_override=True)
               if gdf.crs is None else gdf.to_crs("EPSG:4326"))
        for col, val in (region.get("filter") or {}).items():
            gdf = gdf[gdf[col].astype(str).str.lower() == str(val).lower()]
        geom = gdf.geometry.union_all()
        return tuple(gdf.total_bounds), geom
    return tuple(region["bbox"]), None


# ---------------------------------------------------------------------------
# GEE server-side builders (tile_scenes compositing mode)
# ---------------------------------------------------------------------------

def select_s2_scenes(geom, start: str, end: str, cfg: ExtractConfig) -> Dict[Tuple[int, int], List[Tuple[str, str]]]:
    """
    Select best S2 scenes per month using chip-level cloud score ranking.
    Returns {(year, month): [(system_index, date), ...]} sorted best-first.
    One getInfo call per tile.
    """
    ee = _ee()
    cs  = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    col = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
             .filterBounds(geom).filterDate(start, end)
             .linkCollection(cs, ["cs_cdf"]))
    scored = col.map(lambda img: img.set(
        "median_cs",
        img.select("cs_cdf").unmask(0)
           .reduceRegion(ee.Reducer.median(), geom, 100, maxPixels=1e6).get("cs_cdf")))
    rows = (scored.reduceColumns(ee.Reducer.toList(3),
                                 ["system:index", "median_cs", "system:time_start"])
                  .get("list").getInfo())
    by_month: Dict[Tuple[int, int], List] = {}
    for idx, score, ts in rows:
        if score is None or score < cfg.cs_threshold:
            continue
        d = dt.datetime.fromtimestamp(ts / 1000, tz=dt.timezone.utc).date()
        by_month.setdefault((d.year, d.month), []).append((score, idx, d.isoformat()))
    out = {}
    for key, lst in by_month.items():
        lst.sort(key=lambda r: r[0], reverse=True)
        chosen, seen = [], set()
        for score, idx, d in lst:
            if cfg.dedupe_same_day and d in seen:
                continue
            seen.add(d)
            chosen.append((idx, d))
            if len(chosen) == cfg.passes_per_month:
                break
        out[key] = chosen
    return out


def build_slots(year: int, cfg: ExtractConfig, scenes) -> List[dict]:
    """Build slot list for tile_scenes compositing mode."""
    slots = []
    for k in range(cfg.n_months):
        y, m = add_months(year, cfg.start_month, k)
        chosen = sorted(scenes.get((y, m), []), key=lambda r: r[1])
        synth  = synthetic_dates(y, m, cfg.passes_per_month)
        for p in range(cfg.passes_per_month):
            if p < len(chosen):
                idx, d = chosen[p]
                slots.append(dict(month_idx=k, year=y, month=m, s2_index=idx, date=d, s1_date=d))
            else:
                slots.append(dict(month_idx=k, year=y, month=m, s2_index=None, date=synth[p],
                                  s1_date=synth[p] if cfg.s1_fallback_dates else None))
    return slots


def _const(names, value=SENT):
    ee = _ee()
    return ee.Image.constant([value] * len(names)).rename(names).toFloat()


def build_stack(geom, slots: List[dict], cfg: ExtractConfig, start: str, end: str):
    """
    Build the per-timestep image stack for tile_scenes compositing.
    Cloud masking: cs_cdf >= cfg.cs_threshold per pixel.
    S1: median ±s1_window_days, 5x5 boxcar in linear power.
    ERA5: monthly aggregate (TP, T2M).
    SRTM: elevation + slope, static.
    DW: mosaic ±dw_window_days.
    """
    ee = _ee()
    cs   = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    s2col = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
               .filterBounds(geom).filterDate(start, end)
               .linkCollection(cs, ["cs_cdf"]))
    s1base = (ee.ImageCollection("COPERNICUS/S1_GRD")
                .filterBounds(geom)
                .filter(ee.Filter.eq("instrumentMode", "IW"))
                .filter(ee.Filter.eq("resolution_meters", 10))
                .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
                .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
                .select(["VV", "VH"]))
    dwcol = ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1").filterBounds(geom).select("label")
    era   = ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR").select(
                ["total_precipitation_sum", "temperature_2m"])
    boxcar = ee.Kernel.square(radius=2, units="pixels", normalize=True)

    def s1_img(date_str):
        d   = ee.Date(date_str)
        col = s1base.filterDate(d.advance(-cfg.s1_window_days, "day"),
                                d.advance(cfg.s1_window_days, "day"))
        med = col.median()

        def sm(b):
            return (ee.Image(10.0).pow(med.select(b).divide(10.0))
                      .convolve(boxcar).log10().multiply(10.0).rename(b))

        return ee.Image(ee.Algorithms.If(col.size().gt(0),
                                         sm("VV").addBands(sm("VH")),
                                         _const(["VV", "VH"])))

    def dw_img(date_str):
        d   = ee.Date(date_str)
        col = dwcol.filterDate(d.advance(-cfg.dw_window_days, "day"),
                               d.advance(cfg.dw_window_days, "day"))
        return ee.Image(ee.Algorithms.If(col.size().gt(0),
                                         col.mosaic(),
                                         ee.Image.constant(9).rename("label")))

    era_cache = {}
    imgs = []
    for t, s in enumerate(slots):
        p = f"t{t:02d}_"
        if s["s2_index"] is not None:
            img = ee.Image(s2col.filter(ee.Filter.eq("system:index", s["s2_index"])).first())
            s2  = img.updateMask(img.select("cs_cdf").gte(cfg.cs_threshold)).select(S2_BAND_NAMES).toFloat()
            dw  = dw_img(s["date"])
        else:
            s2 = _const(S2_BAND_NAMES)
            dw = ee.Image.constant(9).rename("label")
        s1 = s1_img(s["s1_date"]) if s["s1_date"] else _const(["VV", "VH"])
        key = (s["year"], s["month"])
        if key not in era_cache:
            a, b = month_bounds(*key)
            ec   = era.filterDate(a, b)
            era_cache[key] = ee.Image(ee.Algorithms.If(
                ec.size().gt(0), ec.first().toFloat(),
                _const(["total_precipitation_sum", "temperature_2m"])))
        imgs += [
            s1.toFloat().rename([p + "VV", p + "VH"]).unmask(SENT),
            s2.rename([p + b for b in S2_BAND_NAMES]).unmask(SENT),
            era_cache[key].rename([p + "TP", p + "T2M"]).unmask(SENT),
            dw.toFloat().rename(p + "DW").unmask(9),
        ]
    dem = ee.Image("USGS/SRTMGL1_003").select("elevation")
    imgs.append(dem.addBands(ee.Terrain.slope(dem)).toFloat()
                   .rename(["ELEV", "SLOPE"]).unmask(SENT))
    return ee.Image.cat(imgs)


def build_labels(geom):
    """
    Optional WorldCereal weak labels (2021 products).
    Only used when cfg.with_worldcereal=True.
    Returns (image, ee.Dictionary of season windows).
    """
    ee = _ee()
    wc      = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map").rename("lab_worldcover")
    models  = ee.ImageCollection("ESA/WorldCereal/2021/MODELS/v100")
    markers = ee.ImageCollection("ESA/WorldCereal/2021/MARKERS/v100")
    bands   = [wc.toFloat()]
    tc = models.filter(ee.Filter.eq("product", "temporarycrops")).select("classification").mosaic()
    bands.append(tc.rename("lab_temporary_crop").toFloat())
    mz = (models.filter(ee.Filter.eq("product", "maize"))
                .filter(ee.Filter.eq("season", "tc-maize-main"))
                .select("classification").mosaic())
    bands.append(mz.rename("lab_maize_main").toFloat())
    windows = {}
    for season in ["tc-maize-main", "tc-maize-second", "tc-wintercereals", "tc-springcereals"]:
        c    = markers.filter(ee.Filter.eq("season", season))
        name = "lab_active_" + season.replace("tc-", "").replace("-", "_")
        bands.append(c.select("classification").mosaic().rename(name).toFloat())
        first = c.filterBounds(geom).first()
        windows[name] = ee.Algorithms.If(
            c.filterBounds(geom).size().gt(0),
            ee.List([ee.Image(first).get("system:time_start"),
                     ee.Image(first).get("system:time_end")]),
            ee.List([]))
    return ee.Image.cat(bands).unmask(-1), ee.Dictionary(windows)


# ---------------------------------------------------------------------------
# Point sampling
# ---------------------------------------------------------------------------

def stratified_points(geom, cfg: ExtractConfig, seed: int):
    """Sample pixels stratified by WorldCover class."""
    ee = _ee()
    wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
    cp = cfg.class_points or {40: cfg.points_per_tile // 2, 10: 6, 20: 4, 30: 6,
                               50: 4, 60: 2, 80: 4, 90: 2}
    return wc.stratifiedSample(
        numPoints=0, classBand="Map", region=geom, scale=cfg.scale,
        seed=seed, classValues=list(cp.keys()), classPoints=list(cp.values()),
        geometries=True, tileScale=cfg.tile_scale)


def points_fc(points: List[dict]):
    """Convert a list of {lon, lat} dicts to ee.FeatureCollection."""
    ee = _ee()
    return ee.FeatureCollection([
        ee.Feature(ee.Geometry.Point([p["lon"], p["lat"]]), {"pid": i})
        for i, p in enumerate(points)
    ])


# ---------------------------------------------------------------------------
# Single tile extraction
# ---------------------------------------------------------------------------

def extract_tile(tile_id: str, bbox, year: int, cfg: ExtractConfig,
                 points: Optional[List[dict]] = None, tag: str = "",
                 district: str = "", sample_geom: Optional[dict] = None) -> Optional[Path]:
    """
    Extract one tile and save as NPZ shard.

    Args:
        tile_id     Unique tile identifier string
        bbox        (lon0, lat0, lon1, lat1)
        year        Crop year (first calendar year)
        cfg         ExtractConfig
        points      Optional explicit pixel locations; if None uses stratified sampling
        tag         Suffix appended to tile_id in filename
        district    District name for metadata
        sample_geom Optional geometry to restrict sampling (tile ∩ district)

    Returns:
        Path to saved .npz, or None if skipped.
    """
    ee = _ee()
    out = Path(cfg.out_dir) / f"{tile_id}{tag}.npz"
    if out.exists():
        return out   # resumable: skip finished tiles
    # Backward-compat: if the shard exists under the old cy{year}/ layout, use it as-is.
    legacy = Path(cfg.out_dir) / f"cy{year}" / f"{tile_id}{tag}.npz"
    if legacy.exists():
        return legacy
    out.parent.mkdir(parents=True, exist_ok=True)

    geom   = ee.Geometry.Rectangle(list(bbox))
    y1, m1 = add_months(year, cfg.start_month, cfg.n_months)
    start  = f"{year}-{cfg.start_month:02d}-01"
    end    = f"{y1}-{m1:02d}-01"

    # --- Build image stack ---
    if cfg.compositing == "dekad":
        from gee import composites
        slots  = composites.plan_slots(year, cfg.start_month, cfg.n_months, cfg.passes_per_month)
        raw    = composites.build_stack(slots, cfg.cs_threshold, geom,
                                        cfg.era5_bilinear, cfg.srtm_bilinear)
        names  = composites.band_names(len(slots))
        dw_b   = [n for n in names if n.endswith("_DW")]
        doy_b  = [n for n in names if n.endswith("_DOY")]
        other  = [n for n in names if n not in dw_b and n not in doy_b]
        stack  = ee.Image.cat([raw.select(other).unmask(SENT),
                               raw.select(dw_b).unmask(9),
                               raw.select(doy_b).unmask(-1)])
    else:
        scenes = select_s2_scenes(geom, start, end, cfg)
        slots  = build_slots(year, cfg, scenes)
        stack  = build_stack(geom, slots, cfg, start, end)

    # --- Optionally add WorldCereal labels ---
    labels_img, windows = (build_labels(geom) if cfg.with_worldcereal
                           else (None, ee.Dictionary({})))
    img = stack.addBands(labels_img) if labels_img is not None else stack

    # --- Sample pixels ---
    seed_key = (f"{tile_id}|{cfg.seed}" if cfg.same_points_across_years
                else f"{tile_id}|{year}|{cfg.seed}")
    seed   = zlib.crc32(seed_key.encode()) & 0x7FFFFFFF
    region = ee.Geometry(sample_geom) if sample_geom is not None else geom
    pts    = points_fc(points) if points is not None else stratified_points(region, cfg, seed)

    fc     = img.sampleRegions(collection=pts, scale=cfg.scale,
                                geometries=True, tileScale=cfg.tile_scale)
    fc_info = fc.getInfo()
    if not isinstance(fc_info, dict) or "features" not in fc_info:
        raise RuntimeError(f"unexpected sampleRegions result: type={type(fc_info).__name__} "
                           f"keys={list(fc_info)[:10] if isinstance(fc_info, dict) else '-'}")
    feats = fc_info["features"]
    if not feats:
        np.savez_compressed(out, empty=np.array(True), district=np.array(district))
        return out

    win_info = windows.getInfo() if cfg.with_worldcereal else {}
    save_shard(out, feats, slots, year, cfg, win_info or {}, points, district)
    return out


def save_shard(out: Path, feats, slots, year, cfg: ExtractConfig,
               windows: dict, points=None, district: str = ""):
    """
    Convert GEE FeatureCollection result into NPZ shard.

    Output keys:
        x          (N, T, 17)   float32   raw physical values, NaN where missing
        dw         (N, T)       uint8     Dynamic World class (9 = missing)
        latlon     (N, 2)       float32   [lat, lon]
        months     (N, T)       float32   fractional month-of-year
        crop_year              int
        district               str
        dates      (T,)         str
        has_s2_scene (T,)       bool
    """
    N, T  = len(feats), len(slots)
    x     = np.full((N, T, NUM_BANDS), np.nan, np.float32)
    dw    = np.full((N, T), 9, np.uint8)
    ll    = np.zeros((N, 2), np.float32)
    cy_start  = dt.date(year, cfg.start_month, 1)
    # Bands 0-13: VV, VH, B2-B12, TP, T2M (in this order)
    s2_names  = ["VV", "VH"] + S2_BAND_NAMES + ["TP", "T2M"]
    s2_cols   = list(range(14))   # columns 0-13 in x
    labs: Dict[str, np.ndarray] = {}
    pids = np.full(N, -1, np.int64)

    for i, f in enumerate(feats):
        pr = f["properties"]
        lon, lat = f["geometry"]["coordinates"]
        ll[i]   = (lat, lon)
        pids[i] = int(pr.get("pid", -1))
        for t in range(T):
            p = f"t{t:02d}_"
            for name, c in zip(s2_names, s2_cols):
                v = pr.get(p + name, SENT)
                x[i, t, c] = np.nan if (v is None or v <= SENT + 1) else v
            dw[i, t] = int(pr.get(p + "DW", 9))
        # SRTM: static — same value replicated across all timesteps
        for c, name in ((14, "ELEV"), (15, "SLOPE")):
            v = pr.get(name, SENT)
            x[i, :, c] = np.nan if (v is None or v <= SENT + 1) else v
        for k, v in pr.items():
            if k.startswith("lab_"):
                labs.setdefault(k, np.full(N, -1, np.int32))[i] = (
                    int(v) if v is not None else -1)

    # Mark entire timestep NaN if every S2 band is NaN
    s2 = x[:, :, 2:12]
    s2_missing = np.isnan(s2).all(-1)
    x[:, :, 2:12][s2_missing] = np.nan

    # NDVI = (B8 - B4) / (B8 + B4), clipped to [-1, 1]  (band index 16)
    b8, b4 = x[:, :, 8], x[:, :, 4]
    denom  = np.where((b8 + b4) == 0, 1e-6, b8 + b4)
    x[:, :, 16] = np.clip((b8 - b4) / denom, -1, 1)
    x[:, :, 16][np.isnan(b8) | np.isnan(b4)] = np.nan
    dw[s2_missing] = 9

    # Months: use actual DOY from dekad compositing when available
    months = np.array([month_of_year(s["date"]) for s in slots], np.float32)
    if "t00_DOY" in feats[0]["properties"]:
        p0 = np.datetime64(slots[0]["start"], "D")
        mp = np.broadcast_to(months, (N, T)).copy()
        for i, f in enumerate(feats):
            pr = f["properties"]
            for t in range(T):
                d = pr.get(f"t{t:02d}_DOY", -1)
                if d is not None and d >= 0 and not np.isnan(x[i, t, 2]):
                    day = p0 + np.timedelta64(int(d), "D")
                    m0  = day.astype("datetime64[M]")
                    ndays = ((m0 + np.timedelta64(1, "M")).astype("datetime64[D]")
                             - m0.astype("datetime64[D]")).astype(int)
                    mp[i, t] = (m0.astype(int) % 12) + (day - m0.astype("datetime64[D]")).astype(int) / ndays
        months = mp.astype(np.float32)

    has_s2 = np.array([s.get("s2_index") is not None for s in slots])
    payload = dict(
        x=x, dw=dw, latlon=ll, months=months,
        has_s2_scene=has_s2,
        dates=np.array([s["date"] for s in slots]),
        crop_year=np.array(year),
        start_month=np.array(cfg.start_month),
        pid=pids,
        district=np.array(district),
    )

    def to_cy_months(ms):
        d = dt.datetime.fromtimestamp(ms / 1000, tz=dt.timezone.utc).date()
        return (d - cy_start).days / DAYS_PER_MONTH

    # WorldCereal labels (optional)
    for k, v in labs.items():
        if k == "lab_worldcover":
            payload[k] = np.array(
                [WORLDCOVER_CODES.index(c) if c in WORLDCOVER_CODES else -1 for c in v],
                np.int32)
        else:
            payload[k] = np.where(v < 0, -1, (v >= 50).astype(np.int32))
        win = windows.get(k)
        if win and len(win) == 2 and win[0] is not None and win[1] is not None:
            a, b = to_cy_months(win[0]), to_cy_months(win[1])
            if 0 < b - a < 13:
                payload[k + "__win"] = np.array([a, b], np.float32)
                if b <= 0 or a >= cfg.n_months:
                    payload[k] = np.full(N, -1, np.int32)

    np.savez_compressed(out, **payload)


# ---------------------------------------------------------------------------
# Retry wrapper
# ---------------------------------------------------------------------------

def _retry(fn, *a, tries=4, **k):
    for i in range(tries):
        try:
            return fn(*a, **k)
        except Exception as e:
            msg   = str(e)
            fatal = any(w in msg for w in (
                "permission", "Permission", "not registered",
                "PERMISSION_DENIED", "Not signed up", "credentials"))
            if fatal or i == tries - 1:
                raise
            wait = 10 * (i + 1) * (3 if ("Too many" in msg or "429" in msg) else 1)
            print(f"   retry {i + 1} in {wait}s: {msg[:150]}")
            time.sleep(wait)


# ---------------------------------------------------------------------------
# GEE access check
# ---------------------------------------------------------------------------

def check_access(project: str):
    """Fail fast with a readable message if GEE can't be used."""
    ee = _ee()
    init_ee(project)
    try:
        assert ee.Number(1).add(1).getInfo() == 2
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").limit(1).size().getInfo()
    except Exception as e:
        raise SystemExit(
            f"\nEarth Engine access check failed for project '{project}':\n  {e}\n\n"
            "Fix: `earthengine authenticate --force` with the Google account that owns the project,\n"
            "make sure the Earth Engine API is enabled and the project is registered, then re-run.\n")
    print(f"  [GEE] ✓ Earth Engine OK (project={project})")


# ---------------------------------------------------------------------------
# Plan management
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Spatial grid helpers (for standalone spatial-attention data extraction)
# ---------------------------------------------------------------------------

def make_spatial_grid(bbox: Tuple[float, float, float, float],
                      grid_size: int = 64) -> List[dict]:
    """
    Create a grid_size × grid_size regular lat/lon point grid within bbox.

    Points are centered inside each cell and returned in row-major order
    (top-left → top-right, then next row down) so that reshaping the returned
    list to (grid_size, grid_size) exactly recovers the spatial layout.

    At 10 m Sentinel-2 resolution:
        grid_size=64  →  640 m × 640 m sub-tile  (~1–2 agricultural fields)
        Adjacent pixels are 10 m apart in real geography.

    Args:
        bbox       (lon0, lat0, lon1, lat1)
        grid_size  number of pixels per row and column (default 64)

    Returns:
        list of {"lat": float, "lon": float} dicts, length = grid_size²
        Row-major: index 0 = top-left, index grid_size-1 = top-right,
                   index grid_size = start of second row, etc.
    """
    lon0, lat0, lon1, lat1 = bbox
    dlon = (lon1 - lon0) / grid_size   # cell width  in degrees
    dlat = (lat1 - lat0) / grid_size   # cell height in degrees

    # Pixel centres: columns left → right, rows top → bottom
    lons = [lon0 + (c + 0.5) * dlon for c in range(grid_size)]
    lats = [lat1 - (r + 0.5) * dlat for r in range(grid_size)]   # top = high lat

    return [
        {"lat": float(lat), "lon": float(lon)}
        for lat in lats          # outer loop = rows (top → bottom)
        for lon in lons          # inner loop = cols (left → right)
    ]


def make_sub_tiles(tile_bbox: Tuple[float, float, float, float],
                   n_sub: int = 10) -> List[Tuple[int, int, Tuple]]:
    """
    Divide one large tile into n_sub × n_sub equal sub-tiles.

    A 0.06° Rajesh tile divided 10×10 gives 100 sub-tiles of 0.006° each.
    At 10 m resolution, 0.006° ≈ 640 m = 64 pixels → one shard per sub-tile.

    Args:
        tile_bbox  (lon0, lat0, lon1, lat1) of the parent tile
        n_sub      divisions per side (default 10 → 100 sub-tiles)

    Returns:
        list of (row, col, sub_bbox) tuples in row-major order.
        row=0 is the TOPMOST row (highest latitudes).
        col=0 is the leftmost column.
    """
    lon0, lat0, lon1, lat1 = tile_bbox
    dlon = (lon1 - lon0) / n_sub
    dlat = (lat1 - lat0) / n_sub

    sub_tiles = []
    for row in range(n_sub):         # row 0 = top (highest lat)
        for col in range(n_sub):     # col 0 = left (lowest lon)
            sub_bbox = (
                lon0 + col * dlon,                # sub-tile lon0
                lat1 - (row + 1) * dlat,          # sub-tile lat0 (south edge)
                lon0 + (col + 1) * dlon,          # sub-tile lon1
                lat1 - row * dlat,                # sub-tile lat1 (north edge)
            )
            sub_tiles.append((row, col, sub_bbox))
    return sub_tiles


# ---------------------------------------------------------------------------

def make_plan(cfg: ExtractConfig, region: dict, replan: bool = False) -> List[dict]:
    """
    Load or create the tile plan.
    If region has 'vector', uses district-based sampling via regions.py.
    Otherwise grids the bbox and picks n_tiles random tiles.
    """
    from gee.regions import load_districts, load_plan, plan_summary, plan_tiles, save_plan
    plan = None if replan else load_plan(cfg.out_dir)
    if plan is None:
        if "vector" in region:
            col = region.get("district_column", "district")
            gdf = load_districts(region["vector"], col, region.get("districts"))
            print(f"  [Plan] {len(gdf)} districts loaded from {region['vector']}")
            plan = plan_tiles(gdf, col,
                              region.get("tiles_per_district", 12), cfg.tile_deg,
                              region.get("min_tile_overlap", 0.6), cfg.seed)
        else:
            tiles = make_tiles(region["bbox"], cfg.tile_deg)
            random.Random(cfg.seed).shuffle(tiles)
            plan = [{"tile_id": tid, "district": "", "bbox": list(b), "sample_geom": None}
                    for tid, b in tiles[:cfg.n_tiles]]
        save_plan(plan, cfg.out_dir)
        print(f"  [Plan] plan saved to {Path(cfg.out_dir) / 'tile_plan.csv'}")
    else:
        print(f"  [Plan] re-using existing plan {Path(cfg.out_dir) / 'tile_plan.csv'}")
        print(f"         (use --replan to redraw)")
    print(plan_summary(plan))
    return plan


# ---------------------------------------------------------------------------
# Main drivers
# ---------------------------------------------------------------------------

def run_sampled(cfg: ExtractConfig, region: dict, replan: bool = False,
                limit: Optional[int] = None):
    """
    Main extraction entry point.
    Downloads cfg.n_tiles tiles x len(cfg.crop_years) crop years, in parallel.
    Resumable: tiles already on disk are skipped.
    """
    check_access(cfg.gee_project)
    plan = make_plan(cfg, region, replan)
    if limit:
        seen, picked = set(), []
        for p in plan:
            if p["district"] not in seen:
                picked.append(p)
                seen.add(p["district"])
            if len(picked) == limit:
                break
        plan = picked or plan[:limit]
    jobs = [
        dict(tile_id=p["tile_id"], bbox=p["bbox"], year=y,
             district=p["district"], sample_geom=p["sample_geom"])
        for p in plan for y in cfg.crop_years
    ]
    print(f"\n  {len(plan)} tiles x {len(cfg.crop_years)} crop years = {len(jobs)} jobs")
    _run(jobs, cfg)


def debug_one(cfg: ExtractConfig, region: dict):
    """
    Extract one planned tile with no threads and no retries.
    Full error tracebacks are visible — use this to debug GEE issues.
    """
    check_access(cfg.gee_project)
    plan = make_plan(cfg, region)
    p    = plan[0]
    y    = cfg.crop_years[0]
    print(f"\n  [debug] tile {p['tile_id']} ({p['district']}) crop year {y} ...")
    t0  = time.time()
    out = extract_tile(p["tile_id"], p["bbox"], y, cfg,
                       district=p["district"], sample_geom=p["sample_geom"])
    z   = np.load(out)
    print(f"  [debug] saved {out} in {time.time() - t0:.0f}s  keys={list(z.keys())}")
    if "x" in z:
        x = z["x"]
        print(f"  pixels={x.shape[0]}  timesteps={x.shape[1]}")
        print(f"  valid S1={np.isfinite(x[:,:,0]).mean():.2f}  "
              f"S2={np.isfinite(x[:,:,2]).mean():.2f}  "
              f"ERA5={np.isfinite(x[:,:,12]).mean():.2f}")
        print(f"  first dates: {z['dates'][:6].tolist()}")


def _run(jobs, cfg):
    log_path = Path(cfg.out_dir) / "extract_errors.log"
    done = failed = 0
    first_error_shown = False
    t0 = time.time()
    with ThreadPoolExecutor(cfg.workers) as pool:
        futs = {
            pool.submit(_retry, extract_tile,
                        j["tile_id"], j["bbox"], j["year"], cfg,
                        j.get("points"), j.get("tag", ""),
                        j.get("district", ""), j.get("sample_geom")): j
            for j in jobs
        }
        for f in as_completed(futs):
            j = futs[f]
            try:
                f.result()
                done += 1
            except Exception as e:
                failed += 1
                tb = traceback.format_exc()
                with open(log_path, "a") as fh:
                    fh.write(f"=== {j['tile_id']} cy{j['year']}\n{tb}\n")
                if not first_error_shown:
                    print(f"\nFIRST ERROR ({j['tile_id']} cy{j['year']}):\n{tb}")
                    first_error_shown = True
                msg = str(e)
                if any(w in msg for w in ("permission", "PERMISSION_DENIED",
                                          "not registered", "credentials")):
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise SystemExit("Stopping: Earth Engine permission problem (see error above).")
            n  = done + failed
            if n % 5 == 0 or n == len(jobs):
                el  = time.time() - t0
                eta = el / max(n, 1) * (len(jobs) - n)
                print(f"  {done} ok / {failed} failed / {len(jobs)}  "
                      f"elapsed {el / 60:.1f} min  eta {eta / 60:.1f} min")
    print(f"\n  finished: {done} ok, {failed} failed"
          + (f"  (details: {log_path})" if failed else ""))

#!/usr/bin/env python3
"""
inference.py - seamless per-pixel embeddings for districts of Andhra Pradesh (or any
polygon layer) for any whole-month window of 1-12 months, with the fine-tuned model.

    python3 inference.py

All parameters are in the CONFIG block below. Output is a folder of GeoTIFF tiles on one
global pixel grid, plus two index files (embeddings.vrt, quality.vrt) that let QGIS/GDAL
open all tiles as one layer without copying any data.

Why there are no tiling or grid artefacts
    * The encoder is strictly per pixel, so a seam can only come from a pixel's inputs
      depending on its tile. Here inputs depend on location and period only: per-pixel
      clearest Cloud Score+ observation in each 10-day period (with its own date), S1
      10-day medians, Dynamic World 10-day mode, bilinear ERA5-Land and SRTM.
    * Every run uses one global EPSG:4326 lattice (origin 0,0, ~10 m), so tiles of any
      district, period or run line up pixel for pixel; tile size is a compute setting only.
    * Missing data is never filled; it is hidden from the encoder, as in training.
    Run with SELF_TEST = True to re-verify (identical embeddings for three tile sizes).

Requirements:  pip install numpy torch rasterio geopandas shapely pyogrio earthengine-api
               earthengine authenticate      (once, with the account owning GEE_PROJECT)
"""
from __future__ import annotations

# =============================================================================== CONFIG
CONFIG = dict(
    # ---- area
    SHP_PATH="/home/jovyan/data/deployment/Embeddings_12102026/shape_file/Prabhani_Praneeth_Block.shp",   # district polygons (.shp/.gpkg/.geojson)
    DISTRICT_COLUMN="block_name",                        # column holding district names
    DISTRICTS=["Parbhani"],                               # list of names, or ["ALL"] for every district
    MASK_TO_DISTRICT=True,     # True: pixels outside the district(s) written as nodata
                               # False: full tiles (reusable by a neighbouring district run)

    # ---- period: whole months, 1..12
    START_MONTH="2025-07",     # YYYY-MM
    N_MONTHS=4,                # Jan..Apr 2026

    # ---- sensors: turn any off. Off = not downloaded and hidden from the model.
    ACTIVE_MODALITIES=dict(
        S1=True,               # Sentinel-1 VV/VH (radar; works through clouds)
        S2=True,               # Sentinel-2 10 bands (+ NDVI and observation dates derive from it)
        ERA5=True,             # ERA5-Land monthly precipitation + 2 m temperature
        SRTM=True,             # elevation + slope
        DYNAMIC_WORLD=False,    # land-cover labels (only used where S2 is clear)
    ),

    # ---- model / Earth Engine
    WEIGHTS="/home/jovyan/data/deployment/Embeddings_12102026/Weights/best.pt",
    GEE_PROJECT="mh-classification-embeddings",

    # ---- output
    OUTPUT_DIR="/home/jovyan/data/deployment/Embeddings_12102026",
    DTYPE="int16",             # int16 (default, ~5000 levels/band), float32, or int8 (posterises in GIS)
    WRITE_VRT=True,            # embeddings.vrt / quality.vrt indexes over all tiles

    # ---- compute
    TILE_PX=512,               # 512 px = 5.1 km. Compute setting only; never changes values
    WORKERS=6,                 # parallel Earth Engine downloads (lower to 2-4 if you see 429s)
    PREFETCH=2,                # downloaded tiles allowed to wait for the GPU (bounds RAM:
                               # peak ~ (WORKERS + PREFETCH) x 100 MB for 512 px, 4 months)
    DEVICE="auto",             # auto -> mps on Apple Silicon
    ATTENTION_BUDGET_GB=1.0,   # bounds the batch size (large MPS batches can silently give NaN)
    CS_THRESHOLD=0.6,          # Cloud Score+ clear threshold (as in training)

    # ---- run control
    DRY_RUN=False,             # True: plan only (tile count, output folder), no download
    LIMIT_TILES=0,             # >0: pilot on N tiles around the district centre
    SELF_TEST=False,           # True: offline check of seams / edge cases, then exit
)
# =============================================================================== end of CONFIG


import argparse
import calendar
import datetime as dt
import difflib
import hashlib
import json
import math
import os
import sys
import tempfile
import time
import traceback
from collections import OrderedDict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
CODE_VERSION = "infer-2"    # unchanged: memory fix does not alter values, existing tiles stay valid




# ============================================================================ bands / normalisation
BAND_GROUPS = OrderedDict([
    ("S1", [0, 1]), ("S2_RGB", [2, 3, 4]), ("S2_Red_Edge", [5, 6, 7]), ("S2_NIR_10m", [8]),
    ("S2_NIR_20m", [9]), ("S2_SWIR", [10, 11]), ("ERA5", [12, 13]), ("SRTM", [14, 15]), ("NDVI", [16]),
])
NUM_DW_CLASSES, DW_MISSING = 9, 9
BAND_MEAN = np.array([-11.20, -17.62, 1569.71, 1389.93, 1322.61, 1584.53, 2210.25, 2476.76, 2418.51,
                      2558.97, 1651.67, 1072.92, 0.068, 278.15, 1163.5, 6.3, 0.36], np.float32)
BAND_STD = np.array([4.50, 5.02, 874.37, 916.35, 930.45, 959.13, 1001.67, 992.52, 1007.36, 1026.64,
                     914.87, 823.01, 0.085, 14.5, 733.5, 7.1, 0.21], np.float32)

S2_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
SLOT_SUFFIXES = ["VV", "VH"] + S2_BANDS + ["TP", "T2M", "DW", "DOY"]
NS = len(SLOT_SUFFIXES)
STATIC_BANDS = ["ELEV", "SLOPE"]
INT16_MISSING = -32768
SCALE = {"VV": 100.0, "VH": 100.0, "TP": 10000.0, "T2M": 100.0, "DW": 1.0, "DOY": 1.0,
         "ELEV": 1.0, "SLOPE": 100.0, **{b: 1.0 for b in S2_BANDS}}
DEFAULT_RES_DEG = 1.0 / 11132.0
F_NO_OPT, F_NO_RADAR, F_NO_ERA5, F_FAILED, F_EMPTY = 1, 2, 4, 8, 16

# ============================================================================ encoder
MANUAL_ATTENTION = os.environ.get("AGRI_EMBED_MANUAL_ATTN", "0") == "1"


def sinusoid_table(n_pos: int, d: int, T: float = 1000.0) -> torch.Tensor:
    pos = np.arange(n_pos, dtype=np.float64)[:, None]
    hid = np.arange(d)[None, :]
    ang = pos / np.power(T, 2 * (hid // 2) / d)
    ang[:, 0::2] = np.sin(ang[:, 0::2])
    ang[:, 1::2] = np.cos(ang[:, 1::2])
    return torch.tensor(ang, dtype=torch.float32)


def month_encoding(months: torch.Tensor, d: int) -> torch.Tensor:
    theta = months.float() * (2 * math.pi / 12.0)
    s = torch.sin(theta).unsqueeze(-1).expand(*theta.shape, d // 2)
    c = torch.cos(theta).unsqueeze(-1).expand(*theta.shape, d // 2)
    return torch.cat([s, c], dim=-1)


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.num_heads, self.head_dim = num_heads, dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, key_keep=None):
        B, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        mask = key_keep[:, None, None, :] if key_keep is not None else None
        if MANUAL_ATTENTION:
            a = (q * self.head_dim ** -0.5) @ k.transpose(-2, -1)
            if mask is not None:
                a = a.masked_fill(~mask, float("-inf"))
            x = a.softmax(-1) @ v
        else:
            x = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class Mlp(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.fc1, self.act, self.fc2 = nn.Linear(d, h), nn.GELU(), nn.Linear(h, d)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1, self.attn = nn.LayerNorm(dim), Attention(dim, heads)
        self.norm2, self.mlp = nn.LayerNorm(dim), Mlp(dim, int(dim * mlp_ratio))

    def forward(self, x, key_keep=None):
        x = x + self.attn(self.norm1(x), key_keep)
        return x + self.mlp(self.norm2(x))


class Encoder(nn.Module):
    """Parameter names match the checkpoints ('encoder.' prefix stripped)."""

    def __init__(self, dim=128, depth=2, heads=8, max_sequence_length=36):
        super().__init__()
        self.embedding_size = dim
        self.band_group_to_idx = {g: i for i, g in enumerate(BAND_GROUPS)}
        self.band_group_to_idx["dynamic_world"] = len(BAND_GROUPS)
        self.eo_patch_embed = nn.ModuleDict({g: nn.Linear(len(i), dim) for g, i in BAND_GROUPS.items()})
        self.dw_embed = nn.Embedding(NUM_DW_CLASSES + 1, dim)
        self.latlon_embed = nn.Linear(3, dim)
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.max_sequence_length = max_sequence_length
        self.ch_dim = int(dim * 0.25)
        self.month_dim = int(dim * 0.25)
        self.pos_dim = dim - self.ch_dim - self.month_dim
        self.pos_embed = nn.Parameter(sinusoid_table(max_sequence_length, self.pos_dim)[None], requires_grad=False)
        self.month_embed = nn.Embedding(12, self.month_dim)       # kept for state-dict compatibility
        self.channel_embed = nn.Embedding(len(BAND_GROUPS) + 1, self.ch_dim)

    def forward(self, x, dw, latlons, months, band_mask):
        B, T, _ = x.shape
        hidden = band_mask.bool() | ~torch.isfinite(x)
        x = torch.where(hidden, torch.zeros_like(x), x)
        m_emb = month_encoding(months, self.month_dim)
        p_emb = self.pos_embed[:, :T, :].expand(B, T, -1)
        toks, keeps = [], []
        for g, idx in BAND_GROUPS.items():
            t = self.eo_patch_embed[g](x[:, :, idx])
            ch = self.channel_embed.weight[self.band_group_to_idx[g]].expand(B, T, -1)
            gh = hidden[:, :, idx].any(-1)
            if g == "SRTM":
                enc = torch.cat([torch.zeros_like(m_emb[:, :1]), ch[:, :1], torch.zeros_like(p_emb[:, :1])], -1)
                t, gh = t[:, :1], gh[:, :1]
            else:
                enc = torch.cat([m_emb, ch, p_emb], -1)
            toks.append(t + enc)
            keeps.append(~gh)
        ch = self.channel_embed.weight[self.band_group_to_idx["dynamic_world"]].expand(B, T, -1)
        toks.append(self.dw_embed(dw) + torch.cat([m_emb, ch, p_emb], -1))
        keeps.append(dw != DW_MISSING)
        r = latlons * math.pi / 180
        cart = torch.stack([torch.cos(r[:, 0]) * torch.cos(r[:, 1]), torch.cos(r[:, 0]) * torch.sin(r[:, 1]),
                            torch.sin(r[:, 0])], -1)
        tokens = torch.cat([self.latlon_embed(cart).unsqueeze(1)] + toks, 1)
        keep = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=x.device)] + keeps, 1)
        for blk in self.blocks:
            tokens = blk(tokens, keep)
        k = keep.unsqueeze(-1).to(tokens.dtype)
        return self.norm((tokens * k).sum(1) / k.sum(1).clamp_min(1.0))


def load_encoder(path: str, device: torch.device, min_seq: int) -> Encoder:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    msl = 36
    if isinstance(ck, dict) and "backbone" in ck:
        msl = int(ck.get("max_sequence_length", 36))
        ck = ck["backbone"]
    ck = ck.get("model", ck.get("state_dict", ck))
    sd = {k[len("encoder."):]: v for k, v in ck.items() if k.startswith("encoder.")}
    if not sd:
        raise ValueError(f"{path}: no encoder weights found")
    enc = Encoder(max_sequence_length=max(msl, min_seq, 36))
    stored_pos = sd.pop("pos_embed", None)
    if stored_pos is not None:                      # fixed sinusoid: check, then use the regenerated table
        ours = enc.pos_embed[0, : stored_pos.shape[1]]
        if (stored_pos[0] - ours).abs().max() > 1e-4:
            raise ValueError("checkpoint positional table is not the expected fixed sinusoid")
    missing, unexpected = enc.load_state_dict(sd, strict=False)
    missing = [m for m in missing if m != "pos_embed"]
    if missing or unexpected:
        raise RuntimeError(f"weights mismatch: missing={missing} unexpected={unexpected}")
    enc.eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    return enc.to(device)


# ============================================================================ periods / composites
def add_months(year: int, month: int, k: int):
    m = month - 1 + k
    return year + m // 12, m % 12 + 1


def plan_slots(start_year: int, start_month: int, n_months: int) -> List[Dict]:
    if not 1 <= n_months <= 12:
        raise ValueError("months must be 1..12 (the model handles at most 36 timesteps)")
    slots = []
    for k in range(n_months):
        y, m = add_months(start_year, start_month, k)
        last = calendar.monthrange(y, m)[1]
        for p, (a, b) in enumerate([(1, 10), (11, 20), (21, last)]):
            s, e = dt.date(y, m, a), dt.date(y, m, b) + dt.timedelta(days=1)
            slots.append(dict(t=len(slots), month_idx=k, year=y, month=m, pass_idx=p, start=s.isoformat(),
                              end=e.isoformat(), date=(s + (e - s) / 2).isoformat(), s2_index="dekad"))
    return slots


def band_names(n_slots: int) -> List[str]:
    return [f"t{t:02d}_{s}" for t in range(n_slots) for s in SLOT_SUFFIXES] + STATIC_BANDS


def build_stack(slots, cs_threshold=0.6, region=None, era5_bilinear=True, srtm_bilinear=True):
    """ee.Image with band_names(len(slots)), masked where missing (nothing filled)."""
    import ee
    p0, p1 = ee.Date(slots[0]["start"]), ee.Date(slots[-1]["end"])
    cs = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    s2 = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterDate(p0, p1)
    s1 = (ee.ImageCollection("COPERNICUS/S1_GRD").filterDate(p0.advance(-1, "day"), p1)
          .filter(ee.Filter.eq("instrumentMode", "IW")).filter(ee.Filter.eq("resolution_meters", 10))
          .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
          .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH")).select(["VV", "VH"]))
    dwc = ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1").filterDate(p0, p1).select("label")
    if region is not None:
        s2, s1, dwc = s2.filterBounds(region), s1.filterBounds(region), dwc.filterBounds(region)
    s2 = s2.linkCollection(cs, ["cs_cdf"])
    boxcar = ee.Kernel.square(radius=2, units="pixels", normalize=True)

    def prep(img):
        clear = img.select("cs_cdf").gte(cs_threshold)
        doy = ee.Image.constant(img.date().difference(p0, "day").floor()).toFloat().rename("DOY")
        return img.select(S2_BANDS).toFloat().addBands(doy).addBands(img.select("cs_cdf").rename("Q")).updateMask(clear)

    s2p = s2.map(prep)

    def empty(names):
        return ee.Image.constant([0] * len(names)).rename(names).toFloat().selfMask().updateMask(0)

    def s2_slot(a, b):
        col = s2p.filterDate(a, b)
        return ee.Image(ee.Algorithms.If(col.size().gt(0), col.qualityMosaic("Q").select(S2_BANDS + ["DOY"]),
                                         empty(S2_BANDS + ["DOY"])))

    def s1_slot(a, b):
        col = s1.filterDate(a, b)
        med = col.median()

        def sm(n):
            return ee.Image(10.0).pow(med.select(n).divide(10.0)).convolve(boxcar).log10().multiply(10.0).rename(n)

        return ee.Image(ee.Algorithms.If(col.size().gt(0), sm("VV").addBands(sm("VH")), empty(["VV", "VH"])))

    def dw_slot(a, b):
        col = dwc.filterDate(a, b)
        return ee.Image(ee.Algorithms.If(col.size().gt(0), col.mode().rename("DW").toFloat(), empty(["DW"])))

    era_cache = {}

    def era5(y, m):
        if (y, m) in era_cache:
            return era_cache[(y, m)]
        a, b = dt.date(y, m, 1), dt.date(*add_months(y, m, 1), 1)
        ndays = (b - a).days
        sel = ["total_precipitation_sum", "temperature_2m"]
        monthly = ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR").filterDate(a.isoformat(), b.isoformat()).select(sel)
        daily = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR").filterDate(a.isoformat(), b.isoformat()).select(sel)
        n = daily.size()
        from_daily = (daily.select(sel[0]).sum().multiply(ndays).divide(n).addBands(daily.select(sel[1]).mean()))
        img = ee.Image(ee.Algorithms.If(monthly.size().gt(0), monthly.first(),
                                        ee.Algorithms.If(n.gt(0), from_daily, empty(sel))))
        img = img.rename(["TP", "T2M"]).toFloat()
        era_cache[(y, m)] = img.resample("bilinear") if era5_bilinear else img
        return era_cache[(y, m)]

    parts = []
    for s in slots:
        pre, a, b = f"t{s['t']:02d}_", s["start"], s["end"]
        s2i = s2_slot(a, b)
        parts.append(ee.Image.cat([s1_slot(a, b), s2i.select(S2_BANDS), era5(s["year"], s["month"]), dw_slot(a, b),
                                   s2i.select("DOY")]).rename([pre + x for x in SLOT_SUFFIXES]))
    dem = ee.Image("USGS/SRTMGL1_003").select("elevation")
    srtm = dem.addBands(ee.Terrain.slope(dem)).toFloat().rename(STATIC_BANDS)
    parts.append(srtm.resample("bilinear") if srtm_bilinear else srtm)
    return ee.Image.cat(parts)


def encode_int16(image, bands):
    import ee
    scales = [SCALE[b.split("_", 1)[1] if b.startswith("t") and "_" in b else b] for b in bands]
    return (image.select(list(bands)).multiply(ee.Image.constant(scales)).round().clamp(-32767, 32767)
            .unmask(INT16_MISSING).toInt16().rename(list(bands)))


# ============================================================================ global grid
@dataclass(frozen=True)
class Tile:
    tx: int
    ty: int
    tile_px: int
    res: float

    @property
    def tid(self) -> str:
        return f"tx{self.tx:+06d}_ty{self.ty:+06d}"

    @property
    def col0(self):
        return self.tx * self.tile_px

    @property
    def row0(self):
        return self.ty * self.tile_px

    @property
    def bounds(self):
        r, p = self.res, self.tile_px
        return (self.col0 * r, self.row0 * r, (self.col0 + p) * r, (self.row0 + p) * r)

    @property
    def transform(self):
        from rasterio.transform import Affine
        return Affine(self.res, 0.0, self.bounds[0], 0.0, -self.res, self.bounds[3])

    def ee_grid(self):
        return {"dimensions": {"width": self.tile_px, "height": self.tile_px},
                "affineTransform": {"scaleX": self.res, "shearX": 0.0, "translateX": self.bounds[0],
                                    "shearY": 0.0, "scaleY": -self.res, "translateY": self.bounds[3]},
                "crsCode": "EPSG:4326"}

    def pixel_centers(self):
        p, r = self.tile_px, self.res
        lat = (self.row0 + p - np.arange(p) - 0.5) * r
        lon = (self.col0 + np.arange(p) + 0.5) * r
        la, lo = np.meshgrid(lat, lon, indexing="ij")
        return la.ravel(), lo.ravel()


def tiles_for_geometry(geom, tile_px, res):
    from shapely.geometry import box
    from shapely.prepared import prep
    lon0, lat0, lon1, lat1 = geom.bounds
    span = tile_px * res
    pg = prep(geom)
    out = []
    for tx in range(math.floor(lon0 / span), math.floor(lon1 / span) + 1):
        for ty in range(math.floor(lat0 / span), math.floor(lat1 / span) + 1):
            t = Tile(tx, ty, tile_px, res)
            if pg.intersects(box(*t.bounds)):
                out.append(t)
    return out


def aoi_mask(geom, tile):
    from rasterio.features import rasterize
    return rasterize([(geom, 1)], out_shape=(tile.tile_px, tile.tile_px), transform=tile.transform,
                     fill=0, all_touched=True, dtype="uint8").astype(bool)


# ============================================================================ fetching
FATAL = ("PERMISSION_DENIED", "credentials", "invalid_grant")


class EEFetcher:
    """Downloads only the bands of ACTIVE modalities; inactive bands are filled as missing,
    so the model never sees them (exactly like a sensor that had no data)."""

    def __init__(self, image, bands, tile_px, max_request_bytes=32_000_000, retries=6, active=None):
        self.all_bands = list(bands)
        self.bands = [b for b in self.all_bands if active is None or b in active]
        self.col = {b: i for i, b in enumerate(self.all_bands)}
        self.image, self.retries = image, retries
        self.chunk = max(1, min(max(1, len(self.bands)), max_request_bytes // (tile_px * tile_px * 2)))

    def n_requests(self):
        return -(-len(self.bands) // self.chunk)

    def __call__(self, tile: Tile) -> np.ndarray:
        import ee
        P = tile.tile_px
        out = np.full((P, P, len(self.all_bands)), INT16_MISSING, np.int16)
        for i in range(0, len(self.bands), self.chunk):
            sub = self.bands[i:i + self.chunk]
            for k in range(self.retries):
                try:
                    arr = ee.data.computePixels({"expression": encode_int16(self.image, sub),
                                                 "fileFormat": "NUMPY_NDARRAY", "grid": tile.ee_grid()})
                    for b in sub:
                        out[:, :, self.col[b]] = np.asarray(arr[b], np.int16)
                    break
                except Exception as e:
                    msg = str(e)
                    if any(f in msg for f in FATAL) or k == self.retries - 1:
                        raise
                    wait = min(300, 15 * 2 ** k)
                    print(f"   {tile.tid} bands {i}-{i + len(sub)}: retry {k + 1} in {wait}s ({msg[:90]})")
                    time.sleep(wait)
        return out.reshape(P * P, len(self.all_bands))


class FunctionFetcher:
    """Offline fetcher: band values are a deterministic function of global (row, col)."""

    def __init__(self, fn):
        self.fn = fn

    def __call__(self, tile: Tile):
        P = tile.tile_px
        R, C = np.meshgrid(tile.row0 + P - 1 - np.arange(P), tile.col0 + np.arange(P), indexing="ij")
        return self.fn(R.ravel(), C.ravel()).astype(np.int16)


# ============================================================================ decode + embed
def month_frac(d) -> np.ndarray:
    d = np.asarray(d, "datetime64[D]")
    m0 = d.astype("datetime64[M]")
    m1 = m0 + np.timedelta64(1, "M")
    return (m0.astype(int) % 12).astype(np.float32) + \
        (d - m0.astype("datetime64[D]")).astype(np.float32) / \
        (m1.astype("datetime64[D]") - m0.astype("datetime64[D]")).astype(np.float32)


class TileDecoder:
    """(N, n_bands) int16 -> x_raw (N,T,17) with NaN gaps, dw (N,T), months (N,T), quality (N,3)."""

    def __init__(self, slots):
        self.T = T = len(slots)
        self.p0 = np.datetime64(slots[0]["start"], "D")
        order = ["VV", "VH"] + S2_BANDS + ["TP", "T2M"]
        self.ch = np.zeros((T, 16), np.int64)
        self.sc = np.ones((T, 16), np.float32)
        for t in range(T):
            for c, n in enumerate(order):
                self.ch[t, c], self.sc[t, c] = t * NS + SLOT_SUFFIXES.index(n), SCALE[n]
            self.ch[t, 14], self.sc[t, 14] = NS * T, SCALE["ELEV"]
            self.ch[t, 15], self.sc[t, 15] = NS * T + 1, SCALE["SLOPE"]
        self.dw_col = np.array([t * NS + SLOT_SUFFIXES.index("DW") for t in range(T)])
        self.doy_col = np.array([t * NS + SLOT_SUFFIXES.index("DOY") for t in range(T)])
        self.s0 = np.array([(np.datetime64(s["start"], "D") - self.p0).astype(int) for s in slots])
        self.s1 = np.array([(np.datetime64(s["end"], "D") - self.p0).astype(int) for s in slots])
        self.mid = np.array([month_frac(np.datetime64(s["date"], "D")) for s in slots], np.float32)

    def __call__(self, A):
        n, T = A.shape[0], self.T
        raw = A[:, self.ch]
        x = np.empty((n, T, 17), np.float32)
        x[:, :, :16] = raw.astype(np.float32) / self.sc
        x[:, :, :16][raw == INT16_MISSING] = np.nan
        s2 = x[:, :, 2:12]
        s2_bad = np.isnan(s2).any(-1) | (s2 == 0).all(-1)
        x[:, :, 2:12][s2_bad] = np.nan
        b8, b4 = x[:, :, 8], x[:, :, 4]
        with np.errstate(invalid="ignore", divide="ignore"):
            x[:, :, 16] = np.clip((b8 - b4) / np.where((b8 + b4) == 0, 1e-6, b8 + b4), -1, 1)
        x[:, :, 16][s2_bad] = np.nan
        s1_bad = np.isnan(x[:, :, 0:2]).any(-1)
        x[:, :, 0:2][s1_bad] = np.nan
        e5_bad = np.isnan(x[:, :, 12:14]).any(-1)
        x[:, :, 12:14][e5_bad] = np.nan
        x[:, :, 14:16][np.isnan(x[:, :, 14:16]).any(-1)] = np.nan
        dw = A[:, self.dw_col].astype(np.int64)
        dw[(dw < 0) | (dw > 8) | s2_bad] = DW_MISSING
        doy = A[:, self.doy_col].astype(np.int64)
        ok = (doy != INT16_MISSING) & (doy >= self.s0) & (doy < self.s1) & ~s2_bad
        months = np.broadcast_to(self.mid, (n, T)).copy()
        if ok.any():
            months[ok] = month_frac(self.p0 + doy[ok].astype("timedelta64[D]"))
        n_opt, n_rad = (~s2_bad).sum(1), (~s1_bad).sum(1)
        flags = ((n_opt == 0) * F_NO_OPT | (n_rad == 0) * F_NO_RADAR | e5_bad.all(1) * F_NO_ERA5
                 | ((n_opt == 0) & (n_rad == 0)) * F_EMPTY).astype(np.uint8)
        return x, dw, months, np.stack([np.minimum(n_opt, 255), np.minimum(n_rad, 255), flags], 1).astype(np.uint8)


def auto_batch(T, budget_bytes=1.0e9):
    tok = 9 * T + 2
    return int(np.clip(budget_bytes // (8 * tok * tok * 16), 32, 8192))


class Embedder:
    def __init__(self, weights, slots, device, budget_bytes=1.0e9, chunk_px=65536):
        self.T, self.device, self.weights = len(slots), device, weights
        self.enc = load_encoder(weights, device, self.T)
        self._cpu = None
        self.dec = TileDecoder(slots)
        self.batch = auto_batch(self.T, budget_bytes)
        self.chunk_px = chunk_px

    @torch.inference_mode()
    def _run(self, enc, dev, xn, mask, dw, ll, mo, batch):
        out = []
        for i in range(0, len(xn), batch):
            j = i + batch
            out.append(enc(torch.from_numpy(xn[i:j]).to(dev), torch.from_numpy(dw[i:j]).to(dev),
                           torch.from_numpy(ll[i:j]).to(dev), torch.from_numpy(mo[i:j]).to(dev),
                           torch.from_numpy(mask[i:j]).to(dev)).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 128), np.float32)

    def embed_tile(self, A, lat, lon):
        N = A.shape[0]
        emb = np.full((N, 128), np.nan, np.float32)
        qual = np.zeros((N, 3), np.uint8)
        ll_all = np.stack([lat, lon], 1).astype(np.float32)
        for i in range(0, N, self.chunk_px):
            j = min(N, i + self.chunk_px)
            x, dw, mo, q = self.dec(A[i:j])
            xn = ((x - BAND_MEAN) / BAND_STD).astype(np.float32)
            mask = np.isnan(xn).astype(np.float32)
            xn = np.nan_to_num(xn, nan=0.0)
            ll = ll_all[i:j]
            e = self._run(self.enc, self.device, xn, mask, dw, ll, mo, self.batch)
            bad = ~np.isfinite(e).all(1)
            if bad.any():            # large MPS batches can silently return NaN: redo those rows on CPU
                if self._cpu is None:
                    self._cpu = load_encoder(self.weights, torch.device("cpu"), self.T)
                e[bad] = self._run(self._cpu, torch.device("cpu"), xn[bad], mask[bad], dw[bad], ll[bad], mo[bad], 256)
                still = ~np.isfinite(e).all(1)
                e[still] = np.nan
                q[still, 2] |= F_FAILED
            nrm = np.linalg.norm(e, axis=1, keepdims=True)
            emb[i:j] = e / np.where(nrm > 0, nrm, 1)
            qual[i:j] = q
        return emb, qual


# ============================================================================ writing / mosaics
EMB_NODATA = {"int8": -128, "int16": -32768, "float32": float("nan")}
QSCALE = {"int8": 127.0, "int16": 32767.0}
# int8 gives only ~20 display levels per band for these embeddings (per-band std ~0.04), which
# looks posterised in GIS; int16 keeps ~5000 levels at half the size of float32.


def _profile(w, h, count, dtype, transform, nodata):
    return dict(driver="GTiff", width=w, height=h, count=count, dtype=dtype, crs="EPSG:4326", transform=transform,
                nodata=nodata, tiled=True, blockxsize=256, blockysize=256, compress="deflate", BIGTIFF="IF_SAFER",
                interleave="pixel")


def encode_emb(emb, dtype):
    if dtype == "float32":
        return emb.astype(np.float32)
    s = QSCALE[dtype]
    q = np.round(np.nan_to_num(emb, nan=0.0) * s).clip(-s, s).astype(dtype)
    q[~np.isfinite(emb).all(-1)] = EMB_NODATA[dtype]
    return q


def decode_emb(arr, dtype):
    """Read helper: stored array (..., 128) -> float32 embeddings, NaN = nodata."""
    if dtype == "float32":
        return arr.astype(np.float32)
    out = arr.astype(np.float32) / QSCALE[dtype]
    out[(arr == EMB_NODATA[dtype]).all(-1)] = np.nan
    return out


def write_tile(pe: Path, pq: Path, tile: Tile, emb, qual, dtype, tags):
    import rasterio
    P = tile.tile_px
    for path, arr, dt_, nod in ((pe, encode_emb(emb, dtype).reshape(P, P, -1).transpose(2, 0, 1), dtype,
                                 EMB_NODATA[dtype]),
                                (pq, qual.reshape(P, P, -1).transpose(2, 0, 1), "uint8", None)):
        tmp = path.with_suffix(".tmp.tif")
        with rasterio.open(tmp, "w", **_profile(P, P, arr.shape[0], dt_, tile.transform, nod)) as d:
            d.write(arr)
            d.update_tags(**tags)
            if dt_ in QSCALE:
                d.scales = [1.0 / QSCALE[dt_]] * arr.shape[0]
        os.replace(tmp, path)          # atomic: a tile either exists complete or not at all


def mosaic(geom, tiles, tile_dir: Path, out_e: Path, out_q: Path, dtype, tags):
    import rasterio
    from rasterio.transform import Affine
    res, P = tiles[0].res, tiles[0].tile_px
    lon0, lat0, lon1, lat1 = geom.bounds
    c0, c1 = math.floor(lon0 / res), math.ceil(lon1 / res)
    r0, rtop = math.floor(lat0 / res), math.ceil(lat1 / res)
    W, H = c1 - c0, rtop - r0
    tf = Affine(res, 0.0, c0 * res, 0.0, -res, rtop * res)
    st = {"tiles": 0, "missing_tiles": 0, "pixels_in_aoi": 0}
    out_e.parent.mkdir(parents=True, exist_ok=True)
    te, tq = out_e.with_suffix(".tmp.tif"), out_q.with_suffix(".tmp.tif")
    with rasterio.open(te, "w", **_profile(W, H, 128, dtype, tf, EMB_NODATA[dtype])) as de, \
            rasterio.open(tq, "w", **_profile(W, H, 3, "uint8", tf, 0)) as dq:
        de.update_tags(**tags)
        if dtype in QSCALE:
            de.scales = [1.0 / QSCALE[dtype]] * 128
        for t in tiles:
            pe, pq = tile_dir / f"{t.tid}.tif", tile_dir / f"{t.tid}_q.tif"
            if not pe.exists():
                st["missing_tiles"] += 1
                continue
            co, ro = t.col0 - c0, rtop - (t.row0 + P)          # tile offset in output pixels (integers)
            ca, cb, ra, rb = max(0, co), min(W, co + P), max(0, ro), min(H, ro + P)
            if ca >= cb or ra >= rb:
                continue
            sl = (slice(ra - ro, rb - ro), slice(ca - co, cb - co))
            m = aoi_mask(geom, t)[sl]
            with rasterio.open(pe) as s:
                e = s.read()[:, sl[0], sl[1]]
            with rasterio.open(pq) as s:
                q = s.read()[:, sl[0], sl[1]]
            e = np.where(m[None], e, EMB_NODATA[dtype]).astype(e.dtype)
            win = rasterio.windows.Window(ca, ra, cb - ca, rb - ra)
            de.write(e, window=win)
            dq.write(np.where(m[None], q, 0).astype(np.uint8), window=win)
            st["tiles"] += 1
            st["pixels_in_aoi"] += int(m.sum())
    os.replace(te, out_e)
    os.replace(tq, out_q)
    return st

# ============================================================================ modalities
MODALITY_SUFFIXES = {
    "S1": ["VV", "VH"],
    "S2": S2_BANDS + ["DOY"],
    "ERA5": ["TP", "T2M"],
    "DYNAMIC_WORLD": ["DW"],
    "SRTM": ["ELEV", "SLOPE"],
}


def active_band_set(all_bands, mods: Dict[str, bool]) -> set:
    unknown = set(mods) - set(MODALITY_SUFFIXES)
    if unknown:
        sys.exit(f"unknown modality names {sorted(unknown)}; use {sorted(MODALITY_SUFFIXES)}")
    on = {s for m, ok in mods.items() if ok for s in MODALITY_SUFFIXES[m]}
    return {b for b in all_bands if (b.split("_", 1)[1] if b.startswith("t") and "_" in b else b) in on}


# ============================================================================ orchestration
def load_aois(shp, column, names):
    import geopandas as gpd
    if not Path(shp).exists():
        sys.exit(f"SHP_PATH not found: {shp}")
    gdf = gpd.read_file(shp)
    gdf = gdf.set_crs("EPSG:4326", allow_override=True) if gdf.crs is None else gdf.to_crs("EPSG:4326")
    if column not in gdf.columns:
        sys.exit(f"DISTRICT_COLUMN '{column}' not in {shp}; available: {list(gdf.columns)}")
    # gdf[column] = gdf[column].astype(str).str.strip()
    # gdf["geometry"] = gdf.geometry.buffer(0)
    gdf = gdf[gdf[column].notna() & gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    gdf[column] = gdf[column].astype(str).str.strip()
    gdf = gdf[gdf[column] != ""].copy()
    gdf["geometry"] = gdf.geometry.buffer(0)
    
    all_names = sorted(gdf[column].unique())
    if [n.upper() for n in names] == ["ALL"]:
        wanted = all_names
    else:
        norm = {" ".join(n.lower().split()): n for n in all_names}
        wanted = []
        for n in names:
            k = " ".join(n.lower().split())
            if k not in norm:
                sys.exit(f"district '{n}' not found. Closest: {difflib.get_close_matches(n, all_names, 3, 0.5)}")
            wanted.append(norm[k])
    aois = {}
    for n in wanted:
        g = gdf[gdf[column] == n].geometry.union_all()
        if g.is_empty:
            sys.exit(f"district '{n}' has an empty geometry")
        aois[n] = g
    return aois


def plan_period(start: str, months: int):
    try:
        y, m = (int(v) for v in str(start).split("-")[:2])
        if not 1 <= m <= 12:
            raise ValueError
    except ValueError:
        sys.exit(f"START_MONTH must look like YYYY-MM, got '{start}'")
    try:
        slots = plan_slots(y, m, int(months))
    except ValueError as e:
        sys.exit(str(e))
    end = dt.date.fromisoformat(slots[-1]["end"])
    today = dt.date.today()
    if end > today - dt.timedelta(days=5):
        sys.exit(f"period ends {end} but imagery is only complete up to about {today - dt.timedelta(days=5)}")
    if (today - end).days < 75:
        print("NOTE: recent months: ERA5 monthly may be unpublished; daily ERA5 is used automatically.")
    return slots


def file_digest(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def run_key(c, slots, wd, aoi_names):
    key = dict(code=CODE_VERSION, weights=wd, start=slots[0]["start"], end=slots[-1]["end"], cs=c["CS_THRESHOLD"],
               res=DEFAULT_RES_DEG, tile_px=c["TILE_PX"], dtype=c["DTYPE"],
               modalities={k: bool(v) for k, v in sorted(c["ACTIVE_MODALITIES"].items())},
               masked_to=sorted(aoi_names) if c["MASK_TO_DISTRICT"] else None)
    h = hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:10]
    off = [k for k, v in c["ACTIVE_MODALITIES"].items() if not v]
    tag = ("_no-" + "-".join(o.lower() for o in off)) if off else ""
    return f"{slots[0]['start'][:7]}_{len(slots) // 3}m{tag}_{h}", key


def _release_device_memory(dev):
    gc.collect()
    try:
        if dev.type == "mps":
            torch.mps.empty_cache()
        elif dev.type == "cuda":
            torch.cuda.empty_cache()
    except Exception:
        pass


def _wait_for_memory(dev, min_free_mb: int = 500, poll_s: float = 15.0, max_wait_s: float = 300.0):
    """Block until at least min_free_mb of device memory is free, or max_wait_s elapses."""
    waited = 0.0
    while waited < max_wait_s:
        try:
            if dev.type == "cuda":
                free_bytes, _ = torch.cuda.mem_get_info(dev)
                free_mb = free_bytes / 2 ** 20
            else:
                import psutil
                free_mb = psutil.virtual_memory().available / 2 ** 20
        except Exception:
            return   # can't measure — just proceed
        if free_mb >= min_free_mb:
            return
        _release_device_memory(dev)
        print(f"  [OOM-wait] free={free_mb:.0f} MB < {min_free_mb} MB needed; "
              f"retrying in {poll_s:.0f}s  (waited {waited:.0f}/{max_wait_s:.0f}s)")
        time.sleep(poll_s)
        waited += poll_s
    print(f"  [OOM-wait] gave up after {max_wait_s:.0f}s; proceeding anyway")


def _embed_with_retry(embedder, A, lat, lon, max_retries: int = 5):
    """Run embedder.embed_tile; on OOM wait for memory to recover and retry.

    Only non-OOM errors (or OOM after all retries) are re-raised so the tile
    ends up in the failed list — OOM alone never silently discards a tile.
    """
    for attempt in range(max_retries):
        try:
            return embedder.embed_tile(A, lat, lon)
        except Exception as exc:
            msg = str(exc).lower()
            is_oom = (
                "out of memory" in msg
                or "cuda out of memory" in msg
                or "mps backend out of memory" in msg
                or type(exc).__name__ == "OutOfMemoryError"
            )
            if is_oom and attempt < max_retries - 1:
                print(f"  [OOM] embed attempt {attempt + 1}/{max_retries} — waiting for memory...")
                _release_device_memory(embedder.device)
                _wait_for_memory(embedder.device)
            else:
                raise


def run_pass(tiles, fetcher, embedder, tile_dir, tags, dtype, workers, union, mask_aoi, prefetch=2):
    """Bounded pipeline. At most workers + prefetch tiles exist in memory at once.

    The old version submitted every tile up front and kept every finished future in a dict,
    so each downloaded tile (~100 MB) stayed in RAM until the whole run ended, and downloads
    outpacing the GPU queued even more. Here a finished tile is dropped as soon as it is
    written, and a new download starts only when a slot frees up.
    """
    failed, t0, done = [], time.time(), 0
    pending = iter(tiles)
    live = {}
    cap = max(1, workers + prefetch)

    def top_up(pool):
        while len(live) < cap:
            t = next(pending, None)
            if t is None:
                return
            live[pool.submit(fetcher, t)] = t

    with open(tile_dir.parent / "errors.log", "a") as log, ThreadPoolExecutor(workers) as pool:
        top_up(pool)
        while live:
            finished, _ = wait(list(live), return_when=FIRST_COMPLETED)
            for f in finished:
                t = live.pop(f)                       # drop the future: its array can now be freed
                try:
                    A = f.result()
                    lat, lon = t.pixel_centers()
                    emb, qual = _embed_with_retry(embedder, A, lat, lon)
                    del A
                    if mask_aoi:
                        inside = aoi_mask(union, t).ravel()
                        emb[~inside] = np.nan
                        qual[~inside] = 0
                    write_tile(tile_dir / f"{t.tid}.tif", tile_dir / f"{t.tid}_q.tif", t, emb, qual, dtype, tags)
                    del emb, qual
                    done += 1
                except Exception:
                    failed.append(t)
                    log.write(f"=== {t.tid}\n{traceback.format_exc()}\n")
                    log.flush()
                    print(f"  FAILED {t.tid}: {traceback.format_exc().strip().splitlines()[-1][:120]}")
                finally:
                    f._result = None                  # belt and braces: no lingering reference
                    del f
                n = done + len(failed)
                if n % 10 == 0:
                    _release_device_memory(embedder.device)
                if n % 5 == 0 or n == len(tiles):
                    el = time.time() - t0
                    print(f"  {done} ok / {len(failed)} failed / {len(tiles)}  {el / 60:.1f} min, "
                          f"eta {el / max(n, 1) * (len(tiles) - n) / 60:.1f} min  | RSS {_rss_mb():.0f} MB")
            top_up(pool)
    _release_device_memory(embedder.device)
    return failed


def _rss_mb():
    """Current resident memory of this process in MB (Linux and macOS)."""
    try:
        with open("/proc/self/statm") as fh:
            return int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20
    except Exception:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 2**20 if sys.platform == "darwin" else r / 1024


GDAL_TYPE = {"int16": "Int16", "int8": "Int8", "float32": "Float32", "uint8": "Byte"}


def write_vrt(path: Path, tiles: List[Tile], tile_dir: Path, suffix: str, count: int, dtype: str, nodata, scale):
    """Index over existing tiles: pure XML, no pixel data copied. Tiles are on one grid, so each
    tile maps to an integer pixel offset (no resampling)."""
    done = [t for t in tiles if (tile_dir / f"{t.tid}{suffix}.tif").exists()]
    if not done:
        return 0
    P, res = done[0].tile_px, done[0].res
    c0 = min(t.col0 for t in done)
    rtop = max(t.row0 + P for t in done)
    W = max(t.col0 + P for t in done) - c0
    H = rtop - min(t.row0 for t in done)
    out = [f'<VRTDataset rasterXSize="{W}" rasterYSize="{H}">',
           '  <SRS>EPSG:4326</SRS>',
           f'  <GeoTransform>{c0 * res!r}, {res!r}, 0.0, {rtop * res!r}, 0.0, {-res!r}</GeoTransform>']
    rel = os.path.relpath(tile_dir, path.parent)
    for b in range(1, count + 1):
        out.append(f'  <VRTRasterBand dataType="{GDAL_TYPE[dtype]}" band="{b}">')
        if nodata is not None:
            out.append(f'    <NoDataValue>{"nan" if isinstance(nodata, float) and np.isnan(nodata) else nodata}</NoDataValue>')
        if scale is not None:
            out.append(f'    <Offset>0</Offset><Scale>{scale!r}</Scale>')
        for t in done:
            xo, yo = t.col0 - c0, rtop - (t.row0 + P)
            out.append(f'    <SimpleSource><SourceFilename relativeToVRT="1">{rel}/{t.tid}{suffix}.tif</SourceFilename>'
                       f'<SourceBand>{b}</SourceBand><SrcRect xOff="0" yOff="0" xSize="{P}" ySize="{P}"/>'
                       f'<DstRect xOff="{xo}" yOff="{yo}" xSize="{P}" ySize="{P}"/></SimpleSource>')
        out.append('  </VRTRasterBand>')
    out.append('</VRTDataset>')
    path.write_text("\n".join(out))
    return len(done)


def report_quality(tiles: List[Tile], tile_dir: Path):
    """Streams over quality tiles (constant memory) instead of concatenating all pixels."""
    import rasterio
    n_in, counts, hist = 0, {b: 0 for b in (F_NO_OPT, F_NO_RADAR, F_NO_ERA5, F_EMPTY, F_FAILED)}, np.zeros(256, np.int64)
    for t in tiles:
        p = tile_dir / f"{t.tid}_q.tif"
        if not p.exists():
            continue
        with rasterio.open(p) as s:
            q = s.read()
        inside = (q[0] > 0) | (q[2] > 0)
        fl = q[2][inside]
        n_in += fl.size
        for b in counts:
            counts[b] += int(((fl & b) > 0).sum())
        hist += np.bincount(q[0][inside], minlength=256)
    if n_in == 0:
        return
    pct = lambda b: 100.0 * counts[b] / n_in
    med = int(np.searchsorted(np.cumsum(hist), n_in / 2))
    print(f"quality: no optical {pct(F_NO_OPT):.1f}% | no radar {pct(F_NO_RADAR):.1f}% | no ERA5 {pct(F_NO_ERA5):.1f}% "
          f"| S2+S1 both missing {pct(F_EMPTY):.2f}% | failed {pct(F_FAILED):.3f}% | "
          f"median clear optical passes {med}")


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run(c: dict):
    mods = c["ACTIVE_MODALITIES"]
    if c["DTYPE"] not in ("int16", "int8", "float32"):
        sys.exit("DTYPE must be int16, int8 or float32")
    if not 64 <= int(c["TILE_PX"]) <= 2048:
        sys.exit("TILE_PX must be 64..2048")
    if not (mods.get("S1") or mods.get("S2")):
        sys.exit("At least one of S1 / S2 must be active; with neither, embeddings describe only place and terrain.")
    if mods.get("DYNAMIC_WORLD") and not mods.get("S2"):
        print("NOTE: Dynamic World is only used where S2 is clear, so with S2 off it is effectively off too.")
    if not Path(c["WEIGHTS"]).exists():
        sys.exit(f"WEIGHTS not found: {c['WEIGHTS']}")
    slots = plan_period(c["START_MONTH"], c["N_MONTHS"])
    aois = load_aois(c["SHP_PATH"], c["DISTRICT_COLUMN"], list(c["DISTRICTS"]))
    wd = file_digest(c["WEIGHTS"])
    load_encoder(c["WEIGHTS"], torch.device("cpu"), len(slots))            # fail early on bad weights
    name, key = run_key(c, slots, wd, list(aois))
    root = Path(c["OUTPUT_DIR"]) / name
    tile_dir = root / "tiles"
    tile_dir.mkdir(parents=True, exist_ok=True)
    from shapely.ops import unary_union
    union = unary_union(list(aois.values()))
    tiles = tiles_for_geometry(union, int(c["TILE_PX"]), DEFAULT_RES_DEG)
    todo = [t for t in tiles if not (tile_dir / f"{t.tid}.tif").exists()]
    n_done = len(tiles) - len(todo)
    if c["LIMIT_TILES"]:
        ctr = union.representative_point()
        todo.sort(key=lambda t: ((t.bounds[0] + t.bounds[2]) / 2 - ctr.x) ** 2 + ((t.bounds[1] + t.bounds[3]) / 2 - ctr.y) ** 2)
        todo = todo[: int(c["LIMIT_TILES"])]
    bands = band_names(len(slots))
    active = active_band_set(bands, mods)
    print(f"period {slots[0]['start']} .. {slots[-1]['end']} ({len(slots)} timesteps)")
    print(f"districts: {list(aois)} | active: {[k for k, v in mods.items() if v]} | off: {[k for k, v in mods.items() if not v]}")
    print(f"tiles: {len(tiles)} total, {n_done} done, {len(todo)} to process | tile {c['TILE_PX']}px "
          f"({c['TILE_PX'] * DEFAULT_RES_DEG * 111.32:.1f} km) | {len(active)} bands downloaded per tile")
    print(f"output: {root}")
    tags = {"period_start": slots[0]["start"], "period_end": slots[-1]["end"], "timesteps": str(len(slots)),
            "weights": Path(c["WEIGHTS"]).name, "weights_sha1": wd, "encoding": c["DTYPE"],
            "int_scale": (f"value/{int(QSCALE[c['DTYPE']])}, nodata {EMB_NODATA[c['DTYPE']]}" if c["DTYPE"] in QSCALE else "none"),
            "grid_res_deg": repr(DEFAULT_RES_DEG), "active_modalities": ",".join(k for k, v in mods.items() if v),
            "compositing": "per-pixel 10-day clearest observation (Cloud Score+)"}
    (root / "manifest.json").write_text(json.dumps({"key": key, "slots": slots, "aois": list(aois),
                                                    "tiles": len(tiles), "config": c}, indent=1, default=str))
    if c["DRY_RUN"]:
        return

    if todo:
        import ee
        try:
            ee.Initialize(project=c["GEE_PROJECT"], opt_url="https://earthengine-highvolume.googleapis.com")
            ee.Number(1).getInfo()
        except Exception as e:
            sys.exit(f"Earth Engine access failed ({e}). Run `earthengine authenticate --force` with the "
                     f"account that owns project '{c['GEE_PROJECT']}'.")
        lon0, lat0 = min(t.bounds[0] for t in todo), min(t.bounds[1] for t in todo)
        lon1, lat1 = max(t.bounds[2] for t in todo), max(t.bounds[3] for t in todo)
        region = ee.Geometry.Rectangle([lon0 - 0.05, lat0 - 0.05, lon1 + 0.05, lat1 + 0.05], None, False)
        image = build_stack(slots, c["CS_THRESHOLD"], region, True, True)
        fetcher = EEFetcher(image, bands, int(c["TILE_PX"]), active=active)
        embedder = Embedder(c["WEIGHTS"], slots, pick_device(c["DEVICE"]),
                            budget_bytes=float(c["ATTENTION_BUDGET_GB"]) * 1e9)
        print(f"device={embedder.device} batch={embedder.batch} requests/tile={fetcher.n_requests()} workers={c['WORKERS']}")
        failed = run_pass(todo, fetcher, embedder, tile_dir, tags, c["DTYPE"], int(c["WORKERS"]), union,
                          c["MASK_TO_DISTRICT"], int(c.get("PREFETCH", 2)))
        if failed:
            print(f"\nretrying {len(failed)} failed tiles once more")
            failed = run_pass(failed, fetcher, embedder, tile_dir, tags, c["DTYPE"], 1, union, c["MASK_TO_DISTRICT"], 1)
        if failed:
            print(f"{len(failed)} tiles still failed (see {root / 'errors.log'}); run again to retry them.")

    finished = sum((tile_dir / f"{t.tid}.tif").exists() for t in tiles)
    print(f"tiles finished: {finished} of {len(tiles)}" + ("" if finished == len(tiles) else "  (run again to continue)"))
    if c["WRITE_VRT"]:
        dq = c["DTYPE"]
        write_vrt(root / "embeddings.vrt", tiles, tile_dir, "", 128, dq, EMB_NODATA[dq],
                  (1.0 / QSCALE[dq]) if dq in QSCALE else None)
        write_vrt(root / "quality.vrt", tiles, tile_dir, "_q", 3, "uint8", None, None)
        print(f"index files: {root / 'embeddings.vrt'} , {root / 'quality.vrt'}  (open in QGIS)")
    report_quality(tiles, tile_dir)


# ============================================================================ self-test (offline)
def self_test(weights):
    """Seamlessness + edge cases with the real embed/write/mosaic code and synthetic inputs."""
    import rasterio
    from shapely.geometry import Polygon
    slots = plan_slots(2025, 7, 3)
    T, nb = len(slots), len(band_names(len(slots)))

    def synth(R, C):
        rp = (np.sin(R * 0.37) + np.cos(C * 0.23)).astype(np.float32)
        out = np.empty((len(R), nb), np.int16)
        for t, s in enumerate(slots):
            b = t * NS
            cloud = (np.sin(R / 17.0 + t) * np.cos(C / 13.0 - t)) > 0.35          # blobs crossing tile borders
            gap = ((R + 3 * C + 11 * t) % 97) < 6
            vv = (-1200 + 300 * rp + 20 * t).astype(np.int16)
            out[:, b], out[:, b + 1] = np.where(gap, INT16_MISSING, vv), np.where(gap, INT16_MISSING, vv - 700)
            for k in range(10):
                out[:, b + 2 + k] = np.where(cloud, INT16_MISSING, (1200 + 400 * rp + 90 * k + 15 * t).astype(np.int16))
            out[:, b + 12], out[:, b + 13] = 1500 + t, 30000 + 10 * t
            out[:, b + 14] = np.where(cloud, INT16_MISSING, (R + C) % 9)
            st = (np.datetime64(s["start"]) - np.datetime64(slots[0]["start"])).astype(int)
            out[:, b + 15] = np.where(cloud, INT16_MISSING, st + (R * 7 + C) % 9)
        out[:, -2], out[:, -1] = (50 + R % 40).astype(np.int16), (200 + C % 50).astype(np.int16)
        e = (R % 53 == 0) & (C % 47 == 0)
        out[e, :-2] = INT16_MISSING                                             # terrain/location only
        ro, ne, wd_ = (R % 53 == 1) & (C % 47 == 1), (R % 53 == 2) & (C % 47 == 2), (R % 53 == 3) & (C % 47 == 3)
        for t in range(T):
            b = t * NS
            out[ro, b + 2:b + 12], out[ro, b + 15] = INT16_MISSING, INT16_MISSING   # radar only
            out[ne, b + 12:b + 14] = INT16_MISSING                                  # no ERA5
            out[wd_, b + 14], out[wd_, b + 15], out[wd_, b + 2:b + 12] = 77, 5000, 0  # invalid DW/DOY, zero S2
        return out

    geom = Polygon([(80.0003, 14.4007), (80.0088, 14.4009), (80.0095, 14.4061), (80.0048, 14.4076), (80.0006, 14.4049)])
    work = Path(tempfile.mkdtemp())
    emb = Embedder(weights, slots, torch.device("cpu"))
    res = {}
    try:
        for p, dtype in ((24, "float32"), (32, "float32"), (50, "float32"), (32, "int8"), (32, "int16")):
            tiles = tiles_for_geometry(geom, p, DEFAULT_RES_DEG)
            td = work / f"t{p}{dtype}"
            td.mkdir()
            for t in tiles:
                lat, lon = t.pixel_centers()
                e, q = emb.embed_tile(FunctionFetcher(synth)(t), lat, lon)
                write_tile(td / f"{t.tid}.tif", td / f"{t.tid}_q.tif", t, e, q, dtype, {})
            oe, oq = work / f"m{p}{dtype}.tif", work / f"q{p}{dtype}.tif"
            mosaic(geom, tiles, td, oe, oq, dtype, {})
            with rasterio.open(oe) as s:
                E, tf = decode_emb(s.read().transpose(1, 2, 0), dtype), s.transform
            with rasterio.open(oq) as s:
                Q = s.read()
            res[(p, dtype)] = (E, Q, tf, len(tiles))
        E0, Q0, tf0, n0 = res[(24, "float32")]
        ok = True
        for p in (32, 50):
            E, Q, tf, n = res[(p, "float32")]
            d = float(np.nanmax(np.abs(E - E0)))
            same = tf == tf0 and (np.isnan(E).all(-1) == np.isnan(E0).all(-1)).all() and (Q == Q0).all()
            print(f"[tile-size invariance] {p}px ({n} tiles) vs 24px ({n0} tiles): max |diff| = {d:.2e}, "
                  f"grid+footprint+quality identical = {same}")
            ok &= d < 1e-5 and same
        inside = Q0.sum(0) > 0
        fl = Q0[2]
        fin = bool(np.isfinite(E0[inside]).all())
        print(f"[edge cases] no-optical px={int(((fl & F_NO_OPT) > 0).sum())}, terrain-only px="
              f"{int(((fl & F_EMPTY) > 0).sum())}, no-ERA5 px={int(((fl & F_NO_ERA5) > 0).sum())}, "
              f"failed={int(((fl & F_FAILED) > 0).sum())}, all embeddings finite = {fin}")
        ok &= fin and ((fl & F_EMPTY) > 0).any() and ((fl & F_NO_ERA5) > 0).any()
        E32 = res[(32, "float32")][0]
        for dt_ in ("int16", "int8"):
            Eq = res[(32, dt_)][0]
            cos = (np.nan_to_num(Eq) * np.nan_to_num(E32)).sum(-1)[inside] / (
                np.linalg.norm(np.nan_to_num(Eq), axis=-1)[inside] * np.linalg.norm(np.nan_to_num(E32), axis=-1)[inside])
            err = float(np.nanmax(np.abs(Eq - E32)))
            print(f"[{dt_} storage] cosine to float32 min {cos.min():.6f}, max per-value error {err:.1e}")
            ok &= cos.min() > 0.999
        print("SELF-TEST PASSED" if ok else "SELF-TEST FAILED")
        return ok
    finally:
        import shutil
        shutil.rmtree(work)


# ============================================================================ entry point
if __name__ == "__main__":
    if CONFIG["SELF_TEST"]:
        sys.exit(0 if self_test(CONFIG["WEIGHTS"]) else 1)
    run(CONFIG)

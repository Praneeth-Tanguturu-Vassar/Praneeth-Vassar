"""
vge2_core.py
============
Model and preprocessing core of the seasonal embedding model (VGE-2), shared by the
SDP pipeline. Everything here is taken from the reference GEE inference script
(crop_classification_updated_scripts/inference.py) so that local-disk inference
applies exactly the same decoding, normalisation, masking and encoder as the GEE path.
Changes from the reference, none of which alter values:
  * Block/Encoder accept the MLP width, which load_encoder reads from the checkpoint,
    so annual (VGE-1) checkpoints with a different MLP width also load.
  * Embedder accepts an already-loaded encoder as well as a weights path.
  * load_encoder accepts the 'backbone', 'model' and 'state_dict' checkpoint layouts.
Do not edit BAND_MEAN / BAND_STD, the month encoding or TileDecoder: they define the
input distribution the weights were trained on.
"""
from __future__ import annotations

import calendar
import datetime as dt
import math
import os
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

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
    def __init__(self, dim, heads, mlp_hidden=512):
        super().__init__()
        self.norm1, self.attn = nn.LayerNorm(dim), Attention(dim, heads)
        self.norm2, self.mlp = nn.LayerNorm(dim), Mlp(dim, mlp_hidden)

    def forward(self, x, key_keep=None):
        x = x + self.attn(self.norm1(x), key_keep)
        return x + self.mlp(self.norm2(x))


class Encoder(nn.Module):
    """Parameter names match the checkpoints ('encoder.' prefix stripped)."""

    def __init__(self, dim=128, depth=2, heads=8, max_sequence_length=36, mlp_hidden=512):
        super().__init__()
        self.embedding_size = dim
        self.band_group_to_idx = {g: i for i, g in enumerate(BAND_GROUPS)}
        self.band_group_to_idx["dynamic_world"] = len(BAND_GROUPS)
        self.eo_patch_embed = nn.ModuleDict({g: nn.Linear(len(i), dim) for g, i in BAND_GROUPS.items()})
        self.dw_embed = nn.Embedding(NUM_DW_CLASSES + 1, dim)
        self.latlon_embed = nn.Linear(3, dim)
        self.blocks = nn.ModuleList([Block(dim, heads, mlp_hidden) for _ in range(depth)])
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




def load_encoder(path: str, device: torch.device, min_seq: int = 36) -> Encoder:
    """Load the encoder half of a checkpoint.

    Supported formats:
      {'backbone': sd, 'max_sequence_length': n}  — seasonal training output
      {'student': sd, 'max_sequence_length': n}   — KD training output (student = encoder)
      {'model': sd} / {'state_dict': sd}           — standard wrappers
      flat state dict with 'encoder.*' keys
    """
    ck = torch.load(path, map_location="cpu", weights_only=False)
    msl = 36
    if isinstance(ck, dict) and "backbone" in ck:
        msl = int(ck.get("max_sequence_length", 36))
        ck = ck["backbone"]
    # KD checkpoint: encoder stored under 'student' key (bare state dict, no 'encoder.' prefix)
    if isinstance(ck, dict) and "student" in ck:
        msl = int(ck.get("max_sequence_length", msl))
        sd = dict(ck["student"])
    else:
        ck = ck.get("model", ck.get("state_dict", ck))
        sd = {k[len("encoder."):]: v for k, v in ck.items() if k.startswith("encoder.")}
        if not sd:
            raise ValueError(f"{path}: no encoder weights found (expected keys starting with 'encoder.')")
    mlp_hidden = int(sd["blocks.0.mlp.fc1.weight"].shape[0])
    enc = Encoder(max_sequence_length=max(msl, min_seq, 36), mlp_hidden=mlp_hidden)
    stored_pos = sd.pop("pos_embed", None)
    if stored_pos is not None:          # fixed sinusoid: verify, then use the regenerated (longer) table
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
    def __init__(self, weights, slots, device, budget_bytes=1.0e9, chunk_px=65536,
                 disable_era5: bool = False, disable_s2: bool = False):
        self.T, self.device, self.weights = len(slots), device, weights
        self.enc = weights if isinstance(weights, nn.Module) else load_encoder(weights, device, self.T)
        self._cpu = None
        self.dec = TileDecoder(slots)
        self.batch = auto_batch(self.T, budget_bytes)
        self.chunk_px = chunk_px
        self.disable_era5 = disable_era5  # mask bands 12-13 (ERA5_P, ERA5_T) to missing at encode time
        self.disable_s2   = disable_s2    # mask bands 2-11 (S2) + 16 (NDVI) to missing at encode time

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
            # ERA5 masking — applied at encode time; NPZ/int16 data is never modified.
            # Mirrors training (disable_era5=true in kd_sdp.yaml).
            if self.disable_era5:
                mask[:, :, 12:14] = 1.0
                xn[:, :, 12:14]   = 0.0
            # S2 masking — diagnostic: mask all S2 bands (2-11) + NDVI (16, derived from S2).
            # Use to check whether S2 scene boundaries are the source of tile-seam artifacts.
            if self.disable_s2:
                mask[:, :, 2:12] = 1.0
                xn[:, :, 2:12]   = 0.0
                mask[:, :, 16]   = 1.0
                xn[:, :, 16]     = 0.0
            ll = ll_all[i:j]
            e = self._run(self.enc, self.device, xn, mask, dw, ll, mo, self.batch)
            bad = ~np.isfinite(e).all(1)
            if bad.any():            # large MPS batches can silently return NaN: redo those rows on CPU
                if self._cpu is None:
                    import copy
                    self._cpu = copy.deepcopy(self.enc).to("cpu") if isinstance(self.weights, nn.Module) \
                        else load_encoder(self.weights, torch.device("cpu"), self.T)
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



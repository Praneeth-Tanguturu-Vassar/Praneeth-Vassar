"""
spatial_embed_generation.py — 128-band GeoTIFF embeddings using encoder + NATTEN.

Reads GEE NPZ shards (32×32 spatial grids produced by gee_extract_spatial.py),
runs the frozen Rajesh encoder + trained NATTEN spatial module, and writes one
128-band GeoTIFF per shard.

Output format identical to Embeddings_12102026:
  - 128 bands, each pixel is a 128-d L2-normalised embedding
  - int16 (scaled × 32767), EPSG:4326, deflate-compressed
  - Nodata = -32768

Shard layout expected:
  {sdp_data_dir}/{district}/{year}/{tile_id}_r{row}_c{col}.npz

Output layout:
  {out_dir}/{district}/{year}/{tile_id}_r{row}_c{col}_spatial.tif
  {out_dir}/{district}/{district}_{year}_mosaic.vrt   (optional)

Usage (called from run_spatial_embed_pipeline.py):
  import spatial_embed_generation as seg
  bb, spatial = seg.load_models(cfg, device)
  seg.run_district("Nandyal", 2025, cfg, bb, spatial, device, logger)
"""
from __future__ import annotations

import logging
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Ensure vge/ and spatial/ from the project root are importable
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from vge.model import Backbone                      # noqa: E402
from vge.constants import BAND_MEAN, BAND_STD       # noqa: E402
from spatial import build_spatial                   # noqa: E402

_NODATA_INT16 = -32768


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
def load_models(cfg: dict, device: torch.device) -> tuple:
    """
    Load frozen encoder from cfg['weights']['encoder'] and
    NATTEN spatial module from cfg['weights']['spatial'].

    Returns (bb: Backbone, spatial_mod: nn.Module) both on `device`, eval mode.
    """
    # Encoder
    max_seq = cfg["encoder"]["max_sequence_length"]
    bb = Backbone(max_sequence_length=max_seq)
    bb.load_base(cfg["weights"]["encoder"])
    bb.encoder.requires_grad_(False)
    bb.encoder.eval()
    bb = bb.to(device)

    # Disable gradient checkpointing for inference
    sp_cfg = cfg["spatial"]
    mname  = sp_cfg["type"]
    if mname in sp_cfg and "use_checkpoint" in sp_cfg[mname]:
        sp_cfg[mname]["use_checkpoint"] = False

    # NATTEN spatial module
    spatial_mod = build_spatial(cfg).to(device)
    ck = torch.load(cfg["weights"]["spatial"], map_location="cpu", weights_only=False)
    spatial_mod.load_state_dict(ck["spatial"])
    spatial_mod.eval()

    return bb, spatial_mod


# ---------------------------------------------------------------------------
# Core: embed one shard
# ---------------------------------------------------------------------------
@torch.inference_mode()
def embed_shard(
    shard_path: Path,
    bb,
    spatial_mod,
    device: torch.device,
    sub_tile_px: int,
    encoder_chunk: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Encode one NPZ shard with frozen encoder + NATTEN spatial module.

    Steps
    -----
    1. Load x, dw, latlon, months from NPZ.
    2. Normalise (same as training).
    3. Run frozen encoder in `encoder_chunk`-pixel mini-batches → raw tokens.
    4. Reshape flat pixel list to (1, H, W, N_tok, 128) for NATTEN.
    5. Apply NATTEN spatial mixing.
    6. Masked-mean pool → LayerNorm → L2-normalise → (N, 128).

    Returns
    -------
    emb    : (N, 128)  float32  L2-normalised spatial embeddings
    latlon : (N, 2)    float32  (lat, lon) per pixel
    """
    H = W = sub_tile_px
    N = H * W

    npz    = np.load(shard_path, allow_pickle=False)
    x_raw  = npz["x"][:N].astype(np.float32)       # (N, T, 17)
    dw     = npz["dw"][:N].astype(np.int64)         # (N, T)
    latlon = npz["latlon"][:N].astype(np.float32)   # (N, 2)
    months = npz["months"][:N].astype(np.float32)   # (N, T)

    # Normalise — identical to SpatialWindowDataset / spatial_infer.py
    band_mask = np.isnan(x_raw).astype(np.float32)
    x_norm    = np.nan_to_num(x_raw, nan=0.0)
    x_norm    = (x_norm - BAND_MEAN) / BAND_STD
    x_norm    = x_norm * (1.0 - band_mask)

    def _t(a):
        return torch.from_numpy(np.ascontiguousarray(a)).to(device)

    xt, dwt, llt, mt, bmt = _t(x_norm), _t(dw), _t(latlon), _t(months), _t(band_mask)

    # Frozen encoder — tokenize() + blocks, NOT encode() (which pools prematurely)
    enc = bb.encoder
    toks, keeps = [], []
    for i in range(0, N, encoder_chunk):
        j = i + encoder_chunk
        tok, keep = enc.tokenize(xt[i:j], dwt[i:j], llt[i:j], mt[i:j], bmt[i:j])
        for blk in enc.blocks:
            tok = blk(tok, keep)
        toks.append(tok)
        keeps.append(keep)
    raw, keep = torch.cat(toks), torch.cat(keeps)   # (N, N_tok, 128), (N, N_tok)

    # NATTEN spatial mixing — reshape to (1, H, W, N_tok, 128)
    N_tok = raw.shape[1]
    out = spatial_mod(
        raw.reshape(1, H, W, N_tok, 128),
        keep.reshape(1, H, W, N_tok),
        origin=(0, 0),
    ).reshape(N, N_tok, 128)

    # Masked-mean pool → LayerNorm → L2-normalise
    k = keep[..., None].float()
    z = enc.norm((out * k).sum(1) / k.sum(1).clamp_min(1.0))   # (N, 128)
    z = F.normalize(z, dim=-1)

    return z.cpu().numpy().astype(np.float32), latlon


# ---------------------------------------------------------------------------
# Write one shard as 128-band GeoTIFF
# ---------------------------------------------------------------------------
def shard_to_geotiff(
    emb: np.ndarray,
    latlon: np.ndarray,
    out_path: Path,
    H: int = 32,
    W: int = 32,
    dtype: str = "int16",
):
    """
    Write (N, 128) L2-normalised embeddings as a 128-band GeoTIFF (EPSG:4326).

    Encoding
    --------
    int16  : emb × 32767  (nodata = -32768)   ← default, matches Embeddings_12102026
    int8   : emb × 127    (nodata = -128)
    float32: stored as-is (nodata = NaN)

    Geotransform
    ------------
    Reconstructed from the latlon grid (pixels are row-major, regular spacing).
    Top-left corner pixel is (lat_max, lon_min); lat decreases going south.
    """
    try:
        import rasterio
        import rasterio.transform
    except ImportError:
        raise ImportError("rasterio required.  pip install rasterio")

    lat = latlon[:, 0].reshape(H, W)
    lon = latlon[:, 1].reshape(H, W)

    # Pixel spacing (centre-to-centre)
    dlat = float(lat[-1, 0] - lat[0, 0]) / max(H - 1, 1)   # negative (south)
    dlon = float(lon[0, -1] - lon[0, 0]) / max(W - 1, 1)   # positive (east)

    # Top-left corner of the top-left pixel
    west  = float(lon[0, 0]) - abs(dlon) / 2
    north = float(lat[0, 0]) - dlat / 2   # dlat < 0, so -dlat/2 > 0 → shifts north

    transform = rasterio.transform.from_origin(west, north, abs(dlon), abs(dlat))

    if dtype == "int16":
        data   = np.clip(np.round(emb * 32767), -32767, 32767).astype(np.int16)
        nodata = _NODATA_INT16
        rdt    = "int16"
    elif dtype == "int8":
        data   = np.clip(np.round(emb * 127), -127, 127).astype(np.int8)
        nodata = -128
        rdt    = "int8"
    else:
        data   = emb.astype(np.float32)
        nodata = float("nan")
        rdt    = "float32"

    # (N, 128) → (128, H, W)
    data = data.reshape(H, W, 128).transpose(2, 0, 1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        out_path, "w",
        driver    = "GTiff",
        height    = H,
        width     = W,
        count     = 128,
        dtype     = rdt,
        crs       = "EPSG:4326",
        transform = transform,
        nodata    = nodata,
        compress  = "deflate",
        predictor = 2,
        tiled     = True,
        blockxsize= 32,
        blockysize= 32,
    ) as dst:
        dst.write(data)


# ---------------------------------------------------------------------------
# VRT mosaic
# ---------------------------------------------------------------------------
def build_vrt(tif_paths: list, vrt_path: Path, logger: logging.Logger):
    """Merge all shard GeoTIFFs into a GDAL VRT (QGIS-ready mosaic)."""
    if not tif_paths:
        return
    vrt_path.parent.mkdir(parents=True, exist_ok=True)
    list_file = vrt_path.with_suffix(".txt")
    list_file.write_text("\n".join(str(p) for p in sorted(tif_paths)))
    try:
        subprocess.run(
            ["gdalbuildvrt", "-input_file_list", str(list_file), str(vrt_path)],
            check=True, capture_output=True,
        )
        logger.info(f"  VRT: {vrt_path.name}  ({len(tif_paths)} shards)")
    except FileNotFoundError:
        logger.warning("  [VRT] gdalbuildvrt not found — skipping VRT creation")
    except subprocess.CalledProcessError as e:
        logger.warning(f"  [VRT] gdalbuildvrt failed: {e.stderr.decode()[:200]}")
    finally:
        list_file.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Retile VRT → 512×512 GeoTIFFs
# ---------------------------------------------------------------------------
def retile_512(vrt_path: Path, retile_dir: Path, logger: logging.Logger):
    """Retile VRT mosaic into 512×512 GeoTIFFs using gdal_retile.py."""
    if not vrt_path.exists():
        logger.warning(f"  [RETILE] VRT not found: {vrt_path} — skipping")
        return
    retile_dir.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            [
                "gdal_retile.py",
                "-ps", "512", "512",
                "-co", "COMPRESS=DEFLATE",
                "-co", "PREDICTOR=2",
                "-co", "TILED=YES",
                "-co", "BLOCKXSIZE=256",
                "-co", "BLOCKYSIZE=256",
                "-targetDir", str(retile_dir),
                str(vrt_path),
            ],
            check=True, capture_output=True,
        )
        tiles = sorted(retile_dir.glob("*.tif"))
        logger.info(f"  Retiled → {len(tiles)} × 512×512 tiles  →  {retile_dir.name}/")
    except FileNotFoundError:
        logger.warning("  [RETILE] gdal_retile.py not found — skipping")
    except subprocess.CalledProcessError as e:
        logger.warning(f"  [RETILE] gdal_retile.py failed: {e.stderr.decode()[:300]}")


# ---------------------------------------------------------------------------
# Main: process one district
# ---------------------------------------------------------------------------
def run_district(
    district: str,
    year: int | None,
    cfg: dict,
    bb,
    spatial_mod,
    device: torch.device,
    logger: logging.Logger,
) -> dict:
    """
    Embed all shards for one district (and optionally one year).

    Input  : {sdp_data_dir}/{district}/{year}/*.npz
    Output : {out_dir}/{district}/{year}_{start_date}_{end_date}/{shard_stem}_spatial.tif
    VRT    : {out_dir}/{district}/{district}_{year}_{start_date}_{end_date}_mosaic.vrt

    Returns a stats dict: {district, done, skip, error}.
    """
    sdp_dir    = Path(cfg["paths"]["sdp_data_dir"])
    out_root   = Path(cfg["paths"]["out_dir"])
    sub_tile   = cfg["spatial"]["sub_tile_px"]
    enc_chunk  = cfg["encoder"].get("chunk", 256)
    dtype      = cfg.get("output", {}).get("dtype", "int16")
    write_vrt  = cfg.get("output", {}).get("write_vrt", True)
    start_date = cfg["paths"].get("start_date", "")
    end_date   = cfg["paths"].get("end_date", "")

    # Discover shards
    glob_pat = f"{district}/{year}/*.npz" if year is not None else f"{district}/*/*.npz"
    shards   = sorted(sdp_dir.glob(glob_pat))

    if not shards:
        logger.warning(f"  [SKIP] No shards: {sdp_dir / glob_pat}")
        return {"district": district, "done": 0, "skip": 0, "error": 0}

    logger.info(f"  {district}  year={year or 'all'}  →  {len(shards)} shards  "
                f"out: {out_root}")

    done = skip = error = 0
    tif_paths: list[Path] = []
    t0 = time.time()

    for i, shard_path in enumerate(shards):
        # Output folder: district/{year}_{start_date}_{end_date}/
        year_dir  = shard_path.parent.name          # e.g. "2025"
        date_tag  = f"{year_dir}_{start_date}_{end_date}" if start_date else year_dir
        out_path  = out_root / district / date_tag / (shard_path.stem + "_spatial.tif")

        if out_path.exists():
            skip += 1
            tif_paths.append(out_path)
            continue

        try:
            emb, latlon = embed_shard(
                shard_path, bb, spatial_mod, device, sub_tile, enc_chunk
            )
            shard_to_geotiff(emb, latlon, out_path, H=sub_tile, W=sub_tile, dtype=dtype)
            tif_paths.append(out_path)
            done += 1
        except Exception as e:
            logger.error(f"    [ERROR] {shard_path.name}: {e}")
            error += 1
            continue

        # Progress log every 200 shards
        if (i + 1) % 200 == 0 or (i + 1) == len(shards):
            elapsed = time.time() - t0
            rate    = max(done + skip, 1) / max(elapsed, 1)
            eta_min = (len(shards) - i - 1) / max(rate, 1e-6) / 60
            logger.info(
                f"    [{i + 1:>6}/{len(shards)}]  "
                f"done={done}  skip={skip}  err={error}  "
                f"ETA={eta_min:.1f} min"
            )

    # VRT mosaic + 512×512 retile for this district × year
    if write_vrt and tif_paths:
        year_tag     = str(year) if year is not None else "all"
        dt_suffix    = f"_{start_date}_{end_date}" if start_date else ""
        vrt_path     = out_root / district / f"{district}_{year_tag}{dt_suffix}_mosaic.vrt"
        tiles512_dir = out_root / district / f"{district}_{year_tag}{dt_suffix}_tiles512"
        build_vrt(tif_paths, vrt_path, logger)
        retile_512(vrt_path, tiles512_dir, logger)

    elapsed_total = (time.time() - t0) / 60
    logger.info(
        f"  {district}: done={done}  skip={skip}  error={error}  "
        f"total_time={elapsed_total:.1f} min"
    )
    return {"district": district, "done": done, "skip": skip, "error": error}

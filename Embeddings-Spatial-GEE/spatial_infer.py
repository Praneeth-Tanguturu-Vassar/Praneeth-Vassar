"""
spatial_infer.py — Generate spatial-aware embeddings with trained spatial module.

For each NPZ shard:
    1. Load frozen Rajesh encoder + trained spatial module from checkpoint.
    2. Encode each pixel independently (frozen encoder).
    3. Run spatial mixing across the sub_tile_px × sub_tile_px pixel grid.
    4. Pool to 128-dim L2-normalised embedding per pixel.
    5. Write output NPZ with embeddings + latlon.

Output files are named  {shard_stem}_spatial.npz  and contain:
    embeddings  (N, 128)  float32  L2-normalised spatial embeddings
    latlon      (N, 2)    float32  (lat, lon) for each pixel

Usage
-----
    python spatial_infer.py \\
        --config     configs/spatial.yaml \\
        --checkpoint runs/swin_v1/checkpoints/best.pt \\
        --out-dir    runs/swin_v1/embeddings/ \\
        --limit      10        # optional: process only first N shards
        --chunk      256       # pixels per encoder mini-batch (reduce if OOM)
"""
from __future__ import annotations

import argparse
import datetime as _dt
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from vge.model import Backbone
from vge.constants import BAND_MEAN, BAND_STD
from spatial import build_spatial


# ---------------------------------------------------------------------------
# Logging helpers — tee to console + text log file (same as spatial_train.py)
# ---------------------------------------------------------------------------
SEP  = "=" * 70
SEP2 = "-" * 70

_text_log = None   # set in main() after the log file is opened


def log(msg: str = "", flush: bool = True):
    """Print to stdout and also write to the text log file."""
    print(msg, flush=flush)
    if _text_log is not None:
        _text_log.write(msg + "\n")
        if flush:
            _text_log.flush()


def log_section(title: str):
    """Print a prominent section separator with the given title."""
    log(f"\n{SEP}")
    log(f"  {title}")
    log(SEP)


# ---------------------------------------------------------------------------
# embed_shard — encode one NPZ shard with frozen encoder + spatial module
# ---------------------------------------------------------------------------
@torch.inference_mode()
def embed_shard(shard_path: Path, bb, spatial, device: torch.device,
                sub_tile_px: int = 64, chunk: int = 256):
    """
    Generate spatial embeddings for one NPZ shard.

    Steps
    -----
    1. Load raw pixel time-series from NPZ (x, dw, latlon, months).
    2. Normalise x using BAND_MEAN / BAND_STD (same as training).
    3. Run the frozen encoder in `chunk`-pixel mini-batches.
    4. Reshape the flat pixel list to (1, H, W, N_tok, D) for spatial mixing.
    5. Apply the spatial module (Swin / NATTEN / …).
    6. Masked-mean pool + LayerNorm + L2 normalise → 128-d embedding per pixel.

    Returns
    -------
    embeddings : (N, 128)  float32  L2-normalised spatial embeddings
    latlon     : (N, 2)    float32  (lat, lon) for each pixel
    """
    H = W = sub_tile_px
    N = H * W

    # --- Load raw data from NPZ shard -----------------------------------------
    npz    = np.load(shard_path, allow_pickle=False)
    x_raw  = npz["x"][:N].astype(np.float32)       # (N, T, 17)  raw band values
    dw     = npz["dw"][:N].astype(np.int64)         # (N, T)      Dynamic World class
    latlon = npz["latlon"][:N].astype(np.float32)   # (N, 2)      lat/lon per pixel
    months = npz["months"][:N].astype(np.float32)   # (N, T)      month-of-year

    # --- Normalise — identical to SpatialWindowDataset in data/pixel_store.py ---
    # 1. Build band_mask: 1 = missing (NaN), 0 = observed.
    # 2. Replace NaN with 0, subtract BAND_MEAN, divide by BAND_STD.
    # 3. Zero out positions where data was missing (preserving the mask).
    band_mask = np.isnan(x_raw).astype(np.float32)   # (N, T, 17)
    x_norm    = np.nan_to_num(x_raw, nan=0.0)
    x_norm    = (x_norm - BAND_MEAN) / BAND_STD
    x_norm    = x_norm * (1.0 - band_mask)

    # --- Move to device -------------------------------------------------------
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)
    xt, dwt, llt, mt, bmt = t(x_norm), t(dw), t(latlon), t(months), t(band_mask)

    # --- Frozen encoder (chunked to bound attention memory) -------------------
    # Each chunk of `chunk` pixels is encoded independently.
    # Output: raw tokens (N, N_tok, 128) and keep mask (N, N_tok).
    enc = bb.encoder
    toks, keeps = [], []
    for i in range(0, N, chunk):
        j = i + chunk
        tok, keep = enc.tokenize(xt[i:j], dwt[i:j], llt[i:j], mt[i:j], bmt[i:j])
        for blk in enc.blocks:
            tok = blk(tok, keep)
        toks.append(tok)
        keeps.append(keep)
    raw, keep = torch.cat(toks), torch.cat(keeps)   # (N, N_tok, 128), (N, N_tok)

    # --- Spatial mixing (Swin / NATTEN / …) -----------------------------------
    # Reshape to (1, H, W, N_tok, D) so the spatial module sees the 2-D grid.
    N_tok = raw.shape[1]
    out = spatial(
        raw.reshape(1, H, W, N_tok, 128),     # token grid
        keep.reshape(1, H, W, N_tok),          # observation mask grid
        origin=(0, 0),
    ).reshape(N, N_tok, 128)                   # back to flat (N, N_tok, 128)

    # --- Pool + normalise → final 128-d embedding per pixel ------------------
    # Masked-mean over the valid token positions, then LayerNorm + L2 normalise.
    k = keep[..., None].float()
    z = enc.norm((out * k).sum(1) / k.sum(1).clamp_min(1.0))   # (N, 128)
    z = F.normalize(z, dim=-1)                                   # L2 normalise

    return z.cpu().numpy(), latlon


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config",     default="configs/spatial.yaml",
                    help="YAML config (same file used for training)")
    ap.add_argument("--checkpoint", required=True,
                    help="path to best.pt saved by spatial_train.py")
    ap.add_argument("--out-dir",    required=True,
                    help="directory to write *_spatial.npz embedding files")
    ap.add_argument("--limit",  type=int, default=0,
                    help="embed only the first N shards (0 = all shards)")
    ap.add_argument("--chunk",  type=int, default=256,
                    help="pixels per encoder mini-batch (reduce to 64 if OOM)")
    args = ap.parse_args()

    cfg    = yaml.safe_load(open(args.config))
    device = torch.device(cfg["training"]["device"]
                          if torch.cuda.is_available() else "cpu")

    # -------------------------------------------------------------------
    # Text log — same location convention as spatial_train.py:
    #   run_dir/../logs/spatial_infer_YYYY-MM-DD_HH-MM-SS_IST.log
    # Falls back to out_dir/logs/ if run_dir is not in cfg.
    # -------------------------------------------------------------------
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    run_dir  = Path(cfg["paths"].get("run_dir", args.out_dir))
    logs_dir = run_dir.parent.parent / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    _IST      = _dt.timezone(_dt.timedelta(hours=5, minutes=30))
    _now_ist  = _dt.datetime.now(_IST)
    _log_fname = f"spatial_infer_{_now_ist.strftime('%Y-%m-%d_%H-%M-%S')}_IST.log"

    global _text_log
    _text_log = open(logs_dir / _log_fname, "w")
    _text_log.write(f"# Spatial Inference Log — "
                    f"{_now_ist.strftime('%Y-%m-%d %H:%M:%S IST')}\n")
    _text_log.write(f"# Config     : {args.config}\n")
    _text_log.write(f"# Checkpoint : {args.checkpoint}\n")
    _text_log.write(f"# Out dir    : {args.out_dir}\n")
    _text_log.flush()

    run_start = time.time()

    # -------------------------------------------------------------------
    # Startup banner
    # -------------------------------------------------------------------
    log_section(f"SPATIAL INFERENCE  —  Frozen Rajesh Encoder + "
                f"{cfg['spatial']['type'].upper()}")
    log(f"  config      : {args.config}")
    log(f"  checkpoint  : {args.checkpoint}")
    log(f"  out dir     : {args.out_dir}")
    log(f"  text log    : {logs_dir / _log_fname}")
    log(f"  device      : {device}")
    log(f"  chunk       : {args.chunk} pixels/pass")
    log(f"  limit       : {'all shards' if args.limit == 0 else f'first {args.limit} shards'}")
    log(SEP2)
    log(f"  encoder wts : {cfg['paths']['encoder_weights']}")
    log(f"  data dir    : {cfg['paths']['sdp_data_dir']}")
    log(SEP)

    # -------------------------------------------------------------------
    # Load frozen backbone (Rajesh's model)
    # -------------------------------------------------------------------
    log_section("LOADING BACKBONE  (encoder + decoder from checkpoint)")

    log(f"  [1/2] Loading checkpoint weights from: {args.checkpoint}")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    log(f"        checkpoint keys : {sorted(ck.keys())}")
    if "best_val_loss" in ck:
        log(f"        best_val_loss   : {ck['best_val_loss']:.6f}")
    if "epoch" in ck:
        log(f"        saved at epoch  : {ck['epoch'] + 1}")

    log(f"\n  [2/2] Building Backbone(max_sequence_length="
        f"{cfg['training']['max_sequence_length']}) ...")
    bb = Backbone(max_sequence_length=cfg["training"]["max_sequence_length"])

    log(f"        loading encoder weights from: {cfg['paths']['encoder_weights']}")
    bb.load_base(cfg["paths"]["encoder_weights"])

    if "decoder" in ck:
        bb.decoder.load_state_dict(ck["decoder"])
        log(f"        loaded fine-tuned decoder from checkpoint")
    else:
        log(f"        [WARN] no 'decoder' key in checkpoint — using base decoder weights")

    bb = bb.to(device).eval()
    n_enc = sum(p.numel() for p in bb.encoder.parameters())
    n_dec = sum(p.numel() for p in bb.decoder.parameters())
    log(f"        encoder : {n_enc:,} params  [frozen at inference]")
    log(f"        decoder : {n_dec:,} params  [used for token pooling only]")

    # -------------------------------------------------------------------
    # Build spatial module
    # -------------------------------------------------------------------
    log_section(f"LOADING SPATIAL MODULE  [{cfg['spatial']['type'].upper()}]")

    # Disable gradient checkpointing at inference (not needed, saves memory overhead)
    mname = cfg["spatial"]["type"]
    if "use_checkpoint" in cfg["spatial"].get(mname, {}):
        cfg["spatial"][mname]["use_checkpoint"] = False
        log(f"  use_checkpoint disabled for inference")

    log(f"  Building {mname.upper()} spatial module ...")
    spatial = build_spatial(cfg).to(device).eval()
    spatial.load_state_dict(ck["spatial"])
    n_sp = sum(p.numel() for p in spatial.parameters())
    log(f"  {mname} : {n_sp:,} params  [loaded from checkpoint]")

    # -------------------------------------------------------------------
    # Find shards
    # -------------------------------------------------------------------
    log_section("DISCOVERING INPUT SHARDS")

    sub_tile_px = cfg["spatial"].get("sub_tile_px", 64)
    root   = Path(cfg["paths"]["sdp_data_dir"])
    log(f"  searching: {root}")

    # Try the standard GEE_SDP_KD layout first, then fall back to any NPZ
    shards = sorted(root.glob("*/sdp_shards/*.npz"))
    if not shards:
        log(f"  [INFO] no shards found at */sdp_shards/*.npz — trying **/*.npz")
        shards = sorted(root.glob("**/*.npz"))

    if not shards:
        log(f"  [ERROR] No NPZ shards found under {root}")
        log(f"  Exiting — nothing to embed.")
        _text_log.close()
        return

    if args.limit:
        log(f"  --limit {args.limit}: using first {args.limit} of {len(shards)} shards")
        shards = shards[:args.limit]

    log(f"  found {len(shards)} shards  |  grid = {sub_tile_px}×{sub_tile_px} pixels")
    log(f"  embeddings per shard : {sub_tile_px ** 2}  (dim=128, L2-normalised)")
    log(f"  total embeddings     : {len(shards) * sub_tile_px ** 2:,}")
    log(f"  out dir              : {out_dir}")

    # -------------------------------------------------------------------
    # Embed each shard
    # -------------------------------------------------------------------
    log_section(f"EMBEDDING  ({len(shards)} shards  |  device={device})")
    log(f"  {'#':>5}  {'shard':<40s}  {'shape':>12}  {'norm_mean':>9}  {'time':>7}")
    log(SEP2)

    shard_times   = []
    all_norm_means = []
    all_norm_stds  = []
    written        = 0
    t_embed_start  = time.time()

    for i, shard_path in enumerate(shards):
        t0 = time.time()

        # --- embed ---
        log(f"  [{i + 1:>{len(str(len(shards)))}}/{len(shards)}]  "
            f"{shard_path.name:<40s}  embedding ...", flush=True)

        emb, latlon = embed_shard(
            shard_path, bb, spatial, device, sub_tile_px, args.chunk
        )

        # --- write output NPZ ---
        stem     = shard_path.stem
        out_path = out_dir / f"{stem}_spatial.npz"
        np.savez_compressed(out_path, embeddings=emb, latlon=latlon)

        # --- stats ---
        elapsed_s   = time.time() - t0
        norms       = np.linalg.norm(emb, axis=1)
        norm_mean   = float(norms.mean())
        norm_std    = float(norms.std())
        shard_times.append(elapsed_s)
        all_norm_means.append(norm_mean)
        all_norm_stds.append(norm_std)
        written += 1

        # Overwrite the "embedding ..." line with the finished result
        log(f"  [{i + 1:>{len(str(len(shards)))}}/{len(shards)}]  "
            f"{shard_path.name:<40s}  "
            f"{str(emb.shape):>12}  "
            f"norm={norm_mean:.4f}±{norm_std:.4f}  "
            f"{elapsed_s:>5.1f}s  → {out_path.name}")

        # ETA after at least one shard
        if len(shard_times) >= 1:
            remaining  = len(shards) - (i + 1)
            avg_s      = sum(shard_times) / len(shard_times)
            eta_s      = avg_s * remaining
            eta_min    = eta_s / 60.0
            if remaining > 0:
                log(f"         ETA: {eta_min:.1f} min  "
                    f"(avg {avg_s:.1f}s/shard, {remaining} remaining)")

    total_elapsed = time.time() - run_start
    embed_elapsed = time.time() - t_embed_start

    # -------------------------------------------------------------------
    # Final summary
    # -------------------------------------------------------------------
    log_section("INFERENCE COMPLETE")
    log(f"  shards processed : {written} / {len(shards)}")
    log(f"  total embeddings : {written * sub_tile_px ** 2:,}  "
        f"(dim=128, L2-normalised)")
    log(SEP2)

    if all_norm_means:
        overall_norm_mean = float(np.mean(all_norm_means))
        overall_norm_std  = float(np.mean(all_norm_stds))
        log(f"  norm stats (across shards):")
        log(f"    mean ± std of per-pixel norms : "
            f"{overall_norm_mean:.6f} ± {overall_norm_std:.6f}  (expected ≈ 1.0)")

    if shard_times:
        log(f"  timing:")
        log(f"    embedding time  : {embed_elapsed:.1f}s  "
            f"({embed_elapsed / 60:.1f} min)")
        log(f"    avg / shard     : {sum(shard_times)/len(shard_times):.2f}s")
        log(f"    total wall time : {total_elapsed:.1f}s  "
            f"({total_elapsed / 60:.1f} min)")

    log(SEP2)
    log(f"  output directory : {out_dir}")
    log(f"  text log         : {logs_dir / _log_fname}")
    log(f"\n  To inspect embeddings:")
    log(f"    import numpy as np")
    log(f"    d = np.load('{out_dir}/<shard>_spatial.npz')")
    log(f"    emb, latlon = d['embeddings'], d['latlon']")
    log(f"    print(emb.shape, latlon.shape)   # ({sub_tile_px**2}, 128) ({sub_tile_px**2}, 2)")
    log(SEP)

    _text_log.close()


if __name__ == "__main__":
    main()

"""
spatial_train.py — Train Swin spatial attention on top of frozen Rajesh encoder.

Pipeline
--------
    Frozen Rajesh Encoder  →  SwinSpatial  →  Decoder (fine-tuned)

Loss (no KD — encoder IS already Rajesh's model):
    1.0 × MAE  +  0.5 × Barlow Twins  +  0.2 × curve

Usage
-----
    python spatial_train.py --config configs/spatial.yaml
    python spatial_train.py --config configs/spatial.yaml --resume

Checkpoints  (all saved inside run_dir/checkpoints/)
-----------
    checkpoints/best.pt         — lowest validation loss (used for inference)
    checkpoints/last.pt         — latest epoch (used for resume)
    checkpoints/epoch_NNNN.pt   — periodic snapshot

Logs
----
    train_log.jsonl             — per-epoch JSON records  (inside run_dir)
    logs/spatial_train_*_IST.log — full text log with IST timestamp (2 levels up)
    config.yaml                 — config backup inside run_dir
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import shutil
import time
from itertools import islice
from pathlib import Path

# Reduce CUDA memory fragmentation — set before any CUDA allocation
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from vge.model import Backbone
from vge.ssl_heads import CurveHead, Projector, barlow_twins, curve_loss, mae_loss
from spatial import build_spatial
from data.pixel_store import SpatialWindowDataset
from data.spatial_view import make_spatial_two_view

# ---------------------------------------------------------------------------
# Logging helpers  (tee to console + text log file, like GEE_SDP_KD)
# ---------------------------------------------------------------------------
SEP  = "=" * 70
SEP2 = "-" * 70

_text_log = None   # set in main() after log file is opened


def log(msg: str = "", flush: bool = True):
    print(msg, flush=flush)
    if _text_log is not None:
        _text_log.write(msg + "\n")
        if flush:
            _text_log.flush()


def log_section(title: str):
    log(f"\n{SEP}")
    log(f"  {title}")
    log(SEP)


# ---------------------------------------------------------------------------
# GPU memory guard — wait until enough VRAM is free
# ---------------------------------------------------------------------------
def wait_for_gpu_memory(required_gb: float, device: torch.device,
                        poll_interval: float = 3.0, timeout: float = 120.0):
    """
    Block until at least `required_gb` of free VRAM is available on `device`.

    Uses torch.cuda.mem_get_info which reflects ALL processes on the GPU,
    so it correctly detects when a co-located process is peaking.
    After `timeout` seconds it logs a warning and proceeds anyway.
    """
    if device.type != "cuda":
        return
    dev_idx  = device.index if device.index is not None else 0
    required = required_gb * (1024 ** 3)
    deadline = time.time() + timeout
    warned   = False
    while True:
        free, _ = torch.cuda.mem_get_info(dev_idx)
        if free >= required:
            return
        if time.time() > deadline:
            if warned:
                log(f"  [GPU] timeout after {timeout:.0f}s — proceeding with "
                    f"{free / 1024**3:.1f} GB free")
            return
        if not warned:
            log(f"  [GPU wait] {free / 1024**3:.1f} GB free < {required_gb:.1f} GB needed "
                f"— waiting for co-located process to release VRAM ...")
            warned = True
        time.sleep(poll_interval)


def gpu_mem_str(device: torch.device) -> str:
    """Returns 'used/total GB' string for the GPU (reflects all processes)."""
    if device.type != "cuda":
        return "CPU"
    idx = device.index if device.index is not None else 0
    free, total = torch.cuda.mem_get_info(idx)
    used = (total - free) / 1024 ** 3
    total_gb = total / 1024 ** 3
    return f"{used:.1f}/{total_gb:.0f}GB"


# ---------------------------------------------------------------------------
# Helper: frozen encoder (chunked to bound attention memory)
# ---------------------------------------------------------------------------
def encode_frozen(enc, x, dw, ll, months, band_mask, chunk: int = 64):
    """
    Run the frozen encoder in chunks of `chunk` pixels at a time.
    Returns raw pre-norm tokens (N, N_tok, D) and keep mask (N, N_tok).
    No gradients are tracked.
    """
    toks, keeps = [], []
    with torch.no_grad():
        for i in range(0, x.shape[0], chunk):
            j = i + chunk
            tok, keep = enc.tokenize(
                x[i:j], dw[i:j], ll[i:j], months[i:j], band_mask[i:j]
            )
            for blk in enc.blocks:
                tok = blk(tok, keep)
            toks.append(tok)
            keeps.append(keep)
    return torch.cat(toks), torch.cat(keeps)


# ---------------------------------------------------------------------------
# Helper: decoder with Swin delta injected at hidden positions
# ---------------------------------------------------------------------------
def decode_swin(dec, norm, raw, out, keep, hidden, months, chunk: int = 64):
    """
    Decoder forward that injects the Swin delta at hidden token positions.

    For visible tokens  : decoded from Swin-refined output (z1).
    For hidden tokens   : mask_token + (z1 - z_raw) so the decoder sees
                          what the neighbours contributed at this masked slot.

    Runs in chunks of `chunk` pixels to bound memory.
    """
    B_total, T = months.shape
    all_eo, all_dw = [], []

    for i in range(0, B_total, chunk):
        j = i + chunk
        r, o  = raw[i:j], out[i:j]
        kp, hd = keep[i:j], hidden[i:j]
        mo     = months[i:j]
        b, _   = mo.shape

        z1    = dec.decoder_embed(norm(o))
        z_raw = dec.decoder_embed(norm(r))
        delta = z1 - z_raw

        z = torch.where(
            kp[..., None], z1,
            dec.mask_token + torch.where(hd[..., None], delta,
                                          torch.zeros_like(delta))
        )
        z = z + dec._embeddings(mo, T)
        for blk in dec.decoder_blocks:
            z = blk(z)
        z = dec.decoder_norm(z)[:, 1:]   # drop latlon token

        eo  = torch.zeros(b, T, 17, device=z.device, dtype=torch.float32)
        pos = 0
        for g, cols in dec.band_groups.items():
            n    = 1 if g == "SRTM" else T
            pred = dec.eo_decoder_pred[g](z[:, pos:pos + n]).float()
            eo[:, :, cols] = pred.expand(b, T, -1) if g == "SRTM" else pred
            pos += n
        dw_logits = dec.dw_decoder_pred(z[:, pos:pos + T])

        all_eo.append(eo)
        all_dw.append(dw_logits)

    return torch.cat(all_eo), torch.cat(all_dw)


# ---------------------------------------------------------------------------
# Helper: masked-mean pool + L2 normalise
# ---------------------------------------------------------------------------
def pool_norm(norm, tokens, keep):
    k = keep[..., None].float()
    z = norm((tokens * k).sum(1) / k.sum(1).clamp_min(1.0))
    return F.normalize(z, dim=-1)


# ---------------------------------------------------------------------------
# Full forward pass for one spatial window (two views)
# ---------------------------------------------------------------------------
def forward_window(bb, spatial, proj, curve_head, batch, cfg, device):
    """
    Returns (total_loss, {mae, bt, curve}) for one spatial window.

    Two views share the same frozen encoder pass for `full_keep` and
    run separately through Swin + decoder.
    """
    H, W = batch["H"], batch["W"]
    N = H * W
    chunk = cfg["training"]["chunk"]

    # --- move tensors to device -------------------------------------------
    x_full  = batch["full_x"].to(device)          # (N, T, 17)
    dw_full = batch["full_dw"].to(device)          # (N, T)
    ll      = batch["latlon"].to(device)           # (N, 2)
    months  = batch["months"].to(device)           # (N, T)
    bm_full = batch["full_band_mask"].to(device)   # (N, T, 17)
    curves  = batch["curves"].to(device)           # (N, 12, 3)
    ctx     = batch["ctx"].to(device)              # (N, 1)

    # --- full keep mask (what is naturally observed in this sequence) -------
    _, full_keep = encode_frozen(bb.encoder, x_full, dw_full, ll, months, bm_full, chunk)

    mae_total   = torch.tensor(0.0, device=device)
    curve_total = torch.tensor(0.0, device=device)
    pooled      = []

    for v in ("a", "b"):
        view_x  = batch[f"{v}_x"].to(device)
        view_dw = batch[f"{v}_dw"].to(device)
        view_bm = batch[f"{v}_band_mask"].to(device)
        hide_tok = batch[f"{v}_mae_tok"]           # numpy bool (N, T, 10)

        # Frozen encoder for this view
        raw, keep = encode_frozen(bb.encoder, view_x, view_dw, ll, months, view_bm, chunk)
        hidden = full_keep & ~keep                 # observed overall, hidden this view

        # Reshape to (1, H, W, N_tok, D) for Swin
        N_tok = raw.shape[1]
        grid_raw    = raw.reshape(1, H, W, N_tok, 128)
        grid_keep   = keep.reshape(1, H, W, N_tok)
        grid_hidden = hidden.reshape(1, H, W, N_tok)

        # Swin spatial mixing (gradients flow through Swin + decoder only)
        out = spatial(grid_raw, grid_keep, grid_hidden, origin=(0, 0))
        out = out.reshape(N, N_tok, 128)

        # Pool for Barlow Twins and curve loss
        z = pool_norm(bb.encoder.norm, out, keep)
        pooled.append(z)

        # Decode with Swin delta
        pred, dw_logits = decode_swin(
            bb.decoder, bb.encoder.norm, raw, out, keep, hidden, months, chunk
        )

        # MAE loss
        l_mae, _, _ = mae_loss(pred, dw_logits, x_full, bm_full, dw_full, hide_tok)
        mae_total = mae_total + 0.5 * l_mae

        # Curve loss
        curve_total = curve_total + 0.5 * curve_loss(curve_head(z, ctx), curves)

    # Barlow Twins between the two views
    pa, pb = proj(pooled[0]), proj(pooled[1])
    bt = barlow_twins(pa.float(), pb.float())

    lw    = cfg["loss_weights"]
    total = lw["mae"] * mae_total + lw["bt"] * bt + lw["curve"] * curve_total

    return total, {"mae": mae_total.item(), "bt": bt.item(), "curve": curve_total.item()}


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/spatial.yaml",
                    help="path to spatial.yaml")
    ap.add_argument("--resume", action="store_true",
                    help="resume from latest spatial_last_e*.pt checkpoint")
    ap.add_argument("--resume-best", action="store_true",
                    help="resume from latest spatial_best_e*.pt (useful after adding new data)")
    ap.add_argument("--epochs", type=int, default=None,
                    help="override training.epochs from config (useful for extending a run)")
    args = ap.parse_args()

    cfg    = yaml.safe_load(open(args.config))
    # CLI --epochs overrides config (useful for extending runs with new data)
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    dev    = torch.device(cfg["training"]["device"]
                          if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg["training"]["seed"])
    rng    = np.random.default_rng(cfg["training"]["seed"])

    # -------------------------------------------------------------------
    # Directories  (same layout as GEE_SDP_KD)
    # -------------------------------------------------------------------
    run_dir  = Path(cfg["paths"]["run_dir"])
    ckpt_dir = run_dir / "checkpoints"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Text log  — lives 2 levels up in a shared logs/ folder
    logs_dir = run_dir.parent.parent / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    _IST      = _dt.timezone(_dt.timedelta(hours=5, minutes=30))
    _now_ist  = _dt.datetime.now(_IST)
    _log_fname = f"spatial_train_{_now_ist.strftime('%Y-%m-%d_%H-%M-%S')}_IST.log"
    global _text_log
    _text_log = open(logs_dir / _log_fname, "w")
    _text_log.write(f"# Spatial Swin Training Log — "
                    f"{_now_ist.strftime('%Y-%m-%d %H:%M:%S IST')}\n")
    _text_log.write(f"# Config  : {args.config}\n")
    _text_log.write(f"# Run dir : {run_dir}\n")
    _text_log.flush()

    # JSONL log  — per-epoch structured records
    jsonl_log = open(run_dir / "train_log.jsonl", "a")

    # Config backup
    shutil.copy(args.config, run_dir / "config.yaml")

    run_start = time.time()

    # -------------------------------------------------------------------
    # Startup banner
    # -------------------------------------------------------------------
    log_section(f"SPATIAL TRAINING  —  Frozen Rajesh Encoder + {cfg['spatial']['type'].upper()}")
    log(f"  config          : {args.config}")
    log(f"  run dir         : {run_dir}")
    log(f"  checkpoints     : {ckpt_dir}")
    log(f"  text log        : {logs_dir / _log_fname}")
    log(f"  jsonl log       : {run_dir / 'train_log.jsonl'}")
    log(f"  device          : {dev}")
    log(f"  resume          : {'--resume-best' if args.resume_best else '--resume' if args.resume else 'no'}")
    log(SEP2)
    log(f"  encoder weights : {cfg['paths']['encoder_weights']}")
    log(f"  data dir        : {cfg['paths']['sdp_data_dir']}")
    log(SEP2)
    tc = cfg["training"]
    log(f"  epochs          : {tc['epochs']}  (early stop patience = {tc['early_stop_patience']})")
    log(f"  warmup          : {int(tc['warmup_frac'] * tc['epochs'])} epochs ({tc['warmup_frac']*100:.0f}%)")
    log(f"  chunk           : {tc['chunk']} pixels/pass  |  num_workers = {tc['num_workers']}")
    log(f"  accum_steps     : {tc.get('accum_steps', 1)}  (effective shard batch per optimizer step)")
    log(SEP2)
    oc = cfg["optimizer"]
    log(f"  lr (swin/heads) : {oc['lr']}  |  lr (decoder) : {oc.get('decoder_lr', oc['lr']*0.5)}")
    log(f"  weight decay    : {oc['weight_decay']}  |  betas = {oc['betas']}")
    log(f"  grad clip       : {oc['clip_grad_norm']}")
    log(SEP2)
    lw = cfg["loss_weights"]
    log(f"  loss weights    : mae={lw['mae']}  barlow_twins={lw['bt']}  curve={lw['curve']}  (no KD)")
    ssl = cfg["ssl_window"]
    log(f"  ssl lengths     : {ssl['lengths']}")
    log(f"  ssl weights     : {ssl['weights']}")
    log(f"  mask ratio      : {ssl['mask_ratio']}  |  p_view_no_dw = {ssl['p_view_no_dw']}")
    log(SEP)

    # -------------------------------------------------------------------
    # Load frozen backbone (Rajesh's model)
    # -------------------------------------------------------------------
    log_section("LOADING BACKBONE  (encoder frozen, decoder fine-tuned)")
    log(f"  loading from : {cfg['paths']['encoder_weights']}")
    bb = Backbone(max_sequence_length=tc["max_sequence_length"])
    bb.load_base(cfg["paths"]["encoder_weights"])
    bb.encoder.requires_grad_(False)
    bb.encoder.eval()
    bb = bb.to(dev)

    enc_params = sum(p.numel() for p in bb.encoder.parameters())
    log(f"  encoder      : {enc_params:,} params  [FROZEN]")

    # Decoder is fine-tuned (channel_embeddings shared with encoder — keep frozen)
    dec_params = [
        p for n, p in bb.decoder.named_parameters()
        if p.requires_grad and not n.startswith("channel_embeddings")
    ]
    for p in dec_params:
        p.requires_grad_(True)
    log(f"  decoder      : {sum(p.numel() for p in dec_params):,} trainable params  [fine-tuned]")

    # -------------------------------------------------------------------
    # Spatial module + SSL heads
    # -------------------------------------------------------------------
    method = cfg["spatial"]["type"]
    log_section(f"BUILDING SPATIAL MODULE  [{method}]  (trained from scratch)")
    spatial    = build_spatial(cfg).to(dev)
    proj       = Projector().to(dev)
    curve_head = CurveHead().to(dev)

    n_swin  = sum(p.numel() for p in spatial.parameters())
    n_proj  = sum(p.numel() for p in proj.parameters())
    n_curve = sum(p.numel() for p in curve_head.parameters())
    log(f"  {method}  : {n_swin:,} params")
    log(f"  Projector    : {n_proj:,} params  (128 → 512, Barlow Twins head)")
    log(f"  CurveHead    : {n_curve:,} params  (128 → monthly NDVI/VV/VH)")
    log(f"  Total trainable: {n_swin + n_proj + n_curve + sum(p.numel() for p in dec_params):,} params")

    # -------------------------------------------------------------------
    # Optimizer
    # -------------------------------------------------------------------
    opt = torch.optim.AdamW(
        [
            {"params": (list(spatial.parameters()) +
                        list(proj.parameters()) +
                        list(curve_head.parameters())),
             "lr": oc["lr"]},
            {"params": dec_params,
             "lr": oc.get("decoder_lr", oc["lr"] * 0.5)},
        ],
        betas=tuple(oc["betas"]),
        weight_decay=oc["weight_decay"],
    )

    # -------------------------------------------------------------------
    # Dataset  (each NPZ shard = one 64×64 spatial window)
    # -------------------------------------------------------------------
    log_section("DATASET")
    sub_tile_px = cfg["spatial"].get("sub_tile_px", 64)
    dataset = SpatialWindowDataset(cfg["paths"]["sdp_data_dir"], sub_tile_px)

    val_n   = max(1, int(0.25 * len(dataset)))
    train_n = len(dataset) - val_n
    train_ds, val_ds = torch.utils.data.random_split(
        dataset, [train_n, val_n],
        generator=torch.Generator().manual_seed(tc["seed"])
    )
    _spe = tc.get("steps_per_epoch", None)
    log(f"  total shards : {len(dataset)}")
    log(f"  train shards : {train_n}  ({train_n / len(dataset) * 100:.0f}%)")
    log(f"  val shards   : {val_n}   ({val_n / len(dataset) * 100:.0f}%)")
    log(f"  window size  : {sub_tile_px}×{sub_tile_px} pixels per shard")
    log(f"  steps/epoch  : {_spe if _spe else train_n}  "
        f"{'(capped)' if _spe and _spe < train_n else '(all shards)'}")

    def collate_one(batch):
        return batch[0]

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=1, shuffle=True,
        num_workers=tc["num_workers"],
        collate_fn=collate_one, pin_memory=(dev.type == "cuda"),
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=1, shuffle=False, num_workers=2,
        collate_fn=collate_one,
    )

    # -------------------------------------------------------------------
    # LR schedule: linear warmup → cosine decay
    # -------------------------------------------------------------------
    total_epochs  = tc["epochs"]
    warmup_epochs = max(1, int(tc["warmup_frac"] * total_epochs))

    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        t = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * t))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    # -------------------------------------------------------------------
    # Resume
    # -------------------------------------------------------------------
    start_epoch      = 0
    best_val_loss    = float("inf")
    patience_counter = 0
    global_step      = 0

    _resume_any = args.resume or args.resume_best
    if _resume_any:
        if args.resume_best:
            _candidates = sorted(ckpt_dir.glob("spatial_best_e*.pt"))
            _label = "best"
        else:
            _candidates = sorted(ckpt_dir.glob("spatial_last_e*.pt"))
            _label = "last"

        # Fallback: old fixed names (last.pt / best.pt) from before new naming scheme
        if not _candidates:
            _old_name = "best.pt" if args.resume_best else "last.pt"
            if (ckpt_dir / _old_name).exists():
                _candidates = [ckpt_dir / _old_name]
                log(f"  [WARN] No spatial_{_label}_e*.pt found — falling back to {_old_name}")

        if _candidates:
            _ckpt_path = _candidates[-1]   # highest epoch number
            log_section(f"RESUMING FROM {_label.upper()} CHECKPOINT")
            log(f"  file : {_ckpt_path.name}")
            ck = torch.load(_ckpt_path, map_location="cpu", weights_only=False)
            spatial.load_state_dict(ck["spatial"])
            proj.load_state_dict(ck["proj"])
            curve_head.load_state_dict(ck["curve_head"])
            bb.decoder.load_state_dict(ck["decoder"])
            opt.load_state_dict(ck["optimizer"])
            if "scheduler" in ck:
                sched.load_state_dict(ck["scheduler"])
            start_epoch      = ck["epoch"] + 1
            best_val_loss    = ck.get("best_val_loss", float("inf"))
            global_step      = ck.get("global_step", 0)
            # When resuming from best, reset patience so training gets a fresh window
            patience_counter = 0 if args.resume_best else ck.get("patience_counter", 0)
            log(f"  resumed from epoch : {ck['epoch'] + 1}  →  continuing from epoch {start_epoch + 1}")
            log(f"  best val loss      : {best_val_loss:.4f}")
            log(f"  global step        : {global_step:,}")
            log(f"  patience           : {patience_counter}/{tc['early_stop_patience']}"
                + ("  [RESET — resume-best]" if args.resume_best else ""))
            log(f"  total epochs       : {tc['epochs']}"
                + (f"  [overridden via --epochs]" if args.epochs is not None else ""))
        else:
            log(f"  [WARN] --resume{'-best' if args.resume_best else ''} set but no "
                f"spatial_{_label}_e*.pt found in {ckpt_dir} — starting fresh")

    patience         = tc["early_stop_patience"]
    ssl_cfg          = cfg["ssl_window"]
    print_every      = cfg["logging"]["print_every"]
    save_every       = cfg["checkpointing"]["save_every"]
    keep_last        = cfg["checkpointing"]["keep_last"]
    min_free_gb      = tc.get("min_free_gb", 1.5)
    steps_per_epoch  = tc.get("steps_per_epoch", None)   # None = use all shards
    accum_steps      = tc.get("accum_steps", 1)

    # -------------------------------------------------------------------
    # Training loop
    # -------------------------------------------------------------------
    log_section(f"TRAINING  (epochs {start_epoch + 1} → {total_epochs})")
    log(f"  {'epoch':>6}  {'train':>8}  {'val':>8}  {'lr':>9}  "
        f"{'time':>7}  {'patience':>12}  {'GPU':>10}  note")
    log(SEP2)

    speed_checked = False

    for epoch in range(start_epoch, total_epochs):
        # Wait once per epoch (not per step) — handles co-located process spikes
        wait_for_gpu_memory(min_free_gb, dev)

        spatial.train(); proj.train(); curve_head.train(); bb.decoder.train()
        bb.encoder.eval()

        train_loss  = 0.0
        opt_steps   = 0    # optimizer steps (after accumulation)
        t0 = time.time()
        cur_lr = opt.param_groups[0]["lr"]
        epoch_steps = steps_per_epoch or len(train_ds)
        opt_steps_total = (epoch_steps + accum_steps - 1) // accum_steps

        # Epoch header
        log(f"\n{SEP}")
        log(f"  Epoch {epoch + 1}/{total_epochs}  |  GPU: {gpu_mem_str(dev)}  |  LR: {cur_lr:.2e}  |"
            f"  {epoch_steps} shards  ({accum_steps} accum → {opt_steps_total} opt-steps)")
        log(SEP2)

        # Gradient accumulation state
        opt.zero_grad(set_to_none=True)
        accum_loss  = 0.0
        accum_parts = {"mae": 0.0, "bt": 0.0, "curve": 0.0}
        accum_count = 0

        for fwd_step, raw_batch in enumerate(islice(train_loader, steps_per_epoch)):
            batch = make_spatial_two_view(raw_batch, ssl_cfg, rng)
            loss, parts = forward_window(bb, spatial, proj, curve_head, batch, cfg, dev)

            # Scale loss by accum_steps so gradients are averaged (not summed)
            (loss / accum_steps).backward()
            accum_loss  += loss.item()
            for k in accum_parts:
                accum_parts[k] += parts[k]
            accum_count += 1

            is_last_fwd = (fwd_step + 1 >= epoch_steps)
            if accum_count == accum_steps or is_last_fwd:
                torch.nn.utils.clip_grad_norm_(
                    list(spatial.parameters()) + list(proj.parameters()) +
                    list(curve_head.parameters()) + dec_params,
                    oc["clip_grad_norm"],
                )
                opt.step()
                opt.zero_grad(set_to_none=True)

                avg_step_loss = accum_loss / accum_count
                for k in accum_parts:
                    accum_parts[k] /= accum_count
                train_loss += avg_step_loss
                opt_steps  += 1
                global_step += 1

                # Step-level log (every print_every optimizer steps)
                if opt_steps % print_every == 0:
                    log(f"    [step {opt_steps:5d}/{opt_steps_total}]  "
                        f"loss={avg_step_loss:.4f}  "
                        f"mae={accum_parts['mae']:.4f}  "
                        f"bt={accum_parts['bt']:.4f}  "
                        f"curve={accum_parts['curve']:.4f}  "
                        f"lr={opt.param_groups[0]['lr']:.2e}  "
                        f"GPU={gpu_mem_str(dev)}")

                # Speed estimate after first 10 optimizer steps (epoch 1 only)
                if not speed_checked and global_step == 10:
                    secs_per_step = (time.time() - t0) / 10
                    est_epoch_min = secs_per_step * opt_steps_total / 60
                    est_total_hrs = secs_per_step * opt_steps_total * total_epochs / 3600
                    log(f"\n  [speed] ~{secs_per_step:.1f}s/opt-step  "
                        f"→ ~{est_epoch_min:.1f} min/epoch  "
                        f"→ ~{est_total_hrs:.1f} hrs for {total_epochs} epochs\n")
                    speed_checked = True

                # Reset accumulation buffers
                accum_loss  = 0.0
                accum_parts = {"mae": 0.0, "bt": 0.0, "curve": 0.0}
                accum_count = 0

        sched.step()
        avg_train = train_loss / max(1, opt_steps)
        cur_lr    = opt.param_groups[0]["lr"]

        # ---------------------------------------------------------------
        # Validation
        # ---------------------------------------------------------------
        spatial.eval(); proj.eval(); curve_head.eval(); bb.decoder.eval()
        val_loss = 0.0
        val_rng  = np.random.default_rng(epoch + 9999)
        val_total = len(val_ds)

        log(f"\n  [val] {val_total} shards  GPU: {gpu_mem_str(dev)}")
        val_t0 = time.time()
        val_steps_taken = 0
        with torch.no_grad():
            for raw_batch in val_loader:
                batch = make_spatial_two_view(raw_batch, ssl_cfg, val_rng)
                loss, _ = forward_window(bb, spatial, proj, curve_head, batch, cfg, dev)
                val_loss += loss.item()
                val_steps_taken += 1
                if val_steps_taken % 500 == 0:
                    log(f"    [val {val_steps_taken:5d}/{val_total}]  "
                        f"running_avg={val_loss / val_steps_taken:.4f}  "
                        f"GPU={gpu_mem_str(dev)}")
        avg_val = val_loss / max(1, val_steps_taken)
        val_elapsed = time.time() - val_t0
        log(f"  [val] done — {val_steps_taken} shards  {val_elapsed:.1f}s  avg={avg_val:.4f}  "
            f"GPU={gpu_mem_str(dev)}")

        elapsed = (time.time() - t0) / 60.0
        note    = ""

        # ---------------------------------------------------------------
        # Best checkpoint + early stopping counter
        # ---------------------------------------------------------------
        if avg_val < best_val_loss:
            delta         = best_val_loss - avg_val
            best_val_loss = avg_val
            patience_counter = 0
            note = f"BEST  (improved {delta:.4f})"
            _best_name = f"spatial_best_e{epoch + 1:04d}.pt"
            torch.save(
                {
                    "spatial":            spatial.state_dict(),
                    "proj":               proj.state_dict(),
                    "curve_head":         curve_head.state_dict(),
                    "decoder":            bb.decoder.state_dict(),
                    "epoch":              epoch,
                    "global_step":        global_step,
                    "best_val_loss":      best_val_loss,
                    "patience_counter":   patience_counter,
                    "max_sequence_length": tc["max_sequence_length"],
                    "config":             cfg,
                },
                ckpt_dir / _best_name,
            )
            log(f"  [checkpoint] {_best_name} saved  "
                f"(val={best_val_loss:.4f}  epoch={epoch + 1})")
        else:
            patience_counter += 1

        # ---------------------------------------------------------------
        # Epoch summary line
        # ---------------------------------------------------------------
        log(f"\n  {epoch + 1:>6}/{total_epochs}  "
            f"{avg_train:>8.4f}  "
            f"{avg_val:>8.4f}  "
            f"{cur_lr:>9.2e}  "
            f"{elapsed:>5.1f}min  "
            f"patience {patience_counter:>2}/{patience}  "
            f"{gpu_mem_str(dev):>10}  "
            f"{note}")

        # ---------------------------------------------------------------
        # JSONL record — per-epoch structured log (like GEE_SDP_KD)
        # ---------------------------------------------------------------
        jsonl_log.write(json.dumps({
            "epoch":      epoch + 1,
            "train_loss": round(avg_train, 6),
            "val_loss":   round(avg_val,   6),
            "lr":         cur_lr,
            "patience":   patience_counter,
            "elapsed_min": round(elapsed, 2),
            "note":       note,
        }) + "\n")
        jsonl_log.flush()

        # ---------------------------------------------------------------
        # Resumable last checkpoint (every epoch)
        # ---------------------------------------------------------------
        _last_name = f"spatial_last_e{epoch + 1:04d}.pt"
        torch.save(
            {
                "spatial":             spatial.state_dict(),
                "proj":                proj.state_dict(),
                "curve_head":          curve_head.state_dict(),
                "decoder":             bb.decoder.state_dict(),
                "optimizer":           opt.state_dict(),
                "scheduler":           sched.state_dict(),
                "epoch":               epoch,
                "global_step":         global_step,
                "best_val_loss":       best_val_loss,
                "patience_counter":    patience_counter,
                "max_sequence_length": tc["max_sequence_length"],
                "config":              cfg,
            },
            ckpt_dir / _last_name,
        )
        # Keep only the latest last checkpoint — delete previous ones
        for _old in sorted(ckpt_dir.glob("spatial_last_e*.pt"))[:-1]:
            _old.unlink()

        # ---------------------------------------------------------------
        # Periodic snapshot
        # ---------------------------------------------------------------
        if (epoch + 1) % save_every == 0:
            snap = ckpt_dir / f"spatial_epoch_{epoch + 1:04d}.pt"
            torch.save({"spatial": spatial.state_dict(),
                        "decoder": bb.decoder.state_dict(),
                        "epoch":   epoch, "val_loss": avg_val,
                        "global_step": global_step}, snap)
            log(f"  [checkpoint] snapshot saved  → checkpoints/{snap.name}")
            # Remove old snapshots beyond keep_last
            snaps = sorted(ckpt_dir.glob("spatial_epoch_*.pt"))
            for old in snaps[:-keep_last]:
                old.unlink()

        # ---------------------------------------------------------------
        # Early stopping
        # ---------------------------------------------------------------
        if patience_counter >= patience:
            log(SEP2)
            log(f"  [early stop] no improvement for {patience} consecutive epochs.")
            log(f"  [early stop] stopped at epoch {epoch + 1}/{total_epochs}.")
            log(f"  [early stop] best val loss = {best_val_loss:.4f}")
            log(SEP2)
            break

    # -------------------------------------------------------------------
    # Final summary
    # -------------------------------------------------------------------
    jsonl_log.close()
    total_elapsed = (time.time() - run_start) / 60.0
    log_section("TRAINING COMPLETE")
    log(f"  total time      : {total_elapsed:.1f} min")
    log(f"  best val loss   : {best_val_loss:.4f}")
    _best_ckpts = sorted(ckpt_dir.glob("spatial_best_e*.pt"))
    _last_ckpts = sorted(ckpt_dir.glob("spatial_last_e*.pt"))
    log(f"  best checkpoint : {_best_ckpts[-1].name if _best_ckpts else 'none'}")
    log(f"  last checkpoint : {_last_ckpts[-1].name if _last_ckpts else 'none'}")
    log(f"  jsonl log       : {run_dir / 'train_log.jsonl'}")
    log(f"  text log        : {logs_dir / _log_fname}")
    _best_ckpt_path = _best_ckpts[-1] if _best_ckpts else ckpt_dir / "spatial_best_e????.pt"
    log(f"\n  To generate embeddings run:")
    log(f"    python spatial_infer.py \\")
    log(f"        --config     {args.config} \\")
    log(f"        --checkpoint {_best_ckpt_path} \\")
    log(f"        --out-dir    {run_dir / 'embeddings'}")
    log(f"\n  To resume or extend training:")
    log(f"    python spatial_train.py --config {args.config} --resume")
    log(f"    python spatial_train.py --config {args.config} --resume-best")
    log(f"    python spatial_train.py --config {args.config} --resume --epochs 800  # extend")
    log(SEP)
    _text_log.close()


if __name__ == "__main__":
    main()

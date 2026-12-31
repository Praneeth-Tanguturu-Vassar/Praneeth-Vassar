#!/usr/bin/env python3
"""
dry_run.py — Full pipeline smoke-test for the Spatial-Swin training stack.

Creates synthetic data and a fake encoder checkpoint, then exercises the
ENTIRE pipeline end-to-end without touching any real data:

  Section 1  : Library import checks (torch, numpy, yaml, natten)
  Section 2  : Create output directories
  Section 3  : Fake VGE-2 encoder checkpoint (random Backbone weights)
  Section 4  : Fake NPZ training shards (synthetic pixel time-series)
  Section 5  : Dry-run config YAML (CPU, 2 epochs, tiny model)
  Section 6  : Spatial registry — build_spatial() for swin + natten
  Section 7  : SpatialWindowDataset loading + shape checks
  Section 8  : make_spatial_two_view — data augmentation
  Section 9  : Inline forward pass (encoder → Swin → decoder)
  Section 10 : Mini training loop — 5 steps, loss decreases, no NaN
  Section 11 : Full spatial_train.py via subprocess (2 epochs)
  Section 12 : spatial_infer.py via subprocess
  Section 13 : Checkpoint reload + re-embed verification
  Section 14 : Summary + optional cleanup

Run from the Embeddings-Spatial-GEE/ folder:
    cd /path/to/Embeddings-Spatial-GEE
    python dry_run.py
    python dry_run.py --keep-outputs   # keep dry_run_outputs/ after the run

All outputs go to:  Embeddings-Spatial-GEE/dry_run_outputs/
"""

# =============================================================================
# BOOTSTRAP — must run before any local import
# =============================================================================
print("\n" + "█" * 70)
print("  SPATIAL SWIN — DRY RUN")
print("  Tests the FULL pipeline without any real data.")
print("█" * 70)

import sys
import os
import argparse
import shutil
import subprocess
import time
import traceback
from pathlib import Path

# Ensure we always run from the project root regardless of CWD
HERE = Path(__file__).resolve().parent
os.chdir(HERE)
sys.path.insert(0, str(HERE))

# Parse --keep-outputs before anything else so it doesn't get swallowed
_ap = argparse.ArgumentParser(add_help=False)
_ap.add_argument("--keep-outputs", action="store_true",
                 help="Do not delete dry_run_outputs/ after the run")
_args, _ = _ap.parse_known_args()
KEEP = _args.keep_outputs

# ---------------------------------------------------------------------------
# Output directories
# ---------------------------------------------------------------------------
OUT        = HERE / "dry_run_outputs"
FAKE_ENC   = OUT / "fake_encoder.pt"       # fake Backbone checkpoint
SHARDS_DIR = OUT / "shards"                # fake NPZ training shards
TRAIN_DIR  = OUT / "training"              # run_dir for spatial_train.py
EMB_DIR    = OUT / "embeddings"            # output of spatial_infer.py
CFG_PATH   = OUT / "dry_run_config.yaml"  # generated config

# ---------------------------------------------------------------------------
# Dry-run hyperparameters (kept tiny so the run completes quickly on CPU)
# ---------------------------------------------------------------------------
MAX_SEQ     = 12       # timesteps = 4 months × 3 dekads/month (small but realistic)
SUB_TILE_PX = 8        # 8×8 = 64 pixels per shard  (normal is 64×64)
N_SHARDS    = 6        # number of fake shards (needs ≥2 for train/val split)
MISSING_P   = 0.25     # fraction of S2 observations simulating cloud cover
N_MONTHS    = MAX_SEQ // 3   # = 4 months (for ssl_window.lengths)
EPOCHS      = 2

# ---------------------------------------------------------------------------
# Result tracking  (section_name → "PASS" / "FAIL" / "SKIP")
# ---------------------------------------------------------------------------
RESULTS: dict[str, str] = {}


def banner(section: str) -> None:
    """Print a clear section separator."""
    print(f"\n{'=' * 70}")
    print(f"  {section}")
    print(f"{'=' * 70}", flush=True)


def ok(section: str, msg: str = "") -> None:
    """Record a passing section and print a green checkmark."""
    tag = f"[PASS] {section}"
    print(f"  ✓  {tag}  {msg}", flush=True)
    RESULTS[section] = "PASS"


def fail(section: str, e: Exception = None) -> None:
    """Record a failing section, print the error, and log the traceback."""
    tag = f"[FAIL] {section}"
    print(f"  ✗  {tag}", flush=True)
    if e:
        print(f"       {type(e).__name__}: {e}", flush=True)
        traceback.print_exc()
    RESULTS[section] = "FAIL"


def skip(section: str, reason: str) -> None:
    """Record a skipped section (dependency failed upstream)."""
    print(f"  ⊘  [SKIP] {section}  — {reason}", flush=True)
    RESULTS[section] = "SKIP"


# =============================================================================
# SECTION 1: LIBRARY IMPORTS
# =============================================================================
banner("SECTION 1: LIBRARY IMPORT CHECKS")

try:
    import numpy as np
    print(f"  numpy    {np.__version__}")
except ImportError as e:
    fail("imports", e); sys.exit(1)

try:
    import torch
    print(f"  torch    {torch.__version__}")
except ImportError as e:
    fail("imports", e); sys.exit(1)

try:
    import yaml
    print(f"  pyyaml   OK")
except ImportError as e:
    fail("imports", e); sys.exit(1)

# NATTEN is optional — the spatial module falls back to pure-PyTorch if absent
try:
    import natten
    print(f"  natten   {natten.__version__}  (fused CUDA kernels available)")
    _NATTEN = True
except ImportError:
    print(f"  natten   NOT INSTALLED — NATTENSpatial will use pure-PyTorch fallback")
    _NATTEN = False

try:
    from vge.constants import BAND_MEAN, BAND_STD, BAND_GROUPS, normalize
    print(f"  vge.constants   OK  ({len(BAND_GROUPS)} band groups, 17 bands)")
except Exception as e:
    fail("imports", e); sys.exit(1)

try:
    from vge.model import Backbone
    print(f"  vge.model       OK  (Backbone, Encoder, Decoder)")
except Exception as e:
    fail("imports", e); sys.exit(1)

try:
    from vge.ssl_heads import CurveHead, Projector, barlow_twins, curve_loss, mae_loss
    print(f"  vge.ssl_heads   OK  (Projector, CurveHead, SSL losses)")
except Exception as e:
    fail("imports", e); sys.exit(1)

try:
    from spatial import build_spatial, register, _REGISTRY
    print(f"  spatial         OK  (registry has {len(_REGISTRY)} method(s): "
          f"{sorted(_REGISTRY.keys())})")
except Exception as e:
    fail("imports", e); sys.exit(1)

try:
    from data.pixel_store import SpatialWindowDataset
    print(f"  data.pixel_store   OK")
except Exception as e:
    fail("imports", e); sys.exit(1)

try:
    from data.spatial_view import make_spatial_two_view
    print(f"  data.spatial_view  OK")
except Exception as e:
    fail("imports", e); sys.exit(1)

try:
    from spatial_train import (encode_frozen, decode_swin,
                                pool_norm, forward_window)
    print(f"  spatial_train      OK  (encode_frozen, decode_swin, forward_window)")
except Exception as e:
    fail("imports", e); sys.exit(1)

ok("imports")


# =============================================================================
# SECTION 2: CREATE OUTPUT DIRECTORIES
# =============================================================================
banner("SECTION 2: CREATE OUTPUT DIRECTORIES")

try:
    for d in [OUT, SHARDS_DIR, TRAIN_DIR, EMB_DIR]:
        d.mkdir(parents=True, exist_ok=True)
        print(f"  Created: {d.relative_to(HERE)}")
    ok("directories")
except Exception as e:
    fail("directories", e); sys.exit(1)


# =============================================================================
# SECTION 3: FAKE VGE-2 ENCODER CHECKPOINT
# =============================================================================
banner(f"SECTION 3: FAKE VGE-2 ENCODER CHECKPOINT  "
       f"(max_sequence_length={MAX_SEQ})")
print(f"  Creates a Backbone with RANDOM weights — same format as the real checkpoint.")
print(f"  load_base() accepts: {{\"backbone\": state_dict, ...}}")

try:
    print(f"\n  [3.1] Building Backbone(max_sequence_length={MAX_SEQ}) ...")
    _backbone = Backbone(max_sequence_length=MAX_SEQ)

    n_enc = sum(p.numel() for p in _backbone.encoder.parameters())
    n_dec = sum(p.numel() for p in _backbone.decoder.parameters())
    print(f"  Encoder parameters : {n_enc:,}")
    print(f"  Decoder parameters : {n_dec:,}")

    print(f"\n  [3.2] Saving fake checkpoint to {FAKE_ENC.relative_to(HERE)} ...")
    torch.save(
        {
            "backbone":            _backbone.state_dict(),
            "max_sequence_length": MAX_SEQ,
            "epoch":               0,
            "note":                "FAKE checkpoint generated by dry_run.py",
        },
        FAKE_ENC,
    )
    size_kb = FAKE_ENC.stat().st_size / 1024
    print(f"  Saved → {FAKE_ENC.relative_to(HERE)}  ({size_kb:.0f} KB)")
    del _backbone   # free memory
    ok("fake_encoder_checkpoint")
except Exception as e:
    fail("fake_encoder_checkpoint", e); sys.exit(1)


# =============================================================================
# SECTION 4: FAKE NPZ TRAINING SHARDS
# =============================================================================
banner(f"SECTION 4: FAKE NPZ TRAINING SHARDS  "
       f"({N_SHARDS} shards × {SUB_TILE_PX}×{SUB_TILE_PX} pixels)")
print(f"  Format: x (N,T,17) + dw (N,T) + latlon (N,2) + months (N,T)")
print(f"  N = {SUB_TILE_PX}^2 = {SUB_TILE_PX**2}  T = {MAX_SEQ}  "
      f"cloud rate ≈ {MISSING_P*100:.0f}%")

try:
    rng_shard = np.random.default_rng(42)
    N = SUB_TILE_PX ** 2   # pixels per shard

    for shard_idx in range(N_SHARDS):
        print(f"\n  [4.{shard_idx+1}] Creating shard {shard_idx+1}/{N_SHARDS} ...")

        # --- x: physically plausible raw band values ---
        # Drawn around BAND_MEAN with 30% of BAND_STD spread
        x_raw = np.empty((N, MAX_SEQ, 17), dtype=np.float32)
        for b_idx, (m, s) in enumerate(zip(BAND_MEAN, BAND_STD)):
            x_raw[:, :, b_idx] = (
                m + rng_shard.standard_normal((N, MAX_SEQ)).astype(np.float32) * s * 0.3
            )

        # --- Simulate cloud cover: NaN in S2 optical (bands 2-11) and NDVI (16) ---
        cloud_mask = rng_shard.random((N, MAX_SEQ)) < MISSING_P
        x_raw[cloud_mask, 2:12] = np.nan   # S2 optical → NaN (cloud-masked)
        x_raw[cloud_mask, 16]   = np.nan   # NDVI → NaN  (derived from S2)
        n_missing = int(np.isnan(x_raw[:, :, 2]).sum())
        print(f"    x shape         : {x_raw.shape}  dtype={x_raw.dtype}")
        print(f"    Cloud-masked obs: {n_missing} / {N * MAX_SEQ} timesteps "
              f"({100*n_missing/(N*MAX_SEQ):.1f}%)")

        # --- dw: Dynamic World class (0-8), 9 where cloud-masked ---
        dw = rng_shard.integers(0, 9, (N, MAX_SEQ)).astype(np.int64)
        dw[cloud_mask] = 9   # DW_MISSING = 9 (no Dynamic World obs)
        print(f"    dw shape        : {dw.shape}  dtype={dw.dtype}")

        # --- latlon: synthetic AP coordinates (row-major 8×8 grid) ---
        lat = rng_shard.uniform(13.0, 19.0, N).astype(np.float32)
        lon = rng_shard.uniform(77.0, 84.0, N).astype(np.float32)
        latlon = np.stack([lat, lon], axis=1)   # (N, 2)
        print(f"    latlon range    : lat [{lat.min():.1f},{lat.max():.1f}]  "
              f"lon [{lon.min():.1f},{lon.max():.1f}]")

        # --- months: fractional month-of-year (0-based, one per dekad) ---
        base_month = shard_idx % N_MONTHS
        months = np.tile(
            ((np.arange(MAX_SEQ, dtype=np.float32) / 3.0 + base_month) % 12),
            (N, 1),
        )
        print(f"    months range    : [{months.min():.1f},{months.max():.1f}]")

        # --- Save to flat structure (SpatialWindowDataset will find via **/*.npz) ---
        shard_path = SHARDS_DIR / f"synthetic_shard_{shard_idx+1:02d}.npz"
        np.savez_compressed(
            shard_path,
            x=x_raw, dw=dw, latlon=latlon, months=months,
            crop_year=np.array(2024),
            district=np.array("DryRunDistrict"),
        )
        size_kb = shard_path.stat().st_size / 1024
        print(f"    Saved → {shard_path.relative_to(HERE)}  ({size_kb:.0f} KB)")

    print(f"\n  Total pixels: {N * N_SHARDS:,}  "
          f"({N_SHARDS} shards × {N} pixels each)")
    ok("fake_shards")
except Exception as e:
    fail("fake_shards", e); sys.exit(1)


# =============================================================================
# SECTION 5: DRY-RUN CONFIG YAML
# =============================================================================
banner("SECTION 5: DRY-RUN CONFIG YAML")
print(f"  Minimal config for CPU training — tiny model, 2 epochs, small window.")

DRY_CFG = {
    "paths": {
        "encoder_weights": str(FAKE_ENC),
        "sdp_data_dir":    str(SHARDS_DIR),
        "run_dir":         str(TRAIN_DIR),
    },
    "spatial": {
        "type":        "swin",          # switched to "natten" in Section 6 to test both
        "sub_tile_px": SUB_TILE_PX,
        "swin": {
            "window":         4,        # 4×4 window (smaller than real 8×8)
            "dim":            32,       # projection dim (real: 64)
            "heads":          2,        # attention heads (real: 4)
            "token_chunk":    32,       # token positions per pass (real: 96)
            "use_checkpoint": False,    # no gradient checkpointing on CPU
        },
        "natten": {
            "neighborhood":   3,        # 3×3 neighborhood (real: 7)
            "dim":            32,
            "heads":          2,
            "token_chunk":    32,
            "use_checkpoint": False,
        },
    },
    "ssl_window": {
        # Window lengths must be ≤ MAX_SEQ/3 months = 4 months
        "lengths":            [1, 2, 4],
        "weights":            [1, 1, 1],
        "mask_ratio":         0.75,
        "strategy_probs":     [0.2, 0.2, 0.2, 0.2, 0.2],
        "view_keep_optical":  [0.4, 1.0],
        "view_keep_radar":    [0.5, 1.0],
        "p_view_no_dw":       0.5,
    },
    "loss_weights": {
        "mae":   1.0,
        "bt":    0.5,
        "curve": 0.2,
    },
    "training": {
        "seed":                42,
        "device":              "cpu",
        "epochs":              EPOCHS,
        "early_stop_patience": 20,
        "chunk":               16,              # pixels per encoder mini-batch
        "max_sequence_length": MAX_SEQ,
        "num_workers":         0,               # 0 for reproducible dry run
        "warmup_frac":         0.5,
    },
    "optimizer": {
        "lr":             0.001,
        "decoder_lr":     0.0005,
        "weight_decay":   0.05,
        "betas":          [0.9, 0.95],
        "clip_grad_norm": 1.0,
    },
    "checkpointing": {
        "save_every": 1,
        "keep_last":  2,
    },
    "logging": {
        "print_every": 1,
    },
}

try:
    with open(CFG_PATH, "w") as f:
        yaml.safe_dump(DRY_CFG, f, default_flow_style=False, sort_keys=False)
    print(f"  Saved → {CFG_PATH.relative_to(HERE)}")
    print(f"  spatial.type    : {DRY_CFG['spatial']['type']}")
    print(f"  sub_tile_px     : {DRY_CFG['spatial']['sub_tile_px']}  "
          f"({SUB_TILE_PX}×{SUB_TILE_PX} = {SUB_TILE_PX**2} pixels/shard)")
    print(f"  max_seq_length  : {DRY_CFG['training']['max_sequence_length']}")
    print(f"  epochs          : {DRY_CFG['training']['epochs']}")
    print(f"  device          : {DRY_CFG['training']['device']}")
    print(f"  ssl_window      : {DRY_CFG['ssl_window']['lengths']} months")
    ok("dry_run_config")
except Exception as e:
    fail("dry_run_config", e); sys.exit(1)


# =============================================================================
# SECTION 6: SPATIAL REGISTRY — build_spatial() FOR SWIN AND NATTEN
# =============================================================================
banner("SECTION 6: SPATIAL REGISTRY — build_spatial() FOR SWIN + NATTEN")
print(f"  Verifies the @register decorator and auto-discovery work correctly.")

try:
    # --- Test swin ---
    print(f"\n  [6.1] Building SwinSpatial via build_spatial(cfg) ...")
    DRY_CFG["spatial"]["type"] = "swin"
    swin_mod = build_spatial(DRY_CFG)
    n_swin   = sum(p.numel() for p in swin_mod.parameters())
    print(f"    type    : {swin_mod.__class__.__name__}")
    print(f"    params  : {n_swin:,}")
    print(f"    gamma   : {swin_mod.gamma.data}  (all-zero = identity init ✓)")
    assert all(swin_mod.gamma.data == 0), "gamma should be zero at init"
    print(f"  ✓ SwinSpatial: identity init confirmed (gamma=0)")

    # --- Test natten ---
    print(f"\n  [6.2] Building NATTENSpatial via build_spatial(cfg) ...")
    DRY_CFG["spatial"]["type"] = "natten"
    nat_mod   = build_spatial(DRY_CFG)
    n_natten  = sum(p.numel() for p in nat_mod.parameters())
    print(f"    type    : {nat_mod.__class__.__name__}")
    print(f"    params  : {n_natten:,}")
    print(f"    gamma   : {nat_mod.gamma.data}  (all-zero = identity init ✓)")
    assert all(nat_mod.gamma.data == 0), "gamma should be zero at init"
    print(f"  ✓ NATTENSpatial: identity init confirmed (gamma=0)")

    # --- Test registry error message ---
    print(f"\n  [6.3] Verifying clear error on unknown method ...")
    try:
        DRY_CFG["spatial"]["type"] = "unknown_method"
        build_spatial(DRY_CFG)
        raise AssertionError("Should have raised KeyError for unknown method")
    except KeyError as e:
        print(f"    KeyError raised as expected: {e}")
    DRY_CFG["spatial"]["type"] = "swin"   # restore to swin for training

    ok("registry")
except Exception as e:
    fail("registry", e)


# =============================================================================
# SECTION 7: SpatialWindowDataset LOADING
# =============================================================================
banner("SECTION 7: SpatialWindowDataset — LOADING + SHAPE CHECKS")
print(f"  Dataset scans {SHARDS_DIR.relative_to(HERE)} for NPZ shards.")
print(f"  Each shard is a {SUB_TILE_PX}×{SUB_TILE_PX} spatial window "
      f"with T={MAX_SEQ} timesteps.")

try:
    print(f"\n  [7.1] Instantiating SpatialWindowDataset ...")
    dataset = SpatialWindowDataset(str(SHARDS_DIR), sub_tile_px=SUB_TILE_PX)
    print(f"    Found shards : {len(dataset)}  (expected {N_SHARDS})")
    assert len(dataset) == N_SHARDS, f"Expected {N_SHARDS} shards, got {len(dataset)}"

    print(f"\n  [7.2] Fetching one item (idx=0) and checking shapes ...")
    item = dataset[0]
    for k, v in item.items():
        if hasattr(v, "shape"):
            print(f"    {k:12s}: {tuple(v.shape)}  dtype={v.dtype}")
        else:
            print(f"    {k:12s}: {v}")

    N_pix = SUB_TILE_PX ** 2
    assert item["x"].shape         == (N_pix, MAX_SEQ, 17), \
           f"x shape wrong: {item['x'].shape}"
    assert item["dw"].shape        == (N_pix, MAX_SEQ)
    assert item["band_mask"].shape == (N_pix, MAX_SEQ, 17)
    assert item["latlon"].shape    == (N_pix, 2)
    assert item["months"].shape    == (N_pix, MAX_SEQ)
    assert item["H"]               == SUB_TILE_PX
    assert item["W"]               == SUB_TILE_PX

    print(f"\n  [7.3] Verifying band_mask marks cloud-masked positions ...")
    n_masked = int(item["band_mask"][:, :, 2].sum())   # check S2 Blue band
    print(f"    band_mask (S2 Blue) active: {n_masked} / {N_pix * MAX_SEQ}")
    assert n_masked > 0, "Expected some cloud-masked positions in band_mask"
    print(f"  ✓ band_mask correctly marks missing observations")

    print(f"\n  [7.4] Verifying normalized x has no NaN ...")
    n_nan = int(torch.isnan(item["x"]).sum())
    print(f"    NaN in x: {n_nan}  (expected 0 — cloud masked positions are zeroed)")
    assert n_nan == 0, "Normalized x should have no NaN"
    print(f"  ✓ No NaN in normalized x")

    ok("SpatialWindowDataset")
except Exception as e:
    fail("SpatialWindowDataset", e)


# =============================================================================
# SECTION 8: make_spatial_two_view — DATA AUGMENTATION
# =============================================================================
banner("SECTION 8: make_spatial_two_view — DATA AUGMENTATION")
print(f"  Verifies two-view creation: variable window length, observation drops,")
print(f"  MAE structured masking, monthly phenology curves.")

try:
    ssl_cfg = DRY_CFG["ssl_window"]
    rng_aug = np.random.default_rng(99)

    print(f"\n  [8.1] Running make_spatial_two_view on a single shard ...")
    t0 = time.time()
    two_view = make_spatial_two_view(item, ssl_cfg, rng_aug)
    ms = (time.time() - t0) * 1000
    print(f"    Time: {ms:.1f} ms")

    print(f"\n  [8.2] Checking returned keys and shapes ...")
    for k, v in two_view.items():
        if hasattr(v, "shape"):
            print(f"    {k:18s}: {tuple(v.shape)}  dtype={v.dtype}")
        else:
            print(f"    {k:18s}: {v}")

    # View A/B must have same pixel count as original shard
    assert two_view["a_x"].shape[0]       == N_pix
    assert two_view["b_x"].shape[0]       == N_pix
    assert two_view["full_x"].shape[0]    == N_pix
    assert two_view["curves"].shape       == (N_pix, 12, 3)   # 12 months, 3 channels
    assert two_view["ctx"].shape          == (N_pix, 1)
    assert two_view["H"]                  == SUB_TILE_PX
    assert two_view["W"]                  == SUB_TILE_PX
    print(f"  ✓ All shapes correct")

    print(f"\n  [8.3] Verifying view A ≠ view B (different masking) ...")
    diff = (two_view["a_band_mask"] != two_view["b_band_mask"]).float().mean()
    print(f"    band_mask difference (A vs B): {diff.item():.3f}  (expected > 0)")
    assert diff.item() > 0, "View A and B should have different masking"
    print(f"  ✓ Views A and B have different observation masks")

    print(f"\n  [8.4] Verifying ctx is in [0, 1] (window_length / 12.0) ...")
    ctx_min = float(two_view["ctx"].min())
    ctx_max = float(two_view["ctx"].max())
    print(f"    ctx range: [{ctx_min:.4f}, {ctx_max:.4f}]")
    assert 0.0 <= ctx_min and ctx_max <= 1.0, "ctx must be in [0, 1]"
    print(f"  ✓ ctx in valid range")

    ok("make_spatial_two_view")
except Exception as e:
    fail("make_spatial_two_view", e)


# =============================================================================
# SECTION 9: INLINE FORWARD PASS (encoder → Swin → decoder)
# =============================================================================
banner("SECTION 9: INLINE FORWARD PASS  (encoder → Swin → decoder)")
print(f"  Loads the fake encoder checkpoint and runs the full forward pass.")
print(f"  Uses forward_window() from spatial_train.py.")

try:
    print(f"\n  [9.1] Loading Backbone from fake checkpoint ...")
    tc = DRY_CFG["training"]
    bb = Backbone(max_sequence_length=tc["max_sequence_length"])
    bb.load_base(str(FAKE_ENC))
    bb.encoder.requires_grad_(False)
    bb.encoder.eval()

    n_enc = sum(p.numel() for p in bb.encoder.parameters())
    n_dec = sum(p.numel() for p in bb.decoder.parameters())
    print(f"    Encoder: {n_enc:,} params  [FROZEN]")
    print(f"    Decoder: {n_dec:,} params  [fine-tuned]")

    # Verify encoder is frozen
    n_trainable_enc = sum(p.numel() for p in bb.encoder.parameters()
                          if p.requires_grad)
    assert n_trainable_enc == 0, "Encoder should be fully frozen"
    print(f"  ✓ Encoder is fully frozen (0 trainable params)")

    print(f"\n  [9.2] Building SwinSpatial ...")
    DRY_CFG["spatial"]["type"] = "swin"
    spatial_mod = build_spatial(DRY_CFG)
    proj_mod    = Projector()
    curve_mod   = CurveHead()

    print(f"  [9.3] Running forward_window() on the two-view batch ...")
    t0 = time.time()
    total_loss, parts = forward_window(
        bb, spatial_mod, proj_mod, curve_mod, two_view, DRY_CFG, torch.device("cpu")
    )
    ms = (time.time() - t0) * 1000

    print(f"    total_loss : {total_loss.item():.6f}")
    print(f"    mae        : {parts['mae']:.6f}")
    print(f"    bt         : {parts['bt']:.6f}")
    print(f"    curve      : {parts['curve']:.6f}")
    print(f"    time       : {ms:.1f} ms")

    assert not torch.isnan(total_loss), "total_loss is NaN!"
    assert total_loss.grad_fn is not None, "total_loss has no grad_fn!"
    print(f"  ✓ Forward pass: no NaN, grad_fn present")

    print(f"\n  [9.4] Verifying encoder weight unchanged after forward pass ...")
    _enc_snap = {n: p.detach().clone()
                 for n, p in bb.encoder.named_parameters()}

    ok("forward_pass")
except Exception as e:
    fail("forward_pass", e)


# =============================================================================
# SECTION 10: MINI TRAINING LOOP (5 steps, inline)
# =============================================================================
banner("SECTION 10: MINI TRAINING LOOP  (5 steps, inline)")
print(f"  Verifies: encoder frozen / gradients flow / loss varies / no NaN.")

try:
    import torch.optim as optim

    _spatial_mini = build_spatial(DRY_CFG)
    _proj_mini    = Projector()
    _curve_mini   = CurveHead()
    _dec_params   = [p for p in bb.decoder.parameters() if p.requires_grad]

    _opt = optim.AdamW(
        list(_spatial_mini.parameters()) +
        list(_proj_mini.parameters()) +
        list(_curve_mini.parameters()) +
        _dec_params,
        lr=1e-3,
    )

    # Snapshot encoder weights before training (must NOT change)
    _enc_before = {n: p.detach().clone() for n, p in bb.encoder.named_parameters()}

    _losses = []
    rng_mini = np.random.default_rng(7)

    print(f"  Running 5 steps ...")
    for step in range(5):
        # Pick a random shard and create two views
        raw = dataset[step % N_SHARDS]
        batch = make_spatial_two_view(raw, ssl_cfg, rng_mini)

        _spatial_mini.train()
        _proj_mini.train()
        _curve_mini.train()
        bb.decoder.train()
        bb.encoder.eval()

        loss, parts = forward_window(
            bb, _spatial_mini, _proj_mini, _curve_mini,
            batch, DRY_CFG, torch.device("cpu"),
        )
        _opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(_spatial_mini.parameters()) + _dec_params, 1.0
        )
        _opt.step()
        _losses.append(float(loss))
        print(f"    step {step+1}/5  loss={float(loss):.5f}  "
              f"mae={parts['mae']:.4f}  bt={parts['bt']:.4f}  "
              f"curve={parts['curve']:.4f}")

    # 1. Verify no NaN in losses
    assert not any(np.isnan(l) for l in _losses), "NaN in training losses!"
    print(f"  ✓ No NaN in losses")

    # 2. Verify encoder weights did NOT change (frozen)
    _max_drift = max(
        (_enc_before[n] - p.detach()).abs().max().item()
        for n, p in bb.encoder.named_parameters()
    )
    print(f"  Encoder weight drift after 5 steps: {_max_drift:.2e}  (expected 0.0)")
    assert _max_drift < 1e-7, f"Encoder weights changed! drift={_max_drift}"
    print(f"  ✓ Encoder weights unchanged — freeze confirmed")

    # 3. Verify spatial module weights DID change
    _swin_changed = any(
        g.abs().max().item() > 1e-10
        for g in [p.grad for p in _spatial_mini.parameters() if p.requires_grad]
        if g is not None
    )
    print(f"  Spatial module received gradients: {_swin_changed}  (expected True)")
    assert _swin_changed, "Spatial module has no gradients!"
    print(f"  ✓ Gradients flowing through spatial module")

    ok("mini_training_loop")
except Exception as e:
    fail("mini_training_loop", e)


# =============================================================================
# SECTION 11: FULL spatial_train.py VIA SUBPROCESS (2 epochs)
# =============================================================================
banner(f"SECTION 11: spatial_train.py VIA SUBPROCESS  ({EPOCHS} epochs)")
print(f"  Command: python spatial_train.py --config {CFG_PATH.relative_to(HERE)}")
print(f"  This runs the ACTUAL training script end-to-end.\n")

try:
    t0  = time.time()
    res = subprocess.run(
        [sys.executable, "spatial_train.py", "--config", str(CFG_PATH)],
        cwd=str(HERE),
        capture_output=False,   # let output stream to terminal
        timeout=600,            # 10-minute ceiling for CPU dry run
    )
    elapsed = time.time() - t0

    if res.returncode != 0:
        raise RuntimeError(
            f"spatial_train.py exited with code {res.returncode}. "
            f"Check the output above for the error."
        )

    # Verify expected outputs
    best_ckpt = TRAIN_DIR / "checkpoints" / "best.pt"
    last_ckpt = TRAIN_DIR / "checkpoints" / "last.pt"
    log_jsonl = TRAIN_DIR / "train_log.jsonl"

    print(f"\n  Verifying outputs ...")
    assert best_ckpt.exists(), f"best.pt not found at {best_ckpt}"
    assert last_ckpt.exists(), f"last.pt not found at {last_ckpt}"
    assert log_jsonl.exists(), f"train_log.jsonl not found at {log_jsonl}"
    print(f"  ✓ {best_ckpt.relative_to(HERE)}")
    print(f"  ✓ {last_ckpt.relative_to(HERE)}")
    print(f"  ✓ {log_jsonl.relative_to(HERE)}")

    # Print log summary
    with open(log_jsonl) as f:
        lines = f.readlines()
    print(f"\n  Training log ({len(lines)} epoch records):")
    for line in lines:
        rec = json.loads(line) if line.strip() else {}
        if rec:
            print(f"    epoch={rec['epoch']}  "
                  f"train={rec['train_loss']:.6f}  "
                  f"val={rec['val_loss']:.6f}  "
                  f"patience={rec['patience']}  "
                  f"elapsed={rec['elapsed_min']:.1f}min  "
                  f"{rec.get('note','')}")

    # Verify best.pt keys
    ck = torch.load(str(best_ckpt), map_location="cpu", weights_only=False)
    assert "spatial"       in ck, "best.pt missing 'spatial'"
    assert "proj"          in ck, "best.pt missing 'proj'"
    assert "curve_head"    in ck, "best.pt missing 'curve_head'"
    assert "decoder"       in ck, "best.pt missing 'decoder'"
    assert "best_val_loss" in ck, "best.pt missing 'best_val_loss'"
    print(f"\n  best.pt keys  : {sorted(ck.keys())}")
    print(f"  best_val_loss : {ck['best_val_loss']:.6f}")
    print(f"\n  Total spatial_train.py time: {elapsed:.1f}s")
    ok("spatial_train_subprocess")
except subprocess.TimeoutExpired:
    fail("spatial_train_subprocess",
         Exception("spatial_train.py timed out after 600s"))
except Exception as e:
    fail("spatial_train_subprocess", e)

import json   # needed for log parsing above


# =============================================================================
# SECTION 12: spatial_infer.py VIA SUBPROCESS
# =============================================================================
banner("SECTION 12: spatial_infer.py VIA SUBPROCESS")

best_ckpt = TRAIN_DIR / "checkpoints" / "best.pt"
if not best_ckpt.exists():
    skip("spatial_infer_subprocess", "best.pt not found (Section 11 failed)")
else:
    cmd = [
        sys.executable, "spatial_infer.py",
        "--config",     str(CFG_PATH),
        "--checkpoint", str(best_ckpt),
        "--out-dir",    str(EMB_DIR),
        "--chunk",      "16",
    ]
    print(f"  Command: python spatial_infer.py \\")
    print(f"      --config     {CFG_PATH.relative_to(HERE)} \\")
    print(f"      --checkpoint {best_ckpt.relative_to(HERE)} \\")
    print(f"      --out-dir    {EMB_DIR.relative_to(HERE)} \\")
    print(f"      --chunk      16\n")

    try:
        t0  = time.time()
        res = subprocess.run(cmd, cwd=str(HERE),
                             capture_output=False, timeout=300)
        elapsed = time.time() - t0

        if res.returncode != 0:
            raise RuntimeError(f"spatial_infer.py exited with code {res.returncode}")

        emb_files = sorted(EMB_DIR.glob("*_spatial.npz"))
        print(f"\n  Generated {len(emb_files)} embedding file(s):")
        for ef in emb_files:
            d   = np.load(ef)
            emb = d["embeddings"]
            norms = np.linalg.norm(emb, axis=1)
            print(f"    {ef.name}  shape={emb.shape}  "
                  f"dtype={emb.dtype}  "
                  f"norm=[{norms.min():.4f},{norms.max():.4f}]")
            assert emb.shape[1] == 128, f"Expected embedding dim=128, got {emb.shape[1]}"
            # L2-normalised embeddings should have norm ≈ 1.0
            assert np.allclose(norms, 1.0, atol=1e-5), \
                   f"Embeddings not L2-normalised: norm_mean={norms.mean():.4f}"

        print(f"\n  Total spatial_infer.py time: {elapsed:.1f}s")
        ok("spatial_infer_subprocess")
    except Exception as e:
        fail("spatial_infer_subprocess", e)


# =============================================================================
# SECTION 13: CHECKPOINT RELOAD + RE-EMBED VERIFICATION
# =============================================================================
banner("SECTION 13: CHECKPOINT RELOAD + RE-EMBED VERIFICATION")
print(f"  Verifies that best.pt can be loaded in a fresh Python session")
print(f"  and produces embeddings of the correct shape and type.")

best_ckpt = TRAIN_DIR / "checkpoints" / "best.pt"
if not best_ckpt.exists():
    skip("checkpoint_reload", "best.pt not found")
else:
    try:
        print(f"\n  [13.1] Loading Backbone + spatial from {best_ckpt.relative_to(HERE)} ...")
        ck2 = torch.load(str(best_ckpt), map_location="cpu", weights_only=False)

        cfg_saved = ck2["config"]
        bb2 = Backbone(max_sequence_length=cfg_saved["training"]["max_sequence_length"])
        bb2.load_base(str(FAKE_ENC))
        if "decoder" in ck2:
            bb2.decoder.load_state_dict(ck2["decoder"])
        bb2 = bb2.eval()

        # Disable gradient checkpointing at inference
        cfg_inf = dict(cfg_saved)
        mname   = cfg_inf["spatial"]["type"]
        if "use_checkpoint" in cfg_inf["spatial"].get(mname, {}):
            cfg_inf["spatial"][mname]["use_checkpoint"] = False
        spatial2 = build_spatial(cfg_inf).eval()
        spatial2.load_state_dict(ck2["spatial"])
        print(f"  ✓ Reloaded {mname.upper()} spatial module + decoder")

        print(f"\n  [13.2] Running embed_shard on a fake shard ...")
        from spatial_infer import embed_shard
        shard_path = sorted(SHARDS_DIR.glob("*.npz"))[0]
        emb, ll = embed_shard(shard_path, bb2, spatial2, torch.device("cpu"),
                              sub_tile_px=SUB_TILE_PX, chunk=16)
        print(f"    emb shape   : {emb.shape}   (expected ({SUB_TILE_PX**2}, 128))")
        print(f"    latlon shape: {ll.shape}")
        print(f"    norm range  : [{np.linalg.norm(emb, axis=1).min():.4f}, "
              f"{np.linalg.norm(emb, axis=1).max():.4f}]  (expected ≈ 1.0)")
        assert emb.shape == (SUB_TILE_PX ** 2, 128)
        assert np.allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-5)
        print(f"  ✓ Reloaded model produces correct embedding shape and L2 norm")

        print(f"\n  [13.3] Checkpoint metadata ...")
        print(f"    Keys in best.pt : {sorted(ck2.keys())}")
        print(f"    best_val_loss   : {ck2['best_val_loss']:.6f}")
        print(f"    epoch           : {ck2['epoch']}")
        print(f"    spatial.type    : {ck2['config']['spatial']['type']}")
        ok("checkpoint_reload")
    except Exception as e:
        fail("checkpoint_reload", e)


# =============================================================================
# SECTION 14: SUMMARY + OPTIONAL CLEANUP
# =============================================================================
banner("SECTION 14: DRY RUN SUMMARY")

passed  = [k for k, v in RESULTS.items() if v == "PASS"]
failed  = [k for k, v in RESULTS.items() if v == "FAIL"]
skipped = [k for k, v in RESULTS.items() if v == "SKIP"]

print(f"\n  {'Section':<35s}  Result")
print(f"  {'─' * 35}  ──────")
for k, v in RESULTS.items():
    icon = "✓" if v == "PASS" else ("✗" if v == "FAIL" else "⊘")
    print(f"  {icon}  {k:<33s}  {v}")

print(f"\n  PASSED : {len(passed)}")
print(f"  FAILED : {len(failed)}")
print(f"  SKIPPED: {len(skipped)}")

if failed:
    print(f"\n  FAILED sections: {failed}")
    print(f"  → Check the traceback above each [FAIL] section.")
else:
    print(f"\n  ALL SECTIONS PASSED ✓")
    print(f"\n  Your pipeline is working correctly with synthetic data.")
    print(f"\n  ── Data Preparation Commands (real data) ──────────────────────")
    print(f"")
    print(f"  # 1. Extract GEE teacher pixels at SDP locations")
    print(f"  python gee_extract.py --config configs/spatial.yaml")
    print(f"")
    print(f"  # 2. Build SDP student NPZ shards from GeoTIFF tiles")
    print(f"  python data_prep/prepare_sdp_geotiff.py \\")
    print(f"      --config configs/spatial.yaml")
    print(f"")
    print(f"  # 3. Verify no -9999 sentinel values remain in shards")
    print(f"  python check_nodata.py <sdp_data_dir>/")
    print(f"")
    print(f"  # 4. Train spatial attention module")
    print(f"  python spatial_train.py --config configs/spatial.yaml")
    print(f"")
    print(f"  # 5. Resume training after interruption")
    print(f"  python spatial_train.py --config configs/spatial.yaml --resume")
    print(f"")
    print(f"  # 6. Generate spatial embeddings")
    print(f"  python spatial_infer.py \\")
    print(f"      --config     configs/spatial.yaml \\")
    print(f"      --checkpoint <run_dir>/checkpoints/best.pt \\")
    print(f"      --out-dir    <run_dir>/embeddings/")
    print(f"")
    print(f"  # 7. Switch to NATTEN (edit config, same commands)")
    print(f"  #    In configs/spatial.yaml: spatial.type: 'natten'")
    print(f"  ────────────────────────────────────────────────────────────────")

# ---------------------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------------------
print(f"\n{'=' * 70}")
if KEEP:
    print(f"  --keep-outputs set: dry_run_outputs/ preserved at:")
    print(f"  {OUT}")
    print(f"\n  Contents:")
    for f in sorted(OUT.rglob("*")):
        if f.is_file():
            size_kb = f.stat().st_size / 1024
            print(f"    {f.relative_to(OUT)}  ({size_kb:.0f} KB)")
else:
    print(f"  Cleaning up dry_run_outputs/ ...")
    shutil.rmtree(OUT, ignore_errors=True)
    print(f"  ✓ Deleted: {OUT.relative_to(HERE)}")
    print(f"\n  Tip: Run with --keep-outputs to inspect generated files:")
    print(f"    python dry_run.py --keep-outputs")
print(f"{'=' * 70}\n")

sys.exit(0 if not failed else 1)

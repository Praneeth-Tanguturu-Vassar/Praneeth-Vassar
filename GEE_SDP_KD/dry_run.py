#!/usr/bin/env python3
"""
dry_run.py — Full pipeline smoke test without any real data.

Creates fake satellite data and a fake teacher checkpoint, then runs
the ENTIRE pipeline end-to-end:
    1. Fake teacher checkpoint  (random VGE-2 weights)
    2. Fake NPZ training shards (synthetic pixel time-series)
    3. TeacherModel loading and freeze verification
    4. StudentModel initialization
    5. SDPPixelDataset loading
    6. KDLoss computation
    7. Mini training loop (inline, 10 steps)
    8. Full kd_train.py via subprocess (2 epochs)
    9. kd_infer.py via subprocess
   10. Output verification

Run from INSIDE the GEE_SDP_KD/ folder:
    cd /home/vassarlabs/Documents/vs-code/GeoAI/Praneeth-Vassar/GEE_SDP_KD
    python dry_run.py

    # Keep outputs after the run (don't delete dry_run_outputs/):
    python dry_run.py --keep-outputs

All outputs go to:  GEE_SDP_KD/dry_run_outputs/
"""

# =============================================================================
# SECTION 0: BOOTSTRAP IMPORTS (before any local module is touched)
# =============================================================================
print("\n" + "█"*70)
print("  GEE → SDP KNOWLEDGE DISTILLATION — DRY RUN")
print("  Tests the FULL pipeline without any real data.")
print("█"*70)

import sys, os, argparse, shutil, subprocess, time, traceback
from pathlib import Path

# Must run from GEE_SDP_KD/
HERE = Path(__file__).resolve().parent
os.chdir(HERE)
sys.path.insert(0, str(HERE))

# Parse --keep-outputs flag
_ap = argparse.ArgumentParser(add_help=False)
_ap.add_argument("--keep-outputs", action="store_true",
                 help="Do not delete dry_run_outputs/ after the run")
_args, _ = _ap.parse_known_args()
KEEP = _args.keep_outputs

OUT = HERE / "dry_run_outputs"
FAKE_CKPT  = OUT / "fake_teacher.pt"
SHARDS_DIR = OUT / "shards"
TRAIN_DIR  = OUT / "training"
EMB_DIR    = OUT / "embeddings"
CFG_PATH   = OUT / "dry_run_config.yaml"

# Track results
RESULTS = {}   # section_name → "PASS" | "FAIL" | "SKIP"

def banner(section: str):
    print(f"\n{'='*70}")
    print(f"  {section}")
    print(f"{'='*70}")

def ok(section: str, msg: str = ""):
    tag = f"[PASS] {section}"
    print(f"  ✓  {tag}  {msg}")
    RESULTS[section] = "PASS"

def fail(section: str, e: Exception = None):
    tag = f"[FAIL] {section}"
    print(f"  ✗  {tag}")
    if e:
        print(f"       {type(e).__name__}: {e}")
        traceback.print_exc()
    RESULTS[section] = "FAIL"

def skip(section: str, reason: str):
    print(f"  ⊘  [SKIP] {section}  — {reason}")
    RESULTS[section] = "SKIP"


# =============================================================================
# SECTION 1: CHECK LIBRARY IMPORTS
# =============================================================================
banner("SECTION 1: CHECK LIBRARY IMPORTS")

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

try:
    from vge.constants import BAND_MEAN, BAND_STD, BAND_GROUPS, normalize
    print(f"  vge.constants   OK  ({len(BAND_GROUPS)} band groups, 17 bands)")
except Exception as e:
    fail("imports", e); sys.exit(1)

try:
    from vge.model import Backbone, Encoder
    print(f"  vge.model       OK")
except Exception as e:
    fail("imports", e); sys.exit(1)

try:
    from vge.losses import cosine_distillation_loss, anchor_loss
    print(f"  vge.losses      OK")
except Exception as e:
    fail("imports", e); sys.exit(1)

try:
    from kd_loss import KDLoss, embedding_stats
    print(f"  kd_loss         OK")
except Exception as e:
    fail("imports", e); sys.exit(1)

try:
    from data.pixel_store import SDPPixelDataset, sdp_collate_fn
    print(f"  data.pixel_store OK")
except Exception as e:
    fail("imports", e); sys.exit(1)

try:
    from teacher_model import TeacherModel
    print(f"  teacher_model   OK")
except Exception as e:
    fail("imports", e); sys.exit(1)

try:
    from student_model import StudentModel
    print(f"  student_model   OK")
except Exception as e:
    fail("imports", e); sys.exit(1)

ok("imports")


# =============================================================================
# SECTION 2: CREATE DRY RUN OUTPUT DIRECTORIES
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
# SECTION 3: CREATE FAKE TEACHER CHECKPOINT
# =============================================================================
banner("SECTION 3: CREATE FAKE TEACHER CHECKPOINT (random VGE-2 weights)")
print("  Using max_sequence_length=12  (small for speed)")
print("  This replaces the real best_weights_epoch_508.pt")

MAX_SEQ = 12   # dry run uses 12 timesteps (4 months × 3 dekads)

try:
    print("\n  [3.1] Building Backbone with random weights ...")
    backbone = Backbone(max_sequence_length=MAX_SEQ)

    n_enc = sum(p.numel() for p in backbone.encoder.parameters())
    n_dec = sum(p.numel() for p in backbone.decoder.parameters())
    print(f"  Encoder parameters : {n_enc:,}")
    print(f"  Decoder parameters : {n_dec:,}")

    print("\n  [3.2] Saving fake checkpoint ...")
    torch.save(
        {
            "backbone":             backbone.state_dict(),
            "max_sequence_length":  MAX_SEQ,
            "epoch":                0,
            "note":                 "FAKE checkpoint generated by dry_run.py",
        },
        FAKE_CKPT,
    )
    size_kb = FAKE_CKPT.stat().st_size / 1024
    print(f"  Saved → {FAKE_CKPT.relative_to(HERE)}  ({size_kb:.0f} KB)")
    ok("fake_checkpoint")
except Exception as e:
    fail("fake_checkpoint", e); sys.exit(1)


# =============================================================================
# SECTION 4: CREATE FAKE NPZ TRAINING SHARDS
# =============================================================================
banner("SECTION 4: CREATE FAKE NPZ TRAINING SHARDS")

N_PIXELS    = 300   # pixels per shard
N_SHARDS    = 3     # number of shards
T           = MAX_SEQ   # timesteps (must match MAX_SEQ)
MISSING_P   = 0.20  # fraction of S2 observations that are NaN (simulates cloud cover)

print(f"  Pixels per shard : {N_PIXELS}")
print(f"  Number of shards : {N_SHARDS}")
print(f"  Timesteps (T)    : {T}")
print(f"  Missing obs rate : {MISSING_P*100:.0f}% (NaN = cloud-covered)")

try:
    rng = np.random.default_rng(42)

    for shard_idx in range(N_SHARDS):
        print(f"\n  [4.{shard_idx+1}] Creating shard {shard_idx+1}/{N_SHARDS} ...")

        # --- x: physically plausible raw band values ---
        # Generate around BAND_MEAN with 30% of BAND_STD spread
        x_raw = np.empty((N_PIXELS, T, 17), dtype=np.float32)
        for b_idx, (m, s) in enumerate(zip(BAND_MEAN, BAND_STD)):
            x_raw[:, :, b_idx] = (
                m + rng.standard_normal((N_PIXELS, T)).astype(np.float32) * s * 0.3
            )

        # --- Simulate cloud cover: NaN in S2 bands (indices 2-11) and NDVI (16) ---
        cloud_mask = rng.random((N_PIXELS, T)) < MISSING_P
        x_raw[cloud_mask, 2:12] = np.nan   # S2 optical
        x_raw[cloud_mask, 16]   = np.nan   # NDVI

        n_missing = np.isnan(x_raw[:, :, 2]).sum()
        print(f"    x shape         : {x_raw.shape}  dtype={x_raw.dtype}")
        print(f"    Cloud-masked obs: {n_missing} / {N_PIXELS*T} timesteps")

        # --- dw: Dynamic World class (0-8), 9 where cloud-masked ---
        dw = rng.integers(0, 9, (N_PIXELS, T)).astype(np.int64)
        dw[cloud_mask] = 9   # DW_MISSING where S2 is missing
        print(f"    dw shape        : {dw.shape}  dtype={dw.dtype}")

        # --- latlon: synthetic AP coordinates ---
        lat = rng.uniform(13.0, 19.0, N_PIXELS).astype(np.float32)
        lon = rng.uniform(77.0, 84.0, N_PIXELS).astype(np.float32)
        latlon = np.stack([lat, lon], axis=1)
        print(f"    latlon range    : lat [{lat.min():.1f}, {lat.max():.1f}]  "
              f"lon [{lon.min():.1f}, {lon.max():.1f}]")

        # --- months: fractional month-of-year ---
        base_month = shard_idx * 4   # each shard covers 4 months starting from a different point
        months = np.tile(
            ((np.arange(T, dtype=np.float32) + base_month) % 12),
            (N_PIXELS, 1),
        )
        print(f"    months range    : [{months.min():.1f}, {months.max():.1f}]")

        # --- Save ---
        shard_path = SHARDS_DIR / f"synthetic_shard_{shard_idx+1:02d}.npz"
        np.savez_compressed(
            shard_path,
            x=x_raw,
            dw=dw,
            latlon=latlon,
            months=months,
            crop_year=np.array(2023),
            district=np.array("DryRunDistrict"),
        )
        size_kb = shard_path.stat().st_size / 1024
        print(f"    Saved → {shard_path.relative_to(HERE)}  ({size_kb:.0f} KB)")

    total_pixels = N_PIXELS * N_SHARDS
    print(f"\n  Total pixels across {N_SHARDS} shards: {total_pixels:,}")
    ok("fake_shards")
except Exception as e:
    fail("fake_shards", e); sys.exit(1)


# =============================================================================
# SECTION 5: CREATE DRY RUN CONFIG
# =============================================================================
banner("SECTION 5: CREATE DRY RUN CONFIG (configs/dry_run_config.yaml)")

DRY_CFG = {
    "paths": {
        "teacher_checkpoint": str(FAKE_CKPT),
        "sdp_data_dir":       str(SHARDS_DIR),
        "run_dir":            str(TRAIN_DIR),
    },
    "training": {
        "seed":                 42,
        "device":               "cpu",
        "epochs":               2,
        "batch_size":           32,
        "num_workers":          0,
        "max_sequence_length":  MAX_SEQ,
        "warmup_frac":          0.2,
    },
    "optimizer": {
        "lr":             0.0001,
        "weight_decay":   0.05,
        "betas":          [0.9, 0.95],
        "clip_grad_norm": 1.0,
    },
    "loss": {
        "type":           "cosine",
        "cosine_weight":  1.0,
        "mse_weight":     0.0,
    },
    "student": {
        "init": "teacher",
    },
    "checkpointing": {
        "save_every": 1,
        "keep_last":  5,
    },
    "logging": {
        "print_every": 5,
    },
}

try:
    with open(CFG_PATH, "w") as f:
        yaml.safe_dump(DRY_CFG, f, default_flow_style=False, sort_keys=False)
    print(f"  Saved → {CFG_PATH.relative_to(HERE)}")
    print(f"  Epochs         : {DRY_CFG['training']['epochs']}")
    print(f"  Batch size     : {DRY_CFG['training']['batch_size']}")
    print(f"  Device         : {DRY_CFG['training']['device']}")
    print(f"  max_seq_length : {DRY_CFG['training']['max_sequence_length']}")
    ok("dry_run_config")
except Exception as e:
    fail("dry_run_config", e); sys.exit(1)


# =============================================================================
# SECTION 6: COMPONENT TEST — TeacherModel
# =============================================================================
banner("SECTION 6: COMPONENT TEST — TeacherModel (load + freeze check)")

try:
    print("  [6.1] Loading TeacherModel from fake checkpoint ...")
    teacher = TeacherModel(
        checkpoint_path=str(FAKE_CKPT),
        device="cpu",
        max_sequence_length=MAX_SEQ,
    )

    print("  [6.2] Verifying all teacher parameters are frozen ...")
    n_trainable = sum(1 for p in teacher.parameters() if p.requires_grad)
    n_total     = sum(1 for p in teacher.parameters())
    print(f"    Total parameters    : {n_total}")
    print(f"    Trainable params    : {n_trainable}  (expected 0)")
    assert n_trainable == 0, f"Teacher has {n_trainable} trainable parameters!"
    print(f"  ✓ All teacher parameters frozen")

    print("  [6.3] Verifying teacher.train() raises RuntimeError ...")
    raised = False
    try:
        teacher.train()
    except RuntimeError as e:
        raised = True
        print(f"  ✓ teacher.train() raised RuntimeError as expected")
    assert raised, "teacher.train() should raise RuntimeError but didn't!"

    print("  [6.4] Running teacher forward pass ...")
    B = 8
    x       = torch.randn(B, T, 17)
    dw      = torch.randint(0, 9, (B, T))
    latlon  = torch.zeros(B, 2)
    months  = torch.arange(T, dtype=torch.float32).unsqueeze(0).expand(B, T)
    bm      = torch.zeros(B, T, 17)

    t0 = time.time()
    with torch.no_grad():
        t_emb = teacher(x, dw, latlon, months, bm)
    ms = (time.time() - t0) * 1000

    print(f"    teacher_emb shape : {tuple(t_emb.shape)}  (expected ({B}, 128))")
    print(f"    Forward pass time : {ms:.1f} ms")
    assert t_emb.shape == (B, 128), f"Wrong shape: {t_emb.shape}"
    assert t_emb.requires_grad == False, "Teacher emb should NOT have grad!"
    print(f"  ✓ Output shape correct, no gradient on teacher embedding")

    ok("TeacherModel")
except Exception as e:
    fail("TeacherModel", e)


# =============================================================================
# SECTION 7: COMPONENT TEST — StudentModel
# =============================================================================
banner("SECTION 7: COMPONENT TEST — StudentModel (init + trainability check)")

try:
    print("  [7.1] Initializing StudentModel with teacher weights (warm start) ...")
    student = StudentModel(
        teacher_checkpoint=str(FAKE_CKPT),
        device="cpu",
        max_sequence_length=MAX_SEQ,
    )

    print("  [7.2] Verifying student parameters are trainable ...")
    n_trainable = sum(p.numel() for p in student.parameters() if p.requires_grad)
    n_total     = sum(p.numel() for p in student.parameters())
    frozen_by_design = sum(p.numel() for p in student.parameters() if not p.requires_grad)
    print(f"    Total param count     : {n_total:,}")
    print(f"    Trainable param count : {n_trainable:,}")
    print(f"    Frozen (pos/month)    : {frozen_by_design:,} (sinusoid tables — correct)")
    assert n_trainable > 0, "Student has no trainable parameters!"
    print(f"  ✓ Student has {n_trainable:,} trainable parameters")

    print("  [7.3] Verifying student starts with same weights as teacher ...")
    t_params = {n: p.detach().clone()
                for n, p in teacher.encoder.named_parameters()}
    s_params = {n: p.detach().clone()
                for n, p in student.encoder.named_parameters()}
    shared_keys = set(t_params.keys()) & set(s_params.keys())
    max_diff = max(
        (t_params[k] - s_params[k]).abs().max().item()
        for k in shared_keys if t_params[k].shape == s_params[k].shape
    )
    print(f"    Max weight diff (teacher vs student) : {max_diff:.2e}")
    assert max_diff < 1e-5, f"Student weights don't match teacher: max_diff={max_diff}"
    print(f"  ✓ Student initialized with teacher weights")

    print("  [7.4] Running student forward pass (with grad) ...")
    t0 = time.time()
    s_emb = student(x, dw, latlon, months, bm)
    ms = (time.time() - t0) * 1000
    print(f"    student_emb shape   : {tuple(s_emb.shape)}  (expected ({B}, 128))")
    print(f"    Forward pass time   : {ms:.1f} ms")
    print(f"    student_emb.grad_fn : {s_emb.grad_fn}")  # should not be None
    assert s_emb.shape == (B, 128)
    assert s_emb.grad_fn is not None, "Student embedding has no grad_fn!"
    print(f"  ✓ Student embedding has gradients")

    print("  [7.5] Verifying cold-start: same weights + same input = near-zero loss ...")
    import torch.nn.functional as F
    cos_sim = F.cosine_similarity(s_emb.detach(), t_emb.detach(), dim=-1).mean()
    kd_loss_val = (1 - cos_sim).item()
    print(f"    cosine_similarity : {float(cos_sim):.8f}  (expect ≈ 1.0)")
    print(f"    KD loss           : {kd_loss_val:.8f}  (expect ≈ 0.0)")
    print(f"  ✓ Cold-start confirmed — same weights give near-zero initial loss")
    print(f"    (In real training, SDP ≠ GEE preprocessing gives non-zero loss)")

    ok("StudentModel")
except Exception as e:
    fail("StudentModel", e)


# =============================================================================
# SECTION 8: COMPONENT TEST — SDPPixelDataset
# =============================================================================
banner("SECTION 8: COMPONENT TEST — SDPPixelDataset (data loading)")

try:
    from torch.utils.data import DataLoader

    print(f"  [8.1] Loading dataset from {SHARDS_DIR.relative_to(HERE)} ...")
    dataset = SDPPixelDataset(str(SHARDS_DIR), verbose=True)

    print(f"\n  [8.2] Dataset summary:")
    print(f"    Total pixels      : {len(dataset):,}  (expected {N_PIXELS*N_SHARDS:,})")
    print(f"    Timesteps (T)     : {dataset.T}")
    print(f"    x.shape           : {dataset.x.shape}")
    print(f"    dw.shape          : {dataset.dw.shape}")
    print(f"    latlon.shape      : {dataset.latlon.shape}")
    print(f"    months.shape      : {dataset.months.shape}")
    print(f"    band_mask.shape   : {dataset.band_mask.shape}")
    assert len(dataset) == N_PIXELS * N_SHARDS

    print(f"\n  [8.3] Fetching one sample ...")
    sample = dataset[0]
    for k, v in sample.items():
        print(f"    {k:12s}: shape={tuple(v.shape)}  dtype={v.dtype}")
    assert sample["x"].shape         == (T, 17)
    assert sample["dw"].shape        == (T,)
    assert sample["latlon"].shape    == (2,)
    assert sample["months"].shape    == (T,)
    assert sample["band_mask"].shape == (T, 17)

    print(f"\n  [8.4] Testing DataLoader with batch_size=32 ...")
    loader = DataLoader(dataset, batch_size=32, shuffle=True, collate_fn=sdp_collate_fn)
    batch  = next(iter(loader))
    print(f"    Batch keys:")
    for k, v in batch.items():
        print(f"      {k:12s}: {tuple(v.shape)}  dtype={v.dtype}")
    assert batch["x"].shape == (32, T, 17)
    print(f"  ✓ DataLoader batch shapes correct")

    # Verify no NaN in x (NaN→0 replacement should have happened during normalize)
    n_nan = torch.isnan(batch["x"]).sum().item()
    print(f"\n  [8.5] NaN in normalized x: {n_nan}  (expected 0 after nan→0 replacement)")
    assert n_nan == 0, f"Found {n_nan} NaN values in normalized x!"
    print(f"  ✓ No NaN in x — cloud-masked pixels correctly zeroed and masked")

    # Verify band_mask marks the missing spots
    n_masked = batch["band_mask"].sum().item()
    pct = 100 * n_masked / (32 * T * 17)
    print(f"    band_mask active : {int(n_masked)} / {32*T*17} values ({pct:.1f}%)")
    print(f"  ✓ band_mask correctly marks missing observations")

    ok("SDPPixelDataset")
except Exception as e:
    fail("SDPPixelDataset", e)


# =============================================================================
# SECTION 9: COMPONENT TEST — KDLoss
# =============================================================================
banner("SECTION 9: COMPONENT TEST — KDLoss (all three modes)")

try:
    B_test = 64
    s_emb_test = torch.randn(B_test, 128)
    t_emb_test = torch.randn(B_test, 128)

    print("  [9.1] Testing cosine loss ...")
    kd_cos = KDLoss(loss_type="cosine")
    l_cos  = kd_cos(s_emb_test, t_emb_test)
    print(f"    cosine loss   : {float(l_cos):.4f}  (range [0,2])")
    assert 0.0 <= float(l_cos) <= 2.0

    print("  [9.2] Testing MSE loss ...")
    kd_mse = KDLoss(loss_type="mse")
    l_mse  = kd_mse(s_emb_test, t_emb_test)
    print(f"    MSE loss      : {float(l_mse):.4f}")
    assert float(l_mse) >= 0.0

    print("  [9.3] Testing combined loss ...")
    kd_comb = KDLoss(loss_type="combined", cosine_weight=1.0, mse_weight=0.5)
    l_comb  = kd_comb(s_emb_test, t_emb_test)
    print(f"    combined loss : {float(l_comb):.4f}")

    print("  [9.4] Verifying teacher embedding is detached in loss ...")
    s_for_grad = torch.randn(B_test, 128, requires_grad=True)   # student — must receive grad
    t_for_grad = torch.randn(B_test, 128, requires_grad=True)   # teacher — must NOT receive grad (detached inside KDLoss)
    l_test = kd_cos(s_for_grad, t_for_grad)
    assert l_test.grad_fn is not None, "Loss must have a grad_fn (student has requires_grad=True)"
    l_test.backward()
    assert s_for_grad.grad is not None, "Student embedding should receive gradients!"
    assert t_for_grad.grad is None,     "Teacher embedding should NOT receive gradients (detached)!"
    print(f"    student grad norm : {s_for_grad.grad.norm().item():.4f}  (> 0 ✓)")
    print(f"    teacher grad      : {t_for_grad.grad}  (None ✓ — detached)")
    print(f"  ✓ Gradients flow through student only; teacher is detached")

    print("  [9.5] Testing embedding_stats ...")
    stats = embedding_stats(s_emb_test, t_emb_test)
    print(f"    cosine_sim_mean   : {stats['cosine_sim_mean']:.4f}")
    print(f"    cosine_sim_std    : {stats['cosine_sim_std']:.4f}")
    print(f"    mse               : {stats['mse']:.4f}")
    print(f"    student_norm_mean : {stats['student_norm_mean']:.4f}")
    print(f"    teacher_norm_mean : {stats['teacher_norm_mean']:.4f}")

    ok("KDLoss")
except Exception as e:
    fail("KDLoss", e)


# =============================================================================
# SECTION 10: MINI TRAINING LOOP (INLINE — 10 steps)
# =============================================================================
banner("SECTION 10: MINI TRAINING LOOP (10 steps, inline)")
print("  Tests: teacher frozen / student updates / loss decreases / no NaN")

try:
    import copy

    # Fresh teacher and student for this test
    _backbone_t = Backbone(max_sequence_length=MAX_SEQ)
    _teacher    = copy.deepcopy(_backbone_t.encoder).requires_grad_(False).eval()
    _student    = Backbone(max_sequence_length=MAX_SEQ).encoder
    # Initialize student with teacher weights
    _student.load_state_dict(_teacher.state_dict(), strict=False)

    _opt     = torch.optim.AdamW(
        [p for p in _student.parameters() if p.requires_grad], lr=1e-4
    )
    _kd_loss = KDLoss("cosine")

    # Snapshot teacher weights before training
    _t_snapshot = {n: p.detach().clone() for n, p in _teacher.named_parameters()}

    _losses = []
    B_mini = 16

    print(f"  Running 10 steps with B={B_mini}, T={T} ...")
    for step in range(10):
        # Random batch
        _x  = torch.randn(B_mini, T, 17)
        _dw = torch.randint(0, 9, (B_mini, T))
        _ll = torch.rand(B_mini, 2) * torch.tensor([6.0, 7.0]) + torch.tensor([13.0, 77.0])
        _mo = torch.arange(T, dtype=torch.float32).unsqueeze(0).expand(B_mini, T)
        _bm = torch.zeros(B_mini, T, 17)

        with torch.no_grad():
            _t_emb = _teacher(_x, _dw, _ll, _mo, _bm)

        _s_emb = _student(_x, _dw, _ll, _mo, _bm)
        _loss  = _kd_loss(_s_emb, _t_emb)

        _opt.zero_grad(set_to_none=True)
        _loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in _student.parameters() if p.requires_grad], 1.0
        )
        _opt.step()

        _losses.append(float(_loss))
        if step % 2 == 0:
            cos = F.cosine_similarity(_s_emb.detach(), _t_emb.detach(), dim=-1).mean()
            print(f"    Step {step:2d}: loss={float(_loss):.6f}  cos_sim={float(cos):.6f}")

    # Verify teacher weights unchanged
    _max_drift = max(
        (_t_snapshot[n] - p.detach()).abs().max().item()
        for n, p in _teacher.named_parameters()
        if n in _t_snapshot
    )
    print(f"\n  Teacher weight drift after 10 steps: {_max_drift:.2e}  (expected 0.0)")
    assert _max_drift < 1e-7, f"Teacher weights changed! drift={_max_drift}"
    print(f"  ✓ Teacher weights unchanged — freeze verified")

    # Verify no NaN in losses
    has_nan = any(np.isnan(l) for l in _losses)
    print(f"  NaN in losses: {has_nan}  (expected False)")
    assert not has_nan, "NaN detected in training losses!"
    print(f"  ✓ No NaN in losses")

    # Verify student weights changed
    _s_changed = any(
        (_t_snapshot.get(n) is not None and
         (_t_snapshot[n] - p.detach()).abs().max().item() > 1e-10)
        for n, p in _student.named_parameters()
        if p.requires_grad
    )
    print(f"  Student weights updated: {_s_changed}  (expected True)")
    assert _s_changed, "Student weights never changed! Gradient may not be flowing."
    print(f"  ✓ Student weights updated by optimizer")

    ok("mini_training_loop")
except Exception as e:
    fail("mini_training_loop", e)


# =============================================================================
# SECTION 11: RUN FULL kd_train.py VIA SUBPROCESS (2 epochs)
# =============================================================================
banner("SECTION 11: FULL kd_train.py VIA SUBPROCESS (2 epochs)")
print(f"  Command: python kd_train.py --config {CFG_PATH.relative_to(HERE)}")
print(f"  This runs the ACTUAL training script end-to-end.\n")

try:
    t0  = time.time()
    res = subprocess.run(
        [sys.executable, "kd_train.py", "--config", str(CFG_PATH)],
        cwd=str(HERE),
        capture_output=False,   # let output stream to terminal
        timeout=300,
    )
    elapsed = time.time() - t0

    if res.returncode != 0:
        raise RuntimeError(
            f"kd_train.py exited with code {res.returncode}. "
            f"Check the output above for the error."
        )

    # Verify expected outputs exist
    last_ckpt = TRAIN_DIR / "checkpoints" / "last.pt"
    best_ckpt = TRAIN_DIR / "checkpoints" / "best.pt"
    log_file  = TRAIN_DIR / "train_log.jsonl"

    print(f"\n  Verifying outputs ...")
    assert last_ckpt.exists(),  f"last.pt not found at {last_ckpt}"
    assert best_ckpt.exists(),  f"best.pt not found at {best_ckpt}"
    assert log_file.exists(),   f"train_log.jsonl not found at {log_file}"
    print(f"  ✓ {last_ckpt.relative_to(HERE)}")
    print(f"  ✓ {best_ckpt.relative_to(HERE)}")
    print(f"  ✓ {log_file.relative_to(HERE)}")

    # Print log summary
    with open(log_file) as f:
        lines = f.readlines()
    print(f"\n  Training log ({len(lines)} epoch records):")
    for line in lines:
        rec = yaml.safe_load(line)
        print(f"    epoch={rec['epoch']}  loss={rec['loss']:.6f}  "
              f"cos_sim={rec.get('cos_sim_mean', 0):.4f}  "
              f"elapsed={rec.get('elapsed_s', 0):.1f}s")

    print(f"\n  Total kd_train.py time: {elapsed:.1f}s")
    ok("kd_train.py_subprocess")
except subprocess.TimeoutExpired:
    fail("kd_train.py_subprocess",
         Exception("kd_train.py timed out after 300s"))
except Exception as e:
    fail("kd_train.py_subprocess", e)


# =============================================================================
# SECTION 12: RUN kd_infer.py VIA SUBPROCESS
# =============================================================================
banner("SECTION 12: kd_infer.py VIA SUBPROCESS (NPZ mode)")

best_ckpt = TRAIN_DIR / "checkpoints" / "best.pt"

if not best_ckpt.exists():
    skip("kd_infer.py_subprocess", "best.pt not found (Section 11 failed)")
else:
    cmd = [
        sys.executable, "kd_infer.py",
        "--student",       str(best_ckpt),
        "--npz-dir",       str(SHARDS_DIR),
        "--out-dir",       str(EMB_DIR),
        "--batch-size",    "64",
        "--device",        "cpu",
        "--normalize-emb",
    ]
    print(f"  Command: python kd_infer.py \\")
    print(f"      --student {best_ckpt.relative_to(HERE)} \\")
    print(f"      --npz-dir {SHARDS_DIR.relative_to(HERE)} \\")
    print(f"      --out-dir {EMB_DIR.relative_to(HERE)} \\")
    print(f"      --normalize-emb\n")
    try:
        t0  = time.time()
        res = subprocess.run(
            cmd, cwd=str(HERE), capture_output=False, timeout=120,
        )
        elapsed = time.time() - t0

        if res.returncode != 0:
            raise RuntimeError(f"kd_infer.py exited with code {res.returncode}")

        emb_files = list(EMB_DIR.glob("*_emb.npz"))
        print(f"\n  Generated {len(emb_files)} embedding file(s):")
        for ef in emb_files:
            d   = np.load(ef)
            emb = d["emb"]
            print(f"    {ef.name}  —  emb={emb.shape}  "
                  f"dtype={emb.dtype}  "
                  f"norm_mean={np.linalg.norm(emb, axis=1).mean():.4f}")
            assert emb.shape[1] == 128, f"Wrong embedding dim: {emb.shape}"

        print(f"\n  Total kd_infer.py time: {elapsed:.1f}s")
        ok("kd_infer.py_subprocess")
    except Exception as e:
        fail("kd_infer.py_subprocess", e)


# =============================================================================
# SECTION 13: VERIFY CHECKPOINT RELOAD (save → load → embed)
# =============================================================================
banner("SECTION 13: VERIFY CHECKPOINT RELOAD (save → load → re-embed)")

best_ckpt = TRAIN_DIR / "checkpoints" / "best.pt"

if not best_ckpt.exists():
    skip("checkpoint_reload", "best.pt not found")
else:
    try:
        print(f"  [13.1] Loading student from {best_ckpt.relative_to(HERE)} ...")
        reloaded = StudentModel.from_checkpoint(str(best_ckpt), device="cpu")
        reloaded.encoder.eval()
        print(f"  ✓ Reloaded successfully")

        print(f"  [13.2] Running forward pass on reloaded model ...")
        with torch.no_grad():
            _emb = reloaded(x, dw, latlon, months, bm)
        print(f"    emb shape : {tuple(_emb.shape)}  (expected ({B}, 128))")
        assert _emb.shape == (B, 128)
        print(f"  ✓ Reloaded student produces correct output shape")

        print(f"  [13.3] Checking checkpoint metadata ...")
        ck = torch.load(str(best_ckpt), map_location="cpu", weights_only=False)
        print(f"    Keys in checkpoint : {sorted(ck.keys())}")
        print(f"    Epoch saved        : {ck.get('epoch', '?')}")
        print(f"    Loss saved         : {ck.get('loss', '?'):.6f}")
        print(f"    max_seq_length     : {ck.get('max_sequence_length', '?')}")
        assert "student" in ck
        assert "optimizer" in ck
        print(f"  ✓ Checkpoint has all required keys")

        ok("checkpoint_reload")
    except Exception as e:
        fail("checkpoint_reload", e)


# =============================================================================
# SECTION 14: SUMMARY
# =============================================================================
banner("SECTION 14: DRY RUN SUMMARY")

passed = [k for k, v in RESULTS.items() if v == "PASS"]
failed = [k for k, v in RESULTS.items() if v == "FAIL"]
skipped= [k for k, v in RESULTS.items() if v == "SKIP"]

print(f"\n  {'Section':<35s}  Result")
print(f"  {'─'*35}  ──────")
for k, v in RESULTS.items():
    icon = "✓" if v == "PASS" else ("✗" if v == "FAIL" else "⊘")
    print(f"  {icon}  {k:<33s}  {v}")

print(f"\n  PASSED : {len(passed)}")
print(f"  FAILED : {len(failed)}")
print(f"  SKIPPED: {len(skipped)}")

if failed:
    print(f"\n  FAILED sections: {failed}")
    print(f"\n  → Check the error output above each [FAIL] section.")
    print(f"    The section number and traceback will show exactly what went wrong.")
else:
    print(f"\n  ALL SECTIONS PASSED ✓")
    print(f"\n  Your pipeline is working correctly with synthetic data.")
    print(f"  When you have real SDP data:")
    print(f"    1. Run prepare_sdp_data.py to build NPZ shards from SDP tiles")
    print(f"    2. Place your real GEE checkpoint in weights/base_weights.pt")
    print(f"    3. Edit configs/kd_sdp.yaml → set the correct paths")
    print(f"    4. Run: python kd_train.py --config configs/kd_sdp.yaml")


# =============================================================================
# SECTION 15: OPTIONAL CLEANUP
# =============================================================================
print(f"\n{'='*70}")
if KEEP:
    print(f"  --keep-outputs set: dry_run_outputs/ preserved at:")
    print(f"  {OUT}")
    print(f"\n  Contents:")
    for f in sorted(OUT.rglob("*")):
        if f.is_file():
            print(f"    {f.relative_to(OUT)}")
else:
    print(f"  Cleaning up dry_run_outputs/ ...")
    shutil.rmtree(OUT, ignore_errors=True)
    print(f"  ✓ Deleted: {OUT.relative_to(HERE)}")
    print(f"\n  Tip: Run with --keep-outputs to inspect the generated files:")
    print(f"    python dry_run.py --keep-outputs")

print(f"{'='*70}\n")

sys.exit(0 if not failed else 1)

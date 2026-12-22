# Config Reference — configs/kd_sdp.yaml (Every Parameter Explained)

This is the **single file you edit** before every run.
Every parameter below is documented with its purpose, default, impact, and when to change it.

---

## paths — File Locations

```yaml
paths:
  teacher_checkpoint: "weights/base_weights.pt"
  sdp_data_dir:       "data/sdp_shards"
  run_dir:            "runs/kd_sdp_run1"
```

| Parameter | What it is | When to change |
|---|---|---|
| `teacher_checkpoint` | Path to GEE-trained VGE-2 `.pt` file | When you have a newer teacher checkpoint |
| `sdp_data_dir` | Where `prepare_sdp_geotiff.py` saved its NPZ shards | Must match `sdp.out_dir` |
| `run_dir` | Where checkpoints + logs are saved | Change for each new experiment |

**Rule:** `paths.sdp_data_dir` MUST equal `sdp.out_dir`. They are both set to `data/sdp_shards` by default.

---

## cache — Shared API Cache

```yaml
cache:
  dir: "data/shared_cache"
```

| Parameter | What it is | When to change |
|---|---|---|
| `dir` | Root for ERA5 (dir/era5/) and SRTM (dir/srtm/) cache | Only change if you move data to another disk |

**Note:** This cache is shared between teacher-side (GEE extraction) and student-side
(SDP GeoTIFF pipeline). They download from the SAME Open-Meteo + Terrarium APIs and
write to the same cache, eliminating ERA5/SRTM domain gap.

---

## sdp — Student Data Preparation

```yaml
sdp:
  s2_root: "/path/to/SENTINEL2/MSI/L2/L2"
  s1_root: "/path/to/SENTINEL1/GRD"
  out_dir: "data/sdp_shards"
  sub_tile_px: 256
  district: "andhra_pradesh"
```

| Parameter | Default | Impact | When to change |
|---|---|---|---|
| `s2_root` | — | MUST set | Your local S2 mount point |
| `s1_root` | — | MUST set | Your local S1 mount point |
| `out_dir` | data/sdp_shards | Must match paths.sdp_data_dir | Rarely |
| `sub_tile_px` | 256 | 256→65k px/shard (~160MB). 128→16k px (~40MB) | Reduce if OOM during data prep |
| `district` | andhra_pradesh | Written into NPZ metadata only | Optional label |

---

## training — Core Training Settings

```yaml
training:
  seed:                42
  device:              "auto"
  epochs:              50
  batch_size:          128
  num_workers:         0
  max_sequence_length: 36
  warmup_frac:         0.05
```

| Parameter | Default | Range / Options | Impact | Fine-tuning guidance |
|---|---|---|---|---|
| `seed` | 42 | any int | Reproducibility | Keep same for comparable runs |
| `device` | auto | auto / cuda / mps / cpu | Speed | Leave as auto |
| `epochs` | 50 | 20–200 | Training length | **KEY.** See guidance below |
| `batch_size` | 128 | 64–512 | Memory + noise | **KEY.** See guidance below |
| `num_workers` | 0 | 0–8 | Data loading speed | Try 2–4 if IO-bound; 0 is safest |
| `max_sequence_length` | 36 | 12–36 | Model capacity for time | Must be ≥ T in your NPZ shards |
| `warmup_frac` | 0.05 | 0.01–0.1 | LR warm-up duration | Increase for very small datasets |

### epochs — Fine-Tuning Guidance

```
Too few epochs:
  Student hasn't had enough gradient steps to adapt to SDP distribution.
  cos_sim still below 0.99 at the end → underfitting.
  → Increase epochs.

Too many epochs:
  cos_sim plateaus (stays flat for 20+ epochs) → wasted compute.
  Potential risk of the student diverging from the teacher embedding space
  (overfitting to SDP noise rather than teacher directions).
  → Monitor train_log.jsonl: when cos_sim_mean stops improving for 10 epochs, stop.

Recommended:
  First run: 50 epochs.
  Resume and add more if still improving.
  Stop when delta cos_sim < 0.0001 for 10 consecutive epochs.
```

### batch_size — Fine-Tuning Guidance

```
Large batch_size (512, 1024):
  + More stable gradient estimates → smoother training curve.
  + Can tolerate higher LR.
  - Uses more GPU VRAM.
  - Fewer gradient steps per epoch.

Small batch_size (32, 64):
  + More gradient steps per epoch → more weight updates.
  - Noisy gradient → loss curve is jagged.
  - May need smaller LR (reduce optimizer.lr by 2×).

Rule of thumb:
  If you double batch_size, multiply lr by sqrt(2) or 2.
  If you halve batch_size, divide lr by the same amount.

Default (128) is a safe middle ground.
If VRAM allows, try 256 and increase lr to 0.0002.
```

---

## optimizer — AdamW Settings

```yaml
optimizer:
  lr:              0.0001
  weight_decay:    0.05
  betas:           [0.9, 0.95]
  clip_grad_norm:  1.0
```

| Parameter | Default | Range | Impact | Fine-tuning guidance |
|---|---|---|---|---|
| `lr` | 0.0001 | 1e-5 – 5e-4 | **Most critical hyperparameter** | See guidance below |
| `weight_decay` | 0.05 | 0.01 – 0.1 | Regularization, prevents weight explosion | Increase if student overfits |
| `betas[0]` | 0.9 | 0.85 – 0.95 | Gradient momentum | Rarely change |
| `betas[1]` | 0.95 | 0.95 – 0.999 | Adaptive scale memory | Rarely change |
| `clip_grad_norm` | 1.0 | 0.5 – 5.0 | Prevents gradient explosion | Increase to 5.0 if loss is very noisy at start |

### lr (learning rate) — The Most Important Parameter

```
Too high (> 0.001):
  Loss spikes or diverges (goes up instead of down).
  grad_norm always clipped (shows as exactly 1.0 every step).
  → Reduce by 10×.

Too low (< 1e-5):
  Loss barely decreases → very slow convergence.
  → Increase by 10×.

Good signs:
  Loss decreases smoothly over first 10 epochs.
  grad_norm < 1.0 most of the time.

Default 0.0001 (1e-4) is a standard transformer learning rate.

If using warm start (student.init="teacher"):
  Lower LR is safer because student already starts near the minimum.
  Try 1e-4 (default) or 5e-5.

If using random start (student.init="random"):
  Can use slightly higher LR: 2e-4 to 5e-4.
  Loss will be large early and decrease fast.
```

---

## loss — Distillation Loss Type

```yaml
loss:
  type:           "cosine"
  cosine_weight:   1.0
  mse_weight:      0.0
```

| Parameter | Default | Options | When to change |
|---|---|---|---|
| `type` | cosine | cosine / mse / combined | See guidance below |
| `cosine_weight` | 1.0 | 0.0 – 1.0 | Weight for cosine in combined mode |
| `mse_weight` | 0.0 | 0.0 – 1.0 | Weight for MSE in combined mode |

### Which loss type to use

```
"cosine" (DEFAULT — recommended):
  loss = mean(1 - cosine_similarity(student, teacher))
  Range: [0, 2]
  → Direction-aware, scale-invariant.
  → Best for downstream similarity search.
  → Gradients remain non-zero even if magnitudes differ.

"mse":
  loss = mean((student - teacher)²)
  → Sensitive to magnitude differences.
  → Can be zero at warm start if SDP≈GEE inputs (no gradient!)
  → Only use if you have confirmed the cosine loss is not training.

"combined" (cosine_weight=1.0, mse_weight=0.5):
  → Regularises both direction and magnitude.
  → Useful if you observe embedding norm collapse (mean_norm → 0).
```

---

## student — Initialization

```yaml
student:
  init: "teacher"
```

| Value | Effect | When to use |
|---|---|---|
| `"teacher"` | Student starts with teacher weights | DEFAULT — fast convergence, non-zero loss from step 1 due to SDP≠GEE preprocessing |
| `"random"` | Student starts with Xavier random weights | When you want clear learning signal from step 1; slower convergence |

### Which to choose

```
Warm start ("teacher"):
  PRO: Student already knows how to embed. Training only adapts to SDP distribution.
       Initial cos_sim ≈ 0.9999 (very close to teacher on the same data).
       Practical because SDP ≠ GEE preprocessing means inputs differ → loss > 0.
  CON: If SDP and GEE produce nearly identical inputs (almost no domain gap),
       loss could be near zero and gradients tiny.

Random start ("random"):
  PRO: Clear strong learning signal from epoch 0.
       Better if the domain gap is very large (SDP differs substantially from GEE).
  CON: Slower — student must first learn to produce meaningful embeddings,
       then align to teacher.
```

---

## checkpointing — Checkpoint Cadence

```yaml
checkpointing:
  save_every:  5
  keep_last:   3
```

| Parameter | Default | Effect |
|---|---|---|
| `save_every` | 5 | Save `epoch_NNNN.pt` every N epochs |
| `keep_last` | 3 | Keep only the last N periodic checkpoints |

**Note:** `best.pt` and `last.pt` are always saved regardless of these settings.

---

## logging — Print and Eval Frequency

```yaml
logging:
  print_every:     20
  eval_every:       5
  eval_max_pixels: 5000
```

| Parameter | Default | Effect |
|---|---|---|
| `print_every` | 20 | Print batch stats every N batches |
| `eval_every` | 5 | Run `evaluate_encoder()` every N epochs. 0 = disable |
| `eval_max_pixels` | 5000 | Pixels sampled for embedding quality eval |

### eval_every guidance

```
eval_every = 5 (default):
  Runs eff_rank, bacc, eta2 every 5 epochs.
  Each eval pass: 5000 pixels through student → ~1–5 seconds.
  Good for monitoring without slowing training much.

eval_every = 0:
  Disable evaluation. Use this for large datasets where eval takes >30s.
  You lose the eff_rank/bacc/eta2 tracking.
  loss and cos_sim_mean in train_log.jsonl are still recorded.

eval_max_pixels = 5000 (default):
  5000 pixels is enough to estimate eff_rank reliably.
  Increase to 20000 for more stable bacc/eta2 estimates.
  Decrease to 1000 for faster eval on slow machines.
```

---

## gee — Teacher-Side Data Extraction

```yaml
gee:
  project: "sustained-pod-261418"
  out_dir: "data/gee_shards"
  crop_years: [2023]
  start_month: 6
  n_months: 12
  cs_threshold: 0.6
  compositing: "dekad"
  n_tiles: 100
  points_per_tile: 64
  tile_deg: 0.06
  with_worldcereal: false
  workers: 4
  seed: 42
  passes_per_month: 3
  s1_window_days: 5
  dw_window_days: 5
  s1_fallback_dates: true
  dedupe_same_day: true
  scale: 10.0
  tile_scale: 4
  era5_bilinear: true
  srtm_bilinear: true
  same_points_across_years: true
```

### Critical GEE parameters

| Parameter | Default | Impact | Guidance |
|---|---|---|---|
| `project` | — | **Must set** | Use org project, NOT personal `ee-rajeshkatta` |
| `start_month` | 6 | First month of crop year | June for Kharif (June→May) |
| `n_months` | 12 | Duration → T = n_months × 3 | 12 months → T=36 timesteps |
| `passes_per_month` | 3 | Dekads per month | Do NOT change — model expects 3 |
| `cs_threshold` | 0.6 | Cloud Score+ threshold | Lower → more data but more cloud |
| `compositing` | dekad | "dekad" or "tile_scenes" | dekad is recommended (matches student side) |
| `n_tiles` | 100 | Total tiles sampled | More tiles → more diverse data → better KD |
| `points_per_tile` | 64 | Pixels per tile | 64 × 100 = 6400 total pixels |
| `scale` | 10.0 | Pixel resolution (metres) | 10m = Sentinel-2 native |
| `workers` | 4 | Parallel GEE downloads | 4 is safe; increase to 8 if GEE allows |

### Relationship: T = n_months × passes_per_month

```
n_months=12, passes_per_month=3 → T=36
n_months=6,  passes_per_month=3 → T=18
n_months=3,  passes_per_month=3 → T=9

max_sequence_length in [training] must be ≥ T.
Default max_sequence_length=36 supports any T up to 36.

If you change n_months on BOTH teacher and student sides consistently,
the student will have fewer/more timesteps but the same 128-d output.
The model handles variable T gracefully (missing timesteps → masked).
```

---

## region — Geographic AOI

```yaml
region:
  bbox: [77.0, 12.5, 84.5, 20.0]   # Andhra Pradesh bounding box
```

Or use a shapefile:
```yaml
region:
  vector: "data/ap_districts.shp"
  district_column: "district"
  tiles_per_district: 12
  min_tile_overlap: 0.6
```

| Parameter | Effect |
|---|---|
| `bbox` | Simple rectangular AOI in degrees [lon0, lat0, lon1, lat1] |
| `vector` | Shapefile with district polygons |
| `tiles_per_district` | Random tiles per district (stratified sampling) |
| `min_tile_overlap` | Minimum fraction of tile inside the district boundary |

---

## Quick Reference — Parameters That Matter Most When Fine-Tuning

```
TIER 1 (always check before training):
  paths.teacher_checkpoint   → correct checkpoint file?
  paths.sdp_data_dir         → matches sdp.out_dir?
  sdp.s2_root / s1_root      → correct local paths?
  training.epochs            → enough to converge?
  optimizer.lr               → start at 1e-4, adjust based on loss curve

TIER 2 (tune based on results):
  training.batch_size        → adjust if VRAM OOM or if gradients too noisy
  loss.type                  → cosine (default) → switch to combined if norm collapsing
  student.init               → teacher (default) → switch to random if loss stays at zero
  logging.eval_every         → set 0 to speed up large training runs

TIER 3 (rarely change):
  training.warmup_frac       → 0.05 is fine for most runs
  optimizer.weight_decay     → 0.05 is standard for transformers
  optimizer.betas            → standard values, rarely need changing
  optimizer.clip_grad_norm   → 1.0 is safe; increase to 5.0 if loss explodes early

NEVER CHANGE (would break checkpoint):
  training.max_sequence_length  → must be ≥ T but ≤ 36
  vge/constants.py              → BAND_MEAN, BAND_STD, BAND_GROUPS
  vge/model.py                  → architecture
```

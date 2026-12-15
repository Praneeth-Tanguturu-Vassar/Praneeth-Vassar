# GEE → SDP Knowledge Distillation Pipeline

Adapts the GEE-trained VGE-2 embedding model to SDP satellite data
using **Knowledge Distillation (Teacher–Student Learning)**.

- **Teacher**: Frozen GEE-trained VGE-2 encoder (`best_weights_epoch_508.pt`)
- **Student**: Same architecture, trained on SDP data to match teacher embeddings
- **Loss**: Cosine similarity distillation — `mean(1 − cos(student, teacher))`

---

## Directory Structure

```
GEE_SDP_KD/
│
├── README.md                        ← This file
├── ARCHITECTURE.md                  ← Architecture diagrams and technical details
├── configs/
│   └── kd_sdp.yaml                  ← All hyperparameters and paths (edit this first)
│
├── vge/                             ← VGE-2 architecture (DO NOT EDIT)
│   ├── constants.py                 ← BAND_GROUPS, BAND_MEAN, BAND_STD, normalize()
│   ├── model.py                     ← Encoder, Decoder, Backbone
│   └── losses.py                    ← anchor_loss, cosine_distillation_loss, etc.
│
├── data/
│   ├── pixel_store.py               ← SDPPixelDataset: loads NPZ shards for training
│   └── __init__.py
│
├── data_prep/                       ← All data preparation code
│   ├── prepare_sdp_geotiff.py       ← MAIN: raw GeoTIFF → NPZ shards (use this)
│   ├── prepare_sdp_data.py          ← LEGACY: pre-processed int16 .npy → NPZ shards
│   │
│   ├── apis/                        ← Shared climate / terrain downloaders
│   │   ├── era5.py                  ← Era5Land: monthly TP + T2M from Open-Meteo
│   │   └── srtm.py                  ← Terrain: elevation + slope from AWS Terrarium
│   │
│   ├── gee/                         ← Re-export stub (points to root gee/)
│   │   └── __init__.py
│   │
│   └── sdp/                         ← SDP GeoTIFF readers and dekad compositors
│       ├── file_io.py               ← read_to_grid, rasterio dataset cache
│       ├── s2_reader.py             ← scan_s2_dir, s2_dekad_composite (SCL masking)
│       ├── s1_reader.py             ← scan_s1_dir, s1_dekad_composite (boxcar filter)
│       └── tile_decoder.py          ← TileDecoder, plan_slots (legacy int16 tiles)
│
├── gee/                             ← GEE extraction (teacher-side data)
│   ├── composites.py                ← plan_slots, dekad compositing helpers
│   ├── extract.py                   ← ExtractConfig, extract functions
│   └── regions.py                   ← district tile planning
│
├── teacher_model.py                 ← Frozen teacher: loads checkpoint, freezes weights
├── student_model.py                 ← Trainable student: same arch, init from teacher
├── kd_loss.py                       ← KDLoss: cosine / MSE / combined distillation
│
├── kd_train.py                      ← MAIN TRAINING SCRIPT
├── kd_infer.py                      ← Generate embeddings with trained student
├── gee_extract.py                   ← GEE teacher-side data extraction CLI
├── check_nodata.py                  ← Check NPZ shards for -9999 contamination
├── dry_run.py                       ← Dry-run smoke test
│
├── weights/                         ← Place teacher checkpoint here
│   └── base_weights.pt              ← (not in git — you provide this)
│
└── runs/                            ← Training outputs (created automatically)
    └── kd_sdp_run1/
        ├── config.yaml
        ├── train_log.jsonl
        └── checkpoints/
            ├── best.pt
            ├── last.pt
            └── epoch_NNNN.pt
```

---

## Step 0: Install Dependencies

```bash
pip install -r requirements.txt
earthengine authenticate    # only needed for GEE teacher-side extraction
```

---

## Step 1: Provide the Teacher Checkpoint

Place the GEE-trained VGE-2 checkpoint in the `weights/` folder:

```bash
cp /path/to/best_weights_epoch_508.pt weights/base_weights.pt
```

Update `paths.teacher_checkpoint` in `configs/kd_sdp.yaml` if you use a different name.

---

## Step 2: Edit the Config

Open `configs/kd_sdp.yaml` and set the three sections that require edits:

```yaml
paths:
  teacher_checkpoint: "weights/base_weights.pt"   # ← your checkpoint
  sdp_data_dir:       "data/sdp_shards"            # ← must match sdp.out_dir
  run_dir:            "runs/kd_sdp_run1"

cache:
  dir: "data/shared_cache"   # ERA5 + SRTM shared cache (auto-created)

sdp:
  s2_root: "/local/path/to/SENTINEL2/MSI/L2/L2"   # ← EDIT THIS
  s1_root: "/local/path/to/SENTINEL1/GRD"          # ← EDIT THIS
  out_dir: "data/sdp_shards"
  sub_tile_px: 256
  district: "andhra_pradesh"
```

Expected GeoTIFF directory layouts:

```
S2: {s2_root}/{year}/{month:02d}/{day:02d}/{granule}/B02.tif, B03.tif, ...SCL.tif
S1: {s1_root}/{year}/{month:02d}/{day:02d}/{granule}/VV.tif, VH.tif
```

---

## Step 3: Prepare SDP Training Data

### Primary path — raw GeoTIFFs from local disk (recommended)

```bash
python data_prep/prepare_sdp_geotiff.py \
    --config configs/kd_sdp.yaml \
    --dry-run          # check file counts first
```

```bash
python data_prep/prepare_sdp_geotiff.py \
    --config configs/kd_sdp.yaml \
    --limit  10        # process only 10 sub-tiles (smoke test)
```

```bash
python data_prep/prepare_sdp_geotiff.py \
    --config configs/kd_sdp.yaml   # full run
```

**What it does**: Reads S2 + S1 GeoTIFFs from local disk, downloads ERA5 (Open-Meteo)
and SRTM (AWS Terrarium) using a shared cache, composites per dekad slot,
and writes one NPZ shard per sub-tile.

**ERA5 and SRTM** are fetched automatically and cached under `data/shared_cache/`.
They are **not** read from S3 or SDP — they come from public APIs. The same cache
is reused by the GEE teacher pipeline to eliminate ERA5/SRTM domain gap.

### Legacy path — pre-processed int16 `.npy` tiles

Only use this if you already have SDP tiles in Rajesh's `(H×W, n_bands) int16 .npy`
format from an older pipeline run:

```bash
python data_prep/prepare_sdp_data.py \
    --tiles-dir  /path/to/sdp/int16_tiles/ \
    --latlon-dir /path/to/latlon_arrays/   \
    --out-dir    data/sdp_shards/           \
    --year 2023 --month 6 --nmonths 6
```

---

## Expected NPZ Shard Format

Both preparation scripts produce shards with these keys:

```
x          (N, T, 17)   float32   RAW physical values (not normalized)
dw         (N, T)       int64     Dynamic World class (9 = missing)
latlon     (N, 2)       float32   (lat, lon) degrees
months     (N, T)       float32   fractional month [0, 12)
crop_year              int
district   (optional)  str
```

`SDPPixelDataset` reads these shards and applies `normalize()` before passing
them to the model. Never pre-normalize the NPZ files.

---

## Step 4: Train the Student

```bash
# Normal run
python kd_train.py --config configs/kd_sdp.yaml

# Resume from last checkpoint
python kd_train.py --config configs/kd_sdp.yaml --resume

# Quick smoke test (load only 5 shards)
python kd_train.py --config configs/kd_sdp.yaml --max-shards 5
```

### What you will see

```
======================================================================
SECTION 7: LOADING TEACHER MODEL (FROZEN)
======================================================================
  Checkpoint : weights/base_weights.pt
  ...
[TeacherModel] ✓ Teacher ready — FROZEN, EVAL MODE

======================================================================
SECTION 8: SETTING UP STUDENT MODEL (TRAINABLE)
======================================================================
  Init strategy : warm start (teacher weights)
  ...
[StudentModel] ✓ Student ready — TRAINABLE

EPOCH 0000 / 0049  |  best_loss=inf  lr=1.00e-06
  ep=0000 | batch=0000/312 | loss=0.000012 | cos_sim=0.9999 | lr=... | grad_norm=...
  ...
  ── Epoch 0000 Summary ──
     Mean loss    : 0.000234 ← BEST
     Mean cos_sim : 0.9999   (target → 1.0)
     Elapsed      : 42.3s
  Saved: runs/kd_sdp_run1/checkpoints/last.pt
  Saved: runs/kd_sdp_run1/checkpoints/best.pt  (new best!)
```

> **Why is the initial cos_sim so high (≈ 0.9999)?**
> Because the student is initialized with teacher weights. As training
> progresses, the student adapts to the SDP input distribution (SCL masking
> vs GEE Cloud Score+, different compositing) while keeping embedding
> directions aligned with the teacher.

---

## Step 5: Generate Embeddings with the Trained Student

```bash
# From pre-built NPZ shards:
python kd_infer.py \
    --student  runs/kd_sdp_run1/checkpoints/best.pt \
    --npz-dir  data/sdp_shards/ \
    --out-dir  runs/kd_sdp_run1/embeddings/ \
    --normalize-emb
```

Output:
```
runs/kd_sdp_run1/embeddings/<shard_name>_emb.npz
  emb    (N, 128)  float32   embeddings
  latlon (N, 2)    float32   pixel coordinates
```

Load in Python:
```python
import numpy as np
d   = np.load("path/to/file_emb.npz")
emb = d["emb"]     # (N, 128) float32
ll  = d["latlon"]  # (N, 2)   float32
```

---

## Step 6: Extract Teacher-Side Data from GEE (optional)

To generate GEE shards for evaluation or comparison:

```bash
# Plan only — see what tiles would be extracted
python gee_extract.py --config configs/kd_sdp.yaml --plan-only

# Full extraction
python gee_extract.py --config configs/kd_sdp.yaml

# Debug: extract one tile, print diagnostics
python gee_extract.py --config configs/kd_sdp.yaml --debug-one
```

Edit `gee.project` in the config to your org GEE project
(do NOT use `ee-rajeshkatta` — personal account).

---

## Understanding the Cold-Start Situation

When the student is initialized with teacher weights (`student.init: "teacher"`):

| Step | Situation |
|------|-----------|
| Step 0 | student ≈ teacher weights → initial KD loss ≈ very small |
| Step 0 (why not 0?) | SDP ≠ GEE preprocessing (SCL vs Cloud Score+, different compositing) → same pixel has different values → non-zero loss |
| Training | Student adapts to SDP input distribution while keeping embedding directions aligned with teacher |
| Convergence | cos_sim → 1.0 on SDP data = student successfully maps SDP inputs to the same embedding space the teacher uses for GEE inputs |

If you observe `loss = 0.000000` and gradients are always 0, your SDP
and GEE preprocessing are producing identical pixel values. Switch to
`student.init: "random"` in the config.

---

## Key Files Reference

| File | What to edit |
|------|-------------|
| `configs/kd_sdp.yaml` | Paths, hyperparameters, S2/S1 roots (always start here) |
| `data_prep/prepare_sdp_geotiff.py` | Sub-tile logic, band assembly (Section 8) |
| `data_prep/sdp/s2_reader.py` | S2 directory layout, SCL masking rules |
| `data_prep/sdp/s1_reader.py` | S1 directory layout, boxcar parameters |
| `data_prep/apis/era5.py` | ERA5 API endpoint, batch size |
| `data_prep/apis/srtm.py` | Terrarium zoom level, slope computation |
| `kd_infer.py` | Embedding generation post-processing |
| `vge/constants.py` | **DO NOT EDIT** — breaks teacher checkpoint |
| `vge/model.py` | **DO NOT EDIT** — breaks teacher checkpoint |

---

## Architecture Reference

See [ARCHITECTURE.md](ARCHITECTURE.md) for:
- Full VGE-2 Encoder diagram
- 17-band layout table
- KD pipeline data flow diagram (teacher + student sides)
- Checkpoint format specification
- File dependency graph

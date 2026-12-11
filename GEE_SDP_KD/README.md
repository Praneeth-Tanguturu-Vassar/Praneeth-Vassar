# GEE → SDP Knowledge Distillation Pipeline

Adapts the GEE-trained VGE-2 embedding model to SDP satellite data
using **Knowledge Distillation (Teacher–Student Learning)**.

- **Teacher**: Frozen GEE-trained VGE-2 encoder (`best_weights_epoch_508.pt`)
- **Student**: Same architecture, trained on SDP data to match teacher embeddings
- **Loss**: Cosine similarity distillation — `mean(1 − cos(student, teacher))`

---

## Directory Structure

```
Praneeth-Vassar/
│
├── README.md                   ← This file
├── ARCHITECTURE.md             ← Architecture diagrams and technical details
├── requirements.txt            ← Python dependencies
│
├── vge/                        ← VGE-2 architecture (copied from Rajesh's code)
│   ├── __init__.py
│   ├── constants.py            ← BAND_GROUPS, BAND_MEAN, BAND_STD, normalize()
│   ├── model.py                ← Encoder, Decoder, Backbone (DO NOT EDIT)
│   └── losses.py               ← anchor_loss, cosine_distillation_loss, etc.
│
├── data/
│   ├── __init__.py
│   ├── pixel_store.py          ← SDPPixelDataset: loads NPZ shards for training
│   └── tile_decoder.py         ← TileDecoder: converts SDP int16 tiles to model inputs
│
├── teacher_model.py            ← Frozen teacher: loads checkpoint, freezes weights
├── student_model.py            ← Trainable student: same arch, initialized from teacher
├── kd_loss.py                  ← KDLoss: cosine / MSE / combined distillation losses
│
├── kd_train.py                 ← MAIN TRAINING SCRIPT
├── kd_infer.py                 ← Generate embeddings with trained student
├── prepare_sdp_data.py         ← Convert SDP tiles → NPZ training shards
│
├── configs/
│   └── kd_sdp.yaml             ← All hyperparameters and paths (edit this first)
│
├── weights/                    ← Place your teacher checkpoint here
│   └── base_weights.pt         ← (you provide this — not in git)
│
└── runs/                       ← Training outputs (created automatically)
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
```

---

## Step 1: Provide the Teacher Checkpoint

Place the GEE-trained VGE-2 checkpoint in the `weights/` folder:

```bash
cp /path/to/best_weights_epoch_508.pt weights/base_weights.pt
```

The file can be named anything — just update `paths.teacher_checkpoint`
in `configs/kd_sdp.yaml`.

---

## Step 2: Edit the Config

Open `configs/kd_sdp.yaml` and set:

```yaml
paths:
  teacher_checkpoint: "weights/base_weights.pt"   # ← your checkpoint
  sdp_data_dir:       "data/sdp_shards"            # ← your SDP data
  run_dir:            "runs/kd_sdp_run1"
```

All other settings have sensible defaults.

---

## Step 3: Prepare SDP Training Data

If you have SDP satellite tiles as int16 raster `.npy` files, convert
them to NPZ training shards:

```bash
python prepare_sdp_data.py \
    --tiles-dir  /path/to/sdp/int16_tiles/ \
    --latlon-dir /path/to/latlon_arrays/   \
    --out-dir    data/sdp_shards/           \
    --year 2023 --month 6 --nmonths 6
```

**Expected NPZ shard format** (also accepted directly if you already have shards):

```
x          (N, T, 17)   float32   RAW physical values (not normalized)
dw         (N, T)       int64     Dynamic World class (9 = missing)
latlon     (N, 2)       float32   (lat, lon) degrees
months     (N, T)       float32   fractional month [0, 12)
crop_year              int
district   (optional)  str
```

> **Note on lat/lon**: edit the `# TODO` section in `prepare_sdp_data.py`
> to load real pixel coordinates from your tile metadata. The model uses
> lat/lon for its Cartesian location encoding.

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
> progresses, the student will depart slightly from the teacher's
> GEE-distribution embedding space and re-converge to match the
> SDP-distribution inputs — this is the domain adaptation.

---

## Step 5: Generate Embeddings with the Trained Student

```bash
# From pre-built NPZ shards:
python kd_infer.py \
    --student  runs/kd_sdp_run1/checkpoints/best.pt \
    --npz-dir  data/sdp_shards/ \
    --out-dir  runs/kd_sdp_run1/embeddings/ \
    --normalize-emb

# From raw SDP raster tiles:
python kd_infer.py \
    --student      runs/kd_sdp_run1/checkpoints/best.pt \
    --tiles-dir    /path/to/sdp/tiles/ \
    --slots-year   2023 --slots-month 6 --slots-nmonths 6 \
    --out-dir      runs/kd_sdp_run1/embeddings/ \
    --normalize-emb
```

Output files:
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

## Understanding the Cold-Start Situation

When the student is initialized with teacher weights (`student.init: "teacher"`):

| Step | Situation |
|------|-----------|
| Step 0 | student ≈ teacher weights → initial KD loss ≈ very small |
| Step 0 (why not 0?) | SDP ≠ GEE preprocessing (SCL vs Cloud Score+, different compositing) → same pixel has different values → non-zero loss |
| Training | Student adapts to SDP input distribution while keeping embedding directions aligned with teacher |
| Convergence | cos_sim → 1.0 on SDP data = student successfully maps SDP inputs to the same embedding space the teacher uses for GEE inputs |

If you observe `loss = 0.000000` and gradients are always 0, your SDP
and GEE preprocessing are producing identical pixel values. In that case,
switch to `student.init: "random"` in the config.

---

## Key Files Reference

| File | What to edit |
|------|-------------|
| `configs/kd_sdp.yaml` | Paths, hyperparameters (always) |
| `prepare_sdp_data.py` | lat/lon loading (Section 5), tile format (Section 6) |
| `kd_infer.py` | lat/lon loading for tile mode (Section 6) |
| `vge/constants.py` | **DO NOT EDIT** — breaks teacher checkpoint |
| `vge/model.py` | **DO NOT EDIT** — breaks teacher checkpoint |

---

## Architecture Reference

See [ARCHITECTURE.md](ARCHITECTURE.md) for:
- Full VGE-2 Encoder diagram
- 17-band layout table
- KD pipeline data flow diagram
- Checkpoint format specification
- File dependency graph

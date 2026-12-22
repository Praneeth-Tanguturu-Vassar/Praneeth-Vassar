# kd_train.py — Complete Story and Overview

## The Big Picture

Imagine you have an **expert professor** (the Teacher) who learned how to read satellite
images from Google Earth Engine. He is brilliant but speaks a dialect of satellite data
that only GEE understands. Now you want to teach a **student** to do the same job —
but the student only has access to local SDP data, which looks slightly different from
GEE data (different cloud-removal techniques, different compositing).

The goal: **make the student produce the same 128-number "fingerprint" (embedding)
for every patch of land as the teacher would, even though their input data is different.**

This is Knowledge Distillation. The student doesn't learn from labels (crop types,
pest names). It learns by being told: "your output should match the teacher's output."

---

## The Seven Phases

```
┌──────────────────────────────────────────────────────────────┐
│  PHASE 1: Awakening              (Sections 1 – 6)           │
│  Import libraries, read config, pick GPU, make folders       │
└──────────────────────────────┬───────────────────────────────┘
                               │
┌──────────────────────────────▼───────────────────────────────┐
│  PHASE 2: Assembling the Masters  (Sections 7 – 8)          │
│  Load frozen Teacher. Build trainable Student.               │
└──────────────────────────────┬───────────────────────────────┘
                               │
┌──────────────────────────────▼───────────────────────────────┐
│  PHASE 3: Gathering the Data      (Section 9)               │
│  Load all SDP NPZ shards into memory, build DataLoader.      │
└──────────────────────────────┬───────────────────────────────┘
                               │
┌──────────────────────────────▼───────────────────────────────┐
│  PHASE 4: Learning Machinery      (Sections 10 – 11)        │
│  AdamW optimizer, cosine-warmup LR schedule, KDLoss.         │
└──────────────────────────────┬───────────────────────────────┘
                               │
┌──────────────────────────────▼───────────────────────────────┐
│  PHASE 5: Memory and Baseline     (Sections 12 – 12b)       │
│  Resume from checkpoint if asked. Run teacher baseline eval. │
└──────────────────────────────┬───────────────────────────────┘
                               │
┌──────────────────────────────▼───────────────────────────────┐
│  PHASE 6: The Training Battle     (Section 13)              │
│  Epoch loop → batch loop → forward → loss → backprop → save.│
└──────────────────────────────┬───────────────────────────────┘
                               │
┌──────────────────────────────▼───────────────────────────────┐
│  PHASE 7: Victory                 (Section 14)              │
│  Print final stats, close log file, tell you what to run.   │
└──────────────────────────────────────────────────────────────┘
```

---

## Complete File Dependency Map

```
kd_train.py
│
├── configs/kd_sdp.yaml        ← All settings (edited by you)
│
├── vge/model.py               ← Backbone class (the actual neural network)
│   └── vge/constants.py       ← BAND_MEAN, BAND_STD, normalize()
│
├── teacher_model.py           ← TeacherModel: loads Backbone, freezes it
│   └── vge/model.py
│
├── student_model.py           ← StudentModel: loads Backbone, keeps it trainable
│   └── vge/model.py
│
├── kd_loss.py                 ← KDLoss: 1 - cosine_similarity
│
└── data/pixel_store.py        ← SDPPixelDataset + sdp_collate_fn
    └── vge/constants.py       ← normalize() applied to raw x values
```

---

## What Each File Contributes

| File | What kd_train.py takes from it |
|---|---|
| `configs/kd_sdp.yaml` | Every hyperparameter: paths, epochs, batch size, LR, loss type, student init |
| `vge/model.py` | `Backbone` class — the actual VGE-2 neural network definition |
| `vge/constants.py` | `BAND_MEAN`, `BAND_STD`, `normalize()` — used inside `pixel_store.py` |
| `teacher_model.py` | `TeacherModel` — frozen encoder, `@no_grad` forward |
| `student_model.py` | `StudentModel` — trainable encoder, same architecture |
| `kd_loss.py` | `KDLoss`, `embedding_stats` — the loss function and diagnostics |
| `data/pixel_store.py` | `SDPPixelDataset`, `sdp_collate_fn` — data loading + collating |

---

## Detailed Phase Files

| File | Sections | What it covers |
|---|---|---|
| [01_setup.md](01_setup.md) | 1 – 6 | Imports, args, config, seeds, device, output dirs |
| [02_models.md](02_models.md) | 7 – 8 | Teacher and Student model setup |
| [03_data.md](03_data.md) | 9 | Data loading and DataLoader |
| [04_optimizer_loss.md](04_optimizer_loss.md) | 10 – 11 | Optimizer, LR scheduler, KDLoss |
| [05_resume_baseline.md](05_resume_baseline.md) | 12 – 12b | Resume logic + teacher baseline eval |
| [06_training_loop.md](06_training_loop.md) | 13 – 14 | The full training loop, checkpointing |

---

## Key Numbers to Know

| Thing | Value |
|---|---|
| Embedding dimension | 128 |
| Input bands | 17 (VV, VH, B2–B12, ERA5P, ERA5T, ELEV, SLOPE, NDVI) |
| Max timesteps | 36 (12 months × 3 dekads) |
| Loss range | [0, 2] — 0 = perfect, 2 = worst |
| Loss at step 0 | ~very small (not 0, because SDP ≠ GEE preprocessing) |
| Target at convergence | cos_sim → 1.0 (loss → 0.0) |

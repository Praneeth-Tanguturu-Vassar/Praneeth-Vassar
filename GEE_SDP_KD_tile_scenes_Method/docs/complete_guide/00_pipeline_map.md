# Complete Pipeline Map — Every File and Its Role

## The Full Picture

```
─────────────────────────────────────────────────────────────────────────────
                        GEE-SDP KNOWLEDGE DISTILLATION PIPELINE
─────────────────────────────────────────────────────────────────────────────

  TEACHER SIDE                           STUDENT SIDE
  (Google Earth Engine)                  (Local SDP disk)

  gee_extract.py                         data_prep/prepare_sdp_geotiff.py
       │                                        │
       │  S2 (Cloud Score+)                     │  S2 (SCL masking)
       │  S1 (GEE median)                       │  S1 (boxcar filter)
       │  ERA5 (GEE monthly)                    │  ERA5 (Open-Meteo API) ───┐
       │  SRTM (GEE)                            │  SRTM (AWS Terrarium) ───┐│
       │  Dynamic World                         │                          ││
       ▼                                        ▼                     shared cache
  data/gee_shards/*.npz              data/sdp_shards/*.npz                 ││
  (N,T,17) + dw + latlon             (N,T,17) + dw + latlon           data/shared_cache/
       │                                        │                     era5/ srtm/
       └──────────────┬─────────────────────────┘
                      │  Both in same NPZ format
                      ▼
              kd_train.py
              │
              ├── teacher_model.py     ← loads GEE checkpoint, FROZEN
              │   └── vge/model.py     ← Encoder architecture
              │
              ├── student_model.py     ← same arch, TRAINABLE
              │   └── vge/model.py     ← same Encoder architecture
              │
              ├── data/pixel_store.py  ← loads sdp_shards, normalizes
              │   └── vge/constants.py ← BAND_MEAN, BAND_STD
              │
              └── kd_loss.py           ← cosine distillation loss
                      │
                      ▼
              runs/kd_sdp_run1/
              ├── checkpoints/best.pt  ← trained student
              ├── checkpoints/last.pt
              └── train_log.jsonl
                      │
                      ▼
              kd_infer.py
              └── → embeddings/*.npz   (N,128) pixel embeddings
```

---

## Every File — What It Does and How Critical It Is

### Core Model (READ-ONLY — do not change)

| File | Role | Criticality |
|---|---|---|
| `vge/model.py` | Encoder, Decoder, Backbone, Attention, Transformer blocks | NEVER edit — checkpoint keys must match exactly |
| `vge/constants.py` | BAND_MEAN, BAND_STD, BAND_GROUPS, normalize() | NEVER edit — normalization is baked into the teacher weights |
| `vge/losses.py` | anchor_loss (not used in KD, only in supervised finetuning) | Read-only reference |

### Configuration

| File | Role | When to Edit |
|---|---|---|
| `configs/kd_sdp.yaml` | ALL hyperparameters: paths, training, optimizer, loss, GEE, region | First thing — before any run |

### Teacher Side

| File | Role | Criticality |
|---|---|---|
| `gee_extract.py` | CLI to download GEE teacher-side NPZ shards | Run once per crop year |
| `gee/extract.py` | ExtractConfig, run_sampled, debug_one, make_plan | Called by gee_extract.py |
| `gee/composites.py` | plan_slots, dekad compositing helpers | Shared with student side |
| `gee/regions.py` | District tile planning, shapefile reading | Used by gee_extract.py |
| `teacher_model.py` | Loads checkpoint, freezes all params, blocks train() mode | Used by kd_train.py |

### Student Side — Data Preparation

| File | Role | Criticality |
|---|---|---|
| `data_prep/prepare_sdp_geotiff.py` | Main pipeline: S2+S1 GeoTIFFs → NPZ shards | Run before training |
| `data_prep/sdp/s2_reader.py` | Scan S2 dirs, SCL masking, dekad composite | Called by prepare_sdp_geotiff.py |
| `data_prep/sdp/s1_reader.py` | Scan S1 dirs, boxcar filter, dekad composite | Called by prepare_sdp_geotiff.py |
| `data_prep/sdp/file_io.py` | read_to_grid, rasterio dataset cache | Low-level IO for s2/s1 readers |
| `data_prep/apis/era5.py` | ERA5-Land monthly TP+T2M from Open-Meteo | Auto-called, cached |
| `data_prep/apis/srtm.py` | Elevation+slope from AWS Terrarium | Auto-called, cached |

### Training

| File | Role | Criticality |
|---|---|---|
| `kd_train.py` | Main training script — full pipeline | Run to train |
| `student_model.py` | Trainable encoder, warm/random init, checkpoint save/load | Used by kd_train.py |
| `kd_loss.py` | cosine/MSE/combined distillation loss | Used by kd_train.py |
| `data/pixel_store.py` | SDPPixelDataset, sdp_collate_fn | Used by kd_train.py |

### Inference

| File | Role | Criticality |
|---|---|---|
| `kd_infer.py` | Generate 128-d embeddings with trained student | Run after training |

### Utilities / Verification

| File | Role |
|---|---|
| `check_nodata.py` | Check NPZ shards for -9999 contamination |
| `dry_run.py` | Smoke test without real data |

---

## Execution Order

```
Step 1  Edit configs/kd_sdp.yaml          (paths, s2_root, s1_root)

Step 2a  python gee_extract.py ...        (teacher data — from GEE)
Step 2b  python data_prep/prepare_sdp_geotiff.py ...  (student data — from local disk)
         Both produce *.npz shards in the same format.

Step 3  python kd_train.py --config configs/kd_sdp.yaml

Step 4  python kd_infer.py --student runs/.../best.pt --npz-dir ... --out-dir ...
```

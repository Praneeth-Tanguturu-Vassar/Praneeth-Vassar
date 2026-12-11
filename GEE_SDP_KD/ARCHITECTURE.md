# VGE-2 Architecture — Knowledge Distillation Pipeline

## 1. Model Architecture (VGE-2 Encoder)

```
Input per pixel (one time series):
┌─────────────────────────────────────────────────────────────────┐
│  x          (B, T, 17)  float32   z-scored bands, NaN=missing  │
│  dw         (B, T)      int64     Dynamic World class           │
│  latlons    (B, 2)      float32   (lat, lon) degrees            │
│  months     (B, T)      float32   fractional month [0, 12)      │
│  band_mask  (B, T, 17)  float32   1 = hide this value           │
└─────────────────────────────────────────────────────────────────┘
                              │
                    ┌─────────▼──────────┐
                    │   TOKENIZATION     │
                    │                    │
                    │  For each band group (S1, S2_RGB, ...):
                    │    Linear(n_bands → 128) → token          │
                    │    + month encoding (sinusoidal)           │
                    │    + channel embedding (learned)           │
                    │    + positional embedding (sinusoidal)     │
                    │                                            │
                    │  Dynamic World tokens: Embedding(10, 128)  │
                    │  LatLon token:  Linear(3, 128)             │
                    │  SRTM: 1 token (static, no position)      │
                    └─────────┬──────────┘
                              │
                    Token sequence: (B, N_tokens, 128)
                    For T=12: N = 1(ll) + 8×12(EO) + 1(SRTM) + 12(DW) = 110
                    For T=36: N = 1(ll) + 8×36(EO) + 1(SRTM) + 36(DW) = 326
                              │
                    ┌─────────▼──────────┐
                    │  TRANSFORMER       │
                    │  depth=2 blocks    │
                    │                    │
                    │  Block × 2:        │
                    │    LayerNorm       │
                    │    Multi-Head Attn │  8 heads, dim=128
                    │    (key_keep mask: │  missing tokens
                    │     excluded from │  attention)
                    │    residual        │
                    │    LayerNorm       │
                    │    MLP (dim→512→dim)│
                    │    residual        │
                    └─────────┬──────────┘
                              │
                    ┌─────────▼──────────┐
                    │  MASKED POOLING    │
                    │                    │
                    │  sum(valid tokens) │
                    │  ─────────────────│
                    │  count(valid tok.) │
                    │  → LayerNorm       │
                    └─────────┬──────────┘
                              │
                    ┌─────────▼──────────┐
                    │  OUTPUT            │
                    │  (B, 128) float32  │
                    └────────────────────┘
```

## 2. 17-Band Input Layout

| Index | Band  | Source    | Physical Unit           | BAND_MEAN  | BAND_STD  |
|-------|-------|-----------|-------------------------|------------|-----------|
| 0     | VV    | Sentinel-1| dB                      | -11.20     | 4.50      |
| 1     | VH    | Sentinel-1| dB                      | -17.62     | 5.02      |
| 2     | B2    | Sentinel-2| Reflectance (×10000)    | 1569.71    | 874.37    |
| 3     | B3    | Sentinel-2| Reflectance             | 1389.93    | 916.35    |
| 4     | B4    | Sentinel-2| Reflectance             | 1322.61    | 930.45    |
| 5     | B5    | Sentinel-2| Reflectance             | 1584.53    | 959.13    |
| 6     | B6    | Sentinel-2| Reflectance             | 2210.25    | 1001.67   |
| 7     | B7    | Sentinel-2| Reflectance             | 2476.76    | 992.52    |
| 8     | B8    | Sentinel-2| Reflectance (NIR 10m)   | 2418.51    | 1007.36   |
| 9     | B8A   | Sentinel-2| Reflectance (NIR 20m)   | 2558.97    | 1026.64   |
| 10    | B11   | Sentinel-2| Reflectance (SWIR 1)    | 1651.67    | 914.87    |
| 11    | B12   | Sentinel-2| Reflectance (SWIR 2)    | 1072.92    | 823.01    |
| 12    | ERA5P | ERA5-Land | Precipitation (m/month) | 0.068      | 0.085     |
| 13    | ERA5T | ERA5-Land | 2m Temperature (K)      | 278.15     | 14.5      |
| 14    | ELEV  | SRTM      | Elevation (m)           | 1163.5     | 733.5     |
| 15    | SLOPE | SRTM      | Slope (°)               | 6.3        | 7.1       |
| 16    | NDVI  | Computed  | (B8−B4)/(B8+B4)        | 0.36       | 0.21      |

## 3. Band Groups (how the encoder sees the bands)

```python
BAND_GROUPS = {
    "S1":          [0, 1],           # 2 bands → Linear(2, 128)
    "S2_RGB":      [2, 3, 4],        # 3 bands → Linear(3, 128)
    "S2_Red_Edge": [5, 6, 7],        # 3 bands → Linear(3, 128)
    "S2_NIR_10m":  [8],              # 1 band  → Linear(1, 128)
    "S2_NIR_20m":  [9],              # 1 band  → Linear(1, 128)
    "S2_SWIR":     [10, 11],         # 2 bands → Linear(2, 128)
    "ERA5":        [12, 13],         # 2 bands → Linear(2, 128)
    "SRTM":        [14, 15],         # 2 bands → Linear(2, 128) [1 token, no time]
    "NDVI":        [16],             # 1 band  → Linear(1, 128)
}
```

## 4. Knowledge Distillation Pipeline

```
                    ┌──────────────────────────────────────────┐
                    │          SDP SATELLITE DATA              │
                    │  int16 tiles from local disk             │
                    │  (S1, S2, ERA5, SRTM via SDP pipeline)  │
                    └───────────────┬──────────────────────────┘
                                    │ prepare_sdp_data.py
                                    │ TileDecoder
                                    ▼
                    ┌──────────────────────────────────────────┐
                    │          NPZ TRAINING SHARDS             │
                    │  x (N,T,17), dw, latlon, months          │
                    └───────────────┬──────────────────────────┘
                                    │ SDPPixelDataset
                                    │ normalize()
                                    ▼
                    ┌──────────────────────────────────────────┐
                    │          TRAINING BATCH                  │
                    │  x (B,T,17)  dw (B,T)                   │
                    │  latlon (B,2) months (B,T)               │
                    └────────────┬─────────────────────────────┘
                                 │ same batch → both models
                    ┌────────────┴────────────┐
                    ▼                         ▼
     ┌──────────────────────┐   ┌──────────────────────────┐
     │   TEACHER (frozen)   │   │   STUDENT (trainable)    │
     │                      │   │                          │
     │  GEE-trained VGE-2   │   │  Same architecture as    │
     │  Encoder             │   │  teacher. Initialized    │
     │  requires_grad=False │   │  with teacher weights.   │
     │  eval() mode         │   │  train() mode            │
     │                      │   │                          │
     │  torch.no_grad()     │   │  Gradients computed ✓    │
     └──────────┬───────────┘   └──────────────┬───────────┘
                │                              │
                ▼                              ▼
     teacher_emb (B, 128)         student_emb (B, 128)
     [detached, no grad]          [gradient attached]
                │                              │
                └──────────┬───────────────────┘
                           ▼
            KD Loss = mean(1 - cosine_similarity(
                           student_emb,
                           teacher_emb.detach()
                      ))
                           │
                           ▼
                   loss.backward()
                           │
               Gradients flow through student ONLY
               Teacher weights NEVER updated
                           │
                           ▼
               optimizer.step()   ← updates student only
```

## 5. Checkpoint Format

### Teacher checkpoint (input, GEE-trained):
```python
{
  "backbone": {
    "encoder.eo_patch_embed.S1.weight":   (128, 2),
    "encoder.eo_patch_embed.S1.bias":     (128,),
    # ... all encoder layers ...
    "decoder.decoder_embed.weight":       (128, 128),
    # ... all decoder layers ...
  },
  "max_sequence_length": 36,
  "epoch": 508,
}
```

### Student checkpoint (output, produced by kd_train.py):
```python
{
  "student": {
    "eo_patch_embed.S1.weight":   (128, 2),
    # ... all encoder layers (encoder. prefix stripped) ...
  },
  "optimizer": { ... },     # AdamW state (for resuming)
  "epoch":        int,
  "loss":         float,
  "best_loss":    float,
  "global_step":  int,
  "max_sequence_length": int,
  "config":       { ... },  # full YAML config
}
```

## 6. File Dependencies

```
kd_train.py
├── vge/model.py          (Backbone, Encoder)
├── vge/constants.py      (BAND_MEAN, BAND_STD, normalize)
├── vge/losses.py         (anchor_loss)
├── teacher_model.py      (TeacherModel)
├── student_model.py      (StudentModel)
├── kd_loss.py            (KDLoss)
└── data/pixel_store.py   (SDPPixelDataset)

kd_infer.py
├── student_model.py
├── vge/constants.py
└── data/tile_decoder.py  (TileDecoder)  [optional, tiles mode]

prepare_sdp_data.py
└── data/tile_decoder.py  (TileDecoder, plan_slots)
```

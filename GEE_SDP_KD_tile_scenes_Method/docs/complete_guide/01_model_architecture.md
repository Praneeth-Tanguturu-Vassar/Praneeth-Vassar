# Model Architecture — vge/model.py + vge/constants.py

> **DO NOT EDIT these files.** The teacher checkpoint weights
> (`best_weights_epoch_508.pt`) were serialised with these exact layer names,
> dimensions, and constants. Any change will make checkpoint loading fail or
> produce silently wrong results.

---

## 1. What the Encoder Does

Takes a pixel's full time series (up to 36 timesteps of 17 bands) and
outputs a single 128-dimensional vector — its "fingerprint" that encodes
land-cover type, seasonal patterns, vegetation state, and geography.

---

## 2. Architecture Diagram

```
INPUT per pixel:
  x         (B, T, 17)  float32   z-scored band values, NaN=missing
  dw        (B, T)      int64     Dynamic World class (0–8, 9=missing)
  latlons   (B, 2)      float32   (lat°, lon°)
  months    (B, T)      float32   fractional month in [0,12)
  band_mask (B, T, 17)  float32   1 = hide this value

                              │
                    ──────────▼──────────
                     TOKENIZATION LAYER
                    ──────────────────────
  For each of 9 band groups (S1, S2_RGB, S2_Red_Edge, S2_NIR_10m,
  S2_NIR_20m, S2_SWIR, ERA5, SRTM, NDVI):

      x[:, :, group_indices]           → shape (B, T, n_bands_in_group)
      Linear(n_bands_in_group → 128)   → shape (B, T, 128)   [eo_patch_embed]
      + month_encoding(months, 32)     → shape (B, T, 32)    [sinusoidal, frozen]
      + channel_embed[group_id]        → shape (B, T, 32)    [learnable]
      + pos_embed[:T]                  → shape (B, T, 64)    [sinusoidal, frozen]
      = token                          → shape (B, T, 128)

  SRTM special: only 1 token per pixel (not T tokens). Month and position = 0.

  Dynamic World: dw_embed(dw) + month + channel + pos  → T tokens
  LatLon: cartesian(lat,lon) → Linear(3→128)            → 1 token (always valid)

  Token sequence:
    [latlon token]
    + [9 band-group × T tokens] (SRTM: ×1 token)
    + [T DW tokens]

  T=36: 1 + 8×36 + 1 + 36 = 1 + 288 + 1 + 36 = 326 tokens
  T=12: 1 + 8×12 + 1 + 12 = 1 + 96 + 1 + 12  = 110 tokens

  key_keep mask: True where the token's band group had any valid observation.
                 Tokens with key_keep=False are excluded from attention.

                              │
                    ──────────▼──────────
                     TRANSFORMER BLOCKS
                    ──────────────────────
  2 identical blocks:
    LayerNorm → Multi-Head Attention (8 heads, dim=128, head_dim=16)
    + residual
    LayerNorm → MLP (128 → 512 → 128, GELU)
    + residual

  Attention uses key_keep mask: missing tokens cannot be attended to.
  Uses torch.nn.functional.scaled_dot_product_attention (FlashAttention if available).

                              │
                    ──────────▼──────────
                     MASKED MEAN POOLING
                    ──────────────────────
  valid_tokens   = tokens × key_keep.unsqueeze(-1)
  pooled (B,128) = sum(valid_tokens, dim=1) / count(valid_tokens, dim=1).clamp_min(1)
  → LayerNorm(pooled)

                              │
                              ▼
                       OUTPUT (B, 128)   float32
                       NOT L2-normalised here.
                       Normalise in kd_infer.py with --normalize-emb if needed.
```

---

## 3. Fixed Architecture Parameters (match the checkpoint — cannot change)

| Parameter | Value | Where defined |
|---|---|---|
| `embedding_size` | 128 | Encoder.__init__ |
| `depth` | 2 | Encoder.__init__ (number of transformer blocks) |
| `num_heads` | 8 | Encoder.__init__ |
| `mlp_ratio` | 4 | Encoder.__init__ (MLP hidden = 128 × 4 = 512) |
| `max_sequence_length` | 36 | Backbone.__init__ (max T) |
| `channel_embed_ratio` | 0.25 | Encoder.__init__ → ch_dim = 128×0.25 = 32 |
| `month_embed_ratio` | 0.25 | Encoder.__init__ → month_dim = 128×0.25 = 32 |
| `pos_dim` | 64 | computed: 128 − 32 − 32 = 64 |
| `NUM_BANDS` | 17 | constants.py |
| `NUM_DW_CLASSES` | 9 | constants.py (class 9 = missing sentinel) |

---

## 4. Learnable vs Frozen Parameters Inside the Encoder

| Component | Type | Learnable? | Reason |
|---|---|---|---|
| `eo_patch_embed.*` | Linear (one per band group) | YES | Main EO representation |
| `dw_embed` | Embedding(10, 128) | YES | DW class → token |
| `latlon_embed` | Linear(3, 128) | YES | Geographic position |
| `blocks.*.norm1/norm2` | LayerNorm | YES | Pre-attention norm |
| `blocks.*.attn.qkv` | Linear(128, 384) | YES | Q, K, V projections |
| `blocks.*.attn.proj` | Linear(128, 128) | YES | Output projection |
| `blocks.*.mlp.fc1/fc2` | Linear(128,512)/(512,128) | YES | Feed-forward |
| `channel_embed` | Embedding(10, 32) | YES | Band-group identity |
| `norm` | LayerNorm(128) | YES | Final pooling norm |
| `pos_embed` | sinusoid table | **NO** (requires_grad=False) | Fixed positional |
| `month_embed` | 12-row table | **NO** (freeze=True) | Fixed month encoding |

**StudentModel** keeps all YES parameters trainable.
**TeacherModel** freezes ALL parameters (both YES and NO rows).

---

## 5. The 17 Bands and Their Groups

```
Group         Bands (indices)   Input shape    Linear layer
──────────────────────────────────────────────────────────────
S1            [0, 1]            (B, T, 2)      Linear(2 → 128)
S2_RGB        [2, 3, 4]         (B, T, 3)      Linear(3 → 128)
S2_Red_Edge   [5, 6, 7]         (B, T, 3)      Linear(3 → 128)
S2_NIR_10m    [8]               (B, T, 1)      Linear(1 → 128)
S2_NIR_20m    [9]               (B, T, 1)      Linear(1 → 128)
S2_SWIR       [10, 11]          (B, T, 2)      Linear(2 → 128)
ERA5          [12, 13]          (B, T, 2)      Linear(2 → 128)
SRTM          [14, 15]          (B, 1, 2)      Linear(2 → 128)  [1 token]
NDVI          [16]              (B, T, 1)      Linear(1 → 128)
DW            (separate)        (B, T)         Embedding(10, 128)
LatLon        (separate)        (B, 3)         Linear(3, 128)   [cartesian]
```

---

## 6. Normalization Constants (vge/constants.py)

These are the z-score statistics **computed from the global GEE training set**.
The teacher weights encode this exact distribution. If you use different values,
the teacher produces garbage embeddings.

```python
BAND_MEAN = [
  -11.20,   # VV (dB)
  -17.62,   # VH (dB)
  1569.71,  # B2 Blue
  1389.93,  # B3 Green
  1322.61,  # B4 Red
  1584.53,  # B5 Red Edge 1
  2210.25,  # B6 Red Edge 2
  2476.76,  # B7 Red Edge 3
  2418.51,  # B8 NIR 10m
  2558.97,  # B8A NIR 20m
  1651.67,  # B11 SWIR 1
  1072.92,  # B12 SWIR 2
  0.068,    # ERA5P (m/month precipitation)
  278.15,   # ERA5T (K temperature)
  1163.5,   # ELEV (m)
  6.3,      # SLOPE (degrees)
  0.36      # NDVI
]

BAND_STD = [
  4.50, 5.02, 874.37, 916.35, 930.45, 959.13, 1001.67,
  992.52, 1007.36, 1026.64, 914.87, 823.01,
  0.085, 14.5, 733.5, 7.1, 0.21
]
```

**What normalize() does:**
```python
x_normalized = (x_raw - BAND_MEAN) / BAND_STD
```
Applied independently per band. After normalization, typical range is [-3, +3].
NaN values are preserved and later masked by `band_mask`.

---

## 7. What Happens to Missing Observations

```
SDP data might have NaN in x_raw (no cloud-free observation for a dekad).

Step 1  band_mask = ~isfinite(x_raw)       → 1 where NaN
Step 2  x_norm = normalize(x_raw)
Step 3  x_norm = nan_to_num(x_norm, nan=0) → NaN → 0
Step 4  Inside Encoder.tokenize():
            hidden = band_mask.bool() | ~isfinite(x)
            x = where(hidden, zeros, x)     → zeroed tokens
            key_keep[group] = ~hidden.any(-1) → token excluded from attention
Step 5  Masked mean pooling skips hidden tokens.
```

A pixel with 50% missing observations (18/36 dekads) will still get a valid
embedding — the transformer attends only to the available tokens.

---

## 8. The Decoder (not used in KD)

The `Decoder` class in `vge/model.py` is the reconstruction head used during
the original MAE-style pretraining of VGE-2. In the KD pipeline:
- It is loaded with `Backbone.load_base()` (to avoid strict-load failures)
- Then discarded: `self.encoder = backbone.encoder` — decoder is thrown away
- The decoder's weights are never used in forward passes or optimization

Do not remove it from `vge/model.py` — it must be there for the checkpoint to load.

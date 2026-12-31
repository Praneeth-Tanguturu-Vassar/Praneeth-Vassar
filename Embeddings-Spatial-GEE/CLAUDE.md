# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Purpose

**Embeddings-Spatial-GEE** trains a Swin-based spatial attention module on top of a frozen VGE-2 (Rajesh's) encoder. The goal is to produce spatially-aware 128-d embeddings by mixing information across neighboring pixels in a 64×64 grid. Data flows from SDP GeoTIFF tiles and/or GEE pixel time series → NPZ shards → spatial Swin training → inference.

## Common Commands

### Training
```bash
# Train the Swin spatial module (main training script)
python spatial_train.py --config configs/spatial.yaml

# Resume from last checkpoint
python spatial_train.py --config configs/spatial.yaml --resume
```

### Inference
```bash
# Generate spatial embeddings from trained checkpoint
python spatial_infer.py \
    --config     configs/spatial.yaml \
    --checkpoint runs/swin_v1/checkpoints/best.pt \
    --out-dir    runs/swin_v1/embeddings/ \
    --limit      10   # optional: first N shards only
    --chunk      256  # reduce if OOM
```

### Data Preparation
```bash
# From GeoTIFF tiles (primary path)
python data_prep/prepare_sdp_geotiff.py --config configs/spatial.yaml

# From pre-processed .npy int16 arrays
python data_prep/prepare_sdp_data.py \
    --tiles-dir /path/to/int16_tiles/ \
    --latlon-dir /path/to/latlon_arrays/ \
    --out-dir data/sdp_shards/ \
    --year 2023 --month 6 --nmonths 6
```

### GEE Extraction
```bash
# Authenticate GEE (one-time per machine)
earthengine authenticate

# Verify credentials and collection access
python gee_extract.py --config configs/spatial.yaml --check-access

# Debug one shard (single-threaded, full errors)
python gee_extract.py --config configs/spatial.yaml --debug-one

# Full extraction (resumable — skips already-finished shards)
python gee_extract.py --config configs/spatial.yaml
```

### Utilities
```bash
# Verify no -9999 sentinel values remain in NPZ shards (should be NaN)
python check_nodata.py data/gee_shards/
python check_nodata.py data/sdp_shards/cy2023/tile_xyz.npz

# End-to-end smoke test using synthetic data (no real data needed)
python dry_run.py
python dry_run.py --keep-outputs   # preserve dry_run_outputs/ for inspection
```

### Environment
```bash
pip install -r requirements.txt
# Python 3.10, PyTorch 2.3+, CUDA 12.1 tested
# Optional: set AGRI_EMBED_MANUAL_ATTN=1 if backend rejects boolean masks in SDPA
```

## Architecture Overview

### Core Model Stack (frozen → trained)

```
SDP GeoTIFF / GEE pixels
        ↓
  NPZ shards  (N, T, 17) + dw + latlon + months
        ↓
  [FROZEN] Rajesh Encoder (vge/model.py: Encoder)
    - Per-pixel temporal transformer
    - Input: 17 bands × T timesteps, Dynamic World class, lat/lon
    - Outputs: raw tokens (N, N_tok, 128) + keep mask (N, N_tok)
        ↓
  [TRAINED] SwinSpatial (spatial/swin.py)
    - Two-block window attention over the 64×64 pixel grid
    - Block 1: regular windows; Block 2: shifted by window//2
    - Identity at init (gamma gate = 0); operates per token position
    - Output: refined tokens (N, N_tok, 128)
        ↓
  [FINE-TUNED] Decoder (vge/model.py: Decoder)
    - Receives Swin-delta-injected tokens
    - Reconstructs bands and Dynamic World class
        ↓
  128-d L2-normalised embedding per pixel
```

### Module Responsibilities

| File | Purpose |
|------|---------|
| `vge/model.py` | `Backbone` (Encoder + Decoder), `Encoder.tokenize()`, `Encoder.encode()` |
| `vge/constants.py` | 17-band layout, `BAND_GROUPS`, `BAND_MEAN`/`BAND_STD` — **do not modify** |
| `vge/ssl_heads.py` | `Projector`, `CurveHead`, `barlow_twins()`, `mae_loss()`, masking utilities |
| `spatial/swin.py` | `SwinSpatial`, `WindowBlock` — the trained spatial module |
| `spatial_train.py` | Main training loop, forward passes, checkpointing |
| `spatial_infer.py` | Inference: encode shards → write `*_spatial.npz` |
| `gee_extract.py` | Download GEE pixel time series at exact SDP pixel locations |
| `gee/extract.py` | `ExtractConfig`, `extract_tile()`, `init_ee()`, `check_access()` |
| `data/pixel_store.py` | `SpatialWindowDataset` — loads NPZ shards as 64×64 spatial grids |
| `data/spatial_view.py` | `make_spatial_two_view()` — two-view augmentation for Swin training |
| `data_prep/prepare_sdp_geotiff.py` | Build NPZ shards from SDP GeoTIFF tiles |

### Loss Combination (spatial training, NO knowledge distillation)
- `1.0 × MAE` — reconstruct hidden tokens using Swin-refined neighbours
- `0.5 × Barlow Twins` — prevent embedding collapse across two views
- `0.2 × curve loss` — predict monthly NDVI/VV/VH phenology curves

### NPZ Shard Format
All shards (SDP and GEE) share the same schema:
```
x        (N, T, 17)   float32   raw physical values, NaN = missing
dw       (N, T)       int64     Dynamic World class (9 = missing)
latlon   (N, 2)       float32   [lat, lon] per pixel
months   (N, T)       float32   fractional month-of-year in [0, 12)
crop_year             int
district              str (optional)
```
where N = `sub_tile_px²` (default 64×64 = 4096), pixels in row-major order.

### Shard Directory Layout
```
{sdp_data_dir}/
└── {district}/
    ├── sdp_shards/   ← student (SDP) data
    │   └── T43PGS__r0012_c0023.npz
    └── gee_shards/   ← teacher (GEE) data, same filenames
        └── T43PGS__r0012_c0023.npz
```
GEE and SDP shards are linked by stem filename.

## Key Configuration (`configs/spatial.yaml`)

| Section | Key fields |
|---------|-----------|
| `paths` | `encoder_weights` (Rajesh's checkpoint), `sdp_data_dir`, `run_dir` |
| `swin` | `window` (8), `dim` (64), `heads` (4), `token_chunk` (96 — reduce if OOM) |
| `spatial` | `sub_tile_px` (64 — must match shard N = sub_tile_px²) |
| `ssl_window` | `lengths`, `weights`, `mask_ratio`, `p_view_no_dw` |
| `training` | `max_sequence_length` (72 = 24 months × 3 dekads, must match checkpoint) |
| `drives` | Dual-drive paths for large dataset storage |

## Checkpoint Layout

Training saves to `{run_dir}/checkpoints/`:
- `best.pt` — lowest validation loss (use for inference)
- `last.pt` — latest epoch (use for `--resume`); also contains `optimizer` and `scheduler`
- `epoch_NNNN.pt` — periodic snapshots (keeps last 3)

`best.pt` keys: `spatial`, `proj`, `curve_head`, `decoder`, `epoch`, `best_val_loss`, `config`

## Important Constraints

- **Never modify** `BAND_MEAN`, `BAND_STD`, or `BAND_GROUPS` in `vge/constants.py` — these are fixed to match the pretrained checkpoint.
- **`max_sequence_length`** in training config must match the checkpoint value (72 for Rajesh's 24-month × 3-dekad model).
- Encoder is **always frozen** during spatial training — only Swin + Projector + CurveHead + Decoder receive gradients.
- `SwinSpatial` identity init (gamma=0) means an untrained module is a safe pass-through.
- GEE project: use `sustained-pod-261418` or your org project — not personal accounts.
- Data runs live on external drives at `/media/vassarml/Expansion_1/` and `/media/vassarml/Data/` — check `drives.roots` in the config.

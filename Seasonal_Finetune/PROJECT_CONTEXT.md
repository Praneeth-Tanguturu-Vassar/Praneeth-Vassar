# PROJECT_CONTEXT — Seasonal_Finetune

## What this project is

`Seasonal_Finetune` fine-tunes a satellite encoder (originally trained via
knowledge distillation in the sibling repo `GEE_SDP_KD`) on **Kharif-season**
Sentinel-1 / Sentinel-2 data for Andhra Pradesh, India. Training is **pure
self-supervised learning (SSL)** — no teacher model, no KD loss.

Losses (same as `GEE_SDP_KD` teacher training):

| Loss | Purpose |
|---|---|
| `l_mae` (MAE) | Masked autoencoder reconstruction of bands + Dynamic World |
| `l_bt` (Barlow Twins) | Redundancy reduction / collapse prevention |
| `l_curve` (Curve) | Monthly NDVI / VV / VH phenology curve prediction |

Combined loss: `mae * l_mae + bt * l_bt + curve * l_curve`

Defaults in `configs/kharif_ap.yaml`: weights `1.0 / 1.0 / 0.2`.

## Related repo

`GEE_SDP_KD/` must be a **sibling folder** of `Seasonal_Finetune/`:

```
GeoAI/Praneeth-Vassar/
├── GEE_SDP_KD/          # shared modules + data prep pipeline
└── Seasonal_Finetune/   # this project
```

Imported from `GEE_SDP_KD`:
- `vge.ssl_heads` — `Projector`, `CurveHead`, `barlow_twins`, `curve_loss`, `mae_loss`
- `student_model.StudentModel` — encoder + decoder (time-series transformer)
- `data.two_view.make_two_view_batch` — builds two augmented SSL views
- `vge.constants` — `normalize`, `DW_MISSING`
- `data_prep/prepare_sdp_geotiff.py` — GEE + SDP shard production (invoked as subprocess)

`sys.path` order puts `Seasonal_Finetune/` first so its local `utils/drives.py`
and `data/sdp_dataset.py` take precedence over the same-named modules in
`GEE_SDP_KD`. `finetune.py` also loads those two modules via `importlib` to
avoid namespace collisions.

## Repository layout

```
Seasonal_Finetune/
├── finetune.py                   # main SSL fine-tuning script (~855 lines)
├── configs/
│   └── kharif_ap.yaml            # all settings: season, paths, districts, hyperparams
├── data/
│   ├── prepare_multi_year.py     # per-year SDP shard production (wraps GEE_SDP_KD)
│   ├── merge_shards.py           # merge years into one dir with _<year>kh suffix
│   └── sdp_dataset.py            # torch Dataset + collate fn over merged shards
├── utils/
│   └── drives.py                 # dual-drive read/write manager
└── PROJECT_CONTEXT.md
```

## Data pipeline

1. **Prepare shards** (`data/prepare_multi_year.py --config configs/kharif_ap.yaml`)
   - For each year in `season.years` (2024, 2025, 2026), builds a temp config and
     calls `GEE_SDP_KD/data_prep/prepare_sdp_geotiff.py`.
   - Output: `paths.out_dir/{year}_kh/{district}/sdp_shards/{stem}.npz`
   - Options: `--year YYYY`, `--dry-run`, `--max-shards N`.

2. **Merge shards** (`data/merge_shards.py --config configs/kharif_ap.yaml`)
   - Copies to `paths.merged_dir/{district}/sdp_shards/{stem}_{year}kh.npz`
     so identical MGRS tiles across different years don't collide.
   - Options: `--year`, `--dry-run`, `--reprocess`, `--plan`.

3. **Fine-tune** (`finetune.py --config configs/kharif_ap.yaml`)
   - Loads a student KD checkpoint (encoder + optional decoder), refuses to start
     if any configured year has zero shards in `merged_dir`.

### Shard NPZ format

| Key | Shape | Dtype | Meaning |
|---|---|---|---|
| `x` | `(N, T, 17)` | float32 | raw physical band values, NaN = missing |
| `dw` | `(N, T)` | uint8 | Dynamic World class (9 = missing for SDP) |
| `latlon` | `(N, 2)` | float32 | `[lat, lon]` per pixel |
| `months` | `(N, T)` | float32 | fractional month-of-year per timestep |

Season window in config: Kharif = **May 1 – Nov 30**, 7 months = **21 dekad
timesteps** (`season.start_month: 5`, `season.n_months: 7`). The encoder is
built with its original `max_sequence_length` (from checkpoint, e.g. 36/72),
so 21-step inputs work unchanged.

## Training (`finetune.py`)

Sections in file order:
1. Path bootstrap (adds `GEE_SDP_KD` and `Seasonal_Finetune` to `sys.path`)
2. CLI args (`--config`, `--resume`, `--resume-best`, `--epochs`, `--patience`,
   `--max-shards`, `--checkpoint`, `--plan`)
3. Load YAML config, dual-drive check
4. Reproducibility seeds (`training.seed`, default 42)
5. Device (`cuda` / `cpu`)
6. Create run dirs + copy config; tee all stdout to a timestamped `.log` file
7. Load `StudentModel` encoder/decoder from `paths.checkpoint` (KD student `.pt`
   with key `"student"`, optional `"student_decoder"`)
8. Init SSL heads: `Projector(d=128,h=512)`, `CurveHead(d=128)`
9. Load merged shards, validate configured years, 70/30 shard-level split
   (spatially independent), build DataLoaders
10. AdamW optimizer (default `lr=1e-5`, wd 0.05, betas `[0.9, 0.95]`, clip 1.0)
    with linear warmup → cosine decay
11. Resume logic (`ft_last_e*.pt` or `ft_best_e*.pt`)
12. Training loop with per-epoch val loss, early stopping, periodic `eff_rank`
    eval (SVD entropy of embeddings), checkpointing
13. Completion summary

Per-step batch flow (`_run_ssl_batch`):
- Optional random pixel subsample (`training.pixel_subsample`, e.g. 64 px/shard)
- `make_two_view_batch` creates two masked/augmented views + targets/curves
- MAE on both views, Barlow Twins on pooled embeddings, Curve on full view
- Masking/strategy/window config lives under `ssl_window` in the YAML

### Checkpoints (written to `paths.run_dir/checkpoints/`)

| File | Meaning |
|---|---|
| `ft_last_e{NNN}.pt` | most recent epoch (previous one deleted) |
| `ft_best_e{NNN}.pt` | lowest val_loss seen (previous best deleted) |
| `ft_epoch_{NNN}.pt` | periodic saves every `checkpointing.save_every`, keeps `keep_last` |

Payload: `student`, `student_decoder`, `projector`, `curve_head`, `optimizer`,
`epoch`, metrics, `max_sequence_length`, full `config` snapshot.

### Logs

- `finetune_{YYYY-MM-DD_HH-MM-SS}_IST.log` under `run_dir/../logs/`
  (all stdout mirrored, IST timestamps)
- `run_dir/train_log.jsonl` — one JSON record per epoch (losses, lr, eff_rank)
- `run_dir/config.yaml` — snapshot of config used

## Dual-drive storage (`utils/drives.py`)

`configs/kharif_ap.yaml` configures two mounted roots in priority order with
`min_free_gb` headroom. Reads search drive[0] then drive[1] (dedup by relative
path); writes go to the first drive with enough free space and always use an
atomic `.part` → rename pattern (NPZ and `.pt`). `--plan` prints where paths
would be read/written without touching disk. Both drives must be mounted at
startup.

## Config quick reference (`configs/kharif_ap.yaml`)

- `drives.roots`, `drives.min_free_gb`
- `season`: `start_month`, `n_months`, `years`
- `paths`: `checkpoint`, `india_roots`, `out_dir`, `merged_dir`, `run_dir`, `cache_dir`
- `districts.entries[]`: `name`, `enabled`, `max_shards` (only Nandyal and
  Ananthapuramu enabled by default)
- `sdp`: GEE prep options (`sub_tile_px`, `skip_era5_srtm`, API retries, `workers`,
  `worldcover_path`)
- `training`: `seed`, `device`, `epochs` (500), `early_stop_patience` (30),
  `batch_size` (4), `pixel_subsample` (64 → 256 px/step), `num_workers`,
  `warmup_frac`, `max_shards` (2000)
- `optimizer`, `loss_weights`, `ssl_window`, `checkpointing`, `logging`

## Typical commands

```bash
# From Seasonal_Finetune/
python data/prepare_multi_year.py --config configs/kharif_ap.yaml
python data/merge_shards.py --config configs/kharif_ap.yaml
python finetune.py --config configs/kharif_ap.yaml
python finetune.py --config configs/kharif_ap.yaml --resume
python finetune.py --config configs/kharif_ap.yaml --resume-best
python finetune.py --config configs/kharif_ap.yaml --plan   # show drive status only
```

## Dependencies

Python 3, `torch`, `numpy`, `pyyaml` (plus whatever `GEE_SDP_KD` and the GEE
data prep pipeline require). GPU expected for real runs (`training.device`).

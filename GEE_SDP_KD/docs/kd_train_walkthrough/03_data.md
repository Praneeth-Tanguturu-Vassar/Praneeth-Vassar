# Phase 3 — Gathering the Training Data (Section 9)

## The Story

The teacher and student are ready. Now we need the **training material** —
piles of satellite observations that the student will learn from.

The data lives in NPZ files (`data/sdp_shards/*.npz`), each one containing
thousands of pixel time series extracted from SDP satellite GeoTIFFs.
The script loads all of them into memory, stacks them into one giant array,
and wraps it in a PyTorch DataLoader that will dish out random shuffled
batches of 128 pixels at a time.

---

## Section 9 — Data Loading (Lines 366 – 390)

### Files involved

```
kd_train.py
└── data/pixel_store.py     ← SDPPixelDataset + sdp_collate_fn
    └── vge/constants.py    ← normalize() applied to raw x values
```

### What `SDPPixelDataset.__init__` does (pixel_store.py, in order)

```
Step 1  Glob for *.npz files:
           files = sorted(glob("data/sdp_shards/**/*.npz", recursive=True))
           → all shards in the directory tree, sorted for reproducibility

Step 2  If max_shards is set:
           files = files[:max_shards]           → limit for smoke tests

Step 3  If no files found:
           raise FileNotFoundError              → with instructions to run
                                                  prepare_sdp_geotiff.py

Step 4  For each shard file:
           z = np.load(f, allow_pickle=False)   → load as numpy NpzFile
           Check "x" key exists                 → skip bad shards with warning
           Verify T matches previous shards      → raise if mismatch
           xs.append(z["x"])                    → (N, T, 17) float32
           dws.append(z["dw"])                  → (N, T) int64
           lls.append(z["latlon"])              → (N, 2) float32
           mos.append(z["months"])              → (N, T) or (T,) float32
                                                  1-D months are broadcast to (N, T)

Step 5  Concatenate all shards:
           x_raw  = np.concatenate(xs, axis=0)  → (N_total, T, 17)
           self.dw, self.latlon, self.months     similarly

Step 6  Compute band_mask BEFORE normalizing:
           band_mask_raw = ~np.isfinite(x_raw)  → True where NaN or inf
           self.band_mask = band_mask_raw.astype(np.float32)  → 1.0 = hide

Step 7  Normalize:
           self.x = normalize(x_raw)            → (x - BAND_MEAN) / BAND_STD
           self.x = np.nan_to_num(self.x, nan=0.0)
           → NaN positions become 0 in x (they are hidden by band_mask anyway)

Step 8  Store self.N = total pixel count
```

### normalize() — from vge/constants.py

```
normalize(x) = (x - BAND_MEAN) / BAND_STD

Applied independently per band.
Example for band 0 (VV, Sentinel-1 dB):
  BAND_MEAN[0] = -11.20
  BAND_STD[0]  =   4.50
  normalized   = (raw_dB - (-11.20)) / 4.50
               = (raw_dB + 11.20) / 4.50

After normalization the typical range for each band is roughly [-3, +3].
```

### NPZ shard schema

```
Key       Shape          dtype    What it is
────────────────────────────────────────────────────────────────────────
x         (N, T, 17)     float32  RAW physical values (before normalize)
                                  NaN where the pixel had no observation
dw        (N, T)         int64    Dynamic World land-cover class (0–8)
                                  9 = no DW observation
latlon    (N, 2)         float32  (latitude, longitude) in degrees WGS84
months    (N, T)         float32  fractional month in [0, 12)
                                  e.g. 6.0 = June, 6.33 = early July
crop_year              int        first calendar year of the crop season
district  (optional)   str        region label
```

### What `SDPPixelDataset.__getitem__` returns

```python
# Called once per pixel index by DataLoader
{
  "x":         torch.Tensor  shape (T, 17)   # normalized, NaN→0
  "dw":        torch.Tensor  shape (T,)      # int64
  "latlon":    torch.Tensor  shape (2,)      # float32
  "months":    torch.Tensor  shape (T,)      # float32
  "band_mask": torch.Tensor  shape (T, 17)  # float32  1=missing
}
```

### What `sdp_collate_fn` does

```
Called by DataLoader to stack B individual pixel dicts into one batch dict.

Input:   list of B dicts, each with shape (T,17), (T,), (2,), (T,), (T,17)
Output:  one dict with shapes:
           x          (B, T, 17)
           dw         (B, T)
           latlon     (B, 2)
           months     (B, T)
           band_mask  (B, T, 17)

Implementation: torch.stack([s["x"] for s in samples]) for each key.
```

---

## Line-by-line in kd_train.py (Section 9)

```
Line 370  dataset = SDPPixelDataset(
Line 371      data_dir   = P["sdp_data_dir"],    → "data/sdp_shards"
Line 372      max_shards = args.max_shards,       → None (all) or N (smoke test)
Line 373      verbose    = True,                  → print each shard as it loads
Line 374  )
          → At this point ALL NPZ data is in memory as numpy arrays
          → self.x, self.dw, self.latlon, self.months, self.band_mask

Line 376  train_loader = DataLoader(
Line 377      dataset,
Line 378      batch_size  = TR["batch_size"],     → 128 (from config)
Line 379      shuffle     = True,                 → random order every epoch
Line 380      num_workers = TR.get("num_workers", 0),  → 0 = main thread (safe default)
Line 381      collate_fn  = sdp_collate_fn,       → stacks pixel dicts into batches
Line 382      pin_memory  = (DEVICE.type == "cuda"),  → faster CPU→GPU transfer
Line 383      drop_last   = True,                 → discard the last partial batch
                                                    → keeps batch_size constant
Line 384  )
```

### Why `drop_last=True`?
If the dataset has 65537 pixels and batch_size=128, the last batch would have
only 1 pixel. That would make the loss for that step noisy and the grad norm
very different. Dropping it keeps training stable.

### Why `num_workers=0`?
With `num_workers > 0`, PyTorch forks subprocesses to load data in parallel.
This can cause issues on some Linux machines, especially with Ray (which also
forks). `0` means data loading runs in the main process — slightly slower but
always safe.

---

## Data Flow — From Disk to Batch

```
data/sdp_shards/
├── tile_00001.npz    (N=65536, T=36, 17 bands)
├── tile_00002.npz    (N=65536, T=36, 17 bands)
└── ...
         │
         │ np.load() — load each file into RAM
         ▼
   xs = [array1, array2, ...]    # list of (N, T, 17) arrays
         │
         │ np.concatenate(xs, axis=0)
         ▼
   x_raw  (N_total, T, 17)   float32   RAW values (physical units)
         │
         │ ~np.isfinite(x_raw)
         ▼
   band_mask (N_total, T, 17)  float32  1 = NaN position
         │
         │ normalize(x_raw) = (x_raw - BAND_MEAN) / BAND_STD
         │ np.nan_to_num(..., nan=0.0)
         ▼
   self.x  (N_total, T, 17)  float32   normalized, NaN→0
         │
         │ DataLoader(shuffle=True, batch_size=128, drop_last=True)
         ▼
   Each training step gets one batch:
   {
     "x":         (128, 36, 17)  float32
     "dw":        (128, 36)      int64
     "latlon":    (128, 2)       float32
     "months":    (128, 36)      float32
     "band_mask": (128, 36, 17)  float32
   }
```

---

## Phase 3 — Complete Flowchart

```
PHASE 2 complete (teacher, student ready)
  │
  ▼
[S9] SDPPixelDataset("data/sdp_shards")
  │
  ├── Glob all *.npz under data_dir
  ├── If max_shards: take first N files
  ├── For each .npz:
  │     Load → check keys → check T consistency
  │     Append x, dw, latlon, months
  │
  ├── Concatenate → x_raw (N_total, T, 17)
  ├── band_mask = ~isfinite(x_raw)       → 1 where NaN
  ├── self.x = normalize(x_raw)
  │   self.x = nan_to_num(self.x, nan=0)
  │
  └── dataset ready: N_total pixels
  │
  ▼
  DataLoader(dataset, batch_size=128, shuffle=True,
             collate_fn=sdp_collate_fn, drop_last=True)
  │
  └── Each iteration → batch dict (B,T,17), (B,T), (B,2), (B,T), (B,T,17)

  → PHASE 4 (optimizer and loss)
```

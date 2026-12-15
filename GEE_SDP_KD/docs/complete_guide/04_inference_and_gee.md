# Inference and GEE Extraction — kd_infer.py + gee_extract.py

---

## kd_infer.py — Generating Embeddings

### What it does
Takes the trained student checkpoint and runs it over NPZ shards (or legacy
int16 tiles) to produce 128-d embeddings for every pixel. Output is one
`*_emb.npz` file per input shard.

### Full argument list

```bash
python kd_infer.py \
  --student    runs/kd_sdp_run1/checkpoints/best.pt   # trained student checkpoint
  --npz-dir    data/sdp_shards/                       # input shards
  --out-dir    runs/kd_sdp_run1/embeddings/           # where to save
  --batch-size 512                                    # pixels per GPU batch
  --device     auto                                   # cuda / mps / cpu / auto
  --normalize-emb                                     # L2-normalize output
```

### Two input modes

```
Mode A: --npz-dir (recommended)
  Reads pre-built NPZ shards.
  Same shards used for training.
  Flow:
    load shard → normalize → embed_pixels() → save *_emb.npz

Mode B: --tiles-dir (legacy)
  Reads Rajesh-format int16 .npy raster tiles.
  Uses data_prep/sdp/tile_decoder.py (TileDecoder).
  WARNING: lat/lon is a placeholder (zeros) in this mode.
           You MUST edit kd_infer.py to load real pixel coordinates.
```

### embed_pixels() — The Core Function

```python
@torch.inference_mode()
def embed_pixels(x_norm, dw, latlon, months, band_mask, batch_size, device, normalize_output):

  # Process in batches of batch_size pixels
  for i in range(0, N, batch_size):
      emb_batch = student(x_t, dw_t, ll_t, mo_t, bm_t)   # (batch, 128)
      out.append(emb_batch.cpu().numpy())

  emb = np.concatenate(out)   # (N, 128)

  if normalize_output:
      norm = np.linalg.norm(emb, axis=1, keepdims=True)
      emb  = emb / np.where(norm > 0, norm, 1.0)
      # Result: each embedding vector has L2 norm = 1
      # cosine_similarity(a, b) = dot(a, b) when both are L2-normalized

  return emb   # (N, 128)
```

### Output format

```
runs/kd_sdp_run1/embeddings/<shard_name>_emb.npz
  emb    (N, 128)  float32   embeddings (raw or L2-normalized)
  latlon (N, 2)    float32   pixel coordinates

Load:
  d = np.load("path/to/file_emb.npz")
  emb    = d["emb"]     # (N, 128)
  latlon = d["latlon"]  # (N, 2)
```

### --normalize-emb — When to Use It

```
Without normalization (default):
  emb vectors have varying L2 norms.
  Use dot product for similarity: dot(a, b) ≠ cosine_similarity.
  Use in FAISS IndexFlatL2 (Euclidean distance index).

With --normalize-emb:
  All vectors have L2 norm = 1.
  Cosine similarity = dot product (much faster).
  Use in FAISS IndexFlatIP (inner product) or simple np.dot().
  Recommended if your downstream task is similarity search / clustering.
```

### batch_size in kd_infer.py

```
Default: 512 (larger than training batch_size=128 — no gradient needed)

GPU VRAM usage: roughly batch_size × 36 × 17 × 4 bytes input + 128-d output
  512 pixels → negligible (~10 MB)
  Can set 2048 or 4096 safely for inference.
  Larger batch_size → fewer kernel launches → faster throughput.
```

---

## gee_extract.py — Teacher-Side Data from GEE

### What it does
Downloads pixel-level satellite time series from Google Earth Engine and saves
them as NPZ shards in the same format as `prepare_sdp_geotiff.py`.
These shards are the TEACHER-side training data: the student tries to match
the teacher's output on these same pixels.

### Workflow — Run in This Order

```bash
# 1. Check GEE credentials
python gee_extract.py --config configs/kd_sdp.yaml --check-access

# 2. Draw tile plan (inspect in QGIS before extracting)
python gee_extract.py --config configs/kd_sdp.yaml --plan-only
# → saves tile_plan.csv and tile_plan.geojson

# 3. Test one tile (single-threaded, full error messages)
python gee_extract.py --config configs/kd_sdp.yaml --debug-one

# 4. Test a few tiles
python gee_extract.py --config configs/kd_sdp.yaml --limit 5

# 5. Full extraction (resumable — re-run skips already-finished tiles)
python gee_extract.py --config configs/kd_sdp.yaml
```

### What GEE returns per tile

```
n_tiles=100 tiles × points_per_tile=64 pixels/tile = 6400 pixels
Each pixel has:
  x       (T, 17) float32   S2 (10 bands) + S1 (2) + ERA5 (2) + SRTM (2) + NDVI (1)
  dw      (T,)    int64     Dynamic World class per dekad
  latlon  (2,)    float32   exact pixel centre coordinates
  months  (T,)    float32   fractional month

T = n_months × passes_per_month = 12 × 3 = 36 (default)
```

### GEE Cloud Masking — cs_threshold

```
GEE uses Cloud Score+ algorithm.
cs_cdf (cumulative distribution function value) ≥ cs_threshold → pixel is clear.

cs_threshold = 0.6 (default)
  → 60th percentile of CS+ score or above = clear
  → Moderate strictness: some hazy pixels pass through

cs_threshold = 0.5 → more lenient → more data but more cloud contamination
cs_threshold = 0.7 → stricter → less data but cleaner

Increasing cs_threshold beyond 0.7 may leave many dekads with no clear pixel
(all NaN) in cloudy regions like Northeast India.
```

### GEE compositing = "dekad"

```
"dekad":
  Within each 10-day window, pick the best pixel per location using
  qualityMosaic(cs_cdf) → highest Cloud Score+ wins.
  Fast. Matches the student-side SCL masking approach (same 10-day window).

"tile_scenes":
  For each chip, find all S2 scenes, rank them, composite per scene.
  More accurate but much more GEE compute quota usage.
  Use only if dekad compositing produces poor results.
```

### GEE project — Critical Note

```
gee.project: "sustained-pod-261418"

DO NOT use "ee-rajeshkatta" (personal account of the person who left).
Personal GEE accounts may be revoked or quota-limited.
Use the organization project: sustained-pod-261418 or mh-classification-embeddings.

If you get a GEE quota error (EEException: Too many requests):
  Reduce gee.workers from 4 to 2.
  Add time.sleep(1) in gee/extract.py between tile downloads.
```

### GEE Output

```
data/gee_shards/cy2023/<tile_id>.npz

Each tile file has the same NPZ schema as sdp_shards:
  x (N, T, 17), dw (N, T), latlon (N, 2), months (N, T), crop_year, district

IMPORTANT: Both gee_shards and sdp_shards must have the SAME T.
If you set n_months=6 in gee extraction → T=18.
You must also run prepare_sdp_geotiff.py for the same 6-month window → T=18.
Then set training.max_sequence_length ≥ 18.
```

### Resumability

```
gee_extract.py is resumable: it checks whether a tile's output file already exists.
Re-running after a crash/timeout skips already-downloaded tiles.
Use --replan only if you want to draw a NEW random tile plan from scratch.
```

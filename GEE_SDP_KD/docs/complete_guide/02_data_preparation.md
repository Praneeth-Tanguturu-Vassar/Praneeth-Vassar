# Data Preparation — All Data Prep Files

## Overview

```
Local SDP GeoTIFFs
   │
   ├── data_prep/sdp/s2_reader.py     S2: SCL masking + dekad composite
   ├── data_prep/sdp/s1_reader.py     S1: boxcar filter + dekad composite
   ├── data_prep/sdp/file_io.py       rasterio IO + LRU cache
   ├── data_prep/apis/era5.py         ERA5 monthly TP+T2M (Open-Meteo)
   ├── data_prep/apis/srtm.py         Elevation + slope (AWS Terrarium)
   │
   └── data_prep/prepare_sdp_geotiff.py   ← orchestrates all of the above
           │
           ▼
       data/sdp_shards/*.npz
       x (N,T,17), dw (N,T), latlon (N,2), months (N,T)
```

---

## prepare_sdp_geotiff.py — The Main Script

### What it does, section by section

```
Section 1  Imports
Section 2  Argparse: --config, --dry-run, --limit, --reprocess, --s2-root, --s1-root, --out-dir
Section 3  Load kd_sdp.yaml → sdp: and cache: sections
Section 4  plan_slots() → list of dekad slot dicts
           Each slot = {year, month, dekad (1/2/3), slot_idx, month_idx, label}
           For 6 months → 18 slots → T=18 timesteps
Section 5  scan_s2_dir() + scan_s1_dir() → index all available GeoTIFFs
Section 6  Discover sub-tiles from S2 granule rasters
           Each granule → Affine transform → divide into sub_tile_px×sub_tile_px blocks
Section 7  Initialize Era5Land and Terrain with shared cache dirs
Section 8  For each sub-tile:
              S2 composite (10 bands) per slot
              S1 composite (2 bands) per slot
              ERA5 (2 values) per month (cached)
              SRTM (2 values) once per tile
              NDVI = clip((B8-B4)/(B8+B4), -1, 1) at band index 16
              Save as NPZ shard
Section 9  Verify first 20 shards for -9999 contamination
Section 10 Summary + next steps
```

### Key argument: `--sub-tile-px` (or `sdp.sub_tile_px` in config)

```
Default: 256
Each S2 granule is split into N×N pixel blocks.
One NPZ shard per block.

Pixels per shard = sub_tile_px²
  256px → 65,536 pixels/shard × 36T × 17 bands × 4 bytes ≈ 160 MB
  128px → 16,384 pixels/shard × 36T × 17 bands × 4 bytes ≈  40 MB

IMPORTANT: Smaller sub_tile_px → more shards → less RAM per shard.
           If you get OOM during data prep, reduce sub_tile_px to 128 or 64.
```

---

## s2_reader.py — Sentinel-2 Compositing

### Directory layout expected
```
{s2_root}/{year}/{month:02d}/{day:02d}/{granule}/
    B02.tif   B03.tif   B04.tif   B05.tif   B06.tif
    B07.tif   B08.tif   B8A.tif   B11.tif   B12.tif
    SCL.tif
```

### scan_s2_dir()
```
Walks the s2_root tree.
Returns: {date_str: {granule_key: {band: path}}}
Only includes products that have ALL 10 S2 bands AND SCL.
```

### s2_dekad_composite() — The Cloud Masking Logic

**This is the most critical part to understand for the domain gap.**

```
Input:
  s2_idx   — dict of available products for this dekad
  slot     — {year, month, dekad (1,2,3)}
  dst_tf   — rasterio Affine for the output grid
  shape    — (H, W) of the output

For each available S2 product in the 10-day window:
  1. Read SCL (Scene Classification Layer)
  2. Rank by SCL quality:
       SCL_GOOD   = {4, 5, 6}        → vegetation, non-veg, water
       SCL_MEDIUM = {0,1,2,3,7,10,11} → all others (medium priority, used if no Good obs)
       SCL_REJECT = {8, 9}            → cloud medium/high probability only
       rank = 2 if good, 1 if medium, 0 if reject
  3. Tiebreak: lowest B2 value (darkest blue = least haze)
  4. Per pixel: pick the product with the highest rank
     (and lowest B2 on ties)
  5. BOA offset: if 1st-percentile B2 > 1000, subtract 1000 from all bands
     (Sentinel-2 processing baseline >= 4.0, post 2022-01-25)

Output: (10, H, W) float32  [B2 B3 B4 B5 B6 B7 B8 B8A B11 B12]
        NaN where no product had a valid observation

Domain gap vs GEE:
  GEE uses Cloud Score+ (cs_cdf >= 0.6).
  SDP uses SCL (class-based).
  The same pixel on the same date may pass one filter but not the other.
  → This is the INTENTIONAL domain gap the student must bridge.
```

### Important constants in s2_reader.py

```python
SCL_REJECT = frozenset({8, 9})         # cloud medium/high probability only
SCL_GOOD   = frozenset({4, 5, 6})      # prefer these
S2_BASELINE4_START = date(2022, 1, 25) # BOA offset threshold date

# SCL_REJECT = {8, 9} only: cloud shadows (3), cirrus (10), saturated (1) are
# now medium-priority (rank 1) and fill a dekad slot if no Good obs exists.
# If you change SCL_REJECT: adjust which classes are excluded vs allowed.
# If you change SCL_GOOD: affects tiebreaking priority.
```

---

## s1_reader.py — Sentinel-1 Compositing

### Directory layout expected
```
{s1_root}/{year}/{month:02d}/{day:02d}/{granule}/
    VV.tif   VH.tif
```

### scan_s1_dir()
```
Returns: [(date_str, {"VV": path, "VH": path}), ...]
Only includes products with BOTH VV and VH.
```

### s1_dekad_composite() — The Boxcar Filter

```
1. For each S1 product in the 10-day dekad window:
     Read VV.tif, VH.tif → (H+4, W+4) with 2px padding each side
     Values are int16 (dB × 100) → divide by 100 to get float dB

2. For each product, apply boxcar smoothing:
     _boxcar_db(db, r=2):
       convert dB → linear power: power = 10^(db/10)
       uniform_filter(power, size=5) on the padded array
       convert back: db_smooth = 10 * log10(power_smooth)
       crop padding → (H, W)

3. Take median across all products in the dekad
   (NaN where no products available)

Output: (2, H, W) float32  [VV_dB, VH_dB]
        NaN where no S1 observation

Important: The 5×5 boxcar is applied in LINEAR POWER space, not dB.
           This matches how the original GEE pipeline processed S1.
           If you change to dB-domain smoothing, the student output will differ.
```

---

## era5.py — ERA5-Land Climate Data

### What it fetches
```
Monthly total precipitation (m) → band index 12 (ERA5P)
Monthly mean 2m temperature (K) → band index 13 (ERA5T)

Source: Open-Meteo archive API (ERA5-Land model, 0.1° native grid)
URL: https://archive-api.open-meteo.com/v1/archive
```

### How the cache works
```
era5 = Era5Land(cache_dir="data/shared_cache/era5")

era5.grid(lat, lon, year=2023, month=6)   → (2, N) float32

Cache structure:
  data/shared_cache/era5/202306/n+1234_+0876.json
  → one JSON file per (lat_node, lon_node, YYYYMM)
  → stores [tp_m, t2m_K]
  → only cached when the month is COMPLETE
     (incomplete months are refetched each run)

Thread-safe: one API fetch lock per instance.
Batch size: 50 nodes per API request (Open-Meteo limit).
```

### Bilinear interpolation
```
ERA5 is on a 0.1° grid. Pixel centres fall between grid nodes.
The class finds the 4 surrounding 0.1° nodes and bilinearly
interpolates:

  weight_a_b = (di if a else 1-di) × (dj if b else 1-dj)
  val = sum over (a,b) in {0,1}²: weight_a_b × node_value(i0+a, j0+b)

This matches the GEE `era5_bilinear=True` setting.
```

### Important parameters

| Parameter | Default | Effect |
|---|---|---|
| `ERA5_NODE_DEG` | 0.1 | Native grid spacing — do not change |
| `HTTP_RETRIES` | 4 | Retry on 429/5xx |
| `HTTP_TIMEOUT` | 30s | Per request timeout |
| Cache TTL | Permanent for complete months | Partial months refetched |

---

## srtm.py — Terrain Data

### What it fetches
```
Elevation (m)    → band index 14 (ELEV)
Slope (degrees)  → band index 15 (SLOPE)

Source: AWS Terrarium elevation tiles (Web Mercator PNG)
URL: https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png
Zoom level: 13 (≈9.5m/pixel at equator)
```

### Terrarium encoding
```
Raw PNG: RGB channels
elevation = R × 256 + G + B/256 - 32768   (metres)
```

### Slope computation
```
Computed on the NATIVE Terrarium (Web Mercator) grid using numpy.gradient.
Then bilinearly reprojected to the EPSG:4326 output grid.

This matches the GEE reference pipeline which also computes slope on
SRTM natively, then resamples. Doing slope in Mercator (not 4326) is
important because Mercator pixels are approximately square → gradient
has consistent units.

slope = arctan(hypot(dz/dx, dz/dy)) in degrees
pixel ground resolution at latitude φ:
  g = tile_res × cos(φ_centre)
```

### Cache structure
```
data/shared_cache/srtm/13_{tx}_{ty}.npy
→ one .npy per Terrarium tile (256×256 float32 elevation)
→ permanent (SRTM is static — terrain doesn't change)
→ shared between teacher (gee_extract) and student (prepare_sdp_geotiff)
```

---

## file_io.py — rasterio LRU Cache

```
_open(path)         → opens rasterio dataset, caches up to 64 open handles
close_all()         → flush and close all cached handles (call after each sub-tile)

read_to_grid(path, dst_tf, shape, resampling, src_nodata, band)
  → reads ONE band from ONE file and reprojects to the target Affine grid
  → returns (H, W) float32 or None if no overlap

Thread-safe: one lock per path.
LRU eviction at 64 open datasets.

IMPORTANT: Call close_all() after every sub-tile to avoid running
           out of file handles on large datasets.
```

---

## NPZ Shard Format — What Both Pipelines Produce

```python
np.savez_compressed(out_path,
    x        = array,  # (N, T, 17) float32   RAW physical values, NaN=missing
    dw       = array,  # (N, T)     int64     Dynamic World class (9=missing)
    latlon   = array,  # (N, 2)     float32   (lat°, lon°)
    months   = array,  # (N, T)     float32   fractional month [0,12)
    crop_year= year,   # int
    district = name,   # str (optional)
)

CRITICAL: x is RAW (not normalized). SDPPixelDataset applies normalize() on load.
          If you accidentally normalize before saving, the model will receive
          double-normalized values and produce wrong embeddings.
```

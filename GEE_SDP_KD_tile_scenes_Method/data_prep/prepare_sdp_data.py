#!/usr/bin/env python3
"""
prepare_sdp_data.py — Convert SDP raster tiles to NPZ training shards.

This is the data preparation step BEFORE running kd_train.py. It converts SDP satellite raster tiles (int16 stacks) into NPZ shards
in the same format as GEE training data, which kd_train.py can load
directly via SDPPixelDataset.

Expected input:
    SDP tiles as (H*W, n_bands) int16 numpy arrays (.npy files)
    OR: GeoTIFF tiles read with rasterio (adapt Section 5 below)

Output:
    data/sdp_shards/<tile_name>.npz with keys:
        x          (N, T, 17)   float32   RAW physical values (not normalized)
        dw         (N, T)       int64
        latlon     (N, 2)       float32
        months     (N, T)       float32
        crop_year              int
        district               str (optional)

Run (from project root GEE_SDP_KD/):
    python data_prep/prepare_sdp_data.py \\
        --tiles-dir  /path/to/sdp/int16_tiles/ \\
        --latlon-dir /path/to/latlon_arrays/   \\
        --out-dir    data/sdp_shards/           \\
        --year       2023 --month 6 --nmonths 6

NOTE: Use this script only if the SDP tiles are ALREADY pre-processed as
    (H*W, n_bands) int16 numpy arrays (.npy files). If you have raw GeoTIFFs
    instead, use data_prep/prepare_sdp_geotiff.py which reads them directly.
"""

# ---------------------------------------------------------------------------
# PATH BOOTSTRAP — ensures project root is on sys.path[0].
# ---------------------------------------------------------------------------
import sys
from pathlib import Path as _Path
_PROJECT_ROOT = str(_Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# =============================================================================
# SECTION 1: IMPORTS
# =============================================================================
print("\n" + "="*70)
print("SECTION 1: IMPORTING LIBRARIES")
print("="*70)

import argparse
import glob
import time
from pathlib import Path

try:
    import numpy as np
    print("  [OK] numpy")
except ImportError:
    raise ImportError("numpy not found. Run: pip install numpy")

from data_prep.sdp.tile_decoder import TileDecoder, plan_slots

print("  [OK] local modules (data_prep.sdp.tile_decoder)")
print("SECTION 1: ✓ Imports done\n")


# =============================================================================
# SECTION 2: ARGUMENT PARSING
# =============================================================================
print("="*70)
print("SECTION 2: PARSING ARGUMENTS")
print("="*70)

ap = argparse.ArgumentParser(description="Prepare SDP NPZ training shards")
ap.add_argument("--tiles-dir",  required=True, help="Directory of SDP int16 tile files (.npy)")
ap.add_argument("--latlon-dir", default=None,  help="Directory of latlon files (N,2 float32 .npy)")
ap.add_argument("--out-dir",    default="data/sdp_shards", help="Output directory for NPZ shards")
ap.add_argument("--year",       type=int, required=True, help="Start year (e.g. 2023)")
ap.add_argument("--month",      type=int, required=True, help="Start month 1-12 (e.g. 6 for June)")
ap.add_argument("--nmonths",    type=int, default=12,    help="Number of months (1-12)")
ap.add_argument("--district",   default="unknown",       help="District/region name for metadata")
ap.add_argument("--min-quality",type=float, default=0.0,
                help="Min fraction of observed timesteps required to keep a pixel "
                     "(0.0 = keep all, 0.3 = keep pixels with >= 30% observations)")
args = ap.parse_args()

print(f"  Tiles dir  : {args.tiles_dir}")
print(f"  LatLon dir : {args.latlon_dir or '(placeholder zeros — EDIT THIS SCRIPT)'}")
print(f"  Output dir : {args.out_dir}")
print(f"  Period     : {args.year}-{args.month:02d} + {args.nmonths} months")
print(f"  District   : {args.district}")
print(f"  Min quality: {args.min_quality}")
print("SECTION 2: ✓ Arguments parsed\n")


# =============================================================================
# SECTION 3: SLOT PLANNING
# =============================================================================
print("="*70)
print("SECTION 3: PLANNING DEKAD SLOTS")
print("="*70)

slots = plan_slots(args.year, args.month, args.nmonths)
T     = len(slots)
print(f"  Planned {T} timestep slots ({args.nmonths} months × 3 dekads)")
for s in slots[:3]:
    print(f"  Slot {s['t']:02d}: {s['start']} → {s['end']}  (month_idx={s['month_idx']})")
if T > 3:
    print(f"  ... ({T-3} more)")
print("SECTION 3: ✓ Slots planned\n")


# =============================================================================
# SECTION 4: TILE DECODER INITIALIZATION
# =============================================================================
print("="*70)
print("SECTION 4: INITIALIZING TILE DECODER")
print("="*70)

decoder = TileDecoder(slots)
print("SECTION 4: ✓ TileDecoder ready\n")


# =============================================================================
# SECTION 5: FIND TILE FILES
# =============================================================================
print("="*70)
print("SECTION 5: SCANNING INPUT TILES")
print("="*70)

tile_files = sorted(glob.glob(str(Path(args.tiles_dir) / "*.npy")))
if not tile_files:
    raise FileNotFoundError(
        f"[ERROR] No .npy tile files found in '{args.tiles_dir}'.\n"
        f"  Expected: (H*W, n_bands) int16 numpy arrays saved as .npy files.\n"
        f"  If your tiles are in a different format (GeoTIFF, HDF5, etc.),\n"
        f"  adapt the loading code in Section 6 of this script."
    )

print(f"  Found {len(tile_files)} tile file(s)")
for f in tile_files[:5]:
    print(f"    {Path(f).name}")
if len(tile_files) > 5:
    print(f"    ... and {len(tile_files)-5} more")
print("SECTION 5: ✓ Tiles found\n")


# =============================================================================
# SECTION 6: PROCESS EACH TILE
# =============================================================================
print("="*70)
print("SECTION 6: PROCESSING TILES → NPZ SHARDS")
print("="*70)

out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)

n_total_saved = 0
n_total_dropped = 0

for tile_idx, tile_path in enumerate(tile_files):
    tile_name = Path(tile_path).stem
    print(f"\n  [{tile_idx+1}/{len(tile_files)}] Processing: {tile_name}")

    # --- Load int16 tile ---
    print(f"    Loading int16 tile ...", flush=True)
    try:
        A = np.load(tile_path)                     # (N, n_bands) int16
    except Exception as e:
        print(f"    [WARNING] Failed to load {tile_path}: {e} — skipping")
        continue

    if A.dtype != np.int16:
        print(f"    [WARNING] Expected int16, got {A.dtype}. Casting ...")
        A = A.astype(np.int16)

    N = A.shape[0]
    print(f"    Pixels: {N:,}  Bands: {A.shape[1]}")

    # --- Load lat/lon ---
    # TODO: Replace this placeholder with real coordinate loading
    if args.latlon_dir is not None:
        ll_path = Path(args.latlon_dir) / f"{tile_name}_latlon.npy"
        if ll_path.exists():
            latlon = np.load(ll_path).astype(np.float32)   # (N, 2)
            print(f"    Loaded latlon from {ll_path.name}")
        else:
            print(f"    [WARNING] LatLon file not found: {ll_path}")
            print(f"    Using zero placeholder. EDIT THIS SCRIPT to load real coordinates.")
            latlon = np.zeros((N, 2), np.float32)
    else:
        print(f"    [WARNING] --latlon-dir not provided. Using zero placeholder.")
        print(f"              The model uses lat/lon for Cartesian encoding.")
        print(f"              Provide real coordinates for best embedding quality.")
        latlon = np.zeros((N, 2), np.float32)

    # --- Decode int16 → (x_raw, dw, months, quality) ---
    print(f"    Decoding int16 tile ...", flush=True)
    t0 = time.time()
    x_raw, dw, months, quality = decoder(A)
    print(f"    Decode done in {time.time()-t0:.1f}s")

    # --- Optional: filter low-quality pixels ---
    if args.min_quality > 0:
        n_opt    = quality[:, 0].astype(float) / max(T, 1)
        keep     = n_opt >= args.min_quality
        n_drop   = int((~keep).sum())
        x_raw    = x_raw[keep]
        dw       = dw[keep]
        latlon   = latlon[keep]
        months   = months[keep]
        quality  = quality[keep]
        n_total_dropped += n_drop
        print(f"    Quality filter ({args.min_quality:.0%} obs): "
              f"dropped {n_drop:,} pixels, kept {keep.sum():,}")

    # --- Save NPZ shard ---
    out_path = out_dir / f"{tile_name}.npz"
    np.savez_compressed(
        out_path,
        x=x_raw,                       # (N, T, 17) float32 RAW (not normalized)
        dw=dw,                         # (N, T) int64
        latlon=latlon,                 # (N, 2) float32
        months=months,                 # (N, T) float32
        crop_year=np.array(args.year), # scalar
        district=np.array(args.district),  # scalar string
        quality=quality,               # (N, 3) uint8
    )
    n_saved = len(x_raw)
    n_total_saved += n_saved
    print(f"    Saved {n_saved:,} pixels → {out_path}")


# =============================================================================
# SECTION 7: SUMMARY
# =============================================================================
print("\n" + "="*70)
print("SECTION 7: DATA PREPARATION COMPLETE")
print("="*70)
print(f"  Tiles processed  : {len(tile_files)}")
print(f"  Pixels saved     : {n_total_saved:,}")
print(f"  Pixels dropped   : {n_total_dropped:,}")
print(f"  Output directory : {out_dir}")
print(f"  Shard files      : {len(list(out_dir.glob('*.npz')))}")
print()
print("  NEXT STEP: Train the student model:")
print(f"  python kd_train.py --config configs/kd_sdp.yaml")
print("="*70)
print("Done.")

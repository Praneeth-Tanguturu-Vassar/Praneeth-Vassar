#!/usr/bin/env python3
"""
kd_infer.py — Generate embeddings using the trained student model.

Accepts SDP GeoTIFF tiles OR pre-built NPZ shards and writes:
    <out_dir>/<tile_name>_emb.npz   — {emb: (N,128), latlon: (N,2), quality: (N,3)}

Run:
    # From a directory of NPZ shards (fastest):
    python kd_infer.py --student runs/kd_run1/checkpoints/best.pt \\
                       --npz-dir  data/sdp_shards/ \\
                       --out-dir  runs/kd_run1/embeddings/

    # From raw SDP raster tiles (uses TileDecoder):
    python kd_infer.py --student runs/kd_run1/checkpoints/best.pt \\
                       --tiles-dir /path/to/sdp/tiles/ \\
                       --slots-year 2023 --slots-month 6 --slots-nmonths 6 \\
                       --out-dir runs/kd_run1/embeddings/
"""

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

try:
    import torch
    import torch.nn.functional as F
    print(f"  [OK] torch {torch.__version__}")
except ImportError:
    raise ImportError("torch not found. Run: pip install torch")

from student_model    import StudentModel
from vge.constants    import BAND_MEAN, BAND_STD, normalize

print("  [OK] local modules")
print("SECTION 1: ✓ Imports done\n")


# =============================================================================
# SECTION 2: ARGUMENT PARSING
# =============================================================================
print("="*70)
print("SECTION 2: PARSING ARGUMENTS")
print("="*70)

ap = argparse.ArgumentParser(description="Student model inference")
ap.add_argument("--student",        required=True, help="Path to trained student .pt checkpoint")
ap.add_argument("--npz-dir",        default=None,  help="Directory of NPZ shards (pre-built)")
ap.add_argument("--tiles-dir",      default=None,  help="Directory of SDP int16 raster tiles")
ap.add_argument("--slots-year",     type=int, default=2023, help="Start year (tiles mode)")
ap.add_argument("--slots-month",    type=int, default=1,    help="Start month (tiles mode)")
ap.add_argument("--slots-nmonths",  type=int, default=12,   help="Number of months (tiles mode)")
ap.add_argument("--out-dir",        required=True, help="Output directory for embedding NPZ files")
ap.add_argument("--batch-size",     type=int, default=512)
ap.add_argument("--device",         default="auto")
ap.add_argument("--normalize-emb",  action="store_true",
                help="L2-normalize output embeddings (cosine similarity ready)")
ap.add_argument("--disable-era5",   action="store_true",
                help="Mask ERA5 bands 12-13 to missing before inference "
                     "(must match training setting)")
ap.add_argument("--disable-s2",     action="store_true",
                help="Mask S2 bands 2-11 + NDVI 16 to missing before inference "
                     "(must match training setting)")
args = ap.parse_args()

if args.npz_dir is None and args.tiles_dir is None:
    raise ValueError(
        "[ERROR] Provide either --npz-dir (pre-built NPZ shards) "
        "or --tiles-dir (raw SDP raster tiles)"
    )

print(f"  Student checkpoint: {args.student}")
print(f"  Input (NPZ dir)   : {args.npz_dir}")
print(f"  Input (Tiles dir) : {args.tiles_dir}")
print(f"  Output dir        : {args.out_dir}")
print(f"  Batch size        : {args.batch_size}")
print(f"  Normalize emb     : {args.normalize_emb}")
print(f"  Disable ERA5      : {args.disable_era5}")
print(f"  Disable S2        : {args.disable_s2}")
print("SECTION 2: ✓ Arguments parsed\n")


# =============================================================================
# SECTION 3: DEVICE SELECTION
# =============================================================================
print("="*70)
print("SECTION 3: SELECTING DEVICE")
print("="*70)

if args.device == "auto":
    if torch.cuda.is_available():
        DEVICE = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        DEVICE = torch.device("mps")
    else:
        DEVICE = torch.device("cpu")
else:
    DEVICE = torch.device(args.device)

print(f"  Using device: {DEVICE}")
print("SECTION 3: ✓ Device selected\n")


# =============================================================================
# SECTION 4: LOAD TRAINED STUDENT MODEL
# =============================================================================
print("="*70)
print("SECTION 4: LOADING TRAINED STUDENT MODEL")
print("="*70)

student = StudentModel.from_checkpoint(args.student, device=str(DEVICE))
student.encoder.eval()

print(f"  Parameters       : {student.num_parameters():,}")
print("SECTION 4: ✓ Student model loaded\n")


# =============================================================================
# SECTION 5: PREPARE OUTPUT DIRECTORY
# =============================================================================
print("="*70)
print("SECTION 5: PREPARING OUTPUT DIRECTORY")
print("="*70)

out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
print(f"  Output directory: {out_dir}")
print("SECTION 5: ✓ Output directory ready\n")


# =============================================================================
# SECTION 6: RUN INFERENCE
# =============================================================================
print("="*70)
print("SECTION 6: RUNNING INFERENCE")
print("="*70)

# ---------------------------------------------------------------------------
# Helper: embed one array of pixels
# ---------------------------------------------------------------------------
@torch.inference_mode()
def embed_pixels(x_norm, dw, latlon, months, band_mask_np, batch_size, device,
                 normalize_output=False):
    """
    Args:
        x_norm      (N, T, 17)  float32  normalized, NaN→0 already
        dw          (N, T)      int64
        latlon      (N, 2)      float32
        months      (N, T)      float32
        band_mask_np(N, T, 17)  float32  1=missing
    Returns:
        emb         (N, 128)    float32
    """
    N   = x_norm.shape[0]
    out = []
    for i in range(0, N, batch_size):
        j = min(N, i + batch_size)
        x_t  = torch.from_numpy(x_norm[i:j]).to(device)
        dw_t = torch.from_numpy(dw[i:j]).to(device)
        ll_t = torch.from_numpy(latlon[i:j]).to(device)
        mo_t = torch.from_numpy(months[i:j]).to(device)
        bm_t = torch.from_numpy(band_mask_np[i:j]).to(device)

        emb_batch = student(x_t, dw_t, ll_t, mo_t, bm_t).float().cpu().numpy()
        out.append(emb_batch)
        if (i // batch_size) % 10 == 0:
            print(f"  ... {j}/{N} pixels embedded", flush=True)

    emb = np.concatenate(out, axis=0)

    if normalize_output:
        norm = np.linalg.norm(emb, axis=1, keepdims=True)
        emb  = emb / np.where(norm > 0, norm, 1.0)

    return emb


# ---------------------------------------------------------------------------
# Mode A: From NPZ shards
# ---------------------------------------------------------------------------
if args.npz_dir is not None:
    print(f"  Mode: NPZ shards from {args.npz_dir}")
    files = sorted(glob.glob(str(Path(args.npz_dir) / "**" / "*.npz"), recursive=True))
    if not files:
        raise FileNotFoundError(f"No .npz files found in {args.npz_dir}")
    print(f"  Found {len(files)} shard file(s)")

    for i, fpath in enumerate(files):
        name = Path(fpath).stem
        print(f"\n  [{i+1}/{len(files)}] Processing shard: {name}")

        z     = np.load(fpath, allow_pickle=False)
        x_raw = z["x"].astype(np.float32)
        dw    = z["dw"].astype(np.int64)
        ll    = z["latlon"].astype(np.float32)
        mo    = z["months"].astype(np.float32)
        if mo.ndim == 1:
            mo = np.broadcast_to(mo, (x_raw.shape[0], x_raw.shape[1])).copy()

        band_mask = (~np.isfinite(x_raw)).astype(np.float32)
        x_norm    = normalize(x_raw)
        x_norm    = np.nan_to_num(x_norm, nan=0.0).astype(np.float32)

        # ERA5 masking — must match training setting (disable_era5 in kd_sdp.yaml)
        if args.disable_era5:
            band_mask[:, :, 12:14] = 1.0
            x_norm[:, :, 12:14]    = 0.0

        # S2 masking — must match training setting (disable_s2 in kd_sdp.yaml)
        if args.disable_s2:
            band_mask[:, :, 2:12] = 1.0
            x_norm[:, :, 2:12]    = 0.0
            band_mask[:, :, 16]   = 1.0
            x_norm[:, :, 16]      = 0.0

        print(f"  Shape: {x_raw.shape}  ({x_raw.shape[0]:,} pixels, T={x_raw.shape[1]})")
        t0  = time.time()
        emb = embed_pixels(x_norm, dw, ll, mo, band_mask,
                           args.batch_size, DEVICE, args.normalize_emb)
        print(f"  Embedded {len(emb):,} pixels in {time.time()-t0:.1f}s")

        out_path = out_dir / f"{name}_emb.npz"
        np.savez_compressed(out_path, emb=emb, latlon=ll)
        print(f"  Saved → {out_path}")

# ---------------------------------------------------------------------------
# Mode B: From SDP raster tiles
# ---------------------------------------------------------------------------
elif args.tiles_dir is not None:
    from data.tile_decoder import TileDecoder, plan_slots

    print(f"  Mode: SDP raster tiles from {args.tiles_dir}")
    slots   = plan_slots(args.slots_year, args.slots_month, args.slots_nmonths)
    decoder = TileDecoder(slots)
    print(f"  Period: {args.slots_year}-{args.slots_month:02d} + {args.slots_nmonths} months")
    print(f"  Slots (timesteps T): {len(slots)}")

    # Find raster files (e.g. *.npy or *.tif as int16 flattened)
    # This assumes tiles were saved as (H*W, n_bands) int16 numpy arrays.
    # Adjust the glob / loading logic to match your SDP tile format.
    tile_files = sorted(glob.glob(str(Path(args.tiles_dir) / "*.npy")))
    if not tile_files:
        raise FileNotFoundError(
            f"No .npy tile files found in {args.tiles_dir}.\n"
            f"  Expected format: (H*W, n_bands) int16 numpy arrays.\n"
            f"  Adjust the glob in kd_infer.py to match your tile format."
        )
    print(f"  Found {len(tile_files)} tile(s)")

    for i, tile_path in enumerate(tile_files):
        name = Path(tile_path).stem
        print(f"\n  [{i+1}/{len(tile_files)}] Processing tile: {name}")

        A       = np.load(tile_path)                     # (N, n_bands) int16
        # Lat/lon must be supplied separately for raster tiles.
        # This is a placeholder — adapt to your tile metadata format.
        lat_lon = np.zeros((A.shape[0], 2), np.float32)  # TODO: load real lat/lon
        print(f"  [WARNING] lat/lon not loaded — using zeros placeholder. "
              f"Edit kd_infer.py to load real pixel coordinates.")

        t0 = time.time()
        x, dw, months, quality = decoder(A)
        band_mask = (~np.isfinite(x)).astype(np.float32)
        x_norm    = normalize(x)
        x_norm    = np.nan_to_num(x_norm, nan=0.0).astype(np.float32)

        emb = embed_pixels(x_norm, dw, lat_lon, months, band_mask,
                           args.batch_size, DEVICE, args.normalize_emb)
        print(f"  Embedded {len(emb):,} pixels in {time.time()-t0:.1f}s")

        out_path = out_dir / f"{name}_emb.npz"
        np.savez_compressed(out_path, emb=emb, latlon=lat_lon, quality=quality)
        print(f"  Saved → {out_path}")


# =============================================================================
# SECTION 7: DONE
# =============================================================================
print("\n" + "="*70)
print("SECTION 7: INFERENCE COMPLETE")
print("="*70)
out_files = list(out_dir.glob("*_emb.npz"))
print(f"  Output files   : {len(out_files)}")
print(f"  Output dir     : {out_dir}")
print(f"  Embedding dim  : 128")
print(f"  L2-normalized  : {args.normalize_emb}")
print()
print("  To load an embedding file:")
print("  >>> import numpy as np")
print("  >>> d = np.load('path/to/file_emb.npz')")
print("  >>> emb = d['emb']     # (N, 128) float32")
print("  >>> ll  = d['latlon']  # (N, 2)   float32")
print("="*70)
print("Done.")

#!/usr/bin/env python3
"""
emb_to_qgis.py — Convert embedding NPZ files to QGIS-loadable formats.

Two output modes:
  geotiff  (default) — 3-band PCA false-color GeoTIFF, drag-and-drop into QGIS
  csv                — CSV with lat, lon, pc1, pc2, pc3 — load via Delimited Text

Usage:
    # GeoTIFF (recommended for large areas):
    python emb_to_qgis.py \\
        --emb-dir  output/embeddings \\
        --out-dir  output/qgis

    # CSV (simpler, no rasterio needed):
    python emb_to_qgis.py \\
        --emb-dir  output/embeddings \\
        --out-dir  output/qgis \\
        --format   csv
"""

import argparse
import glob
import sys
import numpy as np
from pathlib import Path

ap = argparse.ArgumentParser(description="Embedding NPZ → QGIS")
ap.add_argument("--emb-dir",   required=True,
                help="Directory containing *_emb.npz files from kd_infer.py")
ap.add_argument("--out-dir",   required=True,
                help="Output directory for QGIS-ready files")
ap.add_argument("--format",    choices=["geotiff", "csv"], default="geotiff")
ap.add_argument("--pixel-size", type=float, default=0.0001,
                help="GeoTIFF pixel size in degrees (default 0.0001 ≈ 10 m at equator)")
ap.add_argument("--n-components", type=int, default=3,
                help="PCA components to output (default 3 → RGB false-color)")
args = ap.parse_args()

out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)

# =============================================================================
# 1. Load all *_emb.npz files
# =============================================================================
files = sorted(glob.glob(str(Path(args.emb_dir) / "**" / "*_emb.npz"), recursive=True))
if not files:
    sys.exit(f"[ERROR] No *_emb.npz files found in {args.emb_dir}")

print(f"Found {len(files)} embedding file(s)")

all_emb, all_ll = [], []
for f in files:
    z = np.load(f)
    all_emb.append(z["emb"].astype(np.float32))
    all_ll.append(z["latlon"].astype(np.float32))

emb = np.concatenate(all_emb, axis=0)   # (N, 128)
ll  = np.concatenate(all_ll,  axis=0)   # (N, 2) → [lat, lon]
print(f"Total pixels loaded : {len(emb):,}")
print(f"Embedding shape     : {emb.shape}")

# =============================================================================
# 2. PCA: 128-d → n_components (default 3 for false-color RGB)
# =============================================================================
try:
    from sklearn.decomposition import PCA
except ImportError:
    sys.exit("[ERROR] scikit-learn not found. Run: pip install scikit-learn")

print(f"\nRunning PCA ({args.n_components} components) ...")
pca      = PCA(n_components=args.n_components, random_state=42)
emb_pca  = pca.fit_transform(emb)   # (N, n_components)
var_exp  = pca.explained_variance_ratio_.cumsum()[-1] * 100
print(f"Explained variance  : {var_exp:.1f}%")

lat = ll[:, 0]
lon = ll[:, 1]

# =============================================================================
# 3A. Output: CSV
# =============================================================================
if args.format == "csv":
    out_csv = out_dir / "embeddings_pca.csv"
    print(f"\nWriting CSV → {out_csv}")

    header = "lat,lon," + ",".join(f"pc{i+1}" for i in range(args.n_components))
    rows   = np.column_stack([lat, lon, emb_pca])
    np.savetxt(out_csv, rows, delimiter=",", header=header, comments="", fmt="%.6f")

    print(f"Saved {len(rows):,} rows → {out_csv}")
    print()
    print("── Load in QGIS ──────────────────────────────────────────")
    print("  Layer → Add Layer → Add Delimited Text Layer")
    print("  File format : CSV")
    print("  X field     : lon")
    print("  Y field     : lat")
    print("  CRS         : EPSG:4326")
    print("  Then style points by pc1 / pc2 / pc3 values.")
    print("──────────────────────────────────────────────────────────")

# =============================================================================
# 3B. Output: GeoTIFF (rasterized PCA false-color)
# =============================================================================
else:
    try:
        import rasterio
        from rasterio.transform import from_bounds
    except ImportError:
        sys.exit("[ERROR] rasterio not found. Run: pip install rasterio\n"
                 "        Or use --format csv instead.")

    px = args.pixel_size
    min_lon = float(lon.min()) - px / 2
    max_lon = float(lon.max()) + px / 2
    min_lat = float(lat.min()) - px / 2
    max_lat = float(lat.max()) + px / 2

    width  = max(1, int(round((max_lon - min_lon) / px)))
    height = max(1, int(round((max_lat - min_lat) / px)))
    print(f"\nRaster grid         : {width} × {height} pixels")
    print(f"Extent              : lon [{min_lon:.4f}, {max_lon:.4f}]  "
          f"lat [{min_lat:.4f}, {max_lat:.4f}]")

    transform = from_bounds(min_lon, min_lat, max_lon, max_lat, width, height)

    # Rasterize: place each point into nearest pixel
    raster = np.full((args.n_components, height, width), np.nan, dtype=np.float32)
    col_idx = np.clip(((lon - min_lon) / px).astype(int), 0, width  - 1)
    row_idx = np.clip(((max_lat - lat) / px).astype(int), 0, height - 1)

    print("Placing pixels into raster ...")
    for band in range(args.n_components):
        raster[band, row_idx, col_idx] = emb_pca[:, band]

    # Stretch each band to [0, 1] using 2nd–98th percentile for clean visualization
    for band in range(args.n_components):
        b = raster[band]
        finite = b[np.isfinite(b)]
        if len(finite) == 0:
            continue
        lo, hi = np.percentile(finite, [2, 98])
        if hi > lo:
            raster[band] = np.clip((b - lo) / (hi - lo), 0.0, 1.0)
            raster[band][~np.isfinite(b)] = np.nan

    out_tif = out_dir / "embeddings_pca.tif"
    print(f"Writing GeoTIFF → {out_tif}")
    with rasterio.open(
        out_tif, "w",
        driver    = "GTiff",
        height    = height,
        width     = width,
        count     = args.n_components,
        dtype     = np.float32,
        crs       = "EPSG:4326",
        transform = transform,
        compress  = "lzw",
        nodata    = np.nan,
    ) as dst:
        dst.write(raster)
        dst.update_tags(
            description="VGE-2 KD student embeddings — PCA false-color",
            pca_variance_explained=f"{var_exp:.1f}%",
            band1="PC1 (most variance)",
            band2="PC2",
            band3="PC3",
        )

    print(f"Saved → {out_tif}")
    print()
    print("── Load in QGIS ──────────────────────────────────────────")
    print("  Drag and drop embeddings_pca.tif into QGIS.")
    print("  Right-click layer → Properties → Symbology:")
    print("    Render type : Multiband color")
    print("    Red   band  : Band 1  (PC1)")
    print("    Green band  : Band 2  (PC2)")
    print("    Blue  band  : Band 3  (PC3)")
    print("    Min/Max     : Min=0  Max=1  (already stretched)")
    print("  Similar land-cover types appear in similar colors.")
    print("──────────────────────────────────────────────────────────")

print("\nDone.")

#!/usr/bin/env python3
"""
check_embedding_blocks.py
=========================
Two checks to understand why embedding tiles show different colors as blocks.

CHECK 1 — Boundary continuity
    Compares the pixel values at the EDGE between two adjacent SDP tiles.
    If values jump sharply at the boundary → the blocks are REAL embedding
    differences (not just QGIS stretch).
    If values are smooth across the boundary → the blocks are a QGIS
    visualization artifact (each tile getting its own min/max stretch).

CHECK 2 — Cosine similarity SDP vs GEE (same tile location)
    Loads matched SDP and GEE tiles (same tx/ty grid coordinates).
    Computes per-pixel cosine similarity between the 128-d SDP and GEE
    embeddings at every pixel.
    Low cosine similarity (e.g. 78-80%) means the student model's embedding
    space differs from the teacher's → the SDP tiles will look different from
    GEE tiles even for the same location.

Usage:
    python check_embedding_blocks.py
"""

import numpy as np
import rasterio
from pathlib import Path

SDP_DIR = Path("/home/vassarlabs/Downloads/Nandyal_embeddings_epoch96")
GEE_DIR = Path("/home/vassarlabs/Downloads/Nandyal_Emb_2025-06_2025-10"
               "/2025-06_5m_no-dynamic_world_8402050f62/tiles")

EMB_NODATA = -32768   # int16 nodata value used by encode_emb

# ---------------------------------------------------------------------------
# CHECK 1 — Boundary continuity between adjacent SDP tiles
# ---------------------------------------------------------------------------
print("\n" + "="*70)
print("  CHECK 1 — Boundary continuity between adjacent SDP tiles")
print("  (Are the values at the edge between two tiles smooth or abrupt?)")
print("="*70)

# Pick two vertically adjacent tiles: ty+00330 (top) and ty+00331 (below)
# Their shared boundary: bottom rows of ty+00330 == top rows of ty+00331
tile_top = SDP_DIR / "tx+01688_ty+00330_emb.tif"
tile_bot = SDP_DIR / "tx+01688_ty+00331_emb.tif"

if tile_top.exists() and tile_bot.exists():
    with rasterio.open(tile_top) as src_top:
        arr_top = src_top.read().astype(np.float32)   # (128, H, W)
        arr_top[arr_top == EMB_NODATA] = np.nan
    with rasterio.open(tile_bot) as src_bot:
        arr_bot = src_bot.read().astype(np.float32)   # (128, H, W)
        arr_bot[arr_bot == EMB_NODATA] = np.nan

    # Compare last 5 rows of top tile vs first 5 rows of bottom tile
    # across all 128 embedding dimensions and all columns
    n_rows = 5
    edge_top = arr_top[:, -n_rows:, :]   # (128, 5, W) — bottom edge of top tile
    edge_bot = arr_bot[:, :n_rows,  :]   # (128, 5, W) — top edge of bottom tile

    # Mean absolute difference at the boundary
    # If smooth: edge_top last row ≈ edge_bot first row
    # If abrupt: they differ sharply
    diff_at_seam = np.nanmean(np.abs(edge_top[-1:, :, :] - edge_bot[:1, :, :]))
    diff_within_top = np.nanmean(np.abs(np.diff(edge_top, axis=1)))   # row-to-row within top edge
    diff_within_bot = np.nanmean(np.abs(np.diff(edge_bot, axis=1)))   # row-to-row within bot edge

    print(f"\n  Tiles compared:")
    print(f"    Top : {tile_top.name}")
    print(f"    Bot : {tile_bot.name}")
    print(f"\n  Mean |difference| between:")
    print(f"    Last row of top  vs  First row of bot  : {diff_at_seam:.1f}  ← SEAM")
    print(f"    Row-to-row inside top tile edge         : {diff_within_top:.1f}")
    print(f"    Row-to-row inside bot tile edge         : {diff_within_bot:.1f}")
    print()
    if diff_at_seam > 3 * diff_within_top:
        print("  CONCLUSION: Seam difference is MUCH LARGER than within-tile variation.")
        print("  → The blocks are REAL embedding discontinuities, not a QGIS artifact.")
        print("  → The model produces different embeddings on different tile sides.")
    elif diff_at_seam < 1.5 * diff_within_top:
        print("  CONCLUSION: Seam difference is similar to within-tile variation.")
        print("  → The boundary is smooth. Blocks are likely a QGIS visualization artifact.")
        print("  → Fix: in QGIS set Min/Max Extent to 'Whole raster'.")
    else:
        print("  CONCLUSION: Moderate seam. Some real difference + possibly some QGIS stretch.")
else:
    print(f"  [SKIP] Could not find tiles: {tile_top.name} or {tile_bot.name}")


# ---------------------------------------------------------------------------
# CHECK 2 — Cosine similarity: SDP vs GEE at same tile location
# ---------------------------------------------------------------------------
print("\n" + "="*70)
print("  CHECK 2 — Per-pixel cosine similarity: SDP embedding vs GEE embedding")
print("  (How closely does the student model match the teacher at each pixel?)")
print("="*70)

# Find tiles that exist in both SDP and GEE
sdp_index = {p.name.replace("_emb.tif", ""): p for p in SDP_DIR.glob("*_emb.tif")}
gee_index = {p.name.replace(".tif", ""): p
             for p in GEE_DIR.glob("*.tif") if "_q" not in p.name}

matched = [(sdp_index[k], gee_index[k]) for k in sdp_index if k in gee_index]
print(f"\n  Matched tile pairs found: {len(matched)}")

if matched:
    all_sims = []
    per_tile = []
    for sdp_p, gee_p in matched[:6]:   # check first 6 matched tiles
        with rasterio.open(sdp_p) as s:
            sdp_arr = s.read().astype(np.float32)   # (128, H, W)
        with rasterio.open(gee_p) as g:
            gee_arr = g.read().astype(np.float32)   # (128, H, W)

        sdp_arr[sdp_arr == EMB_NODATA] = np.nan
        gee_arr[gee_arr == EMB_NODATA] = np.nan

        # Reshape to (N, 128) where N = H*W pixels
        H, W = sdp_arr.shape[1], sdp_arr.shape[2]
        sdp_px = sdp_arr.reshape(128, -1).T   # (N, 128)
        gee_px = gee_arr.reshape(128, -1).T   # (N, 128)

        # Only compare pixels where both have valid data
        valid = np.isfinite(sdp_px).all(1) & np.isfinite(gee_px).all(1)
        sdp_v = sdp_px[valid]
        gee_v = gee_px[valid]

        if len(sdp_v) == 0:
            continue

        # Cosine similarity per pixel: dot(a,b) / (|a| * |b|)
        sdp_norm = sdp_v / (np.linalg.norm(sdp_v, axis=1, keepdims=True) + 1e-9)
        gee_norm = gee_v / (np.linalg.norm(gee_v, axis=1, keepdims=True) + 1e-9)
        cos_sim = (sdp_norm * gee_norm).sum(axis=1)   # (N,)

        tile_mean = float(cos_sim.mean())
        tile_std  = float(cos_sim.std())
        per_tile.append((sdp_p.name, len(sdp_v), tile_mean, tile_std))
        all_sims.extend(cos_sim.tolist())

    print(f"\n  {'Tile':45s}  {'n_pixels':>9}  {'mean_cos':>9}  {'std':>7}")
    print(f"  {'-'*74}")
    for name, n, m, s in per_tile:
        print(f"  {name:45s}  {n:>9,}  {m:>9.4f}  {s:>7.4f}")

    all_sims = np.array(all_sims)
    print(f"\n  Overall cosine similarity across all tiles:")
    print(f"    mean = {all_sims.mean():.4f}")
    print(f"    std  = {all_sims.std():.4f}")
    print(f"    p10  = {np.percentile(all_sims, 10):.4f}")
    print(f"    p50  = {np.percentile(all_sims, 50):.4f}")
    print(f"    p90  = {np.percentile(all_sims, 90):.4f}")
    print()

    overall = all_sims.mean()
    if overall < 0.85:
        print(f"  CONCLUSION: Cosine similarity = {overall:.2%}.")
        print("  The student model embeddings differ significantly from GEE teacher.")
        print("  This is WHY SDP and GEE tiles look different when visualized together.")
        print("  The student needs more training (more epochs / more data) to close this gap.")
    elif overall < 0.95:
        print(f"  CONCLUSION: Cosine similarity = {overall:.2%}.")
        print("  Moderate agreement. Some visual difference between SDP and GEE is expected.")
    else:
        print(f"  CONCLUSION: Cosine similarity = {overall:.2%} — good agreement.")
else:
    print("  No matched tile pairs found — check SDP_DIR and GEE_DIR paths.")

print("\n" + "="*70 + "\n")

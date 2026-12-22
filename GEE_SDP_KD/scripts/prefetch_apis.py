#!/usr/bin/env python3
"""
scripts/prefetch_apis.py — Pre-download ERA5 and SRTM into the shared cache.

Run this BEFORE prepare_sdp_geotiff.py so the shared cache is fully populated.
Shard prep then makes zero network calls for ERA5 and SRTM, eliminating the
"API slow lane" bottleneck and making per-tile timing deterministic.

Usage:
    python scripts/prefetch_apis.py --config configs/kd_sdp.yaml [--workers N]

What it does:
    1. Reads districts_config to find enabled AP districts.
    2. Scans each district's Sentinel-2 folder headers (rasterio metadata only —
       no pixel reads) to determine the district's WGS84 bounding box.
    3. Pre-fetches ERA5 for every training month × district bbox (Open-Meteo).
       N workers each handle a subset of months; each has its own Era5Land
       instance so their fetch-locks never contend.
    4. Pre-fetches all Terrarium SRTM tiles covering each district bbox (AWS).
       Tiles are cached permanently, so this is a one-time cost.

After this script completes, prepare_sdp_geotiff.py reads from the disk cache:
    <cache_dir>/era5/<YYYYMM>/n{lat:+05d}_{lon:+05d}.json
    <cache_dir>/srtm/<zoom>_<x>_<y>.npy
and makes no network calls for ERA5 or SRTM.
"""

import sys
from pathlib import Path as _Path

# project root on sys.path so we can import data_prep modules
_PROJECT_ROOT = str(_Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import yaml
import rasterio
from rasterio.transform import Affine as _Affine
from rasterio.warp import transform_bounds as _transform_bounds

from data_prep.apis.era5 import Era5Land, ERA5_NODE_DEG
from data_prep.apis.srtm import Terrain


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _scan_shard_bbox(shard_dir: str, max_shards: int = 500):
    """
    Read the 'latlon' array from existing NPZ training shards and return the
    tight bounding box of actual training pixels as
    (lon_min, lat_min, lon_max, lat_max) in EPSG:4326.

    Why this matters:
        ERA5 is fetched on a 0.1° grid.  The district S2 bbox can span
        400–500 ERA5 nodes (covering the full administrative area), but
        training shards typically cover only 50–100 of those nodes.
        Fetching only the nodes that training pixels actually land on
        reduces API calls by ~80% and avoids hitting rate limits.

    Each NPZ shard has a 'latlon' array of shape (N, 2) with
    column 0 = latitude, column 1 = longitude (EPSG:4326).

    Returns None if no NPZ files found or 'latlon' key is missing.
    """
    root = _Path(shard_dir)
    if not root.exists():
        return None

    lat_min = lon_min =  1e9
    lat_max = lon_max = -1e9
    n = 0

    for npz in list(root.rglob("*.npz"))[:max_shards]:
        try:
            with np.load(npz, mmap_mode="r") as f:
                if "latlon" not in f:
                    continue
                ll = f["latlon"]          # (N, 2) — col 0 lat, col 1 lon
                lat_min = min(lat_min, float(ll[:, 0].min()))
                lat_max = max(lat_max, float(ll[:, 0].max()))
                lon_min = min(lon_min, float(ll[:, 1].min()))
                lon_max = max(lon_max, float(ll[:, 1].max()))
                n += 1
        except Exception:
            continue

    return (lon_min, lat_min, lon_max, lat_max) if n > 0 else None


def _scan_bbox(s2_root: str, max_files: int = 100):
    """
    Walk s2_root recursively, open up to max_files B02.tif headers, and return
    the union bounding box in EPSG:4326 as (lon_min, lat_min, lon_max, lat_max).
    Returns None if no GeoTIFFs are found.
    """
    root = _Path(s2_root)
    if not root.exists():
        return None

    lon_min = lat_min =  1e9
    lon_max = lat_max = -1e9
    n = 0

    for tif in root.rglob("B02.tif"):
        try:
            with rasterio.open(tif) as src:
                b = _transform_bounds(src.crs, "EPSG:4326", *src.bounds)
                lon_min = min(lon_min, b[0])
                lat_min = min(lat_min, b[1])
                lon_max = max(lon_max, b[2])
                lat_max = max(lat_max, b[3])
            n += 1
            if n >= max_files:
                break
        except Exception:
            continue

    return (lon_min, lat_min, lon_max, lat_max) if n > 0 else None


def _training_months(crop_years, start_month, n_months):
    """
    Return a deduplicated list of (year, month) tuples for all months in the
    training window, ordered chronologically.
    """
    seen = set()
    result = []
    for cy in crop_years:
        for step in range(n_months):
            y = cy + (start_month + step - 1) // 12
            m = (start_month + step - 1) % 12 + 1
            if (y, m) not in seen:
                seen.add((y, m))
                result.append((y, m))
    return result


def _prefetch_era5_months(era5: Era5Land, bbox, months):
    """
    Pre-fetch ERA5 for the given months across the bbox.

    Builds a 0.1° meshgrid that covers the district bbox (plus one node margin),
    then calls era5.grid() for each month. The grid() call populates the disk
    cache via _fetch(); subsequent calls from prepare_sdp_geotiff.py are cache
    hits and make no network calls.
    """
    lon_min, lat_min, lon_max, lat_max = bbox
    margin = ERA5_NODE_DEG

    lat_nodes = np.arange(
        math.floor(lat_min / ERA5_NODE_DEG) * ERA5_NODE_DEG - margin,
        math.ceil(lat_max  / ERA5_NODE_DEG) * ERA5_NODE_DEG + margin + ERA5_NODE_DEG * 0.5,
        ERA5_NODE_DEG,
    )
    lon_nodes = np.arange(
        math.floor(lon_min / ERA5_NODE_DEG) * ERA5_NODE_DEG - margin,
        math.ceil(lon_max  / ERA5_NODE_DEG) * ERA5_NODE_DEG + margin + ERA5_NODE_DEG * 0.5,
        ERA5_NODE_DEG,
    )
    lat_grid, lon_grid = np.meshgrid(lat_nodes, lon_nodes, indexing="ij")
    lat_flat = lat_grid.ravel().astype(np.float32)
    lon_flat = lon_grid.ravel().astype(np.float32)

    n_ok = n_fail = 0
    for y, m in months:
        try:
            era5.grid(lat_flat, lon_flat, year=y, month=m)
            n_ok += 1
        except Exception as e:
            print(f"    [ERA5] WARN: {y}-{m:02d} failed: {e}")
            n_fail += 1
    return n_ok, n_fail


def _prefetch_srtm(terrain: Terrain, bbox):
    """
    Pre-fetch all Terrarium tiles covering the district bbox.

    Creates a minimal Affine transform that covers the full bbox at ~0.005°
    resolution (≈500 m — only the extent matters for tile selection), then
    calls terrain.grid() which downloads and caches every tile needed.
    Returns True on success.
    """
    lon_min, lat_min, lon_max, lat_max = bbox
    # Affine(xscale, 0, x_origin, 0, yscale, y_origin) — rasterio convention:
    # y_origin is the top (lat_max), yscale is negative.
    res = 0.005   # degrees per pixel — coarse enough to keep (H, W) small
    W   = max(1, math.ceil((lon_max - lon_min) / res))
    H   = max(1, math.ceil((lat_max - lat_min) / res))
    tf  = _Affine(res, 0, lon_min, 0, -res, lat_max)
    try:
        terrain.grid(tf, (H, W))
        return True
    except Exception as e:
        print(f"    [SRTM] WARN: grid fetch failed: {e}")
        return False


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Pre-download ERA5 and SRTM into the shared cache before shard prep.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--config",  required=True,
                    help="Path to kd_sdp.yaml")
    ap.add_argument("--workers", type=int, default=4,
                    help="Parallel ERA5 workers (each handles a subset of months; "
                         "default: 4). One Era5Land instance per worker avoids lock "
                         "contention. SRTM is always single-threaded (tiles are static).")
    args = ap.parse_args()

    config_path = _Path(args.config)
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    with open(config_path) as fh:
        c = yaml.safe_load(fh)

    # --- Cache directories ---
    cache_root = _Path(c.get("cache", {}).get("dir", "data/shared_cache"))
    era5_cache = cache_root / "era5"
    srtm_cache = cache_root / "srtm"
    era5_cache.mkdir(parents=True, exist_ok=True)
    srtm_cache.mkdir(parents=True, exist_ok=True)
    print(f"\n[prefetch_apis] Cache root : {cache_root}")

    # --- Training months (from gee: section) ---
    gee_cfg     = c.get("gee", {})
    crop_years  = gee_cfg.get("crop_years",  [2025])
    start_month = int(gee_cfg.get("start_month", 6))
    n_months    = int(gee_cfg.get("n_months",    12))
    months = _training_months(crop_years, start_month, n_months)
    print(f"[prefetch_apis] Training months ({len(months)}): "
          f"{months[0][0]}-{months[0][1]:02d} → {months[-1][0]}-{months[-1][1]:02d}")

    # --- District list (multi-district or single-district fallback) ---
    sdp_cfg     = c.get("sdp", {})
    india_root  = sdp_cfg.get("india_root")
    dc_path_raw = sdp_cfg.get("districts_config")
    districts   = []   # list of (district_name, s2_root_str)

    if dc_path_raw and india_root:
        dc_path = _Path(dc_path_raw)
        if not dc_path.is_absolute():
            dc_path = _Path(_PROJECT_ROOT) / dc_path
        if not dc_path.exists():
            raise FileNotFoundError(f"districts_config not found: {dc_path}")
        with open(dc_path) as fh:
            dc = json.load(fh)
        state      = dc.get("state", "AP")
        s2_sub     = dc.get("s2_subfolder", "Sentinel2")
        state_root = _Path(india_root) / state
        for d in dc["districts"]:
            if not d.get("enabled", True):
                continue
            s2_root = state_root / d["name"] / s2_sub
            if not s2_root.exists():
                print(f"  [WARN] S2 root not found for {d['name']}: {s2_root} — skipping")
                continue
            districts.append((d["name"], str(s2_root)))
    else:
        s2_root_raw = sdp_cfg.get("s2_root")
        district    = sdp_cfg.get("district", "unknown")
        if not s2_root_raw:
            raise ValueError(
                "No district source configured. Set sdp.india_root + sdp.districts_config "
                "(multi-district) or sdp.s2_root (single-district) in the config."
            )
        districts.append((district, s2_root_raw))

    if not districts:
        raise ValueError("No enabled districts found with existing S2 data.")

    print(f"[prefetch_apis] Districts   : {[d[0] for d in districts]}")
    print(f"[prefetch_apis] ERA5 workers: {args.workers}")

    # --- Shard directories (for tight bbox from actual training pixels) ---
    # ERA5 and SRTM are fetched on a coarse 0.1° grid.  The district S2 bbox
    # can span 400–500 ERA5 nodes (covering the full administrative boundary),
    # but training shards typically only touch 50–100 of those nodes.
    # Fetching only the needed nodes reduces API calls by ~80%.
    # Priority: GEE shards (most reliable) → SDP shards → S2 tile scan fallback.
    _gee_shards_dir = c.get("gee", {}).get("out_dir", "")
    _sdp_shards_dir = (c.get("paths", {}).get("sdp_data_dir", "")
                       or c.get("sdp", {}).get("out_dir", ""))

    print(f"[prefetch_apis] GEE shards dir : {_gee_shards_dir or '(not set)'}")
    print(f"[prefetch_apis] SDP shards dir : {_sdp_shards_dir or '(not set)'}")

    # --- Process each district ---
    total_era5_ok = total_era5_fail = 0
    total_srtm_ok = 0

    for name, s2_root in districts:
        print(f"\n{'='*60}")
        print(f"[prefetch_apis] District: {name}")
        print(f"{'='*60}")

        # 1. Determine bbox — prefer tight shard bbox; fall back to S2 tile scan
        bbox = None

        # Try GEE shards first (latlon from actual extracted pixels)
        if _gee_shards_dir:
            print(f"  Scanning GEE shard bbox ...")
            bbox = _scan_shard_bbox(_gee_shards_dir, max_shards=500)
            if bbox is not None:
                print(f"  Bbox source  : GEE shards ({_gee_shards_dir})")

        # Try SDP shards if GEE shards not found
        if bbox is None and _sdp_shards_dir:
            print(f"  Scanning SDP shard bbox ...")
            bbox = _scan_shard_bbox(_sdp_shards_dir, max_shards=500)
            if bbox is not None:
                print(f"  Bbox source  : SDP shards ({_sdp_shards_dir})")

        # Fall back to full district bbox from S2 tile headers
        if bbox is None:
            print(f"  No shards found — falling back to full S2 tile scan (up to 100 tiles) ...")
            bbox = _scan_bbox(s2_root, max_files=100)
            if bbox is not None:
                print(f"  Bbox source  : S2 tile headers (full district)")

        if bbox is None:
            print(f"  [WARN] Could not determine bbox for {name} — skipping district")
            continue

        # ERA5 node count gives an idea of how many HTTP calls this will generate
        import math as _math
        from data_prep.apis.era5 import ERA5_NODE_DEG as _ERA5_DEG
        _n_lat = _math.ceil((bbox[3] - bbox[1]) / _ERA5_DEG) + 2
        _n_lon = _math.ceil((bbox[2] - bbox[0]) / _ERA5_DEG) + 2
        _n_nodes = _n_lat * _n_lon
        print(f"  Bbox (lon_min lat_min lon_max lat_max): "
              f"{bbox[0]:.3f}  {bbox[1]:.3f}  {bbox[2]:.3f}  {bbox[3]:.3f}")
        print(f"  ERA5 nodes   : ~{_n_nodes}  "
              f"({_n_lat} lat × {_n_lon} lon)  "
              f"→ ~{_math.ceil(_n_nodes/50) * len(months)} HTTP calls")

        # 2. ERA5 — distribute months across N workers, one Era5Land each
        print(f"  ERA5: prefetching {len(months)} months with {args.workers} worker(s) ...")
        era5_instances = [Era5Land(str(era5_cache)) for _ in range(args.workers)]
        month_chunks   = [months[i::args.workers] for i in range(args.workers)]

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {
                ex.submit(_prefetch_era5_months, era5_instances[i], bbox, month_chunks[i]): i
                for i in range(args.workers)
                if month_chunks[i]
            }
            for fut in as_completed(futs):
                ok, fail = fut.result()
                total_era5_ok   += ok
                total_era5_fail += fail

        print(f"  ERA5: {total_era5_ok} months OK, {total_era5_fail} failed")

        # 3. SRTM — one call covers all tiles for the district bbox
        print(f"  SRTM: prefetching tiles ...")
        terrain = Terrain(str(srtm_cache))
        ok = _prefetch_srtm(terrain, bbox)
        total_srtm_ok += int(ok)
        print(f"  SRTM: {'OK — all tiles cached' if ok else 'FAILED'}")

    # --- Summary ---
    print(f"\n{'='*60}")
    print(f"[prefetch_apis] ✓ Prefetch complete")
    print(f"{'='*60}")
    print(f"  ERA5 months fetched : {total_era5_ok}  (failed: {total_era5_fail})")
    print(f"  Districts with SRTM : {total_srtm_ok}/{len(districts)}")
    print(f"  ERA5 cache  : {era5_cache}")
    print(f"  SRTM cache  : {srtm_cache}")
    if total_era5_fail > 0:
        print(f"\n  [WARN] {total_era5_fail} ERA5 month(s) failed — "
              f"prepare_sdp_geotiff.py will retry them per api_retry_rounds config.")
    if total_srtm_ok < len(districts):
        print(f"  [WARN] {len(districts) - total_srtm_ok} district(s) failed SRTM prefetch — "
              f"prepare_sdp_geotiff.py will attempt them per-tile.")


if __name__ == "__main__":
    main()

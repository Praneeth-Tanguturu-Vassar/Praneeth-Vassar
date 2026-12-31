#!/usr/bin/env python3
"""
download_data.py
=================
Standalone pre-download script for ERA5-Land and SRTM (Terrarium) data.

Reads a job config (same format as ap_embeddings.json), derives the AOI
bounding box from the geojson / shapefile entry, then pre-fetches:

  ERA5-Land  — one JSON file per (ERA5 node, month) covering the AOI.
               Stored in <drive_root>/<cache_subdir>/era5/
               Files that already exist on EITHER drive are skipped.

  SRTM       — one .npy file per Terrarium tile (zoom 13) covering the AOI.
               Stored in <drive_root>/<cache_subdir>/srtm/
               Tiles already on EITHER drive are never re-downloaded.

Dual-drive rules
----------------
  1. Both drives MUST be mounted — script stops with a clear error if not.
  2. Before downloading a file, check drive 1, then drive 2.
     If a valid copy exists on either, skip it.
  3. Otherwise download to drive 1 if it has > min_free_gb free, else drive 2.
  4. Free space is re-checked before every file download.
  5. Downloads use a .tmp staging file (ERA5 / SRTM internal), then
     os.replace() — equivalent to .part → rename, atomic on POSIX.
     Orphaned .tmp files from crashed runs are cleaned at startup.
  6. Saved lists (mandals_selected.json, etc.) are searched on drive 1 first,
     then drive 2 (via DriveRouter.resolve_path).

Config keys (top-level in JSON)
--------------------------------
  drives        list of two drive root paths, priority order
  min_free_gb   write to drive[0] only if this much free (default 30)
  cache_subdir  relative subdir under each drive root for the cache
                (default "shared_cache")
  geojson       AOI geometry — file path, GeoJSON string, or dict
  startdate     YYYYMMDD
  n_months      integer
  active        {"ERA5": true, "SRTM": true}   (both true by default)

Usage
-----
  python download_data.py                          # uses ap_embeddings.json
  python download_data.py --config my_config.json
  python download_data.py --plan                   # show plan, no download
  python download_data.py --plan --config cfg.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob as _glob
import json
import math
import shutil
import sys
from pathlib import Path

# ── sys.path so we can import data_prep and drive_router modules ─────────────
_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT / "Embeddings"))

import numpy as np
from data_prep.era5 import Era5Land, ERA5_NODE_DEG
from data_prep.srtm import Terrain, TERRARIUM_ZOOM
from drive_router import DriveRouter


# =============================================================================
# Config helpers
# =============================================================================

def _parse_drives_cfg(cfg: dict) -> dict:
    """
    Normalise the drives section from the config dict.

    Supports two formats in the JSON:

      Format A (preferred for download_data.py):
        "drives":       ["/drive1/root", "/drive2/root"],
        "min_free_gb":  30,
        "cache_subdir": "shared_cache"

      Format B (same as ap_embeddings.json top-level):
        "drives":       ["/drive1/root", "/drive2/root"],
        "min_free_gb":  50

    Returns a normalised dict:
        {"roots": [...], "min_free_gb": float, "cache_subdir": str}
    """
    raw = cfg.get("drives")
    if not raw:
        return {}

    if isinstance(raw, list):
        roots = raw
    elif isinstance(raw, dict):
        roots = raw.get("roots", [])
    else:
        raise ValueError(f"'drives' must be a list or dict, got {type(raw)}")

    return {
        "roots":        [Path(r) for r in roots],
        "min_free_gb":  float(cfg.get("min_free_gb", raw.get("min_free_gb", 30))
                              if isinstance(raw, dict)
                              else cfg.get("min_free_gb", 30)),
        "cache_subdir": (raw.get("cache_subdir", "shared_cache")
                         if isinstance(raw, dict)
                         else cfg.get("cache_subdir", "shared_cache")),
    }


# =============================================================================
# Geometry helpers
# =============================================================================

def _load_geojson(value, router: DriveRouter | None = None,
                  shp_column=None, shp_value=None):
    """
    Accept dict, JSON string, .json/.geojson file, or .shp/.gpkg shapefile.
    If router is provided, searches both drives for file paths that don't exist
    as given (e.g. mandals_selected.json, AOI shapefiles).
    """
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        p = Path(value)
        # Try to find on either drive if the path doesn't exist as-is
        if not p.exists() and router is not None:
            p = router.resolve_path(str(p))
        if p.exists():
            if p.suffix.lower() in (".shp", ".gpkg"):
                import geopandas as gpd
                from shapely.geometry import mapping
                gdf = gpd.read_file(str(p)).to_crs("EPSG:4326")
                if shp_column and shp_value:
                    mask = (gdf[shp_column].astype(str).str.strip().str.lower()
                            == str(shp_value).strip().lower())
                    gdf = gdf[mask]
                    if gdf.empty:
                        raise ValueError(
                            f"No features with {shp_column}={shp_value!r} in {p}"
                        )
                geom = (gdf.geometry.union_all()
                        if hasattr(gdf.geometry, "union_all")
                        else gdf.geometry.unary_union)
                return {"type": "Feature", "geometry": mapping(geom), "properties": {}}
            with open(p) as f:
                return json.load(f)
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            raise ValueError(f"Not a valid JSON string or existing file: {value!r}")
    raise TypeError(f"geojson must be dict or string; got {type(value)}")


def _bbox(geojson: dict):
    """Return (lon_min, lat_min, lon_max, lat_max) from a GeoJSON Feature/geometry."""
    import shapely.geometry as sg
    gj = geojson
    if gj.get("type") == "Feature":
        gj = gj["geometry"]
    return sg.shape(gj).bounds   # (minx, miny, maxx, maxy)


def _next_month(year: int, month: int):
    if month == 12:
        return year + 1, 1
    return year, month + 1


# =============================================================================
# Orphaned temp file cleanup
# =============================================================================

def _cleanup_tmp_files(dirs: list[Path]) -> int:
    """
    Remove .tmp staging files left by previous crashed runs.

    Both Era5Land._fetch() and Terrain._tile() write to
    ``{filename}.{pid}.{tid}.tmp`` then os.replace() → final.  If the process
    crashed before the rename, the .tmp file is left orphaned.

    Returns the number of files removed.
    """
    removed = 0
    for d in dirs:
        if not d.exists():
            continue
        for tmp in d.rglob("*.tmp"):
            try:
                tmp.unlink()
                removed += 1
            except Exception:
                pass
    return removed


# =============================================================================
# Dual-drive free-space picker
# =============================================================================

def _pick_drive(roots: list[Path], subdir: str, min_free_gb: float,
                label: str = "") -> Path:
    """
    Return the cache root to write to.

    Re-checks free space at call time (called before every file download).
    drive[0] is used if it has > min_free_gb free, else drive[1].
    """
    d0 = roots[0]
    free0 = shutil.disk_usage(d0).free / (1024 ** 3)
    if free0 > min_free_gb:
        target = d0 / subdir
        if label:
            print(f"      → drive[0]  ({free0:.1f} GB free)", flush=True)
        return target

    d1 = roots[1]
    free1 = shutil.disk_usage(d1).free / (1024 ** 3)
    if label:
        print(f"      → drive[1]  (drive[0] only {free0:.1f} GB < {min_free_gb} GB; "
              f"drive[1] has {free1:.1f} GB free)", flush=True)
    return d1 / subdir


# =============================================================================
# ERA5 dual-drive download
# =============================================================================

def download_era5(
    drives_cfg: dict,
    geojson: dict,
    start_year: int,
    start_month: int,
    n_months: int,
    plan: bool = False,
):
    """
    Download ERA5-Land monthly data for every node covering *geojson* and every
    month in [start_year/start_month, +n_months).

    Dual-drive rules:
      - Skip file if it exists on EITHER drive.
      - Re-check free space before each month's batch download.
      - Write atomically via internal .tmp staging + os.replace().
    """
    roots       = drives_cfg["roots"]
    subdir      = drives_cfg["cache_subdir"] + "/era5"
    min_free_gb = drives_cfg["min_free_gb"]

    lon_min, lat_min, lon_max, lat_max = _bbox(geojson)
    s = ERA5_NODE_DEG   # 0.1 °

    i_min = int(math.floor(lat_min / s)) - 1
    i_max = int(math.floor(lat_max / s)) + 1
    j_min = int(math.floor(lon_min / s)) - 1
    j_max = int(math.floor(lon_max / s)) + 1
    all_nodes = [(i, j)
                 for i in range(i_min, i_max + 1)
                 for j in range(j_min, j_max + 1)]

    d1_era5 = roots[0] / subdir
    d2_era5 = roots[1] / subdir

    print(f"\n[ERA5] bbox   : lon=[{lon_min:.3f}, {lon_max:.3f}]  "
          f"lat=[{lat_min:.3f}, {lat_max:.3f}]")
    print(f"[ERA5] nodes  : {len(all_nodes)}  "
          f"(i=[{i_min},{i_max}]  j=[{j_min},{j_max}])")
    print(f"[ERA5] period : {start_year}-{start_month:02d}  ×{n_months} months")
    print(f"[ERA5] cache  : drive[0] → {d1_era5}")
    print(f"[ERA5] cache  : drive[1] → {d2_era5}")

    y, m = start_year, start_month
    for _ in range(n_months):
        yyyymm = f"{y}{m:02d}"

        # --- Check which nodes are missing from BOTH drives ---
        missing = []
        for i, j in all_nodes:
            fname = f"{yyyymm}/n{i:+05d}_{j:+05d}.json"
            if (d1_era5 / fname).exists():
                continue
            if (d2_era5 / fname).exists():
                continue
            missing.append((i, j))

        n_total  = len(all_nodes)
        n_skip   = n_total - len(missing)
        n_fetch  = len(missing)

        if plan:
            print(f"[ERA5] {y}-{m:02d}  [PLAN]  "
                  f"{n_skip}/{n_total} already cached, "
                  f"{n_fetch} to fetch", end="")
            if n_fetch:
                target = _pick_drive(roots, subdir, min_free_gb)
                print(f"  → {target}", flush=True)
            else:
                print(flush=True)
        else:
            print(f"[ERA5] {y}-{m:02d} : {n_skip}/{n_total} already cached "
                  f"— fetching {n_fetch} …", flush=True)

            if n_fetch:
                # Re-check free space and pick target drive for this batch
                target_cache = _pick_drive(roots, subdir, min_free_gb)
                era5 = Era5Land(str(target_cache))
                era5._fetch(missing, y, m)

                # Verify outcome
                cached = sum(
                    1 for i, j in all_nodes
                    if (d1_era5 / f"{yyyymm}/n{i:+05d}_{j:+05d}.json").exists()
                    or (d2_era5 / f"{yyyymm}/n{i:+05d}_{j:+05d}.json").exists()
                )
                print(f"[ERA5] {y}-{m:02d} : done  ({cached}/{n_total} on disk)",
                      flush=True)

        y, m = _next_month(y, m)


# =============================================================================
# SRTM dual-drive download
# =============================================================================

def download_srtm(
    drives_cfg: dict,
    geojson: dict,
    zoom: int = TERRARIUM_ZOOM,
    plan: bool = False,
):
    """
    Download all Terrarium SRTM tiles (at *zoom*) covering *geojson*.

    Dual-drive rules:
      - Skip tile if it exists on EITHER drive.
      - Re-check free space before each tile download.
      - Write atomically via internal .tmp staging + os.replace().
    """
    roots       = drives_cfg["roots"]
    subdir      = drives_cfg["cache_subdir"] + "/srtm"
    min_free_gb = drives_cfg["min_free_gb"]

    lon_min, lat_min, lon_max, lat_max = _bbox(geojson)
    n = 2 ** zoom

    def _ll_to_tile(lon: float, lat: float):
        tx = (lon + 180.0) / 360.0 * n
        lr = math.radians(lat)
        ty = (1.0 - math.log(math.tan(lr) + 1.0 / math.cos(lr)) / math.pi) / 2.0 * n
        return int(math.floor(tx)), int(math.floor(ty))

    xa, ya = _ll_to_tile(lon_min, lat_max)   # top-left → smaller ty
    xb, yb = _ll_to_tile(lon_max, lat_min)   # bottom-right → larger ty
    xs = range(xa - 1, xb + 2)
    ys = range(ya - 1, yb + 2)
    total = len(xs) * len(ys)

    d1_srtm = roots[0] / subdir
    d2_srtm = roots[1] / subdir

    print(f"\n[SRTM] bbox   : lon=[{lon_min:.3f}, {lon_max:.3f}]  "
          f"lat=[{lat_min:.3f}, {lat_max:.3f}]")
    print(f"[SRTM] tiles  : {total}  "
          f"(x=[{xs.start},{xs.stop-1}]  y=[{ys.start},{ys.stop-1}]  zoom={zoom})")
    print(f"[SRTM] cache  : drive[0] → {d1_srtm}")
    print(f"[SRTM] cache  : drive[1] → {d2_srtm}")

    downloaded = 0
    skipped    = 0

    for ty in ys:
        for tx in xs:
            fname = f"{zoom}_{tx}_{ty}.npy"

            # --- Check both drives ---
            if (d1_srtm / fname).exists() or (d2_srtm / fname).exists():
                skipped += 1
                continue

            if plan:
                target = _pick_drive(roots, subdir, min_free_gb)
                print(f"  [PLAN] tile {zoom}/{tx}/{ty}  → {target / fname}", flush=True)
                continue

            # --- Re-check free space and download ---
            target_cache = _pick_drive(roots, subdir, min_free_gb)
            terrain = Terrain(str(target_cache), zoom=zoom)
            terrain._tile(tx, ty)
            downloaded += 1

    if not plan:
        print(f"[SRTM] done   : {downloaded} downloaded, {skipped} already cached "
              f"({total} total)", flush=True)
    else:
        print(f"[SRTM] [PLAN] : {skipped} already cached, "
              f"{total - skipped} would be downloaded", flush=True)


# =============================================================================
# Plan summary
# =============================================================================

def print_plan_header(drives_cfg: dict) -> None:
    """Print a drive status summary before the plan."""
    roots       = drives_cfg["roots"]
    min_free_gb = drives_cfg["min_free_gb"]

    print("\n" + "=" * 70)
    print("  PLAN MODE — no files will be downloaded")
    print("=" * 70)
    print(f"  Threshold  : {min_free_gb} GB")
    for idx, root in enumerate(roots):
        mounted = root.exists()
        free    = shutil.disk_usage(root).free / (1024 ** 3) if mounted else 0.0
        status  = f"{free:.1f} GB free" if mounted else "NOT MOUNTED"
        arrow   = " ← WRITE TARGET" if (idx == 0 and free > min_free_gb) else \
                  (" ← FALLBACK"     if idx == 1 else "")
        print(f"  drive[{idx}]  : {root}  [{status}]{arrow}")
    print("=" * 70)


# =============================================================================
# main
# =============================================================================

def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]

    parser = argparse.ArgumentParser(
        description="Pre-download ERA5 and SRTM cache for the Embeddings-SDP pipeline.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "config_positional", nargs="?", default=None,
        metavar="CONFIG",
        help="Path to config JSON (positional, for backward compatibility).",
    )
    parser.add_argument(
        "--config", "-c", default=None, metavar="CONFIG",
        help="Path to config JSON (named flag; overrides positional).",
    )
    parser.add_argument(
        "--plan", action="store_true",
        help="Show what would be downloaded to each drive without actually downloading.",
    )
    args = parser.parse_args(argv)

    # Resolve config path: --config flag takes priority, then positional, then default
    if args.config:
        config_path = Path(args.config)
    elif args.config_positional:
        config_path = Path(args.config_positional)
    else:
        config_path = Path("ap_embeddings.json")

    if not config_path.exists():
        # Try looking in configs/ subdirectory
        alt = Path("configs") / config_path.name
        if alt.exists():
            config_path = alt
        else:
            print(f"ERROR: config not found: {config_path}", file=sys.stderr)
            sys.exit(1)

    with open(config_path) as f:
        cfg = json.load(f)

    # Merge base_config into top level (ap_embeddings.json style)
    base = cfg.get("base_config", {})
    if base:
        for k, v in base.items():
            cfg.setdefault(k, v)

    # ── Dual-drive setup ──────────────────────────────────────────────────────
    drives_cfg = _parse_drives_cfg(cfg)

    if not drives_cfg:
        # ── Single-drive fallback (backward compat) ───────────────────────────
        output_dir = Path(cfg.get("output_dir", "output"))
        cache_dir  = Path(cfg.get("cache_dir", str(output_dir / "cache")))
        era5_cache = cache_dir / "era5"
        srtm_cache = cache_dir / "srtm"

        print("=" * 70)
        print("Embeddings-SDP — Pre-download ERA5 + SRTM  (single-drive mode)")
        print("=" * 70)
        print(f"Config    : {config_path.resolve()}")
        print(f"Cache dir : {cache_dir}")

        geojson = _load_geojson(
            cfg["geojson"],
            shp_column=cfg.get("shp_column"),
            shp_value=cfg.get("shp_value"),
        )
        s = dt.datetime.strptime(str(cfg["startdate"]), "%Y%m%d").date()
        active = {"S1": True, "S2": True, "ERA5": True, "SRTM": True,
                  **cfg.get("active", {})}

        if active.get("ERA5", True):
            era5 = Era5Land(str(era5_cache))
            y, m = s.year, s.month
            for _ in range(int(cfg["n_months"])):
                era5._fetch(
                    [(i, j)
                     for i in range(
                         int(math.floor(_bbox(geojson)[1] / ERA5_NODE_DEG)) - 1,
                         int(math.floor(_bbox(geojson)[3] / ERA5_NODE_DEG)) + 2)
                     for j in range(
                         int(math.floor(_bbox(geojson)[0] / ERA5_NODE_DEG)) - 1,
                         int(math.floor(_bbox(geojson)[2] / ERA5_NODE_DEG)) + 2)],
                    y, m,
                )
                y, m = _next_month(y, m)
        if active.get("SRTM", True):
            terrain = Terrain(str(srtm_cache))
            lon_min, lat_min, lon_max, lat_max = _bbox(geojson)
            # (tiling handled inside Terrain.grid; here we pre-fetch all tiles)
            download_srtm_single(srtm_cache, geojson)
        print("\n" + "=" * 70)
        print("Pre-download complete.")
        print("=" * 70)
        return

    # ── Dual-drive mode ───────────────────────────────────────────────────────
    router = DriveRouter(
        drives=[str(r) for r in drives_cfg["roots"]],
        min_free_gb=drives_cfg["min_free_gb"],
    )

    # 1. Mount check — hard stop if either drive is not mounted
    try:
        router.validate_mounts()
    except RuntimeError as e:
        print(f"\nERROR: {e}", file=sys.stderr)
        sys.exit(1)

    # 2. Clean up orphaned .tmp files from previous crashed runs
    cache_dirs_to_clean = [
        drives_cfg["roots"][0] / drives_cfg["cache_subdir"],
        drives_cfg["roots"][1] / drives_cfg["cache_subdir"],
    ]
    n_cleaned = _cleanup_tmp_files(cache_dirs_to_clean)
    if n_cleaned:
        print(f"[startup] Removed {n_cleaned} orphaned .tmp file(s) from previous run.")

    # 3. Resolve AOI — searches both drives for geojson / saved lists
    geojson_path = cfg.get("geojson", "")
    geojson = _load_geojson(
        geojson_path,
        router=router,
        shp_column=cfg.get("shp_column"),
        shp_value=cfg.get("shp_value"),
    )

    # 4. Period
    s = dt.datetime.strptime(str(cfg["startdate"]), "%Y%m%d").date()
    start_year, start_month = s.year, s.month
    n_months = int(cfg["n_months"])

    active = {"S1": True, "S2": True, "ERA5": True, "SRTM": True,
              **cfg.get("active", {})}

    # 5. Print plan header or regular header
    if args.plan:
        print_plan_header(drives_cfg)
    else:
        print("=" * 70)
        print("Embeddings-SDP — Pre-download ERA5 + SRTM  (dual-drive mode)")
        print("=" * 70)
        print(f"Config      : {config_path.resolve()}")
        print(f"Period      : {start_year}-{start_month:02d}  ×{n_months} months")
        print(f"Threshold   : {drives_cfg['min_free_gb']} GB")
        print(f"Cache subdir: {drives_cfg['cache_subdir']}")
        for idx, root in enumerate(drives_cfg["roots"]):
            free = shutil.disk_usage(root).free / (1024 ** 3)
            print(f"  drive[{idx}]  : {root}  ({free:.1f} GB free)")
        router.print_status() if hasattr(router, "print_status") else None

    # 6. ERA5
    if active.get("ERA5", True):
        download_era5(
            drives_cfg, geojson, start_year, start_month, n_months,
            plan=args.plan,
        )
    else:
        print("\n[ERA5] Skipped (disabled in config)")

    # 7. SRTM
    if active.get("SRTM", True):
        download_srtm(drives_cfg, geojson, plan=args.plan)
    else:
        print("\n[SRTM] Skipped (disabled in config)")

    if not args.plan:
        print("\n" + "=" * 70)
        print("Pre-download complete.")
        print("=" * 70)
    else:
        print("\n" + "=" * 70)
        print("Plan complete — run without --plan to execute.")
        print("=" * 70)


# =============================================================================
# Single-drive SRTM fallback (backward compat — no drives config)
# =============================================================================

def download_srtm_single(srtm_cache_dir: Path, geojson: dict,
                         zoom: int = TERRARIUM_ZOOM):
    lon_min, lat_min, lon_max, lat_max = _bbox(geojson)
    n = 2 ** zoom

    def _ll_to_tile(lon: float, lat: float):
        tx = (lon + 180.0) / 360.0 * n
        lr = math.radians(lat)
        ty = (1.0 - math.log(math.tan(lr) + 1.0 / math.cos(lr)) / math.pi) / 2.0 * n
        return int(math.floor(tx)), int(math.floor(ty))

    xa, ya = _ll_to_tile(lon_min, lat_max)
    xb, yb = _ll_to_tile(lon_max, lat_min)
    xs = range(xa - 1, xb + 2)
    ys = range(ya - 1, yb + 2)
    total = len(xs) * len(ys)

    terrain   = Terrain(str(srtm_cache_dir), zoom=zoom)
    downloaded = 0
    skipped    = 0
    for ty in ys:
        for tx in xs:
            p = srtm_cache_dir / f"{zoom}_{tx}_{ty}.npy"
            if p.exists():
                skipped += 1
            else:
                terrain._tile(tx, ty)
                downloaded += 1

    print(f"[SRTM] done   : {downloaded} downloaded, {skipped} already cached "
          f"({total} total)")


if __name__ == "__main__":
    main()

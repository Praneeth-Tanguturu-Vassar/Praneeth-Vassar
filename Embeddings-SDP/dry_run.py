#!/usr/bin/env python3
"""
dry_run.py
==========
Validates the Embeddings-SDP pipeline end-to-end WITHOUT running the VGE-2
encoder.  Use this to catch import errors, bad paths, and API connectivity
issues before committing to a full (potentially hours-long) run.

Usage
-----
    python dry_run.py                      # uses config_nandyal.json
    python dry_run.py my_config.json       # any single-job config
    python dry_run.py my_config.json --one-tile   # also encode 1 tile

Checks performed
----------------
  [1]  Core library imports   (torch, rasterio, geopandas, shapely, …)
  [2]  Pipeline module imports (vge2_core, satellite_fetcher, data_prep.*)
  [3]  Config keys and file / directory paths
  [4]  Weights file (size + torch.load header)
  [5]  S2 directory scan  → product count per date
  [6]  S1 directory scan  → acquisition count per date
  [7]  Dekad slot planning
  [8]  AOI tile grid
  [9]  ERA5 API connectivity  (fetches 1 sample node)
  [10] SRTM connectivity      (fetches 1 tile)
  [11] Tile stack assembly    (1 tile, no encoder)
  [12] [optional] Single-tile embed  (--one-tile flag)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT))               # for Crop_Classification package
sys.path.insert(0, str(_ROOT / "Embeddings")) # vge2_core, satellite_fetcher, data_prep, …

PASS = "PASS"
FAIL = "FAIL"
SKIP = "SKIP"
WARN = "WARN"

_results: list[tuple[str, str, str]] = []   # (check_name, status, detail)


def _record(name: str, status: str, detail: str = ""):
    _results.append((name, status, detail))
    sym = {"PASS": "✓", "FAIL": "✗", "SKIP": "-", "WARN": "!"}.get(status, "?")
    print(f"  [{sym}] {name}")
    if detail:
        for line in detail.splitlines():
            print(f"       {line}")


def _section(title: str):
    print(f"\n{'─' * 60}")
    print(f"  {title}")
    print(f"{'─' * 60}")


# ============================================================ [1] core libs
def check_core_imports():
    _section("[1] Core library imports")
    libs = ["torch", "numpy", "rasterio", "geopandas", "shapely",
            "requests", "PIL", "osgeo"]
    for lib in libs:
        try:
            mod = __import__(lib)
            ver = getattr(mod, "__version__", "?")
            _record(lib, PASS, f"version {ver}")
        except ImportError as e:
            _record(lib, FAIL, str(e))


# ============================================================ [2] pipeline modules
def check_pipeline_imports():
    _section("[2] Pipeline module imports")
    modules = [
        ("vge2_core",                   ["Encoder", "Embedder", "Tile", "plan_slots",
                                          "tiles_for_geometry", "load_encoder"]),
        ("satellite_fetcher",            ["build_tile_stack"]),
        ("data_prep.file_io",            ["read_to_grid", "close_all"]),
        ("data_prep.era5",               ["Era5Land"]),
        ("data_prep.srtm",               ["Terrain"]),
        ("data_prep.s1_reader",          ["scan_s1_dir"]),
        ("data_prep.s2_reader",          ["scan_s2_dir"]),
        ("data_prep.run_data_pipeline",  ["prepare_sources"]),
        ("embeddings_pipeline",          ["generate_embeddings", "run_pipeline"]),
    ]
    ok = True
    for mod_name, attrs in modules:
        try:
            mod = __import__(mod_name, fromlist=attrs)
            missing = [a for a in attrs if not hasattr(mod, a)]
            if missing:
                _record(mod_name, FAIL, f"missing attributes: {missing}")
                ok = False
            else:
                _record(mod_name, PASS, f"attrs OK: {attrs}")
        except Exception as e:
            _record(mod_name, FAIL, str(e))
            ok = False
    return ok


# ============================================================ [3] config & paths
def check_config(config: dict) -> bool:
    _section("[3] Config keys and paths")
    required = ["s1_root", "s2_root", "startdate", "n_months",
                "output_dir", "weights_path", "geojson"]
    ok = True
    for k in required:
        if k not in config:
            _record(f"key:{k}", FAIL, "missing")
            ok = False
        else:
            _record(f"key:{k}", PASS, str(config[k])[:80])

    for dir_key in ("s1_root", "s2_root"):
        if dir_key in config:
            p = Path(config[dir_key])
            if p.exists():
                _record(f"dir:{dir_key}", PASS, str(p))
            else:
                _record(f"dir:{dir_key}", FAIL, f"not found: {p}")
                ok = False

    if "output_dir" in config:
        p = Path(config["output_dir"])
        try:
            p.mkdir(parents=True, exist_ok=True)
            _record("output_dir:create", PASS, str(p))
        except Exception as e:
            _record("output_dir:create", FAIL, str(e))
            ok = False

    return ok


# ============================================================ [4] weights file
def check_weights(config: dict) -> bool:
    _section("[4] Weights file")
    wp = Path(config.get("weights_path", ""))
    if not wp.exists():
        _record("weights_path", FAIL, f"not found: {wp}")
        return False
    size_mb = wp.stat().st_size / 1e6
    _record("weights_path:exists", PASS, f"{wp}  ({size_mb:.1f} MB)")
    try:
        import torch
        hdr = torch.load(str(wp), map_location="cpu", weights_only=True)
        _record("weights_path:load", PASS,
                f"keys: {list(hdr.keys())[:5]}{'…' if len(hdr) > 5 else ''}")
        return True
    except Exception as e:
        _record("weights_path:load", FAIL, str(e))
        return False


# ============================================================ [5] S2 scan
def check_s2(config: dict, slots: list) -> dict:
    _section("[5] S2 directory scan")
    import datetime as dt
    from vge2_core import add_months
    from data_prep.s2_reader import scan_s2_dir

    s2_root = config["s2_root"]
    startdate = config["startdate"]
    n_months = int(config["n_months"])
    s = dt.datetime.strptime(str(startdate), "%Y%m%d").date()
    ey, em = add_months(s.year, s.month, n_months)
    scan_start = dt.date(s.year, s.month, 1)
    scan_end   = dt.date(ey, em, 1)

    try:
        t0 = time.time()
        s2_idx = scan_s2_dir(s2_root, scan_start, scan_end)
        elapsed = time.time() - t0
        in_window = lambda d: (
            slots[0]["start"].replace("-", "") <= d < slots[-1]["end"].replace("-", "")
        )
        n_in = sum(len(v) for d, v in s2_idx.items() if in_window(d))
        _record("S2:scan", PASS if s2_idx else WARN,
                f"{len(s2_idx)} dates, {n_in} granule-dates in window  ({elapsed:.1f}s)")
        if not s2_idx:
            _record("S2:no_data", WARN, "no S2 products found — check s2_root and date range")
        return s2_idx
    except Exception as e:
        _record("S2:scan", FAIL, str(e))
        return {}


# ============================================================ [6] S1 scan
def check_s1(config: dict, slots: list) -> list:
    _section("[6] S1 directory scan")
    import datetime as dt
    from vge2_core import add_months
    from data_prep.s1_reader import scan_s1_dir

    s1_root = config["s1_root"]
    startdate = config["startdate"]
    n_months = int(config["n_months"])
    s = dt.datetime.strptime(str(startdate), "%Y%m%d").date()
    ey, em = add_months(s.year, s.month, n_months)
    scan_start = dt.date(s.year, s.month, 1)
    scan_end   = dt.date(ey, em, 1)

    try:
        t0 = time.time()
        s1_idx = scan_s1_dir(s1_root, scan_start, scan_end)
        elapsed = time.time() - t0
        in_window = lambda d: (
            slots[0]["start"].replace("-", "") <= d < slots[-1]["end"].replace("-", "")
        )
        n_in = sum(1 for d, _ in s1_idx if in_window(d))
        _record("S1:scan", PASS if s1_idx else WARN,
                f"{len(s1_idx)} acquisitions, {n_in} in window  ({elapsed:.1f}s)")
        if not s1_idx:
            _record("S1:no_data", WARN, "no S1 acquisitions found — check s1_root and date range")
        return s1_idx
    except Exception as e:
        _record("S1:scan", FAIL, str(e))
        return []


# ============================================================ [7] slot planning
def check_slots(config: dict):
    _section("[7] Dekad slot planning")
    import datetime as dt
    from vge2_core import plan_slots

    startdate = config["startdate"]
    n_months  = int(config["n_months"])
    s = dt.datetime.strptime(str(startdate), "%Y%m%d").date()
    try:
        slots = plan_slots(s.year, s.month, n_months)
        _record("plan_slots", PASS,
                f"{len(slots)} dekads  |  {slots[0]['start']} → {slots[-1]['end']}")
        return slots
    except Exception as e:
        _record("plan_slots", FAIL, str(e))
        return []


# ============================================================ [8] tile grid
def check_tiles(config: dict):
    _section("[8] AOI tile grid")
    from vge2_core import tiles_for_geometry, DEFAULT_RES_DEG
    from data_prep.run_data_pipeline import _geometry

    tile_px = int(config.get("tile_px", 512))
    try:
        geom = _geometry(config["geojson"])
        bounds = geom.bounds
        _record("AOI:parse", PASS,
                f"bounds  lon [{bounds[0]:.3f}, {bounds[2]:.3f}]  "
                f"lat [{bounds[1]:.3f}, {bounds[3]:.3f}]")
        tiles = tiles_for_geometry(geom, tile_px, DEFAULT_RES_DEG)
        area_km2 = geom.area * 111**2   # rough km²
        _record("tile_grid", PASS,
                f"{len(tiles)} tiles  |  tile_px={tile_px}  "
                f"|  AOI ≈ {area_km2:.0f} km²")
        return tiles, geom
    except Exception as e:
        _record("tile_grid", FAIL, str(e))
        return [], None


# ============================================================ [9] ERA5 API
def check_era5(config: dict, geom):
    _section("[9] ERA5 API connectivity")
    from data_prep.era5 import Era5Land
    from pathlib import Path

    cache_dir = Path(config.get("cache_dir",
                                str(Path(config["output_dir"]) / "cache")))
    if geom is None:
        _record("ERA5:api", SKIP, "no geometry — skipping")
        return None

    era5 = Era5Land(str(cache_dir / "era5"))
    bounds = geom.bounds
    sample_lat = round((bounds[1] + bounds[3]) / 2, 1)
    sample_lon = round((bounds[0] + bounds[2]) / 2, 1)
    import datetime as dt
    s = dt.datetime.strptime(str(config["startdate"]), "%Y%m%d").date()

    try:
        import numpy as np
        t0  = time.time()
        arr = era5.grid(np.array([sample_lat]), np.array([sample_lon]), s.year, s.month)
        elapsed = time.time() - t0
        _record("ERA5:api", PASS,
                f"node ({sample_lat}, {sample_lon}) — "
                f"TP={arr[0,0]:.4f} m, T2M={arr[1,0]:.1f} K  ({elapsed:.1f}s)")
        return era5
    except Exception as e:
        _record("ERA5:api", FAIL, str(e))
        return None


# ============================================================ [10] SRTM
def check_srtm(config: dict, tiles: list):
    _section("[10] SRTM connectivity")
    from data_prep.srtm import Terrain
    from pathlib import Path

    cache_dir = Path(config.get("cache_dir",
                                str(Path(config["output_dir"]) / "cache")))
    if not tiles:
        _record("SRTM:fetch", SKIP, "no tiles — skipping")
        return None

    terrain = Terrain(str(cache_dir / "srtm"))
    tile    = tiles[0]  # first tile
    try:
        t0  = time.time()
        arr = terrain.grid(tile.transform, (tile.tile_px, tile.tile_px))
        elapsed = time.time() - t0
        elev_m  = arr[0].mean()
        slope_d = arr[1].mean()
        _record("SRTM:fetch", PASS,
                f"tile {tile.tid}  elev_mean={elev_m:.0f} m  "
                f"slope_mean={slope_d:.1f}°  ({elapsed:.1f}s)")
        return terrain
    except Exception as e:
        _record("SRTM:fetch", FAIL, str(e))
        return None


# ============================================================ [11] tile stack
def check_stack(config: dict, tiles: list, slots: list,
                s2_idx: dict, s1_idx: list, era5, terrain):
    _section("[11] Tile stack assembly (1 tile, no encoder)")
    import satellite_fetcher as SDF
    from vge2_core import DEFAULT_RES_DEG

    _DEFAULT_ACTIVE = dict(S1=True, S2=True, ERA5=True, SRTM=True, DYNAMIC_WORLD=False)
    active = {**_DEFAULT_ACTIVE, **config.get("active", {})}

    if not tiles or not slots:
        _record("stack:build", SKIP, "no tiles or slots")
        return

    tile = tiles[0]
    try:
        t0  = time.time()
        A   = SDF.build_tile_stack(tile, slots, s2_idx, s1_idx, era5, terrain, active)
        elapsed = time.time() - t0
        _record("stack:build", PASS,
                f"tile {tile.tid}  shape={A.shape}  "
                f"dtype={A.dtype}  ({elapsed:.1f}s)")
        nonzero = (A != 0).sum()
        _record("stack:nonzero", PASS if nonzero > 0 else WARN,
                f"{nonzero:,} / {A.size:,} non-zero elements  "
                f"({100*nonzero/A.size:.1f}%)")
    except Exception as e:
        _record("stack:build", FAIL, str(e))


# ============================================================ [12] single tile embed (optional)
def check_one_tile(config: dict, tiles: list, slots: list,
                   s2_idx: dict, s1_idx: list, era5, terrain):
    _section("[12] Single-tile encode (optional)")
    import torch
    import satellite_fetcher as SDF
    from vge2_core import load_encoder, Embedder, aoi_mask
    from data_prep.run_data_pipeline import _geometry

    _DEFAULT_ACTIVE = dict(S1=True, S2=True, ERA5=True, SRTM=True, DYNAMIC_WORLD=False)
    active = {**_DEFAULT_ACTIVE, **config.get("active", {})}

    wp = Path(config.get("weights_path", ""))
    if not wp.exists():
        _record("one_tile:weights", SKIP, f"weights not found: {wp}")
        return

    if not tiles or not slots:
        _record("one_tile:tiles", SKIP, "no tiles or slots")
        return

    tile = tiles[0]
    geom = _geometry(config["geojson"])

    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _record("one_tile:device", PASS, str(device))

        t0 = time.time()
        encoder = load_encoder(str(wp), device, min_seq=len(slots))
        _record("one_tile:load_encoder", PASS, f"{time.time()-t0:.1f}s")

        t0 = time.time()
        A    = SDF.build_tile_stack(tile, slots, s2_idx, s1_idx, era5, terrain, active)
        lat, lon = tile.pixel_centers()
        embedder = Embedder(encoder, slots, device,
                            budget_bytes=float(config.get("attention_budget_gb", 1.0)) * 1e9)
        emb, qual = embedder.embed_tile(A, lat, lon)
        elapsed = time.time() - t0

        mask_to_aoi = bool(config.get("mask_to_aoi", True))
        if mask_to_aoi:
            mask = aoi_mask(geom, tile).ravel()
            emb[~mask] = float("nan")

        import numpy as np
        valid = np.isfinite(emb).all(1)
        _record("one_tile:encode", PASS,
                f"emb {emb.shape}  valid {valid.mean():.0%}  ({elapsed:.1f}s)")
    except Exception as e:
        _record("one_tile:encode", FAIL, str(e))


# ============================================================ summary
def _summary():
    print(f"\n{'=' * 60}")
    print("  DRY-RUN SUMMARY")
    print(f"{'=' * 60}")
    n_pass = sum(1 for _, s, _ in _results if s == PASS)
    n_fail = sum(1 for _, s, _ in _results if s == FAIL)
    n_warn = sum(1 for _, s, _ in _results if s == WARN)
    n_skip = sum(1 for _, s, _ in _results if s == SKIP)
    print(f"  PASS: {n_pass}   FAIL: {n_fail}   WARN: {n_warn}   SKIP: {n_skip}")
    if n_fail:
        print("\n  FAILED checks:")
        for name, status, detail in _results:
            if status == FAIL:
                print(f"    ✗ {name}  —  {detail[:120]}")
    if n_warn:
        print("\n  Warnings:")
        for name, status, detail in _results:
            if status == WARN:
                print(f"    ! {name}  —  {detail[:120]}")
    print(f"{'=' * 60}")
    return n_fail == 0


# ============================================================ main
def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]

    # Parse args
    run_one_tile = "--one-tile" in argv
    argv = [a for a in argv if a != "--one-tile"]

    config_path = Path(argv[0]) if argv else Path("config_nandyal.json")
    if not config_path.exists():
        print(f"ERROR: config not found: {config_path}", file=sys.stderr)
        sys.exit(1)

    with open(config_path) as f:
        config = json.load(f)
        # Strip _comment keys (not valid pipeline keys)
        config = {k: v for k, v in config.items() if not k.startswith("_")}
        if isinstance(config.get("geojson"), dict):
            config["geojson"] = {k: v for k, v in config["geojson"].items()
                                 if not k.startswith("_")}

    print("=" * 60)
    print("  Embeddings-SDP  —  DRY RUN")
    print("=" * 60)
    print(f"  Config  : {config_path.resolve()}")
    print(f"  s1_root : {config.get('s1_root')}")
    print(f"  s2_root : {config.get('s2_root')}")
    print(f"  period  : {config.get('startdate')} + {config.get('n_months')} months")
    print(f"  one-tile: {run_one_tile}")
    print("=" * 60)

    check_core_imports()
    mods_ok = check_pipeline_imports()
    if not mods_ok:
        print("\nERROR: pipeline module import(s) failed — fix before continuing.\n")
        _summary()
        sys.exit(1)

    check_config(config)
    check_weights(config)

    slots        = check_slots(config)
    tiles, geom  = check_tiles(config)
    s2_idx       = check_s2(config, slots)
    s1_idx       = check_s1(config, slots)
    era5         = check_era5(config, geom)
    terrain      = check_srtm(config, tiles)
    check_stack(config, tiles, slots, s2_idx, s1_idx, era5, terrain)

    if run_one_tile:
        check_one_tile(config, tiles, slots, s2_idx, s1_idx, era5, terrain)
    else:
        _record("one_tile:encode", SKIP, "pass --one-tile to enable")

    ok = _summary()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

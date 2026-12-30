#!/usr/bin/env python3
"""
run_embeddings_pipeline.py
==========================
Main entry point — runs the Embeddings-SDP pipeline for one or more areas
defined under "folder_paths" in a JSON config file.

Usage
-----
    python run_embeddings_pipeline.py                           # uses configs/embeddings.json
    python run_embeddings_pipeline.py configs/nandyal_embeddings.json  # named config
    python run_embeddings_pipeline.py configs/embeddings.json --plan   # dry-run: show drive routing

How it works
------------
1.  Reads configs/embeddings.json (or the path you pass).
2.  Merges "base_config" with each entry in "folder_paths" (job-level keys
    override base-level keys).
3.  Runs all jobs in parallel (up to "parallel_jobs" at a time).
4.  For each job:
      a. data_prep.run_data_pipeline.prepare_sources()
         — scans S1/S2, initialises ERA5/SRTM fetchers
      b. embeddings_pipeline.generate_embeddings()
         — per-tile stack assembly + VGE-2 encoder + GeoTIFF output
5.  OOM errors and timeouts are caught per-job; other jobs continue.
6.  All output is written to local disk only (no S3).

Output layout (per job)
-----------------------
    <output_dir>/
        embeddings/           ← *_emb.tif  (128-band int16)
        embeddings_quality/   ← *_q.tif    (3-band uint8)
        embeddings.vrt        ← GDAL VRT mosaic
        quality.vrt
        logs/                 ← per-job log copied here at end

Config keys
-----------
Top-level:
    parallel_jobs        (int, default 1)    : Jobs running concurrently.
    job_timeout_seconds  (int, default 7200) : Per-job wall-clock timeout.
    drives               (list[str])         : [drive1_root, drive2_root] for dual-drive routing.
    min_free_gb          (float, default 30) : Minimum free GB on Drive 1 before falling back to Drive 2.

base_config (shared by all jobs; job-level keys override):
    weights_path         (str, REQUIRED)
    cache_dir            (str, optional)  : ERA5/SRTM cache.
    tile_px              (int, default 512)
    workers              (int, default 2) : Tile-prep threads.
    attention_budget_gb  (float, default 1.0)
    mask_to_aoi          (bool, default true)
    oom_wait_max_seconds (float, default 300)
    active               (dict) : Per-modality on/off switches.

folder_paths (list of job dicts):
    name         (str, optional)  : Human-readable label for logs.
    s1_root      (str, REQUIRED)
    s2_root      (str, REQUIRED)
    startdate    (int, REQUIRED)  : YYYYMMDD
    n_months     (int, REQUIRED)  : 1–12
    output_dir   (str, REQUIRED)  : Absolute path (drive prefix is stripped automatically
                                    when dual-drive routing is active).
    geojson      (str/dict)       : File path, JSON string, or inline dict.
    # any base_config key can be overridden here per-job
"""
from __future__ import annotations

import concurrent.futures
import datetime as _dt
import json
import logging
import os
import sys
import time
from pathlib import Path

# Ensure the package root is on sys.path when invoked directly
sys.path.insert(0, str(Path(__file__).resolve().parent))

REQUIRED_JOB_KEYS = ("s1_root", "s2_root", "startdate", "n_months", "output_dir",
                     "weights_path", "geojson")


# ============================================================ logger
def _ist_now() -> str:
    """Current time in IST (UTC+5:30) as YYYYMMDD_HHMMSS."""
    ist = _dt.timezone(_dt.timedelta(hours=5, minutes=30))
    return _dt.datetime.now(ist).strftime("%Y%m%d_%H%M%S")


def setup_logger(log_dir: Path, name: str = "embeddings") -> tuple:
    """
    Create <log_dir>/ and configure a logger that writes to both a file and
    the console.  Returns (logger, log_file_path).
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"embeddings_{_ist_now()}IST.log"
    logger   = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(sh)
    logger.info(f"Log file: {log_file}")
    return logger, log_file


# ============================================================ config helpers
def _load_shapefile(path: Path, column: str | None, value: str | None) -> dict:
    """Read a shapefile/GPKG, optionally filter by column=value, return GeoJSON Feature."""
    import geopandas as gpd
    from shapely.geometry import mapping

    gdf = gpd.read_file(str(path)).to_crs("EPSG:4326")
    if column and value:
        mask = gdf[column].astype(str).str.strip().str.lower() == str(value).strip().lower()
        gdf = gdf[mask]
        if gdf.empty:
            avail = sorted(gpd.read_file(str(path))[column].dropna().unique().tolist())
            raise ValueError(
                f"No features with {column}={value!r} in {path}. "
                f"Available values: {avail}"
            )
    geom = gdf.geometry.union_all() if hasattr(gdf.geometry, "union_all") else gdf.geometry.unary_union
    return {"type": "Feature", "geometry": mapping(geom), "properties": {}}


def _load_geojson(value, shp_column: str | None = None, shp_value: str | None = None,
                  router=None):
    """
    Accept a GeoJSON dict, JSON string, file path (.json/.geojson), or shapefile (.shp/.gpkg).

    When *router* is provided and the path does not exist as-is, both drives are
    searched in priority order (Drive 1 first) before raising an error.
    """
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        p = Path(value)
        # Resolve through drive router if file is not found at the given path
        if not p.exists() and router is not None:
            p = router.resolve_config_file(value)
        if p.exists():
            if p.suffix.lower() in (".shp", ".gpkg"):
                return _load_shapefile(p, shp_column, shp_value)
            with open(p) as f:
                return json.load(f)
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            raise ValueError(
                f"geojson: not a valid JSON string or existing file path: {value!r}"
            )
    raise TypeError(f"geojson must be dict, JSON string, or file path; got {type(value)}")


def _build_job_config(base: dict, job: dict, router=None, min_free_gb: float = 0.0) -> dict:
    """
    Merge base_config with one folder_paths entry.
    Job-level keys override base-level keys.
    Injects _drive_router and _min_free_gb for use by embeddings_pipeline.
    """
    cfg = dict(base)
    cfg.update(job)
    cfg["geojson"] = _load_geojson(
        cfg["geojson"],
        shp_column=cfg.get("shp_column"),
        shp_value=cfg.get("shp_value"),
        router=router,
    )
    # Resolve input data directories across both drives.
    # Uses resolve_data_dir() so that an empty directory on Drive 1 is skipped
    # and Drive 2 is checked instead.
    if router is not None:
        for key in ("s1_root", "s2_root"):
            if key in cfg:
                original = cfg[key]
                resolved = str(router.resolve_data_dir(cfg[key]))
                cfg[key] = resolved
                if resolved != original:
                    import logging as _logging
                    _logging.getLogger("embeddings").info(
                        f"  [{key}] resolved: {original} → {resolved}"
                    )
    cfg["_drive_router"] = router
    cfg["_min_free_gb"]  = min_free_gb
    return cfg


# ============================================================ per-job execution
def process_job(cfg: dict, logger: logging.Logger) -> Path:
    """
    Run the full pipeline for one job (called in a worker thread).

    Raises on failure so the caller can distinguish success from error.
    """
    name = cfg.get("name", cfg.get("output_dir", "?"))
    t0   = time.time()

    # ---- resolve output_dir to the correct drive ----
    router = cfg.get("_drive_router")
    if router is not None:
        resolved = router.resolve_output_dir(cfg["output_dir"])
        if str(resolved) != cfg["output_dir"]:
            logger.info(f"[{name}]   output_dir (resolved) : {resolved}")
        cfg = dict(cfg)   # shallow copy so we don't mutate the shared dict
        cfg["output_dir"] = str(resolved)

    logger.info(f"[{name}] ── START ──────────────────────────────")
    logger.info(f"[{name}]   s1_root    : {cfg['s1_root']}")
    logger.info(f"[{name}]   s2_root    : {cfg['s2_root']}")
    logger.info(f"[{name}]   startdate  : {cfg['startdate']}")
    logger.info(f"[{name}]   n_months   : {cfg['n_months']}")
    logger.info(f"[{name}]   output_dir : {cfg['output_dir']}")
    logger.info(f"[{name}]   weights    : {cfg['weights_path']}")

    try:
        import torch
        from vge2_core import load_encoder
        from data_prep.run_data_pipeline import prepare_sources
        from embeddings_pipeline import generate_embeddings

        # ---- prepare data sources (scan + ERA5/SRTM init) ----
        logger.info(f"[{name}] Preparing data sources …")
        sources = prepare_sources(cfg)
        n_slots = len(sources["slots"])
        n_tiles = len(sources["tiles"])
        logger.info(
            f"[{name}] {n_slots} dekad slots, {n_tiles} tiles, "
            f"S2={len(sources['s2_idx'])} dates, S1={len(sources['s1_idx'])} acqs"
        )

        # ---- load encoder ----
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"[{name}] Loading encoder on {device} …")
        encoder = load_encoder(str(cfg["weights_path"]), device, min_seq=n_slots)
        n_par   = sum(p.numel() for p in encoder.parameters())
        logger.info(f"[{name}] Encoder: {n_par:,} params, device={device}")

        # ---- generate embeddings ----
        logger.info(f"[{name}] Generating embeddings …")
        chips_dir = generate_embeddings(encoder, device, cfg, sources)

        elapsed = time.time() - t0
        logger.info(
            f"[{name}] ── SUCCESS  ({elapsed:.0f}s) ─────────────────"
        )
        logger.info(f"[{name}]   Tiles at: {chips_dir}")
        return chips_dir

    except RuntimeError as exc:
        elapsed = time.time() - t0
        msg = str(exc)
        if "out of memory" in msg.lower() or "cuda out of memory" in msg.lower():
            logger.error(
                f"[{name}] FAILED — GPU out of memory after {elapsed:.0f}s\n"
                f"           {exc}\n"
                "           Tip: reduce 'workers', 'tile_px', or 'attention_budget_gb'"
            )
        else:
            logger.error(
                f"[{name}] FAILED after {elapsed:.0f}s: {exc}", exc_info=True
            )
        raise

    except Exception as exc:
        elapsed = time.time() - t0
        logger.error(f"[{name}] FAILED after {elapsed:.0f}s: {exc}", exc_info=True)
        raise


# ============================================================ main
def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]

    import argparse
    parser = argparse.ArgumentParser(description="Embeddings-SDP pipeline")
    parser.add_argument("config", nargs="?", default="configs/embeddings.json",
                        help="Path to JSON config (default: configs/embeddings.json)")
    parser.add_argument("--district", metavar="NAME",
                        help="Run only the district whose 'name' matches NAME (case-insensitive). "
                             "Example: --district Nandyal")
    parser.add_argument("--plan", action="store_true",
                        help="Show what would go to each drive without writing any files.")
    args = parser.parse_args(argv)

    # ---- load config ----
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"ERROR: config file not found: {config_path}", file=sys.stderr)
        sys.exit(1)

    with open(config_path) as f:
        top = json.load(f)

    base_config   = top.get("base_config", {})
    folder_paths  = top.get("folder_paths", [])
    parallel_jobs = int(top.get("parallel_jobs", 1))
    job_timeout   = int(top.get("job_timeout_seconds", 7200))
    drives_cfg    = top.get("drives", [])
    min_free_gb   = float(top.get("min_free_gb", 30.0))

    if not folder_paths:
        print("ERROR: 'folder_paths' list is empty in config", file=sys.stderr)
        sys.exit(1)

    # ---- dual-drive router (optional) ----
    router = None
    if drives_cfg:
        from drive_router import DriveRouter
        router = DriveRouter(drives_cfg, min_free_gb)
        router.validate_mounts()   # hard stop — clear error if either drive is absent

    # ---- skip disabled entries ("enabled": false) ----
    folder_paths = [j for j in folder_paths if j.get("enabled", True)]
    if not folder_paths:
        print("ERROR: all entries in 'folder_paths' have \"enabled\": false", file=sys.stderr)
        sys.exit(1)

    # ---- optional single-district filter ----
    if args.district:
        folder_paths = [j for j in folder_paths
                        if j.get("name", "").lower() == args.district.lower()]
        if not folder_paths:
            print(f"ERROR: no district named '{args.district}' found in config. "
                  f"Available: {[j.get('name') for j in top.get('folder_paths', [])]}",
                  file=sys.stderr)
            sys.exit(1)
        print(f"  [filter] Running district: {args.district}")

    # ---- set up logging ----
    log_root = Path(base_config.get("log_dir", "logs"))
    logger, log_file = setup_logger(log_root)

    logger.info("=" * 70)
    logger.info("Embeddings-SDP Pipeline")
    logger.info("=" * 70)
    logger.info(f"Config file   : {config_path.resolve()}")
    logger.info(f"Jobs          : {len(folder_paths)}")
    logger.info(f"Parallel jobs : {parallel_jobs}")
    logger.info(f"Job timeout   : {job_timeout}s")
    logger.info(f"Weights       : {base_config.get('weights_path', '(per-job)')}")
    logger.info(f"Log root      : {log_root.resolve()}")
    if router is not None:
        for idx, d in enumerate(router.drives, start=1):
            logger.info(f"Drive {idx}        : {d}  ({router.free_gb(d):.1f} GB free)")
        logger.info(f"Min free GB   : {min_free_gb}")
    logger.info("=" * 70)

    # ---- build and validate per-job configs ----
    job_configs = []
    for idx, job in enumerate(folder_paths):
        cfg  = _build_job_config(base_config, job, router=router, min_free_gb=min_free_gb)
        name = cfg.get("name", f"job_{idx}")
        missing = [k for k in REQUIRED_JOB_KEYS if k not in cfg]
        if missing:
            logger.error(
                f"Job '{name}' is missing required keys: {missing}  — SKIPPED"
            )
            continue
        # Verify weights file exists before queueing the job
        if not Path(cfg["weights_path"]).exists():
            logger.error(
                f"Job '{name}': weights_path not found: {cfg['weights_path']}  — SKIPPED"
            )
            continue
        job_configs.append(cfg)

    if not job_configs:
        logger.error("No valid jobs to run. Exiting.")
        sys.exit(1)

    logger.info(f"Valid jobs queued: {len(job_configs)}")

    # ---- --plan mode: show routing without writing anything ----
    if args.plan:
        logger.info("── PLAN MODE (no files will be written) ──────────────")
        if router is None:
            logger.info("  Dual-drive routing is NOT configured ('drives' key absent).")
            logger.info("  Each job will write to its output_dir as specified.")
            for cfg in job_configs:
                logger.info(f"  Job '{cfg.get('name','?')}' → {cfg['output_dir']}")
        else:
            logger.info(f"  Drive 1: {router.drives[0]}  ({router.free_gb(router.drives[0]):.1f} GB free)")
            logger.info(f"  Drive 2: {router.drives[1]}  ({router.free_gb(router.drives[1]):.1f} GB free)")
            logger.info(f"  Minimum free GB threshold: {min_free_gb}")
            logger.info("")
            for cfg in job_configs:
                # Resolve output dir so we can count existing tiles
                try:
                    resolved = router.resolve_output_dir(cfg["output_dir"])
                    chips_dir = resolved / "embeddings"
                    # We don't have tiles here (sources not prepared) so just show paths
                    plan_lines = [
                        f"  Job: {cfg.get('name','?')}",
                        f"    output_dir (config) : {cfg['output_dir']}",
                        f"    output_dir (resolved): {resolved}",
                        f"    relative path        : {router._rel_path(cfg['output_dir'])}",
                    ]
                    # Check both drives for existing work
                    for didx, drive in enumerate(router.drives, start=1):
                        rel = router._rel_path(cfg["output_dir"])
                        c   = drive / rel / "embeddings"
                        n   = len(list(c.glob("*_emb.tif"))) if c.is_dir() else 0
                        plan_lines.append(f"    Drive {didx}: {c}  ({n} tiles found)")
                    for line in plan_lines:
                        logger.info(line)
                    logger.info("")
                except Exception as exc:
                    logger.warning(f"  Job '{cfg.get('name','?')}': could not resolve — {exc}")
        logger.info("── END OF PLAN ────────────────────────────────────────")
        sys.exit(0)

    # ---- run jobs ────────────────────────────────────────────────────────
    failed: list[str] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=parallel_jobs) as pool:
        # Submit all jobs
        future_to_cfg: dict[concurrent.futures.Future, dict] = {
            pool.submit(process_job, cfg, logger): cfg
            for cfg in job_configs
        }

        # Track submission time for per-job timeout
        submit_time = {fut: time.time() for fut in future_to_cfg}

        # Poll loop — check for completions and enforce per-job timeout
        pending = set(future_to_cfg.keys())
        while pending:
            # Wait up to 30s for the next completion (non-blocking check)
            done, pending = concurrent.futures.wait(
                pending, timeout=30,
                return_when=concurrent.futures.FIRST_COMPLETED,
            )

            # Process completed futures
            for fut in done:
                cfg  = future_to_cfg[fut]
                name = cfg.get("name", cfg.get("output_dir", "?"))
                try:
                    fut.result()          # re-raises any exception from the thread
                    logger.info(f"[{name}] SUCCESS")
                except RuntimeError as exc:
                    msg = str(exc)
                    if "out of memory" in msg.lower():
                        logger.error(f"[{name}] FAILED — OOM: {msg}")
                    else:
                        logger.error(f"[{name}] FAILED: {msg}")
                    failed.append(name)
                except Exception as exc:
                    logger.error(f"[{name}] FAILED: {exc}")
                    failed.append(name)

            # Check per-job timeout for still-running futures
            now = time.time()
            timed_out = set()
            for fut in list(pending):
                elapsed = now - submit_time[fut]
                if elapsed > job_timeout:
                    cfg  = future_to_cfg[fut]
                    name = cfg.get("name", cfg.get("output_dir", "?"))
                    logger.error(
                        f"[{name}] TIMED OUT after {elapsed:.0f}s "
                        f"(limit={job_timeout}s) — moving on"
                    )
                    failed.append(name)
                    timed_out.add(fut)
                    fut.cancel()   # no-op if already running, but marks it

            pending -= timed_out

    # ---- summary ────────────────────────────────────────────────────────
    ok = len(job_configs) - len(failed)
    logger.info("=" * 70)
    logger.info(f"Finished: {ok}/{len(job_configs)} job(s) successful")
    if failed:
        logger.error(f"Failed  : {failed}")
    logger.info("=" * 70)

    sys.exit(0 if not failed else 1)


if __name__ == "__main__":
    main()

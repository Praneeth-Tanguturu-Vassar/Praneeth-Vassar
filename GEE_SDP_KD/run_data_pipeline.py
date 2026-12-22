#!/usr/bin/env python3
"""
run_pipeline.py — Parallel SDP preparation + GEE extraction pipeline.

Instead of running two separate sequential steps:
    Step 1: python data_prep/prepare_sdp_geotiff.py  (creates SDP shards)
    Step 2: python gee_extract.py                     (creates GEE shards)

This script runs BOTH simultaneously:
    - prepare_sdp_geotiff.py runs as a subprocess, writing SDP shards one-by-one
    - As each SDP shard appears, GEE extraction is IMMEDIATELY queued
    - GEE workers run in parallel threads alongside SDP preparation
    - Folders stay the same: sdp_shards/ and gee_shards/ as configured

Usage:
    python run_pipeline.py --config configs/kd_sdp.yaml
    python run_pipeline.py --config configs/kd_sdp.yaml --gee-workers 8
    python run_pipeline.py --config configs/kd_sdp.yaml --dry-run
"""

import argparse
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import yaml

from gee.extract import ExtractConfig, extract_tile, init_ee


# =============================================================================
# ARGS
# =============================================================================
ap = argparse.ArgumentParser(description="Parallel SDP + GEE pipeline")
ap.add_argument("--config",      default="configs/kd_sdp.yaml",
                help="Path to YAML config (default: configs/kd_sdp.yaml)")
ap.add_argument("--gee-workers", type=int, default=None,
                help="Number of parallel GEE extraction threads "
                     "(default: gee.workers from config)")
ap.add_argument("--dry-run",     action="store_true",
                help="Pass --dry-run to SDP preparation (no NPZ written)")
ap.add_argument("--poll-sec",    type=float, default=5.0,
                help="Seconds between SDP shard directory scans (default: 5)")
ap.add_argument("--max-shards",  type=int,   default=None,
                help="Max SDP shards to build, e.g. 300 (passed to prepare_sdp_geotiff.py)")
ap.add_argument("--sdp-workers", type=int,   default=None,
                help="Parallel SDP tile-processing workers (default: 4, passed to prepare_sdp_geotiff.py). "
                     "Increase to 16 on multi-core machines with I/O-bound GeoTIFF reads.")
args = ap.parse_args()

# =============================================================================
# LOAD CONFIG
# =============================================================================
cfg_path = Path(args.config)
if not cfg_path.exists():
    sys.exit(f"[Pipeline] ERROR: config not found: {args.config}")

with open(cfg_path) as f:
    C = yaml.safe_load(f)

sdp_cfg  = C["sdp"]
gee_cfg  = C["gee"]

sdp_dir  = Path(sdp_cfg.get("out_dir", "data/npz_shards"))
gee_dir  = Path(gee_cfg.get("out_dir", "data/npz_shards"))
n_workers = args.gee_workers or gee_cfg.get("workers", 4)
default_year = gee_cfg.get("crop_years", [2025])[0]

sdp_dir.mkdir(parents=True, exist_ok=True)
gee_dir.mkdir(parents=True, exist_ok=True)

print("\n" + "=" * 70)
print("[Pipeline] PARALLEL SDP + GEE EXTRACTION")
print("=" * 70)
print(f"  Config        : {args.config}")
print(f"  SDP shard dir : {sdp_dir}")
print(f"  GEE shard dir : {gee_dir}")
print(f"  GEE workers   : {n_workers}")
print(f"  Poll interval : {args.poll_sec}s")
print(f"  Dry run       : {args.dry_run}")
print()

# =============================================================================
# BUILD ExtractConfig (same as gee_extract.py SECTION 4)
# =============================================================================
print("[Pipeline] Building ExtractConfig ...")
extract_cfg = ExtractConfig(
    out_dir           = str(gee_dir),
    gee_project       = gee_cfg["project"],
    crop_years        = gee_cfg.get("crop_years",        [2025]),
    start_month       = gee_cfg.get("start_month",       6),
    n_months          = gee_cfg.get("n_months",          12),
    passes_per_month  = gee_cfg.get("passes_per_month",  3),
    cs_threshold      = gee_cfg.get("cs_threshold",      0.6),
    s1_window_days    = gee_cfg.get("s1_window_days",    5),
    dw_window_days    = gee_cfg.get("dw_window_days",    5),
    s1_fallback_dates = gee_cfg.get("s1_fallback_dates", True),
    dedupe_same_day   = gee_cfg.get("dedupe_same_day",   True),
    tile_deg          = gee_cfg.get("tile_deg",          0.06),
    n_tiles           = gee_cfg.get("n_tiles",           100),
    points_per_tile   = gee_cfg.get("points_per_tile",   64),
    workers           = n_workers,
    seed              = gee_cfg.get("seed",              42),
    scale             = gee_cfg.get("scale",             10.0),
    tile_scale        = gee_cfg.get("tile_scale",        4),
    with_worldcereal  = gee_cfg.get("with_worldcereal",  False),
    same_points_across_years = gee_cfg.get("same_points_across_years", True),
    compositing       = gee_cfg.get("compositing",       "dekad"),
    era5_bilinear     = gee_cfg.get("era5_bilinear",     True),
    srtm_bilinear     = gee_cfg.get("srtm_bilinear",     True),
)

# =============================================================================
# INIT GEE
# =============================================================================
print("[Pipeline] Initializing Google Earth Engine ...")
init_ee(extract_cfg.gee_project)
print("[Pipeline] GEE initialized ✓\n")

# =============================================================================
# PER-SHARD GEE EXTRACTION FUNCTION
# =============================================================================
_BBOX_PAD = 0.001   # ~100 m padding

def _extract_one(sdp_path: Path) -> str:
    """
    Extract GEE time series for one SDP shard.
    Mirrors the logic in gee_extract.py:_shard_to_gee().
    Returns a status string: 'skipped', 'done', 'empty', or 'error:...'
    """
    rel_path = sdp_path.relative_to(sdp_dir)
    # New district structure: npz_shards/{district}/sdp_shards/{tile}.npz
    #                     →   npz_shards/{district}/gee_shards/{tile}.npz
    _parts = rel_path.parts
    if len(_parts) >= 2 and _parts[-2] == "sdp_shards":
        _gee_base = sdp_dir / _parts[0] / "gee_shards"
    else:
        _gee_base = gee_dir
    out_path = _gee_base / rel_path.name

    # Integrity-checked skip
    if out_path.exists():
        try:
            z = np.load(out_path, allow_pickle=False)
            _ = z["x"]; _ = z["latlon"]
            return "skipped"
        except Exception:
            try:
                out_path.unlink()
            except OSError:
                pass

    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load SDP shard — access arrays inside try because NpzFile loads lazily;
    # z["latlon"] can raise BadZipFile even when np.load() itself succeeds
    # (happens when the shard was partially written e.g. during "too many open files").
    try:
        z        = np.load(sdp_path, allow_pickle=False)
        if "latlon" not in z:
            return "error:no_latlon"
        latlon   = z["latlon"]
        district = str(z["district"]) if "district" in z else ""
        year     = int(z["crop_year"]) if "crop_year" in z else default_year
    except Exception as e:
        return f"error:load:{e}"

    points = [{"lat": float(ll[0]), "lon": float(ll[1])} for ll in latlon]
    lats, lons = latlon[:, 0], latlon[:, 1]
    bbox = (
        float(lons.min()) - _BBOX_PAD,
        float(lats.min()) - _BBOX_PAD,
        float(lons.max()) + _BBOX_PAD,
        float(lats.max()) + _BBOX_PAD,
    )

    tile_stem = rel_path.stem   # e.g. "T43PGS__r0012_c0023"

    from dataclasses import replace as _dc_replace
    _call_cfg = _dc_replace(extract_cfg, out_dir=str(_gee_base))

    try:
        result = extract_tile(
            tile_id  = tile_stem,
            bbox     = bbox,
            year     = year,
            cfg      = _call_cfg,
            points   = points,
            district = district,
        )
        return "done" if (result and Path(result).exists()) else "empty"
    except Exception as e:
        return f"error:{e}"


# =============================================================================
# WATCHER THREAD — polls SDP dir and enqueues new shards
# =============================================================================
_work_queue  = queue.Queue()
_stop_event  = threading.Event()
_seen_shards = set()
_seen_lock   = threading.Lock()

def _scan_sdp_shards() -> set:
    """Return the set of SDP shard paths under npz_shards/*/sdp_shards/*.npz."""
    found = set(sdp_dir.glob("*/sdp_shards/**/*.npz"))
    if not found:
        # Legacy flat fallback
        found = set(sdp_dir.rglob("*.npz"))
    return found


def _watcher():
    """Poll sdp_dir every poll_sec seconds; enqueue newly appeared .npz files."""
    while not _stop_event.is_set():
        with _seen_lock:
            current = _scan_sdp_shards()
            new = sorted(current - _seen_shards)
            for p in new:
                _work_queue.put(p)
                _seen_shards.add(p)
            if new:
                print(f"  [Watcher] +{len(new)} new SDP shard(s) queued "
                      f"(queue depth: {_work_queue.qsize()})", flush=True)
        time.sleep(args.poll_sec)

    # Final scan after SDP subprocess finishes
    with _seen_lock:
        current = _scan_sdp_shards()
        new = sorted(current - _seen_shards)
        for p in new:
            _work_queue.put(p)
            _seen_shards.add(p)
        if new:
            print(f"  [Watcher] Final scan: +{len(new)} shard(s) queued", flush=True)
    print("  [Watcher] Done.", flush=True)


# =============================================================================
# GEE WORKER THREADS — drain the queue
# =============================================================================
_counters = {"done": 0, "skipped": 0, "empty": 0, "error": 0}
_counter_lock = threading.Lock()

def _gee_worker(worker_id: int):
    while True:
        try:
            sdp_path = _work_queue.get(timeout=10)
        except queue.Empty:
            if _stop_event.is_set() and _work_queue.empty():
                break
            continue

        try:
            status = _extract_one(sdp_path)
        except Exception as e:
            status = f"error:uncaught:{e}"

        with _counter_lock:
            key = "error" if status.startswith("error") else status
            _counters[key] = _counters.get(key, 0) + 1

        icon = {"done": "✓", "skipped": "–", "empty": "·"}.get(
            status.split(":")[0], "✗")
        print(f"  [GEE w{worker_id}] {icon} {sdp_path.name}  ({status})", flush=True)
        _work_queue.task_done()

    print(f"  [GEE w{worker_id}] Worker exiting.", flush=True)


# =============================================================================
# START WATCHER + GEE WORKERS
# =============================================================================
print("[Pipeline] Starting watcher and GEE workers ...")

watcher_thread = threading.Thread(target=_watcher, name="Watcher", daemon=True)
watcher_thread.start()

gee_threads = []
for wid in range(n_workers):
    t = threading.Thread(target=_gee_worker, args=(wid,), name=f"GEE-{wid}", daemon=True)
    t.start()
    gee_threads.append(t)

print(f"[Pipeline] {n_workers} GEE worker thread(s) started.")
print("[Pipeline] Watching for SDP shards ...\n")

# =============================================================================
# RUN SDP PREPARATION AS SUBPROCESS
# =============================================================================
sdp_cmd = [
    sys.executable, "-u",
    "data_prep/prepare_sdp_geotiff.py",
    "--config", str(cfg_path),
]
if args.dry_run:
    sdp_cmd.append("--dry-run")
if args.max_shards is not None:
    sdp_cmd += ["--max-shards", str(args.max_shards)]
if args.sdp_workers is not None:
    sdp_cmd += ["--workers", str(args.sdp_workers)]

print("[Pipeline] Starting SDP preparation:")
print(f"  {' '.join(sdp_cmd)}\n")

t_start = time.time()
proc = subprocess.run(sdp_cmd)   # blocks until prepare_sdp_geotiff.py finishes

elapsed_sdp = time.time() - t_start
print(f"\n[Pipeline] SDP preparation finished in {elapsed_sdp/60:.1f} min "
      f"(exit code: {proc.returncode})")

# =============================================================================
# WAIT FOR GEE QUEUE TO DRAIN
# =============================================================================
print("[Pipeline] Waiting for remaining GEE extractions to finish ...")

# Signal watcher to do a final scan then stop
_stop_event.set()
watcher_thread.join(timeout=15)

# Wait until all queued work is done
_work_queue.join()

for t in gee_threads:
    t.join(timeout=30)

# =============================================================================
# RETRY PASS — re-extract any GEE shards with NaN in ERA5 or SRTM
# =============================================================================
# ERA5 (bands 12-13) and SRTM (bands 14-15) must be fully valid in GEE shards.
# SRTM is static so GEE always has it. ERA5 from ECMWF/ERA5_LAND/MONTHLY_AGGR
# is a complete archive; NaN means the GEE extraction failed transiently.
# We delete the corrupted shard and re-run extract_tile synchronously.

ERA5_BANDS  = slice(12, 14)   # TP, T2M
SRTM_BANDS  = slice(14, 16)   # ELEV, SLOPE


def _gee_shard_needs_retry(gee_path: Path) -> str:
    """
    Return '' if the shard is healthy, or a reason string if it needs retry.
    Checks ERA5 (bands 12-13) and SRTM (14-15) for any NaN.
    """
    try:
        z    = np.load(gee_path, allow_pickle=False)
        x    = z["x"]                                   # (N, T, 17)
        if not np.isfinite(x[:, :, ERA5_BANDS]).all():
            return "era5_nan"
        if not np.isfinite(x[:, :, SRTM_BANDS]).all():
            return "srtm_nan"
        return ""
    except Exception as e:
        return f"load_error:{e}"


print("\n[Pipeline] Scanning GEE shards for ERA5/SRTM failures ...")
all_gee = sorted(gee_dir.glob("*/gee_shards/**/*.npz")) or sorted(gee_dir.rglob("*.npz"))
needs_retry = [(p, _gee_shard_needs_retry(p)) for p in all_gee]
needs_retry = [(p, reason) for p, reason in needs_retry if reason]

print(f"[Pipeline] {len(needs_retry)}/{len(all_gee)} GEE shard(s) need retry "
      f"({'none' if not needs_retry else ', '.join(set(r for _, r in needs_retry))}).")

retry_done = retry_fail = 0
for gee_path, reason in needs_retry:
    rel   = gee_path.relative_to(gee_dir)
    # gee path: {district}/gee_shards/{tile}.npz → sdp: {district}/sdp_shards/{tile}.npz
    _rparts = rel.parts
    if len(_rparts) >= 2 and _rparts[-2] == "gee_shards":
        sdp_path = sdp_dir / _rparts[0] / "sdp_shards" / rel.name
    else:
        sdp_path = sdp_dir / rel
    if not sdp_path.exists():
        print(f"  [Retry] ✗ {gee_path.name}  no SDP shard — skipped")
        retry_fail += 1
        continue

    # Delete the bad shard so _extract_one doesn't skip it
    try:
        gee_path.unlink()
    except OSError as e:
        print(f"  [Retry] ✗ {gee_path.name}  cannot delete ({e}) — skipped")
        retry_fail += 1
        continue

    status = _extract_one(sdp_path)
    if status == "done":
        # Verify the retry actually fixed the bands
        verify_reason = _gee_shard_needs_retry(gee_path)
        if verify_reason:
            print(f"  [Retry] ✗ {gee_path.name}  still bad after retry ({verify_reason})")
            retry_fail += 1
        else:
            print(f"  [Retry] ✓ {gee_path.name}  fixed  (was: {reason})")
            retry_done += 1
    else:
        print(f"  [Retry] ✗ {gee_path.name}  extract failed ({status})")
        retry_fail += 1

if needs_retry:
    print(f"[Pipeline] Retry results: {retry_done} fixed, {retry_fail} still failed.")

elapsed_total = time.time() - t_start

# =============================================================================
# SUMMARY
# =============================================================================
print("\n" + "=" * 70)
print("[Pipeline] DONE")
print("=" * 70)
print(f"  Total time     : {elapsed_total/60:.1f} min")
print(f"  SDP shard dir  : {sdp_dir}")
print(f"  GEE shard dir  : {gee_dir}")
sdp_count = len(list(sdp_dir.glob("*/sdp_shards/**/*.npz")) or list(sdp_dir.rglob("*.npz")))
gee_count = len(list(gee_dir.glob("*/gee_shards/**/*.npz")) or list(gee_dir.rglob("*.npz")))
print(f"  SDP shards     : {sdp_count}")
print(f"  GEE shards     : {gee_count}")
print(f"  GEE done       : {_counters['done']}")
print(f"  GEE skipped    : {_counters['skipped']}")
print(f"  GEE empty      : {_counters['empty']}")
print(f"  GEE errors     : {_counters['error']}")
if needs_retry:
    print(f"  ERA5/SRTM retry: {retry_done} fixed, {retry_fail} still failed")
print()
print("  Next step:")
print(f"  python kd_train.py --config {args.config}")
print("=" * 70)

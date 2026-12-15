#!/usr/bin/env python3
"""
run_pipeline.py
===============
Combined pipeline — Embeddings Generation → Crop Classification.
All data stays local (no S3, no cloud uploads).

For each job defined in the config:

  Phase 1 — Embeddings Generation
    Scans S1/S2, downloads ERA5/SRTM, runs the VGE-2 encoder, writes
    *_emb.tif tiles + VRT mosaics to <emb_output_dir>.

  Phase 2 — Crop Classification  (optional per job)
    Reads embedding tiles from Phase 1 (or a pre-existing folder),
    trains RF/XGBoost/Ensemble models (if mode="training") and runs
    inference → mosaic → agri-clip → threshold → area for every
    threshold value.  Sieve filter + confusion matrix are computed
    when a ground-truth mask is supplied.

Usage
-----
    python run_pipeline.py                    # uses config_pipeline.json
    python run_pipeline.py my_pipeline.json

Config structure
----------------
{
  "parallel_jobs"       : 2,          // jobs running concurrently
  "job_timeout_seconds" : 14400,      // per-job wall-clock timeout

  "emb_base_config": {               // shared embeddings settings
    "weights_path"        : "...",   // VGE-2 encoder .pt file  (REQUIRED)
    "cache_dir"           : "...",   // ERA5/SRTM disk cache
    "tile_px"             : 512,
    "workers"             : 2,
    "attention_budget_gb" : 1.0,
    "mask_to_aoi"         : true,
    "oom_wait_max_seconds": 300,
    "active"              : {"S1":true,"S2":true,"ERA5":true,"SRTM":true,"DYNAMIC_WORLD":false}
  },

  "cls_base_config": {               // shared classification settings
    "thresholds"          : [0.5, 0.6, 0.7],
    "train_models"        : ["rf","xgb","ensemble"],
    "infer_model"         : "ensemble",
    "batch_size"          : 10000,
    "max_pixels_per_tile" : 10000,
    "max_total_pixels"    : 400000,
    "merge_mode"          : "max",
    "agri_keep_value"     : 1,
    "clip_resampling"     : "bilinear",
    "area_crs"            : "EPSG:32644",
    "window_size"         : 2048,
    "overwrite"           : false,
    "sieve_threshold"     : 100,
    "sieve_connectivity"  : 4
  },

  "jobs": [
    {
      "name"        : "Nandyal_Cotton",

      // ── Embeddings phase ──
      "s1_root"     : "/data/nandyal/s1",
      "s2_root"     : "/data/nandyal/s2",
      "startdate"   : 20250601,
      "n_months"    : 5,
      "geojson"     : "/data/nandyal/aoi.geojson",   // or inline dict
      "emb_output_dir": "/output/nandyal/embeddings",

      // ── Classification phase (optional) ──
      "run_classification" : true,
      "mode"               : "training",   // "training" or "prediction"
      "crop_name"          : "Cotton",
      "cls_output_dir"     : "/output/nandyal/classification",
      "agri_mask_tif"      : null,         // null → step 4 passthrough
      "gt_mask_tif"        : "/data/nandyal/cotton_labels.tif",
      "training_model_dir" : null          // required only for prediction mode

      // Any emb_base_config or cls_base_config key can be overridden here.
    }
  ]
}

Notes
-----
- When run_classification=true and embeddings_dir is not set, the pipeline
  automatically uses <emb_output_dir>/embeddings/ as the input for
  classification.
- If embeddings already exist (tile files present), Phase 1 skips already-done
  tiles (resume-safe).
- Classification always runs after embeddings for the same job in the same
  thread — set parallel_jobs>1 to process multiple jobs concurrently.
"""
from __future__ import annotations

import concurrent.futures
import datetime as _dt
import json
import logging
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT))               # for Crop_Classification package
sys.path.insert(0, str(_ROOT / "Embeddings")) # for vge2_core, embeddings_pipeline, data_prep, …

from run_embeddings_pipeline import (        # noqa: E402
    _build_job_config as _build_emb_config,
    _load_geojson,
    _ist_now,
    setup_logger,
    REQUIRED_JOB_KEYS,
)
import Crop_Classification.run_classification_pipeline as cls_pipe  # noqa: E402

# ── required keys per job (embeddings phase) ─────────────────────────
_EMB_REQUIRED = ("s1_root", "s2_root", "startdate", "n_months",
                 "emb_output_dir", "weights_path", "geojson")

# ── required keys per job (classification phase) ─────────────────────
_CLS_REQUIRED = ("crop_name", "cls_output_dir", "mode")


# ============================================================ job runner
def _process_one_job(job_cfg: dict, logger: logging.Logger):
    """
    Run Phase 1 (embeddings) + Phase 2 (classification) for one job.
    Raises on failure — caller catches and records as failed.
    """
    name = job_cfg.get("name", job_cfg.get("emb_output_dir", "?"))
    t0   = time.time()

    # ── Phase 1: Embeddings ───────────────────────────────────────────
    logger.info(f"[{name}] ━━ PHASE 1: Embeddings ━━━━━━━━━━━━━━━━━━━━━━━━")

    import torch
    from vge2_core import load_encoder
    from data_prep.run_data_pipeline import prepare_sources
    from embeddings_pipeline import generate_embeddings

    # Build embeddings config (use emb_output_dir as output_dir)
    emb_cfg = {k: v for k, v in job_cfg.items()
               if k not in ("run_classification", "cls_output_dir", "mode",
                             "crop_name", "gt_mask_tif", "training_model_dir",
                             "agri_mask_tif", "emb_output_dir")}
    emb_cfg["output_dir"] = job_cfg["emb_output_dir"]
    emb_cfg["geojson"]    = _load_geojson(emb_cfg["geojson"])

    logger.info(f"[{name}]   s1_root    : {emb_cfg['s1_root']}")
    logger.info(f"[{name}]   s2_root    : {emb_cfg['s2_root']}")
    logger.info(f"[{name}]   startdate  : {emb_cfg['startdate']}")
    logger.info(f"[{name}]   n_months   : {emb_cfg['n_months']}")
    logger.info(f"[{name}]   emb_output : {emb_cfg['output_dir']}")

    logger.info(f"[{name}] Preparing data sources …")
    sources = prepare_sources(emb_cfg)
    n_slots = len(sources["slots"])
    logger.info(f"[{name}] {n_slots} dekads, {len(sources['tiles'])} tiles")

    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"[{name}] Loading encoder on {device} …")
    encoder = load_encoder(str(emb_cfg["weights_path"]), device, min_seq=n_slots)
    n_par   = sum(p.numel() for p in encoder.parameters())
    logger.info(f"[{name}] Encoder: {n_par:,} params")

    logger.info(f"[{name}] Generating embeddings …")
    chips_dir = generate_embeddings(encoder, device, emb_cfg, sources)
    logger.info(f"[{name}] PHASE 1 done: {chips_dir}  ({time.time()-t0:.0f}s)")

    # ── Phase 2: Classification (optional) ───────────────────────────
    if not job_cfg.get("run_classification", False):
        logger.info(f"[{name}] run_classification=false — skipping Phase 2")
        return chips_dir

    logger.info(f"[{name}] ━━ PHASE 2: Crop Classification ━━━━━━━━━━━━━━━━")

    # Derive embeddings_dir from Phase 1 output unless explicitly provided
    embeddings_dir = str(job_cfg.get("embeddings_dir") or chips_dir)

    cls_cfg = {
        "name":               name,
        "mode":               job_cfg["mode"],
        "crop_name":          job_cfg["crop_name"],
        "embeddings_dir":     embeddings_dir,
        "cls_output_dir":     job_cfg["cls_output_dir"],
        "agri_mask_tif":      job_cfg.get("agri_mask_tif"),
        "gt_mask_tif":        job_cfg.get("gt_mask_tif"),
        "training_model_dir": job_cfg.get("training_model_dir"),
        "run_tag":            job_cfg.get("run_tag", ""),
        **{k: job_cfg[k] for k in (
            "thresholds", "train_models", "infer_model", "batch_size",
            "max_pixels_per_tile", "max_total_pixels", "test_size",
            "merge_mode", "agri_keep_value", "clip_resampling",
            "area_crs", "window_size", "overwrite",
            "sieve_threshold", "sieve_connectivity",
        ) if k in job_cfg},
    }

    logger.info(f"[{name}]   mode          : {cls_cfg['mode']}")
    logger.info(f"[{name}]   crop          : {cls_cfg['crop_name']}")
    logger.info(f"[{name}]   embeddings_dir: {cls_cfg['embeddings_dir']}")
    logger.info(f"[{name}]   cls_output_dir: {cls_cfg['cls_output_dir']}")

    cls_pipe.process_job(cls_cfg, logger)

    elapsed = time.time() - t0
    logger.info(f"[{name}] ━━ BOTH PHASES DONE  ({elapsed:.0f}s) ━━━━━━━━━━━━━━━")
    return chips_dir


# ============================================================ main
def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]

    config_path = Path(argv[0]) if argv else Path("config_pipeline.json")
    if not config_path.exists():
        print(f"ERROR: config not found: {config_path}", file=sys.stderr)
        sys.exit(1)

    with open(config_path) as f:
        top = json.load(f)

    emb_base  = top.get("emb_base_config", {})
    cls_base  = top.get("cls_base_config", {})
    jobs      = top.get("jobs", [])
    parallel  = int(top.get("parallel_jobs", 1))
    timeout   = int(top.get("job_timeout_seconds", 14400))

    if not jobs:
        print("ERROR: 'jobs' list is empty in config", file=sys.stderr)
        sys.exit(1)

    # Logging
    log_root = Path(emb_base.get("log_dir", "logs"))
    logger, _lf = setup_logger(log_root)

    logger.info("=" * 70)
    logger.info("Embeddings-SDP  ·  Combined Pipeline")
    logger.info("  Phase 1: Embeddings Generation")
    logger.info("  Phase 2: Crop Classification")
    logger.info("=" * 70)
    logger.info(f"Config        : {config_path.resolve()}")
    logger.info(f"Jobs          : {len(jobs)}")
    logger.info(f"Parallel jobs : {parallel}")
    logger.info(f"Job timeout   : {timeout}s")
    logger.info(f"Weights       : {emb_base.get('weights_path', '(per-job)')}")
    logger.info("=" * 70)

    # Build + validate per-job configs
    job_configs = []
    for idx, job in enumerate(jobs):
        # Merge: emb_base then cls_base then job (job wins)
        merged = {**emb_base, **cls_base, **job}
        name   = merged.get("name", f"job_{idx}")

        # Validate embeddings required keys
        missing_emb = [k for k in _EMB_REQUIRED if k not in merged]
        if missing_emb:
            logger.error(f"Job '{name}' missing embeddings keys: {missing_emb}  — SKIPPED")
            continue

        # Validate classification required keys (only if run_classification=true)
        if merged.get("run_classification", False):
            missing_cls = [k for k in _CLS_REQUIRED if not merged.get(k)]
            if missing_cls:
                logger.error(f"Job '{name}' missing classification keys: {missing_cls}  — SKIPPED")
                continue

        # Weights file
        if not Path(merged.get("weights_path", "")).exists():
            logger.error(f"Job '{name}': weights_path not found: {merged.get('weights_path')}  — SKIPPED")
            continue

        job_configs.append(merged)

    if not job_configs:
        logger.error("No valid jobs to run. Exiting.")
        sys.exit(1)

    logger.info(f"Valid jobs queued: {len(job_configs)}")
    failed: list[str] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=parallel) as pool:
        future_to_cfg = {pool.submit(_process_one_job, cfg, logger): cfg
                         for cfg in job_configs}
        submit_time   = {fut: time.time() for fut in future_to_cfg}
        pending       = set(future_to_cfg.keys())

        while pending:
            done, pending = concurrent.futures.wait(
                pending, timeout=30,
                return_when=concurrent.futures.FIRST_COMPLETED)

            for fut in done:
                cfg  = future_to_cfg[fut]
                name = cfg.get("name", cfg.get("emb_output_dir", "?"))
                try:
                    fut.result()
                    logger.info(f"[{name}] SUCCESS")
                except RuntimeError as exc:
                    msg = str(exc)
                    if "out of memory" in msg.lower():
                        logger.error(f"[{name}] FAILED — OOM: {msg}")
                    else:
                        logger.error(f"[{name}] FAILED: {msg}", exc_info=True)
                    failed.append(name)
                except Exception as exc:
                    logger.error(f"[{name}] FAILED: {exc}", exc_info=True)
                    failed.append(name)

            now = time.time()
            for fut in list(pending):
                elapsed = now - submit_time[fut]
                if elapsed > timeout:
                    cfg  = future_to_cfg[fut]
                    name = cfg.get("name", "?")
                    logger.error(f"[{name}] TIMED OUT after {elapsed:.0f}s — moving on")
                    failed.append(name)
                    fut.cancel()
                    pending.discard(fut)

    ok = len(job_configs) - len(failed)
    logger.info("=" * 70)
    logger.info(f"Finished: {ok}/{len(job_configs)} job(s) successful")
    if failed:
        logger.error(f"Failed  : {failed}")
    logger.info("=" * 70)
    sys.exit(0 if not failed else 1)


if __name__ == "__main__":
    main()

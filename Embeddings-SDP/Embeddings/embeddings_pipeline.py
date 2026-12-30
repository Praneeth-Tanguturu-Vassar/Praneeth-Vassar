"""
embeddings_pipeline.py
======================
Core VGE-2 embedding generation from pre-prepared data sources.

Two entry points
----------------
generate_embeddings(encoder, device, config, sources)
    Receives a pre-prepared *sources* dict (from data_prep.run_data_pipeline.prepare_sources),
    runs the per-tile encode loop, writes *_emb.tif + *_q.tif tiles to output_dir,
    and returns chips_dir.

run_pipeline(config)
    Single-job convenience wrapper: calls prepare_sources then generate_embeddings.
    Useful for standalone use (python run.py config.json).
    For multi-job parallel runs use run_embeddings_pipeline.py instead.

Output layout
-------------
    <output_dir>/
        embeddings/           ← *_emb.tif  (128-band int16, unit-length embeddings)
        embeddings_quality/   ← *_q.tif   (3-band uint8: n_opt, n_radar, flags)
        embeddings.vrt        ← GDAL VRT mosaic of embedding tiles
        quality.vrt           ← GDAL VRT mosaic of quality tiles
        logs/                 ← per-job log file (written by run_embeddings_pipeline.py)
"""
from __future__ import annotations

import gc
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

import vge2_core as _core
from vge2_core import (
    DEFAULT_RES_DEG, EMB_NODATA, QSCALE,
    Embedder, Tile,
    _profile, aoi_mask, encode_emb, plan_slots, tiles_for_geometry,
)
import satellite_fetcher as SDF
from data_prep.file_io import close_all

# ================================================================ constants
TILE_PX      = 512
EMB_DTYPE    = "int16"
CODE_VERSION = "sdp-vge2-local-1"

_DEFAULT_ACTIVE = dict(S1=True, S2=True, ERA5=True, SRTM=True, DYNAMIC_WORLD=False)


# ================================================================ directory helpers
def quality_dir_for(chips_dir: Path) -> Path:
    """Quality tiles live beside the embedding dir so glob(*.tif) on emb dir is unambiguous."""
    chips_dir = Path(chips_dir)
    return chips_dir.parent / f"{chips_dir.name}_quality"


# ================================================================ tile I/O
def write_tile(chips_dir: Path, qual_dir: Path, tile: Tile, emb, qual, tags, tile_px: int,
               min_free_gb: float = 0.0):
    """
    Write embedding and quality tiles atomically.

    Changes vs original:
    - Part-file extension changed from .tmp.tif to .tif.part (stale parts cleaned
      before write; rename to final only after validation).
    - If min_free_gb > 0, free space on the destination drive is checked before
      each write; a RuntimeError is raised immediately if the drive is too full.
    - After writing the .part file, a lightweight rasterio validation is run
      (band count > 0) before the atomic rename.
    """
    import rasterio
    import shutil

    if min_free_gb > 0:
        free = shutil.disk_usage(chips_dir).free / (1024 ** 3)
        if free < min_free_gb:
            raise RuntimeError(
                f"Drive almost full: {free:.1f} GB free at {chips_dir} "
                f"(threshold {min_free_gb} GB) — aborting to avoid partial output"
            )

    P  = tile_px
    pe = chips_dir / f"{tile.tid}_emb.tif"
    pq = qual_dir  / f"{tile.tid}_q.tif"
    for path, arr, dtype, nod in (
        (pe,
         encode_emb(emb, EMB_DTYPE).reshape(P, P, -1).transpose(2, 0, 1),
         EMB_DTYPE, EMB_NODATA[EMB_DTYPE]),
        (pq,
         qual.reshape(P, P, -1).transpose(2, 0, 1),
         "uint8", None),
    ):
        part = path.with_name(path.name + ".part")
        part.unlink(missing_ok=True)   # clean up any stale part from a prior interrupted run
        with rasterio.open(part, "w", **_profile(P, P, arr.shape[0], dtype, tile.transform, nod)) as d:
            d.write(arr)
            d.update_tags(**tags)
            if dtype in QSCALE:
                d.scales = [1.0 / QSCALE[dtype]] * arr.shape[0]
            if path is pq:
                d.descriptions = ("n_optical_dates", "n_radar_dates", "flags")
        # Validate before rename
        with rasterio.open(part) as check:
            if check.count == 0:
                part.unlink(missing_ok=True)
                raise RuntimeError(f"Tile written with zero bands: {part}")
        os.replace(part, path)   # atomic rename


def tile_is_done(chips_dir: Path, qual_dir: Path, tile: Tile,
                 alt_chips_dir: Path | None = None,
                 alt_qual_dir:  Path | None = None) -> bool:
    """
    Return True if both emb and quality tiles exist for *tile*.

    When *alt_chips_dir* / *alt_qual_dir* are provided (the same relative path on
    the other physical drive), those locations are also checked so the pipeline
    skips tiles that are already done on either drive.
    """
    tid = tile.tid
    if ((chips_dir / f"{tid}_emb.tif").exists() and
            (qual_dir  / f"{tid}_q.tif").exists()):
        return True
    if alt_chips_dir is not None and alt_qual_dir is not None:
        return ((alt_chips_dir / f"{tid}_emb.tif").exists() and
                (alt_qual_dir  / f"{tid}_q.tif").exists())
    return False


# ================================================================ GPU memory helpers
def _release_device_memory(device):
    gc.collect()
    try:
        if device.type == "mps":
            torch.mps.empty_cache()
        elif device.type == "cuda":
            torch.cuda.empty_cache()
    except Exception:
        pass


def _wait_for_memory(
    device,
    min_free_mb: float = 500.0,
    poll_s: float      = 15.0,
    max_wait_s: float  = 300.0,
):
    """
    Poll until the CUDA device has ≥ min_free_mb free, or give up after max_wait_s.
    Configurable via config key 'oom_wait_max_seconds' (default 300).
    """
    if device.type != "cuda":
        return
    deadline = time.time() + max_wait_s
    while time.time() < deadline:
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        free, _ = torch.cuda.mem_get_info(dev_idx)
        if free / 1e6 >= min_free_mb:
            return
        print(
            f"[Embedding] GPU free {free/1e6:.0f} MB < {min_free_mb:.0f} MB; "
            f"waiting {poll_s:.0f}s …"
        )
        time.sleep(poll_s)
    print(f"[Embedding] WARNING: OOM wait timed out ({max_wait_s:.0f}s); proceeding anyway")


def _embed_with_retry(embedder, A, lat, lon, device, max_retries: int = 5):
    """
    Call embedder.embed_tile(); on CUDA OOM release memory and retry up to
    max_retries times before re-raising.
    """
    for attempt in range(max_retries + 1):
        try:
            return embedder.embed_tile(A, lat, lon)
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower() or attempt == max_retries:
                raise
            print(
                f"[Embedding] OOM (attempt {attempt+1}/{max_retries}); "
                "releasing memory and waiting …"
            )
            _release_device_memory(device)
            _wait_for_memory(device)


# ================================================================ VRT index
def write_vrt(path: Path, tiles, tile_dir: Path, suffix: str):
    """Write a GDAL VRT mosaic of all written tiles."""
    try:
        from osgeo import gdal
    except ImportError:
        print(f"[Embedding] osgeo not available — skipping VRT for {path.name}")
        return
    sources = [
        str(tile_dir / f"{t.tid}{suffix}.tif")
        for t in tiles
        if (tile_dir / f"{t.tid}{suffix}.tif").exists()
    ]
    if not sources:
        print(f"[Embedding] write_vrt: no tiles present for {path.name}")
        return
    ds = gdal.BuildVRT(str(path), sources)
    if ds is None:
        print(f"[Embedding] write_vrt: BuildVRT failed for {path.name}")
        return
    ds.FlushCache()
    ds = None   # close before reopening for stats

    # Pre-compute global statistics so QGIS uses accurate min/max automatically.
    # Without this, QGIS "Estimate (faster)" samples a few tiles and gets
    # a biased range → each tile block appears a different colour in the viewer.
    # approx=False reads every pixel (slow for 128 bands but runs only once).
    try:
        ds = gdal.Open(str(path), gdal.GA_Update)
        n  = ds.RasterCount
        for b in range(1, n + 1):
            ds.GetRasterBand(b).ComputeStatistics(True)    # True = approximate (fast; exact is too slow for 128 bands)
        ds.FlushCache()
        ds = None
        print(f"[Embedding] VRT written: {path.name}  ({len(sources)} tiles, stats computed)")
    except Exception as e:
        print(f"[Embedding] VRT written: {path.name}  ({len(sources)} tiles) — stats skipped: {e}")


# ================================================================ tile pass
def _run_pass(
    pending, prepare_fn, embedder,
    chips_dir, qual_dir, tags,
    workers, device, n_slots, tile_px,
    oom_wait_max_s: float = 300.0,
    min_free_gb: float = 0.0,
):
    """
    One pass over *pending* tiles using a thread pool for I/O-bound preparation.
    Returns (n_ok, failed_tile_list).
    Tiles with no valid pixels are logged and skipped (not retried).
    Tiles that raised an exception go into *failed* and can be retried.

    *min_free_gb* is forwarded to write_tile() for per-file free-space checking.
    """
    failed = []
    ok     = 0
    n_done = 0
    t0     = time.time()

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        # Seed the queue with the first batch so I/O overlaps with encoding
        queue = [(pool.submit(prepare_fn, t), t) for t in pending[:workers + 1]]
        nxt   = workers + 1

        while queue:
            f, orig_tile = queue.pop(0)

            # Submit the next tile while we wait for the current one
            if nxt < len(pending):
                queue.append((pool.submit(prepare_fn, pending[nxt]), pending[nxt]))
                nxt += 1

            try:
                tile, A, mask, lat, lon, ovlp = f.result()
                emb, qual = _embed_with_retry(embedder, A, lat, lon, device)
                del A

                # Crop overlap border — keep only the central tile_px × tile_px pixels
                if ovlp > 0:
                    P     = tile.tile_px
                    P_ext = P + 2 * ovlp
                    emb  = emb.reshape(P_ext, P_ext, -1)[ovlp:ovlp+P, ovlp:ovlp+P, :].reshape(P*P, -1)
                    qual = qual.reshape(P_ext, P_ext, -1)[ovlp:ovlp+P, ovlp:ovlp+P, :].reshape(P*P, -1)

                if mask is not None:
                    emb[~mask] = np.nan
                    qual[~mask] = 0

                valid  = np.isfinite(emb).all(1)
                n_done += 1

                if not valid.any():
                    print(f"  - {tile.tid}: no valid pixels, not written")
                    continue

                write_tile(chips_dir, qual_dir, tile, emb, qual, tags, tile_px,
                           min_free_gb=min_free_gb)
                ok += 1
                q  = qual[valid]
                print(
                    f"  + {tile.tid}  valid {valid.mean():.0%}  "
                    f"median clear optical {int(np.median(q[:, 0]))}/{n_slots}  "
                    f"radar {int(np.median(q[:, 1]))}/{n_slots}  "
                    f"[{n_done}/{len(pending)}, {time.time()-t0:.0f}s]"
                )
            except Exception as exc:
                n_done += 1
                failed.append(orig_tile)
                print(f"  x {orig_tile.tid} failed: {exc}")

    return ok, failed


# ================================================================ core generation
def generate_embeddings(encoder, device, config: dict, sources: dict) -> Path:
    """
    Run the VGE-2 encoder over all tiles in *sources* and write the GeoTIFF
    output files.

    Parameters
    ----------
    encoder  : torch.nn.Module — loaded with vge2_core.load_encoder (eval mode).
    device   : torch.device.
    config   : dict with output/compute settings (output_dir, workers, …).
    sources  : dict returned by data_prep.run_data_pipeline.prepare_sources().

    Returns
    -------
    chips_dir (Path) — directory containing *_emb.tif tiles.
    """
    output_dir   = Path(config["output_dir"])
    tile_px      = int(config.get("tile_px", TILE_PX))
    workers      = int(config.get("workers", 2))
    budget_gb    = float(config.get("attention_budget_gb", 1.0))
    mask_to_aoi  = bool(config.get("mask_to_aoi", True))
    oom_wait_s   = float(config.get("oom_wait_max_seconds", 300.0))
    ovlp         = int(config.get("tile_overlap_px", 0))
    router       = config.get("_drive_router")          # DriveRouter or None
    min_free_gb  = float(config.get("_min_free_gb", 0.0))

    output_dir.mkdir(parents=True, exist_ok=True)
    chips_dir = output_dir / "embeddings"
    chips_dir.mkdir(parents=True, exist_ok=True)
    qual_dir  = quality_dir_for(chips_dir)
    qual_dir.mkdir(parents=True, exist_ok=True)

    # Unpack sources
    slots   = sources["slots"]
    s2_idx  = sources["s2_idx"]
    s1_idx  = sources["s1_idx"]
    era5    = sources["era5"]
    terrain = sources["terrain"]
    geom    = sources["geom"]
    tiles   = sources["tiles"]
    active  = sources["active"]

    # Window summary
    in_window = (
        lambda d: slots[0]["start"].replace("-","") <= d < slots[-1]["end"].replace("-","")
    )
    n_s2 = sum(len(v) for d, v in s2_idx.items() if in_window(d))
    n_s1 = sum(1 for d, _ in s1_idx if in_window(d))
    print(
        f"[Embedding] {len(slots)} dekads | {len(tiles)} tiles | "
        f"S2 in window {n_s2} | S1 in window {n_s1}"
    )
    if active.get("S2") and n_s2 == 0:
        print("[Embedding] WARNING: no S2 products — embeddings will rest on radar only")
    if active.get("S1") and n_s1 == 0:
        print("[Embedding] WARNING: no S1 acquisitions in window")

    # Dynamic World (optional)
    ee = None
    if active.get("DYNAMIC_WORLD", False):
        try:
            import ee as _ee
            ee = _ee
        except ImportError:
            print("[Embedding] earthengine-api not installed — DW disabled")

    # Embedder — disable_era5/disable_s2 mirror active flags set in run_data_pipeline.py.
    # NPZ/int16 data keeps all 17 bands; bands are masked to missing at encode time only.
    embedder = Embedder(encoder, slots, device, budget_bytes=budget_gb * 1e9,
                        disable_era5=not active.get("ERA5", True),
                        disable_s2=not active.get("S2", True))
    tags = dict(
        code         = CODE_VERSION,
        period_start = slots[0]["start"],
        period_end   = slots[-1]["end"],
        n_months     = str(config.get("n_months", "")),
        modalities   = ",".join(k for k, v in active.items() if v),
        grid_res_deg = repr(DEFAULT_RES_DEG),
        values       = f"unit-length 128-d embedding, {EMB_DTYPE} (/{QSCALE.get(EMB_DTYPE, 1)}); NaN=nodata",
    )

    # Determine alt dirs on the other drive (if dual-drive routing is active)
    alt_chips_dir = alt_qual_dir = None
    if router is not None:
        alt = router.alt_dirs(output_dir)
        if alt:
            alt_chips_dir, alt_qual_dir = alt

    pending = [t for t in tiles
               if not tile_is_done(chips_dir, qual_dir, t, alt_chips_dir, alt_qual_dir)]
    print(f"[Embedding] tiles total {len(tiles)}, pending {len(pending)}")

    def prepare(t: Tile):
        """Build the int16 tile stack (I/O-bound; runs in thread pool).

        When tile_overlap_px > 0 the read region is extended by *ovlp* pixels on
        every side.  The encoder then sees real neighbours at tile edges (instead
        of zero-padded ones), eliminating the hard seam lines between tiles.
        The caller crops the central tile_px × tile_px block after encoding.
        """
        if ovlp > 0:
            from rasterio.transform import Affine
            # Extend the read window by *ovlp* pixels on each side.
            ext_tf = Affine(t.res, 0.0,
                            t.bounds[0] - ovlp * t.res,
                            0.0, -t.res,
                            t.bounds[3] + ovlp * t.res)
            P_ext  = t.tile_px + 2 * ovlp
            A      = SDF.build_tile_stack(t, slots, s2_idx, s1_idx, era5, terrain, active, ee,
                                          dst_tf=ext_tf, dst_px=P_ext)
            # Pixel centres for the extended grid (fed to the encoder as positional context)
            _c   = np.arange(P_ext)
            _r   = np.arange(P_ext)
            _lon = ext_tf.c + (_c + 0.5) * ext_tf.a
            _lat = ext_tf.f + (_r + 0.5) * ext_tf.e
            _la, _lo = np.meshgrid(_lat, _lon, indexing="ij")
            lat, lon = _la.ravel(), _lo.ravel()
            ovlp_px  = ovlp
        else:
            A    = SDF.build_tile_stack(t, slots, s2_idx, s1_idx, era5, terrain, active, ee)
            lat, lon = t.pixel_centers()
            ovlp_px  = 0

        mask = aoi_mask(geom, t).ravel() if mask_to_aoi else None
        return t, A, mask, lat, lon, ovlp_px

    # First pass — parallel tile preparation
    t0 = time.time()
    ok, failed = _run_pass(
        pending, prepare, embedder, chips_dir, qual_dir, tags,
        workers, device, len(slots), tile_px, oom_wait_s,
        min_free_gb=min_free_gb,
    )

    # Second pass — retry failures with 1 worker (reduces concurrent memory pressure)
    if failed:
        print(f"[Embedding] retrying {len(failed)} failed tile(s) with 1 worker …")
        ok2, still_failed = _run_pass(
            failed, prepare, embedder, chips_dir, qual_dir, tags,
            1, device, len(slots), tile_px, oom_wait_s,
            min_free_gb=min_free_gb,
        )
        ok += ok2
        if still_failed:
            print(
                "[Embedding] tiles still failed after retry: "
                + ", ".join(t.tid for t in still_failed)
            )
    else:
        still_failed = []

    close_all()
    print(
        f"[Embedding] complete: {ok} written, {len(still_failed)} failed/empty, "
        f"{time.time()-t0:.0f}s"
    )

    if ok == 0 and pending:
        raise RuntimeError(
            "[Embedding] no embedding tile was produced — "
            "check S1/S2 paths and date range"
        )

    # VRT index files for QGIS / downstream tools
    write_vrt(output_dir / "embeddings.vrt", tiles, chips_dir, "_emb")
    write_vrt(output_dir / "quality.vrt",    tiles, qual_dir,  "_q")

    return chips_dir


# ================================================================ standalone entry
def run_pipeline(config: dict) -> Path:
    """
    Single-job convenience entry point.
    Loads encoder, prepares data sources, then calls generate_embeddings().

    For multi-job parallel runs use run_embeddings_pipeline.py instead.
    """
    from data_prep.run_data_pipeline import prepare_sources
    from vge2_core import load_encoder

    weights_path = config["weights_path"]

    print(f"[Pipeline] Preparing data sources …")
    sources  = prepare_sources(config)
    n_slots  = len(sources["slots"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Pipeline] Loading encoder from {weights_path}  (device={device}) …")
    encoder = load_encoder(str(weights_path), device, min_seq=n_slots)
    n_par   = sum(p.numel() for p in encoder.parameters())
    print(f"[Pipeline] Encoder: {n_par:,} params, max {encoder.max_sequence_length} time steps")

    return generate_embeddings(encoder, device, config, sources)

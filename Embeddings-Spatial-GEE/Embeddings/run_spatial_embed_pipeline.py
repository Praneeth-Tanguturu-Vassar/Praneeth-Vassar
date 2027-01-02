"""
run_spatial_embed_pipeline.py — Multi-district spatial embedding pipeline.

Reads GEE NPZ shards (32×32 spatial grids), runs frozen Rajesh encoder +
trained NATTEN spatial module, writes 128-band GeoTIFF embeddings.

Output format identical to Embeddings_12102026:
  128-band GeoTIFF, int16 (scaled × 32767), EPSG:4326, deflate-compressed.

Usage
-----
    # All districts, all years
    python run_spatial_embed_pipeline.py

    # Specific districts
    python run_spatial_embed_pipeline.py --districts Nandyal Akola

    # One year only
    python run_spatial_embed_pipeline.py --year 2025

    # Custom config
    python run_spatial_embed_pipeline.py --config ../configs/spatial_embed.yaml

    # With S3 upload (set S3_ACCESS_KEY and S3_SECRET_KEY env vars)
    python run_spatial_embed_pipeline.py --upload-s3

S3 layout:
    <s3_root>/<District>/<year>/<District>_<year>_Emb_spatial.zip
    (s3_root is read from cfg['paths']['s3_root'] in spatial_embed.yaml)
"""
from __future__ import annotations

import argparse
import datetime as _dt
import logging
import os
import shutil
import sys
import zipfile
from pathlib import Path

import torch
import yaml

_HERE = Path(__file__).resolve().parent
_PROJECT_ROOT = _HERE.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import spatial_embed_generation as seg   # noqa: E402


# ---------------------------------------------------------------------------
# S3 settings — keys hardcoded (same as Embeddings_12102026), env vars override
# s3_root is read from cfg['paths']['s3_root'] at runtime
# ---------------------------------------------------------------------------
S3_ENDPOINT   = "https://s3.object.webwerksvmx.com"
S3_BUCKET     = "vaassarlabs"
S3_ACCESS_KEY = os.environ.get("S3_ACCESS_KEY", "K-B1UOFELh9FPLDWWNxvv911xvZDwHEI")
S3_SECRET_KEY = os.environ.get("S3_SECRET_KEY", "fEYnYAMZywE7TQq6ePr6XEWimuf9l5Hj")


# ---------------------------------------------------------------------------
# Logging helpers
# ---------------------------------------------------------------------------
def _ist_now() -> str:
    ist = _dt.timezone(_dt.timedelta(hours=5, minutes=30))
    return _dt.datetime.now(ist).strftime("%Y%m%d_%H%M%S")


def setup_logger(out_dir: str) -> tuple:
    """Create logs/ dir and return (logger, log_file_path)."""
    log_dir  = Path(out_dir) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"spatial_embed_{_ist_now()}IST.log"

    logger = logging.getLogger("spatial_embed")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s",
                                datefmt="%Y-%m-%d %H:%M:%S")
        fh = logging.FileHandler(log_file)
        fh.setFormatter(fmt)
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(sh)

    return logger, log_file


# ---------------------------------------------------------------------------
# S3 helpers (optional — only used with --upload-s3)
# ---------------------------------------------------------------------------
def _upload_to_s3(zip_path: Path, s3_key: str, logger: logging.Logger):
    try:
        import boto3
        from boto3.s3.transfer import TransferConfig
        from botocore.client import Config as BotoCfg
    except ImportError:
        logger.error("boto3 not installed — pip install boto3")
        return

    s3 = boto3.client(
        "s3",
        endpoint_url        = S3_ENDPOINT,
        aws_access_key_id   = S3_ACCESS_KEY,
        aws_secret_access_key = S3_SECRET_KEY,
        config              = BotoCfg(signature_version="s3v4"),
    )
    tc = TransferConfig(multipart_threshold=50 * 1024 * 1024,
                        multipart_chunksize=50 * 1024 * 1024)
    s3.upload_file(str(zip_path), S3_BUCKET, s3_key, Config=tc)
    size_mb = zip_path.stat().st_size / 1e6
    logger.info(f"  [S3] Uploaded {size_mb:.1f} MB → s3://{S3_BUCKET}/{s3_key}")


def _zip_dir(src_dir: Path, zip_path: Path) -> float:
    """Zip all .tif and .vrt files under src_dir. Returns size in MB."""
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
        for f in sorted(src_dir.rglob("*")):
            if f.is_file() and f.suffix in (".tif", ".vrt"):
                zf.write(f, f.relative_to(src_dir.parent))
    return zip_path.stat().st_size / 1e6


# ---------------------------------------------------------------------------
# Per-district job
# ---------------------------------------------------------------------------
def _process_job(
    district: str,
    year: int | None,
    cfg: dict,
    bb,
    spatial_mod,
    device: torch.device,
    logger: logging.Logger,
    upload_s3: bool,
) -> str | None:
    """
    Run embedding generation for one (district, year) pair.
    Returns None on success, error label on failure.
    """
    label = f"{district} (year={year or 'all'})"
    logger.info("=" * 70)
    logger.info(f"  District : {district}  |  year={year or 'all'}")
    logger.info("=" * 70)

    try:
        stats = seg.run_district(district, year, cfg, bb, spatial_mod, device, logger)
    except Exception as e:
        logger.error(f"[FAIL] {label}: {e}")
        return label

    if stats["error"] > 0 and stats["done"] == 0:
        logger.error(f"[FAIL] {label}: all {stats['error']} shards failed")
        return label

    if upload_s3 and (S3_ACCESS_KEY and S3_SECRET_KEY):
        out_root   = Path(cfg["paths"]["out_dir"])
        year_tag   = str(year) if year is not None else "all"
        start_date = cfg["paths"].get("start_date", "")
        end_date   = cfg["paths"].get("end_date", "")
        dt_suffix  = f"_{start_date}_{end_date}" if start_date else ""
        date_tag     = f"{year_tag}{dt_suffix}"           # e.g. 2025_20250601_20260531
        tiles512_dir = out_root / district / f"{district}_{date_tag}_tiles512"
        zip_name     = f"{district}_{date_tag}_Emb_spatial.zip"
        zip_path   = out_root / "zips" / zip_name
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        s3_root    = cfg["paths"].get("s3_root", "Embeddings_testing/Embeddings_Spatial/District")
        s3_key     = f"{s3_root}/{district}/{date_tag}/{zip_name}"

        logger.info(f"  Zipping {tiles512_dir} ...")
        size_mb = _zip_dir(tiles512_dir, zip_path)
        logger.info(f"  Zip size: {size_mb:.1f} MB")

        _upload_to_s3(zip_path, s3_key, logger)

        # Clean up zip (keep TIFs locally)
        zip_path.unlink(missing_ok=True)

    return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--config", default=str(_PROJECT_ROOT / "configs" / "spatial_embed.yaml"),
        help="path to spatial_embed.yaml (default: ../configs/spatial_embed.yaml)",
    )
    ap.add_argument(
        "--districts", nargs="*", default=None,
        help="districts to process (default: all found in sdp_data_dir)",
    )
    ap.add_argument(
        "--year", type=int, default=None,
        help="process only this year (default: all years found per district)",
    )
    ap.add_argument(
        "--upload-s3", action="store_true",
        help="zip and upload output to S3 (requires S3_ACCESS_KEY + S3_SECRET_KEY env vars)",
    )
    args = ap.parse_args()

    cfg    = yaml.safe_load(open(args.config))
    out_dir = cfg["paths"]["out_dir"]
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    logger, log_file = setup_logger(out_dir)

    logger.info("=" * 70)
    logger.info("  SPATIAL EMBEDDING PIPELINE")
    logger.info("=" * 70)
    logger.info(f"  config     : {args.config}")
    logger.info(f"  encoder    : {cfg['weights']['encoder']}")
    logger.info(f"  spatial    : {cfg['weights']['spatial']}")
    logger.info(f"  data dir   : {cfg['paths']['sdp_data_dir']}")
    logger.info(f"  out dir    : {out_dir}")
    logger.info(f"  sub_tile   : {cfg['spatial']['sub_tile_px']}×{cfg['spatial']['sub_tile_px']}")
    logger.info(f"  enc_chunk  : {cfg['encoder'].get('chunk', 256)} px/pass")
    logger.info(f"  dtype      : {cfg.get('output', {}).get('dtype', 'int16')}")
    logger.info(f"  write_vrt  : {cfg.get('output', {}).get('write_vrt', True)}")
    logger.info(f"  upload_s3  : {args.upload_s3}")

    # Validate weight files
    for label, key in [("encoder", "encoder"), ("spatial", "spatial")]:
        p = Path(cfg["weights"][key])
        if not p.exists():
            logger.error(f"  [FAIL] {label} weights not found: {p}")
            sys.exit(1)
        logger.info(f"  {label:8s} weights : {p.name}  ({p.stat().st_size / 1e6:.1f} MB)")

    # Discover districts from sdp_data_dir
    sdp_dir = Path(cfg["paths"]["sdp_data_dir"])
    if args.districts:
        districts = args.districts
    else:
        districts = sorted(d.name for d in sdp_dir.iterdir() if d.is_dir())

    if not districts:
        logger.error(f"No district folders found under {sdp_dir}")
        sys.exit(1)

    logger.info(f"  districts  : {len(districts)}  →  {districts}")
    logger.info(f"  year       : {args.year or 'all'}")

    # Determine which (district, year) pairs to process
    jobs: list[tuple[str, int | None]] = []
    for district in districts:
        if args.year is not None:
            jobs.append((district, args.year))
        else:
            # Discover years from sdp_data_dir/{district}/
            dist_dir = sdp_dir / district
            years = sorted(
                int(y.name) for y in dist_dir.iterdir()
                if y.is_dir() and y.name.isdigit()
            )
            if years:
                for yr in years:
                    jobs.append((district, yr))
            else:
                jobs.append((district, None))   # flat layout fallback

    logger.info(f"  total jobs : {len(jobs)}")
    logger.info("=" * 70)

    # Load models once — GPU is single-process, no benefit in parallel loading
    device_str = cfg.get("device", "cuda:0")
    device     = torch.device(device_str if torch.cuda.is_available() else "cpu")
    logger.info(f"Loading models on {device} ...")

    bb, spatial_mod = seg.load_models(cfg, device)

    n_enc = sum(p.numel() for p in bb.encoder.parameters())
    n_sp  = sum(p.numel() for p in spatial_mod.parameters())
    logger.info(f"  encoder : {n_enc:,} params [frozen]")
    logger.info(f"  NATTEN  : {n_sp:,} params")

    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device.index or 0)
        used = (total - free) / 1024 ** 3
        logger.info(f"  GPU     : {used:.1f}/{total / 1024**3:.0f} GB used after model load")

    # Run jobs sequentially (GPU is single-threaded for NATTEN)
    failed: list[str] = []
    for district, year in jobs:
        result = _process_job(
            district, year, cfg, bb, spatial_mod, device, logger, args.upload_s3
        )
        if result is not None:
            failed.append(result)

    # Summary
    logger.info("=" * 70)
    ok = len(jobs) - len(failed)
    logger.info(f"Finished: {ok}/{len(jobs)} job(s) successful.")
    if failed:
        logger.error(f"Failed  : {failed}")
        sys.exit(1)

    logger.info(f"Log : {log_file}")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()

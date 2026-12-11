#!/usr/bin/env python3
"""
run_embeddings_pipeline.py
==========================
Runs Embeddings_Generation.py for one or more districts, zips each output,
uploads to S3, and cleans up local files.

S3 layout:
  <S3_PREFIX>/<District_Name>/<start_month>_<end_month>/
      <District_Name>_Emb_<start_month>_<end_month>.zip

How to run:
  python3 run_embeddings_pipeline.py

  Add entries to DISTRICT_JOBS below. Each job specifies its own
  shapefile, district column, and time period. PARALLEL_JOBS controls
  how many districts run concurrently (default 2).
  Logs are written to {OUTPUT_DIR}/logs/embeddings_<date>_<IST_time>.log

Requires: boto3   (pip install boto3)
          All packages required by Embeddings_Generation.py
"""

import datetime as _dt
import logging
import os
import sys
import shutil
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import boto3
from botocore.client import Config as BotoCfg
from boto3.s3.transfer import TransferConfig

sys.path.insert(0, str(Path(__file__).parent))
import Embeddings_Generation as emb_gen  # noqa: E402


# S3 Config

S3_ENDPOINT   = "https://s3.object.webwerksvmx.com"
S3_BUCKET     = "vaassarlabs"
S3_PREFIX     = "Embeddings_testing/Embeddings_12102026/Embeddings_IN/Embeddings_MH/District"
S3_ACCESS_KEY = os.environ.get("S3_ACCESS_KEY", "K-B1UOFELh9FPLDWWNxvv911xvZDwHEI")
S3_SECRET_KEY = os.environ.get("S3_SECRET_KEY", "fEYnYAMZywE7TQq6ePr6XEWimuf9l5Hj")

PARALLEL_JOBS = 2

# MLflow Config  (model weights download)

MLFLOW_TRACKING_URI  = "https://artifacts.vassarlabs.com/api/v4/projects/60/ml/mlflow"
MLFLOW_MODEL_NAME    = "Embeddings"
MLFLOW_MODEL_VERSION = "1.0.1"
WEIGHTS_DOWNLOAD_DIR = "/home/praneeth/data/deployment/Embeddings_12102026/Weights/"


# Shared Settings Applied to every job

BASE_CONFIG = dict(
    MASK_TO_DISTRICT = True,

    ACTIVE_MODALITIES = dict(S1  = True, S2 = True, ERA5 = True, SRTM = True, DYNAMIC_WORLD = False, ),

    # Path of Pre-Trained model & GEE Project ID
    WEIGHTS     = "/home/jovyan/data/deployment/Embeddings_12102026/Weights/best.pt",
    GEE_PROJECT = "mh-classification-embeddingsv1",

    # local output directory and it gets deleted locally at the last
    OUTPUT_DIR  = "Embeddings_testing/Embeddings_12102026/District/",
    DTYPE       = "int16",
    WRITE_VRT   = True,

    # Compute
    TILE_PX             = 512,
    WORKERS             = 12,
    PREFETCH            = 4,
    DEVICE              = "auto",
    ATTENTION_BUDGET_GB = 16.0,
    CS_THRESHOLD        = 0.6,

    # run control
    DRY_RUN     = False,
    LIMIT_TILES = 0,
    SELF_TEST   = False,
)

DISTRICT_JOBS = [
    dict(
        district        = "Ch.Sambhajinagar",
        shp_path        = "/home/praneeth/data/deployment/IN/MH/MH_District_wise_shp/Ch_Sambhajinagar.shp",
        district_column = "dtname",
        start_month     = "2026-06",
        n_months        = 5,
    ),
    
    dict(
        district        = "Ch.Sambhajinagar",
        shp_path        = "/home/praneeth/data/deployment/IN/MH/MH_District_wise_shp/Ch_Sambhajinagar.shp",
        district_column = "dtname",
        start_month     = "2026-06",
        n_months        = 7,
    )
    # Add more entries here as needed
]


def _ist_now() -> str:
    """Current time in IST (UTC+5:30) as YYYYMMDD_HHMMSS."""
    ist = _dt.timezone(_dt.timedelta(hours=5, minutes=30))
    return _dt.datetime.now(ist).strftime("%Y%m%d_%H%M%S")


def setup_logger(output_dir: str):
    """Create OUTPUT_DIR/logs/ and return (logger, log_file_path)."""
    log_dir = Path(output_dir) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"embeddings_{_ist_now()}IST.log"
    logger = logging.getLogger("embeddings_pipeline")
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
    logger.info(f"Log file: {log_file}")
    return logger, log_file

# Helper Functions
def compute_end_month(start_month: str, n_months: int) -> str:
    """Return the last month in the period, e.g. '2026-06' + 4 -> '2026-09'."""
    y, m = (int(v) for v in start_month.split("-"))
    total = y * 12 + (m - 1) + (n_months - 1)
    return f"{total // 12}-{total % 12 + 1:02d}"


def get_output_root(cfg: dict, district: str) -> Path:
    """Compute the output directory path that Embeddings_Generation will create."""
    slots   = emb_gen.plan_period(cfg["START_MONTH"], cfg["N_MONTHS"])
    aois    = emb_gen.load_aois(cfg["SHP_PATH"], cfg["DISTRICT_COLUMN"], [district])
    wd      = emb_gen.file_digest(cfg["WEIGHTS"])
    name, _ = emb_gen.run_key(cfg, slots, wd, list(aois))
    return Path(cfg["OUTPUT_DIR"]) / name


def zip_directory(src_dir: Path, zip_path: Path):
    """Zip all files inside src_dir into zip_path."""
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
        for f in sorted(src_dir.rglob("*")):
            if f.is_file():
                zf.write(f, f.relative_to(src_dir.parent))
    size_mb = zip_path.stat().st_size / 1_000_000
    return size_mb


def upload_to_s3(zip_path: Path, s3_key: str):
    """Upload zip_path to S3 using multipart transfer for large files."""
    if not S3_ACCESS_KEY or not S3_SECRET_KEY:
        raise RuntimeError(
            "S3 credentials not set. "
            "Export S3_ACCESS_KEY and S3_SECRET_KEY before running."
        )
    s3 = boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT,
        aws_access_key_id=S3_ACCESS_KEY,
        aws_secret_access_key=S3_SECRET_KEY,
        config=BotoCfg(signature_version="s3v4"),
    )
    tc = TransferConfig(
        multipart_threshold=50 * 1024 * 1024,
        multipart_chunksize=50 * 1024 * 1024,
    )
    s3.upload_file(str(zip_path), S3_BUCKET, s3_key, Config=tc)
    size_mb = zip_path.stat().st_size / 1_000_000
    return size_mb


def _upload_folder_to_s3(folder: Path, s3_prefix: str, logger: logging.Logger):
    """Upload every file inside folder to S3, mirroring the local path under s3_prefix."""
    if not S3_ACCESS_KEY or not S3_SECRET_KEY:
        raise RuntimeError("S3 credentials not set.")
    s3 = boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT,
        aws_access_key_id=S3_ACCESS_KEY,
        aws_secret_access_key=S3_SECRET_KEY,
        config=BotoCfg(signature_version="s3v4"),
    )
    tc = TransferConfig(multipart_threshold=50 * 1024 * 1024,
                        multipart_chunksize=50 * 1024 * 1024)
    files = sorted(f for f in folder.rglob("*") if f.is_file())
    logger.info(f"  Uploading {len(files)} file(s) to s3://{S3_BUCKET}/{s3_prefix}/")
    for f in files:
        s3_key = f"{s3_prefix}/{f.relative_to(folder)}"
        s3.upload_file(str(f), S3_BUCKET, s3_key, Config=tc)
        logger.info(f"  -> s3://{S3_BUCKET}/{s3_key}")


def _copy_log_to_dir(target_dir: Path, logger: logging.Logger):
    """Flush the file handler and copy the current log file into target_dir/logs/."""
    for h in logger.handlers:
        if isinstance(h, logging.FileHandler):
            h.flush()
            log_src = Path(h.baseFilename)
            if log_src.exists():
                log_dst_dir = target_dir / "logs"
                log_dst_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(str(log_src), str(log_dst_dir / log_src.name))
            break


def _upload_log_to_s3(log_file: Path, s3_key: str, logger: logging.Logger):
    """Flush all handlers and upload the log file to the given S3 key."""
    try:
        for h in logger.handlers:
            h.flush()
        s3 = boto3.client(
            "s3",
            endpoint_url=S3_ENDPOINT,
            aws_access_key_id=S3_ACCESS_KEY,
            aws_secret_access_key=S3_SECRET_KEY,
            config=BotoCfg(signature_version="s3v4"),
        )
        tc = TransferConfig(multipart_threshold=50 * 1024 * 1024,
                            multipart_chunksize=50 * 1024 * 1024)
        s3.upload_file(str(log_file), S3_BUCKET, s3_key, Config=tc)
        print(f"  [S3] Log uploaded: s3://{S3_BUCKET}/{s3_key}")
    except Exception as e:
        print(f"  [WARN] Log upload to S3 failed: {e}")


def _s3_key_exists(s3_key: str) -> bool:
    """Return True if the given key already exists in S3_BUCKET."""
    s3 = boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT,
        aws_access_key_id=S3_ACCESS_KEY,
        aws_secret_access_key=S3_SECRET_KEY,
        config=BotoCfg(signature_version="s3v4"),
    )
    try:
        s3.head_object(Bucket=S3_BUCKET, Key=s3_key)
        return True
    except Exception:
        return False


def delete_local(root: Path, zip_path: Path, logger: logging.Logger):
    """Remove the output directory and the local zip file."""
    if root.exists():
        shutil.rmtree(root)
        logger.info(f"  Deleted dir : {root}")
    if zip_path.exists():
        zip_path.unlink()
        logger.info(f"  Deleted zip : {zip_path}")



# MLflow weights download

def _load_dotenv():
    """Load KEY=value pairs from .env in the project root into os.environ."""
    env_file = Path(__file__).parent.parent / ".env"
    if not env_file.exists():
        return
    with open(env_file) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip()
            if key and key not in os.environ:
                os.environ[key] = value


def _download_weights(logger: logging.Logger) -> Path:
    """Download best.pt from GitLab MLflow model registry. Returns the local path."""
    _load_dotenv()
    try:
        import mlflow
    except ImportError:
        raise RuntimeError("mlflow not installed. Run: pip install mlflow")

    token = os.environ.get("MLFLOW_TRACKING_TOKEN")
    if not token:
        raise RuntimeError(
            "MLFLOW_TRACKING_TOKEN is not set.\n"
            "Create a personal access token (api scope) in your GitLab profile and:\n"
            "  export MLFLOW_TRACKING_TOKEN='<your-token>'"
        )

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    weights_dir = Path(WEIGHTS_DOWNLOAD_DIR)
    weights_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"[weights] Downloading '{MLFLOW_MODEL_NAME}' v{MLFLOW_MODEL_VERSION} "
                f"from {MLFLOW_TRACKING_URI}")

    local_path = mlflow.artifacts.download_artifacts(
        artifact_uri=f"models:/{MLFLOW_MODEL_NAME}/{MLFLOW_MODEL_VERSION}",
        dst_path=str(weights_dir),
    )

    local_path = Path(local_path)
    if local_path.is_file() and local_path.name == "best.pt":
        weights_file = local_path
    else:
        candidates = list(local_path.rglob("best.pt")) if local_path.is_dir() else []
        if not candidates:
            raise FileNotFoundError(
                f"best.pt not found in downloaded artifacts at {local_path}"
            )
        weights_file = candidates[0]

    logger.info(f"[weights] Ready: {weights_file}  "
                f"({weights_file.stat().st_size / 1e6:.1f} MB)")
    return weights_file


# per-job pipeline
def _build_cfg(job: dict) -> dict:
    """Merge BASE_CONFIG with job-specific keys and return a complete cfg dict."""
    cfg = dict(BASE_CONFIG)
    cfg["SHP_PATH"]        = job["shp_path"]
    cfg["DISTRICT_COLUMN"] = job["district_column"]
    cfg["START_MONTH"]     = job["start_month"]
    cfg["N_MONTHS"]        = job["n_months"]
    cfg["DISTRICTS"]       = [job["district"]]
    _job_only = {"district", "shp_path", "district_column", "start_month", "n_months"}
    for k, v in job.items():
        if k not in _job_only:
            cfg[k] = v
    return cfg


def process_job(job: dict, logger: logging.Logger) -> str | None:
    """Run the full 4-step pipeline for one job.  Returns None on success, label on failure."""
    district    = job["district"]
    start_month = job["start_month"]
    n_months    = job["n_months"]
    end_month   = compute_end_month(start_month, n_months)
    period_tag  = f"{start_month}_{end_month}"
    label       = f"{district} ({period_tag})"

    logger.info(f"{'=' * 70}")
    logger.info(f"  District : {district}  |  {start_month} -> {end_month}")
    logger.info(f"  Shapefile: {job['shp_path']}")
    logger.info(f"{'=' * 70}")

    cfg = _build_cfg(job)

    # Route inference output into  OUTPUT_DIR/{district}/  so tiles,
    # errors.log and manifest.json all land inside the district folder.
    base_output  = Path(BASE_CONFIG["OUTPUT_DIR"])
    district_dir = base_output / district
    cfg["OUTPUT_DIR"] = str(district_dir)

    # Destination folders created up-front
    emb_dir = district_dir / "Emb"
    log_dir = district_dir / "log"
    emb_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    zip_name = f"{district}_Emb_{period_tag}.zip"
    zip_path = emb_dir / zip_name
    s3_key   = f"{S3_PREFIX}/{district}/Emb/{zip_name}"

    try:
        root = get_output_root(cfg, district)
    except SystemExit as e:
        logger.error(f"[SKIP] Could not resolve output path for '{district}': {e}")
        return label

    # ── Check if zip already exists locally or on S3 — skip generation if so ──
    zip_on_s3 = _s3_key_exists(s3_key)

    if zip_on_s3:
        logger.info(f"[SKIP] Zip already on S3 ({s3_key}) — skipping all steps")
        return None

    need_generate = True
    if zip_path.exists():
        logger.info(f"[1/4] Local zip found ({zip_name}) — skipping generation")
        need_generate = False

    if need_generate:
        # Step 1: Embeddings Generation
        logger.info(f"[1/4] Generating embeddings  ({district})")
        try:
            emb_gen.run(cfg)
        except SystemExit as e:
            logger.error(f"[FAIL] emb_gen.run() exited: {e}")
            return label
        except Exception as e:
            logger.error(f"[FAIL] emb_gen.run() raised: {e}")
            return label

        if not root.exists():
            logger.error(f"[FAIL] Expected output dir not found: {root}")
            return label

        # Move errors.log and manifest.json into log/ with district+date names
        for src_name, dst_name in [
            ("errors.log",    f"{district}_errors_{period_tag}.log"),
            ("manifest.json", f"{district}_manifest_{period_tag}.json"),
        ]:
            src = root / src_name
            if src.exists():
                src.rename(log_dir / dst_name)
                logger.info(f"  Moved {src_name} -> log/{dst_name}")

        # Step 2: Zipping the file
        logger.info(f"[2/4] Creating zip  ({zip_name})")
        try:
            size_mb = zip_directory(root, zip_path)
            logger.info(f"  Zip size: {size_mb:.1f} MB  -> {zip_path}")
        except Exception as e:
            logger.error(f"[FAIL] Zip failed: {e}")
            return label

    # Step 3: Upload to S3
    logger.info(f"[3/4] Uploading to S3  s3://{S3_BUCKET}/{s3_key}")
    try:
        size_mb = upload_to_s3(zip_path, s3_key)
        logger.info(f"  Upload done: {size_mb:.1f} MB")
    except Exception as e:
        logger.error(f"[FAIL] Upload failed: {e}  | local files preserved: {root}  {zip_path}")
        return label

    # Copy log into emb_dir/logs/ and upload to S3
    _copy_log_to_dir(emb_dir, logger)
    try:
        _upload_folder_to_s3(emb_dir / "logs", f"{S3_PREFIX}/{district}/Emb/logs", logger)
    except Exception as e:
        logger.warning(f"[emb-logs] S3 upload of emb logs failed: {e}")

    # Step 4: Clean up – delete tile dir + zip
    logger.info(f"[4/4] Cleaning up local files")
    delete_local(root, zip_path, logger)

    logger.info(f"Done: s3://{S3_BUCKET}/{s3_key}")
    return None   # success


def main():
    logger, log_file = setup_logger(BASE_CONFIG["OUTPUT_DIR"])
    logger.info(f"Jobs      : {len(DISTRICT_JOBS)}")
    logger.info(f"Parallel  : {PARALLEL_JOBS}")
    logger.info(f"S3        : {S3_ENDPOINT}  bucket={S3_BUCKET}")
    logger.info(f"Prefix    : {S3_PREFIX}")

    # Download model weights from GitLab MLflow
    try:
        weights_path = _download_weights(logger)
    except Exception as e:
        logger.error(f"[FAIL] Could not download model weights: {e}")
        sys.exit(1)
    BASE_CONFIG["WEIGHTS"] = str(weights_path)

    failed = []

    with ThreadPoolExecutor(max_workers=PARALLEL_JOBS) as pool:
        futures = {pool.submit(process_job, job, logger): job for job in DISTRICT_JOBS}
        for fut in as_completed(futures):
            job = futures[fut]
            try:
                result = fut.result()
            except Exception as exc:
                label = f"{job['district']} ({job['start_month']})"
                logger.error(f"[FAIL] Unexpected error for {label}: {exc}")
                failed.append(label)
                continue
            if result is not None:
                failed.append(result)

    ok = len(DISTRICT_JOBS) - len(failed)
    logger.info(f"{'=' * 70}")
    logger.info(f"Finished: {ok}/{len(DISTRICT_JOBS)} job(s) successful.")
    if failed:
        logger.error(f"Failed  : {failed}")

    # Delete downloaded weights
    logger.info("[weights] Removing downloaded weights file")
    if weights_path.exists():
        weights_path.unlink()
        logger.info(f"  Deleted: {weights_path}")

    # Upload main logs folder to S3
    log_dir = Path(BASE_CONFIG["OUTPUT_DIR"]) / "logs"
    if log_dir.exists():
        for h in logger.handlers:
            if isinstance(h, logging.FileHandler):
                h.flush()
        try:
            _upload_folder_to_s3(log_dir, f"{S3_PREFIX}/logs", logger)
        except Exception as e:
            logger.error(f"[logs] S3 upload of main logs failed: {e}")

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()



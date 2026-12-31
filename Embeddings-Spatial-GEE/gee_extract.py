#!/usr/bin/env python3
"""
gee_extract.py — Download GEE pixel time series at the SAME locations as SDP shards.

APPROACH (same-pixel extraction):
  For every SDP shard in paths.sdp_data_dir:
    1. Load lat/lon coordinates from the shard's 'latlon' array
    2. Call GEE extract_tile() with those exact pixel locations (points= arg)
    3. Save output to gee.out_dir/<same relative path>.npz

  This guarantees teacher (GEE-preprocessed) and student (SDP-preprocessed)
  see identical geographic pixels, so the KD embedding-matching loss is meaningful.
  Pairs are linked at training time by shard filename (stem must match).

Output format (identical to SDP shards):
    gee.out_dir/cy<year>/<shard_stem>.npz
    Keys: x (N,T,17), dw (N,T), latlon (N,2), months (N,T),
          pid (N,) = original row index in SDP shard (for ordering in paired_store.py)

Usage:
    # 1. Authenticate GEE (one-time per machine)
    earthengine authenticate

    # 2. Verify GEE credentials and collection access
    python gee_extract.py --config configs/kd_sdp.yaml --check-access

    # 3. Test one shard (single-threaded, full errors visible)
    python gee_extract.py --config configs/kd_sdp.yaml --debug-one

    # 4. Test a few shards
    python gee_extract.py --config configs/kd_sdp.yaml --limit 3

    # 5. Full extraction (resumable: re-run skips already-finished shards)
    python gee_extract.py --config configs/kd_sdp.yaml

    # 6. Train KD model
    python kd_train.py --config configs/kd_sdp.yaml

IMPORTANT:
    Set gee.project in configs/kd_sdp.yaml to your GEE project.
    Do NOT use ee-rajeshkatta (personal account, will expire).
    Use sustained-pod-261418 or your org project.
"""

# =============================================================================
# SECTION 1: IMPORTS
# =============================================================================
print("\n" + "=" * 70)
print("SECTION 1: IMPORTING LIBRARIES")
print("=" * 70)

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

try:
    import yaml
    print("  [OK] yaml")
except ImportError:
    raise ImportError("PyYAML not found. Run: pip install pyyaml")

try:
    import numpy as np
    print("  [OK] numpy")
except ImportError:
    raise ImportError("numpy not found. Run: pip install numpy")

from gee.extract import ExtractConfig, check_access, extract_tile, init_ee
try:
    from utils.drives import load_drives
    print("  [OK] utils.drives")
except ImportError:
    def load_drives(cfg, **kw): return None

print("  [OK] gee.extract")
print("SECTION 1: ✓ Imports done\n")


# =============================================================================
# SECTION 2: ARGUMENT PARSING
# =============================================================================
print("=" * 70)
print("SECTION 2: PARSING ARGUMENTS")
print("=" * 70)

ap = argparse.ArgumentParser(
    description="Download GEE pixel time series at the same locations as SDP shards",
    formatter_class=argparse.RawDescriptionHelpFormatter,
)
ap.add_argument("--config",       default="configs/kd_sdp.yaml", help="Path to kd_sdp.yaml")
ap.add_argument("--check-access", action="store_true", help="Verify GEE credentials and exit")
ap.add_argument("--debug-one",    action="store_true", help="Extract one shard, single-threaded")
ap.add_argument("--limit",        type=int,            help="Extract only N shards (for quick tests)")
ap.add_argument("--plan",         action="store_true", help="Show drive plan for GEE shards and exit")
args = ap.parse_args()

print(f"  Config : {args.config}")
print(f"  Mode   : "
      f"{'check-access' if args.check_access else 'debug-one' if args.debug_one else f'limit={args.limit}' if args.limit else 'full'}")
print("SECTION 2: ✓ Arguments parsed\n")


# =============================================================================
# SECTION 3: LOAD CONFIG
# =============================================================================
print("=" * 70)
print("SECTION 3: LOADING CONFIG")
print("=" * 70)

config_path = Path(args.config)
if not config_path.exists():
    raise FileNotFoundError(f"Config not found: {config_path}")

with open(config_path) as fh:
    C = yaml.safe_load(fh)

if "gee" not in C:
    raise KeyError(
        f"Config '{args.config}' has no 'gee:' section.\n"
        "Add a 'gee:' block — see the template at the bottom of configs/kd_sdp.yaml.")

if "paths" not in C:
    raise KeyError(f"Config '{args.config}' has no 'paths:' section.")

if "sdp_data_dir" not in C["paths"]:
    raise KeyError(
        f"Config '{args.config}' paths: section has no 'sdp_data_dir'.\n"
        "This must point to the directory of SDP shards from prepare_sdp_data.py.")

gee_cfg  = C["gee"]
SDP_DIR  = Path(C["paths"]["sdp_data_dir"])

# --- Dual-drive manager (optional) ---
_drives = load_drives(C, plan_mode=args.plan)
if _drives:
    _drives.check_mounted()
    _drives.print_status()
    if args.plan:
        _ex = SDP_DIR / "example_district" / "gee_shards" / "example.npz"
        print(f"  [PLAN] GEE shards would be written under:")
        print(f"         {_drives.plan(_ex)}")
        import sys as _sys; _sys.exit(0)

print(f"  GEE project  : {gee_cfg.get('project', '(NOT SET)')}")
print(f"  GEE out dir  : {gee_cfg.get('out_dir', 'data/gee_shards')}")
print(f"  SDP shard dir: {SDP_DIR}  (source of pixel coordinates)")
print(f"  Crop years   : {gee_cfg.get('crop_years', [2023])}")
print(f"  n_months     : {gee_cfg.get('n_months', 12)}")
print(f"  Compositing  : {gee_cfg.get('compositing', 'tile_scenes')}")
print(f"  cs_threshold : {gee_cfg.get('cs_threshold', 0.6)}")
print(f"  Workers      : {gee_cfg.get('workers', 4)}")
print("SECTION 3: ✓ Config loaded\n")


# =============================================================================
# SECTION 4: BUILD ExtractConfig
# =============================================================================
print("=" * 70)
print("SECTION 4: BUILDING ExtractConfig")
print("=" * 70)

cfg = ExtractConfig(
    out_dir          = gee_cfg.get("out_dir", "data/gee_shards"),
    gee_project      = gee_cfg["project"],
    crop_years       = gee_cfg.get("crop_years", [2023]),
    start_month      = gee_cfg.get("start_month", 6),
    n_months         = gee_cfg.get("n_months", 12),
    passes_per_month = gee_cfg.get("passes_per_month", 3),
    cs_threshold     = gee_cfg.get("cs_threshold", 0.6),
    s1_window_days   = gee_cfg.get("s1_window_days", 5),
    dw_window_days   = gee_cfg.get("dw_window_days", 5),
    s1_fallback_dates= gee_cfg.get("s1_fallback_dates", True),
    dedupe_same_day  = gee_cfg.get("dedupe_same_day", True),
    tile_deg         = gee_cfg.get("tile_deg", 0.06),
    n_tiles          = gee_cfg.get("n_tiles", 100),
    points_per_tile  = gee_cfg.get("points_per_tile", 64),
    workers          = gee_cfg.get("workers", 4),
    seed             = gee_cfg.get("seed", 42),
    scale            = gee_cfg.get("scale", 10.0),
    tile_scale       = gee_cfg.get("tile_scale", 4),
    with_worldcereal = gee_cfg.get("with_worldcereal", False),
    same_points_across_years = gee_cfg.get("same_points_across_years", True),
    compositing      = gee_cfg.get("compositing", "dekad"),
    era5_bilinear    = gee_cfg.get("era5_bilinear", True),
    srtm_bilinear    = gee_cfg.get("srtm_bilinear", True),
)

T = cfg.n_months * cfg.passes_per_month
print(f"  T (timesteps)      : {T}  ({cfg.n_months} months × {cfg.passes_per_month} passes)")
print(f"  Compositing mode   : {cfg.compositing}")
print(f"  With WorldCereal   : {cfg.with_worldcereal}")
print("SECTION 4: ✓ ExtractConfig ready\n")


# =============================================================================
# SECTION 5: CHECK-ACCESS MODE
# =============================================================================
if args.check_access:
    print("=" * 70)
    print("SECTION 5: GEE ACCESS CHECK")
    print("=" * 70)
    print("  Running GEE access check ...")
    check_access(cfg.gee_project)
    print("SECTION 5: ✓ GEE access OK — ready to extract\n")
    sys.exit(0)


# =============================================================================
# SECTION 5: SCAN SDP SHARDS
# =============================================================================
print("=" * 70)
print("SECTION 5: SCANNING SDP SHARDS")
print("=" * 70)

if not SDP_DIR.exists():
    raise FileNotFoundError(
        f"\n[gee_extract] ERROR: SDP shard directory not found: '{SDP_DIR}'\n"
        f"  Run prepare_sdp_data.py first to generate SDP shards, then run this script."
    )

# New district structure: npz_shards/{district}/sdp_shards/*.npz
# Legacy flat structure: sdp_shards/*.npz — detected by absence of sdp_shards subdir
sdp_shards = sorted(SDP_DIR.glob("*/sdp_shards/**/*.npz"))
if not sdp_shards:
    sdp_shards = sorted(SDP_DIR.rglob("*.npz"))
if not sdp_shards:
    raise FileNotFoundError(
        f"\n[gee_extract] ERROR: No .npz files found under '{SDP_DIR}'\n"
        f"  Run prepare_sdp_data.py first."
    )

if args.limit:
    sdp_shards = sdp_shards[:args.limit]
if args.debug_one:
    sdp_shards = sdp_shards[:1]

print(f"  SDP shard root    : {SDP_DIR}")
print(f"  Shards found      : {len(sdp_shards)}")
print(f"  GEE output root   : {cfg.out_dir}")
print("SECTION 5: ✓ Shard list ready\n")


# =============================================================================
# SECTION 6: HELPER — extract one SDP shard via GEE
# =============================================================================

_BBOX_PAD_DEG = 0.001   # ~100 m padding around pixel cloud (reduces GEE edge effects)


def _shard_to_gee(sdp_path: Path, default_year: int) -> tuple:
    """
    Extract GEE time series at the same pixels as one SDP shard.

    Args:
        sdp_path      Path to the SDP .npz shard
        default_year  Fallback crop year if the shard has no 'crop_year' key

    Returns:
        (sdp_path, status_str)   status is "skipped", "done", or "empty"
    """
    # --- Determine output path ---
    # New structure: SDP_DIR/{district}/sdp_shards/{tile}.npz
    #            → GEE at:  SDP_DIR/{district}/gee_shards/{tile}.npz
    # Legacy flat: SDP_DIR/{tile}.npz → GEE at: cfg.out_dir/{tile}.npz
    rel_path = sdp_path.relative_to(SDP_DIR)
    _parts   = rel_path.parts
    if len(_parts) >= 2 and _parts[-2] == "sdp_shards":
        # New district structure
        _gee_base = SDP_DIR / _parts[0] / "gee_shards"
    else:
        # Legacy flat structure
        _gee_base = Path(cfg.out_dir)
    out_path = _gee_base / rel_path.name
    # Check both drives for an existing valid copy before writing.
    _existing = (_drives.find_existing(out_path) if _drives
                 else (out_path if out_path.exists() else None))
    if _existing is not None:
        # Integrity check: a truncated/empty write leaves a corrupt NPZ.
        try:
            _z = np.load(_existing, allow_pickle=False)
            _ = _z["x"]; _ = _z["latlon"]   # required keys
            return sdp_path, "skipped"
        except Exception as _e:
            print(f"  [WARN] {_existing.name}: corrupt/incomplete ({_e}) — re-extracting")
            try:
                _existing.unlink()
            except OSError:
                pass

    # Pick the write target drive for this shard.
    if _drives:
        _gee_base = _drives.pick_write(out_path).parent
        out_path  = _gee_base / rel_path.name
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # --- Load SDP shard ---
    try:
        z = np.load(sdp_path, allow_pickle=False)
    except Exception as e:
        return sdp_path, f"error:load:{e}"

    if "latlon" not in z:
        return sdp_path, "error:no_latlon"

    latlon   = z["latlon"]           # (N, 2)  [lat, lon]
    district = str(z["district"]) if "district" in z else ""
    year     = int(z["crop_year"])   if "crop_year" in z else default_year

    # --- Build explicit pixel list ([{lat, lon}, ...]) ---
    points = [{"lat": float(ll[0]), "lon": float(ll[1])} for ll in latlon]

    # --- Bounding box that covers all pixels (with padding) ---
    lats = latlon[:, 0]
    lons = latlon[:, 1]
    bbox = (
        float(lons.min()) - _BBOX_PAD_DEG,
        float(lats.min()) - _BBOX_PAD_DEG,
        float(lons.max()) + _BBOX_PAD_DEG,
        float(lats.max()) + _BBOX_PAD_DEG,
    )

    # extract_tile writes to: cfg.out_dir / f"{tile_id}.npz"
    # Point cfg.out_dir at the per-district gee_shards subdir so the file lands in the
    # right place: npz_shards/{district}/gee_shards/{tile_stem}.npz
    tile_stem = rel_path.stem   # e.g. "T43PGS__r0012_c0023"

    from dataclasses import replace as _dc_replace
    _call_cfg = _dc_replace(cfg, out_dir=str(_gee_base))   # _gee_base already points to picked drive

    result = extract_tile(
        tile_id  = tile_stem,
        bbox     = bbox,
        year     = year,
        cfg      = _call_cfg,
        points   = points,
        district = district,
    )
    if result is None:
        return sdp_path, "empty"

    # --- Verify pixel count ---
    try:
        z_gee = np.load(result, allow_pickle=False)
        if "x" in z_gee:
            n_gee = z_gee["x"].shape[0]
            n_sdp = len(points)
            if n_gee < n_sdp:
                print(f"  [WARN] {sdp_path.name}: GEE returned {n_gee}/{n_sdp} pixels "
                      f"(some may fall outside coverage)")
        elif "empty" in z_gee:
            return sdp_path, "empty"
    except Exception:
        pass

    return sdp_path, "done"


# =============================================================================
# SECTION 7: RUN EXTRACTION
# =============================================================================
print("=" * 70)
print("SECTION 7: RUNNING GEE EXTRACTION")
print("=" * 70)

# Initialize GEE (do this once in the main thread before any ThreadPoolExecutor)
print(f"  Initializing GEE project: {cfg.gee_project} ...")
init_ee(cfg.gee_project)
print(f"  GEE initialized ✓")

default_year = cfg.crop_years[0]
n_total  = len(sdp_shards)
n_done   = 0
n_skip   = 0
n_empty  = 0
n_error  = 0
t_start  = time.time()

if args.debug_one:
    # Single-threaded — full tracebacks visible
    print(f"\n  DEBUG MODE: extracting 1 shard (no threads, full errors visible)")
    sdp_path = sdp_shards[0]
    print(f"  → {sdp_path.name}")
    path, status = _shard_to_gee(sdp_path, default_year)
    print(f"  Status: {status}")
    print("SECTION 7: ✓ Debug extraction done\n")

else:
    n_workers = 1 if args.limit and args.limit <= 2 else min(cfg.workers, n_total)
    print(f"  Extracting {n_total} shards with {n_workers} worker(s) ...")
    print(f"  (Re-run is safe — already-finished shards are skipped)\n")

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futures = {pool.submit(_shard_to_gee, p, default_year): p
                   for p in sdp_shards}
        for i, fut in enumerate(as_completed(futures), 1):
            sdp_path = futures[fut]
            try:
                _, status = fut.result()
            except Exception as e:
                status = f"error:{e}"
            if status == "skipped":
                n_skip += 1
            elif status == "done":
                n_done += 1
            elif status == "empty":
                n_empty += 1
            else:
                n_error += 1
                print(f"  [ERROR] {sdp_path.name}: {status}")

            if i % max(1, n_total // 10) == 0 or i == n_total:
                elapsed = time.time() - t_start
                rate    = i / max(1, elapsed)
                eta     = (n_total - i) / max(1e-3, rate)
                print(f"  [{i:4d}/{n_total}]  done={n_done} skip={n_skip} "
                      f"empty={n_empty} err={n_error}  "
                      f"elapsed={elapsed:.0f}s  ETA={eta:.0f}s")

    print("\nSECTION 7: ✓ Extraction complete\n")


# =============================================================================
# SECTION 8: SUMMARY
# =============================================================================
print("=" * 70)
print("SECTION 8: SUMMARY")
print("=" * 70)

gee_out = Path(cfg.out_dir)
n_shards_out = len(list(gee_out.rglob("*.npz")))
elapsed = time.time() - t_start

print(f"  SDP source dir : {SDP_DIR}")
print(f"  GEE output dir : {gee_out}")
print(f"  GEE shards     : {n_shards_out}")
if not args.debug_one:
    print(f"  Done  : {n_done}")
    print(f"  Skipped (already done) : {n_skip}")
    print(f"  Empty (no pixels)      : {n_empty}")
    print(f"  Errors                 : {n_error}")
    print(f"  Elapsed : {elapsed:.0f}s")
print()
print("  NEXT STEPS:")
print("  1. Verify a GEE shard matches its SDP shard:")
print("     python -c \"")
print("       import numpy as np")
print(f"       g = np.load('{gee_out}/cy2023/YOUR_SHARD.npz')")
print(f"       s = np.load('{SDP_DIR}/cy2023/YOUR_SHARD.npz')")
print("       print('GEE pixels:', g['x'].shape, '  SDP pixels:', s['x'].shape)\"")
print()
print("  2. Run KD training with paired data:")
print("     python kd_train.py --config configs/kd_sdp.yaml")
print("=" * 70)
print("Done.")

#!/usr/bin/env python3
"""
patch_boa_offset_from_stac.py
==============================
Standalone script: check the STAC metadata flag `earthsearch:boa_offset_applied`
for each raw Sentinel-2 granule and apply the BOA +1000 correction to the raw
GeoTIFFs if the flag says the offset has NOT been applied yet.

BACKGROUND
----------
ESA's L2A processing baseline ≥ 04.00 (from 2022-01-25) adds a +1000 offset to
all reflectance bands to avoid negative stored integers.  Element84's STAC API
(earth-search.aws.element84.com) downloads sometimes already reverse this offset
before writing the GeoTIFF (`earthsearch:boa_offset_applied = True`), and sometimes
they don't (`earthsearch:boa_offset_applied = False`).

The pipeline's `s2_reader.py` uses a data-driven approach (1st percentile of B2 > 1000)
to detect and subtract the offset, but that is a heuristic that can fire incorrectly.
This script uses the authoritative STAC flag to determine whether a correction is needed
and patches the raw GeoTIFFs on disk so the pipeline sees clean, offset-free tiles.

DECISION LOGIC
--------------
  boa_offset_applied = True   → Element84 already subtracted 1000.  Skip — files are correct.
  boa_offset_applied = False  → Offset still present.  Subtract 1000 from reflectance bands
                                 (B02–B12 excl. SCL) and clip to 0.
  flag missing / unknown      → Report and skip.  The pipeline's data-driven fallback handles it.
  date < 2022-01-25           → Pre-baseline-4.  No offset ever.  Always skip.

HOW THE FLAG IS FOUND (in order of priority)
---------------------------------------------
  1. `stac_item.json` in the granule directory — written by the download script if it saved
     the full STAC item alongside the GeoTIFFs.
  2. Query the Element84 STAC API using the granule directory name as the STAC item ID.
  3. Unknown (skipped with a warning).

USAGE
-----
    # Dry run — only report, touch nothing
    python scripts/patch_boa_offset_from_stac.py --s2-root /data/s2 --dry-run

    # Apply corrections in-place
    python scripts/patch_boa_offset_from_stac.py --s2-root /data/s2

    # Read root from config
    python scripts/patch_boa_offset_from_stac.py --config configs/kd_sdp.yaml [--dry-run]

    # Limit STAC queries to avoid rate-limiting
    python scripts/patch_boa_offset_from_stac.py --s2-root /data/s2 --max-stac-queries 200

SAFETY
------
  - Rewrites each corrected file atomically: write to a `.tmp` file, then rename.
  - Only reflectance bands are modified (B02–B12 excluding SCL).
  - Only subtraction + clip to 0 — no other change.
  - `--dry-run` performs no writes.
"""

import argparse
import datetime as dt
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import rasterio
from rasterio.transform import from_bounds

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

STAC_URL       = "https://earth-search.aws.element84.com/v1"
COLLECTION     = "sentinel-2-l2a"
BOA_FLAG_KEY   = "earthsearch:boa_offset_applied"
BASELINE4_DATE = dt.date(2022, 1, 25)

# Band file stems that carry reflectance values (offset applies to these)
REFLECTANCE_STEMS = frozenset({
    "B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A",
    "B09", "B11", "B12",
})

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

ap = argparse.ArgumentParser(
    description="Check earthsearch:boa_offset_applied and patch raw S2 GeoTIFFs."
)
ap.add_argument("--s2-root",          default=None,
                help="Root of the raw S2 tile tree ({s2_root}/YYYY/MM/DD/granule/).")
ap.add_argument("--config",           default="configs/kd_sdp.yaml",
                help="YAML config (used to read s2_root when --s2-root not given).")
ap.add_argument("--dry-run",          action="store_true",
                help="Report what would change but do not write any files.")
ap.add_argument("--stac-url",         default=STAC_URL,
                help=f"Element84 STAC base URL (default: {STAC_URL}).")
ap.add_argument("--max-stac-queries", type=int, default=500,
                help="Max API calls to make (to avoid rate-limiting). Default 500.")
ap.add_argument("--verbose",          action="store_true",
                help="Print per-granule details even when no action is needed.")
args = ap.parse_args()

# ---------------------------------------------------------------------------
# Resolve s2_root
# ---------------------------------------------------------------------------

if args.s2_root:
    s2_root = Path(args.s2_root)
else:
    import yaml
    with open(args.config) as f:
        C = yaml.safe_load(f)
    s2_root = Path(C["sdp"]["s2_root"])

if not s2_root.exists():
    raise SystemExit(f"[ERROR] s2_root does not exist: {s2_root}")

print(f"\n{'='*72}")
print(f"  patch_boa_offset_from_stac.py")
print(f"  s2_root  : {s2_root}")
print(f"  dry-run  : {args.dry_run}")
print(f"  STAC URL : {args.stac_url}")
print(f"{'='*72}\n")

# ---------------------------------------------------------------------------
# STAC item lookup (tries local JSON first, then API)
# ---------------------------------------------------------------------------

_stac_query_count = 0


def _load_stac_item_json(granule_dir: Path) -> Optional[dict]:
    """Return parsed STAC item dict if a stac_item.json exists in the dir."""
    for name in ("stac_item.json", "item.json", "metadata.json"):
        p = granule_dir / name
        if p.exists():
            try:
                with open(p) as fh:
                    return json.load(fh)
            except Exception:
                pass
    return None


import re as _re

# Matches granule names like S2A_MSI_REFLECTANCE_T43PGS_20250603
# or any name containing T<2digit><letter><2digit><2letter>_<8digits>
_GRANULE_RE = _re.compile(
    r"T(?P<mgrs>[0-9]{2}[A-Z][A-Z]{2})_(?P<date>[0-9]{8})$",
    _re.IGNORECASE,
)

# Cache: (mgrs, date_str) → Optional[bool]
_stac_cache: dict = {}


def _parse_granule_name(granule_name: str):
    """Return (mgrs, date_str YYYYMMDD) parsed from the granule folder name, or (None, None)."""
    m = _GRANULE_RE.search(granule_name)
    if m:
        return m.group("mgrs").upper(), m.group("date")
    return None, None


def _query_stac_by_tile_date(mgrs: str, date_str: str, stac_base: str) -> Optional[bool]:
    """
    Search the Element84 STAC API for a sentinel-2-l2a item matching the MGRS
    tile and acquisition date, and return the boa_offset_applied flag.

    Uses the /search endpoint with s2:mgrs_tile + datetime filters.
    Returns True/False if the flag is found, None otherwise.
    """
    global _stac_query_count
    if _stac_query_count >= args.max_stac_queries:
        return None

    cache_key = (mgrs, date_str)
    if cache_key in _stac_cache:
        return _stac_cache[cache_key]

    try:
        import urllib.request

        # Build the date range: the acquisition date only (next day as end)
        y, mo, d = int(date_str[:4]), int(date_str[4:6]), int(date_str[6:8])
        date_obj  = dt.date(y, mo, d)
        date_next = date_obj + dt.timedelta(days=1)
        datetime_param = f"{date_obj.isoformat()}T00:00:00Z/{date_next.isoformat()}T00:00:00Z"

        payload = json.dumps({
            "collections": [COLLECTION],
            "datetime":    datetime_param,
            "query":       {"s2:mgrs_tile": {"eq": mgrs}},
            "fields":      {"include": [f"properties.{BOA_FLAG_KEY}"]},
            "limit":       1,
        }).encode()

        url = f"{stac_base}/search"
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            _stac_query_count += 1
            result = json.loads(resp.read().decode())

        features = result.get("features") or result.get("items") or []
        flag = None
        if features:
            props = features[0].get("properties", {})
            if BOA_FLAG_KEY in props:
                flag = bool(props[BOA_FLAG_KEY])

        _stac_cache[cache_key] = flag
        return flag

    except Exception:
        _stac_query_count += 1
        _stac_cache[cache_key] = None
        return None


def _boa_flag(granule_dir: Path, granule_name: str) -> Optional[bool]:
    """
    Return the `earthsearch:boa_offset_applied` flag for this granule.

    Returns:
        True   — Element84 already subtracted 1000.
        False  — offset still present; this script should apply it.
        None   — flag not found (skip; pipeline data-driven fallback handles it).
    """
    # 1. Try local JSON (if download script saved it)
    item = _load_stac_item_json(granule_dir)
    if item is not None:
        props = item.get("properties", {})
        if BOA_FLAG_KEY in props:
            return bool(props[BOA_FLAG_KEY])

    # 2. Parse MGRS tile + date from folder name and search the STAC API
    mgrs, date_str = _parse_granule_name(granule_name)
    if mgrs and date_str:
        flag = _query_stac_by_tile_date(mgrs, date_str, args.stac_url)
        if flag is not None:
            return flag

    return None   # unknown


# ---------------------------------------------------------------------------
# Granule date extractor from directory path
# ---------------------------------------------------------------------------

def _granule_date(day_dir: Path) -> Optional[dt.date]:
    """Extract date from the YYYY/MM/DD path components above the granule dir."""
    try:
        day   = int(day_dir.name)
        month = int(day_dir.parent.name)
        year  = int(day_dir.parent.parent.name)
        return dt.date(year, month, day)
    except (ValueError, OverflowError):
        return None


# ---------------------------------------------------------------------------
# In-place GeoTIFF patch: subtract 1000 and clip to 0
# ---------------------------------------------------------------------------

def _patch_geotiff(tif_path: Path, dry_run: bool) -> bool:
    """
    Subtract 1000 from all pixels (excluding nodata) and clip to 0.

    Writes atomically (temp file → rename).
    Returns True if the file was (or would be) modified.
    """
    with rasterio.open(tif_path) as src:
        profile = src.profile.copy()
        data    = src.read()           # (bands, H, W)  — keep dtype (int16 or uint16)
        nodata  = src.nodata

    # Identify valid pixels
    if nodata is not None:
        valid = data != nodata
    else:
        valid = np.ones(data.shape, dtype=bool)

    # Apply correction only to valid pixels
    corrected = data.astype(np.int32)   # promote to avoid int16 underflow
    corrected[valid] -= 1000
    corrected[valid]  = np.clip(corrected[valid], 0, None)
    corrected         = corrected.astype(data.dtype)

    if np.array_equal(corrected, data):
        return False   # no change (data was already 0 or exactly 1000 less)

    if dry_run:
        return True    # would have changed

    # Write atomically via temp file
    tmp_fd, tmp_path = tempfile.mkstemp(
        suffix=".tmp", dir=tif_path.parent, prefix=tif_path.stem + "_"
    )
    os.close(tmp_fd)
    try:
        with rasterio.open(tmp_path, "w", **profile) as dst:
            dst.write(corrected)
        shutil.move(tmp_path, tif_path)
    except Exception:
        Path(tmp_path).unlink(missing_ok=True)
        raise

    return True


# ---------------------------------------------------------------------------
# Main scan loop
# ---------------------------------------------------------------------------

n_granules   = 0
n_skipped_pre2022  = 0
n_already_ok       = 0   # boa_offset_applied = True
n_patched          = 0   # boa_offset_applied = False → corrected
n_unknown          = 0   # flag missing
n_errors           = 0

unknown_list = []
patched_list = []

for year_dir in sorted(s2_root.iterdir()):
    if not year_dir.is_dir():
        continue
    try:
        year = int(year_dir.name)
    except ValueError:
        continue

    for month_dir in sorted(year_dir.iterdir()):
        if not month_dir.is_dir():
            continue
        try:
            month = int(month_dir.name)
        except ValueError:
            continue

        for day_dir in sorted(month_dir.iterdir()):
            if not day_dir.is_dir():
                continue

            acq_date = _granule_date(day_dir)
            if acq_date is None:
                continue

            for granule_dir in sorted(day_dir.iterdir()):
                if not granule_dir.is_dir():
                    continue

                n_granules += 1
                gname = granule_dir.name

                # Pre-baseline-4: no offset ever
                if acq_date < BASELINE4_DATE:
                    n_skipped_pre2022 += 1
                    if args.verbose:
                        print(f"  [PRE-2022] {acq_date}  {gname}")
                    continue

                # Look up the STAC flag
                flag = _boa_flag(granule_dir, gname)

                if flag is True:
                    # Already corrected by Element84 — nothing to do
                    n_already_ok += 1
                    if args.verbose:
                        print(f"  [OK    ] {acq_date}  {gname}  boa_offset_applied=True")
                    continue

                if flag is None:
                    # Cannot determine — skip
                    n_unknown += 1
                    unknown_list.append((str(acq_date), gname))
                    print(f"  [UNKNOWN] {acq_date}  {gname}  "
                          f"(flag missing; pipeline data-driven fallback will handle)")
                    continue

                # flag is False → offset NOT yet applied; patch reflectance GeoTIFFs
                print(f"  [PATCH ] {acq_date}  {gname}  boa_offset_applied=False"
                      + ("  (dry-run)" if args.dry_run else ""))

                any_changed = False
                for tif in sorted(granule_dir.glob("*.tif")):
                    stem = tif.stem.upper()
                    if stem not in REFLECTANCE_STEMS:
                        if args.verbose:
                            print(f"           skip {tif.name} (not a reflectance band)")
                        continue
                    try:
                        changed = _patch_geotiff(tif, dry_run=args.dry_run)
                        if changed:
                            any_changed = True
                            if args.verbose or args.dry_run:
                                action = "would patch" if args.dry_run else "patched"
                                print(f"           {action}: {tif.name}")
                    except Exception as exc:
                        n_errors += 1
                        print(f"  [ERROR ] {tif}: {exc}")

                if any_changed or not args.dry_run:
                    n_patched += 1
                    patched_list.append((str(acq_date), gname))

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

print(f"\n{'='*72}")
print(f"  Summary")
print(f"{'='*72}")
print(f"  Granules scanned       : {n_granules}")
print(f"  Pre-2022 (skipped)     : {n_skipped_pre2022}")
print(f"  Already OK (flag=True) : {n_already_ok}")
print(f"  Patched   (flag=False) : {n_patched}"
      + ("  (dry-run — no files written)" if args.dry_run else ""))
print(f"  Unknown flag (skipped) : {n_unknown}")
print(f"  Errors                 : {n_errors}")
print(f"  STAC API queries made  : {_stac_query_count}")
print()

if unknown_list:
    print(f"  Granules with unknown STAC flag ({len(unknown_list)}):")
    for date_s, gname in unknown_list[:20]:
        print(f"    {date_s}  {gname}")
    if len(unknown_list) > 20:
        print(f"    ... and {len(unknown_list) - 20} more")
    print()
    print("  For unknowns: the pipeline's data-driven BOA detection (_boa_offset in")
    print("  s2_reader.py) will handle these.  Run verify_boa_offset.py to confirm.")

if patched_list and not args.dry_run:
    print(f"\n  Patched granules ({len(patched_list)}):")
    for date_s, gname in patched_list[:20]:
        print(f"    {date_s}  {gname}")
    if len(patched_list) > 20:
        print(f"    ... and {len(patched_list) - 20} more")

if args.dry_run and patched_list:
    print(f"\n  DRY RUN — {len(patched_list)} granule(s) would be patched.")
    print("  Re-run without --dry-run to apply corrections.")

print(f"\n{'='*72}\n")

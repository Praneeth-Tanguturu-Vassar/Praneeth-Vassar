#!/usr/bin/env python3
"""
scripts/check_districts.py — Pre-flight check before prepare_sdp_geotiff.py.

For every enabled district in districts_config, prints:
  - Number of MGRS tiles and sub-tiles
  - ASCII map of which sub-tiles have valid S2 coverage
  - Month-by-month S2 acquisition counts for the training window
  - PASS / FAIL for temporal completeness (requires data up to last_month − 2)

Usage:
    python scripts/check_districts.py --config configs/kd_sdp.yaml

Run this BEFORE prepare_sdp_geotiff.py so you know:
  1. How many sub-tiles exist (determines max shards you can produce)
  2. Whether the S2 data covers enough of the training year to be usable
"""

import sys
import json
import math
import re as _re
import datetime as dt
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
import yaml
import rasterio
from rasterio.enums import Resampling

from data_prep.sdp.s2_reader import scan_s2_dir


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_MGRS_RE    = _re.compile(r'T\d{2}[A-Z]{3}')   # e.g. T43PGS, T44PKB
_MAP_WIDTH  = 72   # max chars per row in the ASCII sub-tile map


# ---------------------------------------------------------------------------
# Helpers — calendar
# ---------------------------------------------------------------------------

def _add_months(year: int, month: int, n: int):
    """Add n months to (year, month), returns (year, month)."""
    total = year * 12 + (month - 1) + n
    return total // 12, total % 12 + 1


def _training_end(crop_year: int, start_month: int, n_months: int):
    """Last (year, month) in the training window."""
    return _add_months(crop_year, start_month, n_months - 1)


def _required_min_ym(crop_year: int, start_month: int, n_months: int):
    """
    Minimum acceptable (year, month) for temporal completeness check.
    = training end − 2 months.
    """
    end_y, end_m = _training_end(crop_year, start_month, n_months)
    total = end_y * 12 + (end_m - 1) - 2
    return total // 12, total % 12 + 1


def _month_label(year: int, month: int) -> str:
    return f"{dt.date(year, month, 1).strftime('%b')}-{year % 100:02d}"


# ---------------------------------------------------------------------------
# Sub-tile ASCII map
# ---------------------------------------------------------------------------

def _build_subtile_map(ref_path: Path, sub_tile_px: int, mgrs_key: str):
    """
    Open ref_path at sub-tile resolution (1 pixel per sub-tile) and build
    an ASCII map showing which sub-tiles contain valid S2 pixels.

    Returns (n_rows, n_cols, n_valid, total, map_lines).
    """
    try:
        with rasterio.open(ref_path) as ds:
            H, W    = ds.height, ds.width
            n_rows  = math.ceil(H / sub_tile_px)
            n_cols  = math.ceil(W / sub_tile_px)
            nodata  = ds.nodata if ds.nodata is not None else 0
            # Read at exactly one pixel per sub-tile
            arr = ds.read(
                1,
                out_shape=(n_rows, n_cols),
                resampling=Resampling.nearest,
            )
            valid_map = (arr != nodata) & (arr > 0)
    except Exception as e:
        return 0, 0, 0, 0, [f"    [ERROR reading {ref_path.name}]: {e}"]

    total   = n_rows * n_cols
    n_valid = int(valid_map.sum())

    # Downscale to _MAP_WIDTH cols for display
    scale     = max(1, math.ceil(n_cols / _MAP_WIDTH))
    disp_cols = math.ceil(n_cols / scale)
    disp_rows = math.ceil(n_rows / scale)

    # Pad valid_map to multiples of scale, then block-mean
    pc = disp_cols * scale
    pr = disp_rows * scale
    padded         = np.zeros((pr, pc), dtype=float)
    padded[:n_rows, :n_cols] = valid_map.astype(float)
    disp = padded.reshape(disp_rows, scale, disp_cols, scale).mean(axis=(1, 3))

    lines = []
    lines.append(f"    MGRS {mgrs_key}:  {n_rows} × {n_cols} sub-tiles = {total:,} total  "
                 f"|  valid: {n_valid:,} ({100 * n_valid / max(total, 1):.0f}%)")
    if scale > 1:
        lines.append(f"    Map: 1 char = {scale}×{scale} sub-tiles    █ all-valid  ▓ partial  ░ sparse  · nodata")
    else:
        lines.append("    Map: 1 char = 1 sub-tile    █ valid  · nodata")
    lines.append("    ┌" + "─" * disp_cols + "┐")
    for row in disp:
        chars = ""
        for v in row:
            if   v >= 0.9: chars += "█"
            elif v >= 0.6: chars += "▓"
            elif v >= 0.2: chars += "░"
            else:           chars += "·"
        lines.append(f"    │{chars}│")
    lines.append("    └" + "─" * disp_cols + "┘")

    return n_rows, n_cols, n_valid, total, lines


# ---------------------------------------------------------------------------
# Temporal coverage check
# ---------------------------------------------------------------------------

def _check_temporal(s2_dates: list, crop_year: int, start_month: int, n_months: int):
    """
    Check whether S2 data covers enough of the training window.

    Policy: data must reach at least (training_end_month − 2).
    Returns (ok: bool, lines: list[str]).
    """
    end_y, end_m = _training_end(crop_year, start_month, n_months)
    req_y, req_m = _required_min_ym(crop_year, start_month, n_months)
    req_ym       = req_y * 12 + req_m

    # Count acquisitions per (year, month)
    counts: dict = {}
    for d in s2_dates:
        y, m = int(d[:4]), int(d[4:6])
        counts[(y, m)] = counts.get((y, m), 0) + 1

    # Training window months in order
    window_months = [_add_months(crop_year, start_month, i) for i in range(n_months)]

    # Latest month in window that has data
    covered_in_window = [(y, m) for (y, m) in window_months if counts.get((y, m), 0) > 0]
    if covered_in_window:
        latest_y, latest_m = max(covered_in_window)
        latest_ym          = latest_y * 12 + latest_m
    else:
        latest_y, latest_m = 0, 0
        latest_ym          = -1

    ok = latest_ym >= req_ym

    lines = []
    lines.append(f"\n    Training window: {_month_label(crop_year, start_month)} → "
                 f"{_month_label(end_y, end_m)}  ({n_months} months)")

    # Month header row (abbreviated)
    col_w = 7
    hdr = "    " + "".join(f"{_month_label(y, m):>{col_w}}" for y, m in window_months)
    lines.append(hdr)

    # Acquisition count row
    def _cell(y, m):
        cnt = counts.get((y, m), 0)
        if cnt > 0:
            return f"  {cnt:2d} ✓"
        else:
            return "   —  "

    cnt_row = "    " + "".join(_cell(y, m) for y, m in window_months)
    lines.append(cnt_row)

    lines.append("")
    if covered_in_window:
        lines.append(f"    Latest month with S2 data : {_month_label(latest_y, latest_m)}")
    else:
        lines.append("    Latest month with S2 data : (none — no data in window)")

    lines.append(f"    Required minimum           : {_month_label(req_y, req_m)}"
                 f"  (end {_month_label(end_y, end_m)} − 2)")

    if ok:
        lines.append(f"    Temporal coverage          : ✓  PASS")
    else:
        gap = req_ym - latest_ym
        lines.append(f"    Temporal coverage          : ✗  FAIL  "
                     f"(need {gap} more month(s) of S2 data)")

    return ok, lines


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    import argparse
    ap = argparse.ArgumentParser(
        description="Pre-flight check: district tile counts, sub-tile maps, temporal coverage.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--config", required=True, help="Path to kd_sdp.yaml")
    args = ap.parse_args()

    with open(args.config) as fh:
        c = yaml.safe_load(fh)

    sdp_cfg     = c["sdp"]
    gee_cfg     = c.get("gee", {})
    crop_years  = gee_cfg.get("crop_years", [2025])
    start_month = int(gee_cfg.get("start_month", 6))
    n_months    = int(gee_cfg.get("n_months", 12))
    sub_tile_px = int(sdp_cfg.get("sub_tile_px", 64))
    crop_year   = crop_years[0]

    end_y, end_m = _training_end(crop_year, start_month, n_months)
    req_y, req_m = _required_min_ym(crop_year, start_month, n_months)

    # S2 scan window — small pad on each side
    scan_start = dt.date(crop_year, start_month, 1) - dt.timedelta(days=5)
    scan_end   = dt.date(end_y, end_m, 1) + dt.timedelta(days=40)

    print("\n" + "=" * 70)
    print("DISTRICT PRE-FLIGHT CHECK")
    print("=" * 70)
    print(f"  Config           : {args.config}")
    print(f"  Crop year        : {crop_year}")
    print(f"  Training window  : {_month_label(crop_year, start_month)} → "
          f"{_month_label(end_y, end_m)}  ({n_months} months)")
    print(f"  Required minimum : {_month_label(req_y, req_m)}  "
          f"(end_month − 2 = {_month_label(end_y, end_m)} − 2)")
    print(f"  Sub-tile size    : {sub_tile_px} × {sub_tile_px} px")
    print()

    # ── Load district list ────────────────────────────────────────────────
    dc_path_raw = sdp_cfg.get("districts_config")
    india_root  = sdp_cfg.get("india_root")
    districts   = []  # list of (name, s2_root Path)

    if dc_path_raw and india_root:
        dc_path = Path(dc_path_raw)
        if not dc_path.is_absolute():
            dc_path = Path(_ROOT) / dc_path
        if not dc_path.exists():
            sys.exit(f"[ERROR] districts_config not found: {dc_path}")
        with open(dc_path) as fh:
            dc = json.load(fh)
        state      = dc.get("state", "AP")
        s2_sub     = dc.get("s2_subfolder", "Sentinel2")
        state_root = Path(india_root) / state
        for d in dc["districts"]:
            if not d.get("enabled", True):
                continue
            s2_root = state_root / d["name"] / s2_sub
            if not s2_root.exists():
                print(f"  [SKIP] {d['name']}: S2 folder not found — {s2_root}")
                continue
            districts.append((d["name"], s2_root))
    else:
        s2_root_raw = sdp_cfg.get("s2_root")
        district    = sdp_cfg.get("district", "unknown")
        if not s2_root_raw:
            sys.exit("[ERROR] Neither districts_config nor sdp.s2_root configured.")
        districts.append((district, Path(s2_root_raw)))

    if not districts:
        sys.exit("[ERROR] No districts found.")

    # ── Per-district check ────────────────────────────────────────────────
    total_subtiles    = 0
    total_valid_tiles = 0
    all_pass          = True
    district_results  = []

    for name, s2_root in districts:
        print("─" * 70)
        print(f"  District : {name}")
        print(f"  S2 root  : {s2_root}")

        # Scan available S2 dates
        s2_idx   = scan_s2_dir(str(s2_root), scan_start, scan_end)
        s2_dates = sorted(s2_idx.keys())

        print(f"  S2 dates : {len(s2_dates)}  ", end="")
        if s2_dates:
            print(f"({s2_dates[0]} → {s2_dates[-1]})")
        else:
            print("(none found)")

        # Discover unique MGRS tiles and their reference rasters
        granule_refs: dict = {}  # mgrs_key → Path of reference band
        for date_str, prods in s2_idx.items():
            for granule_key, bands in prods.items():
                m = _MGRS_RE.search(granule_key)
                mgrs_key = m.group() if m else granule_key
                if mgrs_key not in granule_refs:
                    ref_band = "B2" if "B2" in bands else \
                               next((b for b in bands if b != "SCL"), None)
                    if ref_band:
                        granule_refs[mgrs_key] = Path(bands[ref_band])

        print(f"  MGRS tiles: {len(granule_refs)}  ({sorted(granule_refs.keys())})")

        # Sub-tile maps
        dist_total = dist_valid = 0
        for mgrs_key in sorted(granule_refs):
            ref_path = granule_refs[mgrs_key]
            n_rows, n_cols, n_valid, total, map_lines = \
                _build_subtile_map(ref_path, sub_tile_px, mgrs_key)
            dist_total += total
            dist_valid += n_valid
            for line in map_lines:
                print(line)

        total_subtiles    += dist_total
        total_valid_tiles += dist_valid
        print(f"\n  Sub-tiles this district: {dist_total:,} total  |  {dist_valid:,} with valid S2 pixels")

        # Temporal coverage
        ok, temp_lines = _check_temporal(s2_dates, crop_year, start_month, n_months)
        for line in temp_lines:
            print(line)
        print()

        if not ok:
            all_pass = False

        district_results.append({
            "name":       name,
            "subtiles":   dist_total,
            "valid":      dist_valid,
            "dates":      len(s2_dates),
            "mgrs":       sorted(granule_refs.keys()),
            "temporal_ok": ok,
        })

    # ── Summary ───────────────────────────────────────────────────────────
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  {'District':<25}  {'MGRS tiles':>10}  {'Sub-tiles':>10}  "
          f"{'Valid':>8}  {'S2 dates':>8}  {'Temporal'}")
    print("  " + "─" * 68)
    for r in district_results:
        status = "✓ PASS" if r["temporal_ok"] else "✗ FAIL"
        print(f"  {r['name']:<25}  {len(r['mgrs']):>10}  {r['subtiles']:>10,}  "
              f"{r['valid']:>8,}  {r['dates']:>8}  {status}")
    print("  " + "─" * 68)
    print(f"  {'TOTAL':<25}  {'':>10}  {total_subtiles:>10,}  "
          f"{total_valid_tiles:>8,}")
    print()
    print(f"  At 256 px/shard  : up to {total_valid_tiles * 256:>14,} training pixels")
    print(f"  At 256 px/shard  : up to {total_valid_tiles:>14,} shards  (one per valid sub-tile)")
    print()
    if all_pass:
        print("  Temporal coverage : ✓  ALL DISTRICTS PASS — ready to run prepare_sdp_geotiff.py")
    else:
        failing = [r["name"] for r in district_results if not r["temporal_ok"]]
        print(f"  Temporal coverage : ✗  FAILING: {', '.join(failing)}")
        print(f"  → Download S2 data up to {_month_label(req_y, req_m)} for failing districts")
        print(f"    before running prepare_sdp_geotiff.py")
    print()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
prepare_multi_year.py — Prepare Kharif SDP shards for multiple crop years.

Reads configs/kharif_ap.yaml and runs the GEE_SDP_KD prepare_sdp_geotiff.py
pipeline for each year in season.years, writing shards to:
    paths.out_dir/{year}_kh/{district}/sdp_shards/{stem}.npz

After this, run merge_shards.py to rename stems with year suffix and merge
all years into paths.merged_dir (avoids stem collisions across years).

Usage:
    # From inside Seasonal_Finetune/
    python data/prepare_multi_year.py --config configs/kharif_ap.yaml
    python data/prepare_multi_year.py --config configs/kharif_ap.yaml --year 2024
    python data/prepare_multi_year.py --config configs/kharif_ap.yaml --dry-run
    python data/prepare_multi_year.py --config configs/kharif_ap.yaml --max-shards 100
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

# ---------------------------------------------------------------------------
# Locate GEE_SDP_KD — must be a sibling folder of Seasonal_Finetune/
# ---------------------------------------------------------------------------
_SF_ROOT    = Path(__file__).resolve().parent.parent   # Seasonal_Finetune/
_KD_ROOT    = _SF_ROOT.parent / "GEE_SDP_KD"
_PREP_SCRIPT = _KD_ROOT / "data_prep" / "prepare_sdp_geotiff.py"

if not _PREP_SCRIPT.exists():
    raise FileNotFoundError(
        f"prepare_sdp_geotiff.py not found at {_PREP_SCRIPT}.\n"
        f"Expected GEE_SDP_KD/ at: {_KD_ROOT}\n"
        f"Make sure Seasonal_Finetune/ and GEE_SDP_KD/ are sibling folders."
    )


def _build_temp_configs(cfg: dict, year: int, out_dir: str, tmp_dir: Path) -> str:
    """
    Build temporary kd_sdp.yaml + districts.json for one year.
    Returns path to the temp kd_sdp.yaml file.

    prepare_sdp_geotiff.py reads:
      sdp.india_root + sdp.districts_config → multi-district mode
      gee.crop_years, gee.start_month, gee.n_months → time window
      sdp.out_dir → where to write shards
      cache.dir → shared ERA5/SRTM cache
    """
    season   = cfg["season"]
    paths    = cfg["paths"]
    sdp      = cfg.get("sdp", {})
    dist_cfg = cfg["districts"]

    # --- Build districts.json (same format as GEE_SDP_KD/configs/districts.json) ---
    dist_json = {
        "_comment": f"Auto-generated for {year} Kharif fine-tuning.",
        "state":        dist_cfg.get("state", "AP"),
        "s2_subfolder": dist_cfg.get("s2_subfolder", "Sentinel2"),
        "s1_subfolder": dist_cfg.get("s1_subfolder", "SENTINEL1"),
        "districts": [
            {
                "name":       e["name"],
                "enabled":    e.get("enabled", True),
                "max_shards": e.get("max_shards", 150),
                "worldcover": e.get("worldcover", None),
            }
            for e in dist_cfg.get("entries", [])
        ],
    }
    dist_json_path = tmp_dir / f"districts_{year}_kh.json"
    dist_json_path.write_text(json.dumps(dist_json, indent=2))

    # --- Build kd_sdp.yaml style config ---
    # Support both india_roots (list, preferred) and india_root (single path, legacy).
    _india_roots = paths.get("india_roots") or [paths["india_root"]]
    sdp_section = {
        "india_roots":       _india_roots,
        "districts_config":  str(dist_json_path),
        "out_dir":           out_dir,
        "sub_tile_px":       int(sdp.get("sub_tile_px", 64)),
        "skip_era5_srtm":    bool(sdp.get("skip_era5_srtm", False)),
        "api_fail_threshold": int(sdp.get("api_fail_threshold", 20)),
        "api_retry_rounds":  int(sdp.get("api_retry_rounds", 3)),
    }
    _wc = sdp.get("worldcover_path")
    if _wc:
        sdp_section["worldcover_path"] = str(_wc)

    kd_cfg = {
        "sdp": sdp_section,
        "gee": {
            "crop_years":  [year],
            "start_month": int(season["start_month"]),
            "n_months":    int(season["n_months"]),
        },
        "cache": {
            "dir": paths["cache_dir"],
        },
    }

    kd_cfg_path = tmp_dir / f"kd_sdp_{year}_kh.yaml"
    kd_cfg_path.write_text(yaml.dump(kd_cfg, default_flow_style=False))
    return str(kd_cfg_path)


def run_year(year: int, cfg: dict, args) -> bool:
    """Run SDP prep for one year. Returns True on success."""
    paths    = cfg["paths"]
    sdp      = cfg.get("sdp", {})
    year_out = str(Path(paths["out_dir"]) / f"{year}_kh")

    print(f"\n{'='*70}")
    print(f"  YEAR {year} — Kharif season  "
          f"(start_month={cfg['season']['start_month']:02d}, "
          f"n_months={cfg['season']['n_months']})")
    print(f"  Output dir: {year_out}")
    print(f"{'='*70}")

    with tempfile.TemporaryDirectory(prefix=f"sf_prep_{year}_") as tmp_str:
        tmp_dir     = Path(tmp_str)
        kd_cfg_path = _build_temp_configs(cfg, year, year_out, tmp_dir)

        cmd = [
            sys.executable,
            str(_PREP_SCRIPT),
            "--config", kd_cfg_path,
            "--workers", str(sdp.get("workers", 4)),
        ]
        if args.dry_run:
            cmd.append("--dry-run")
        if args.max_shards is not None:
            cmd.extend(["--max-shards", str(args.max_shards)])
        if args.reprocess:
            cmd.append("--reprocess")

        print(f"  Command: {' '.join(cmd)}")
        if args.dry_run:
            print("  [DRY-RUN] Would execute the above command (subprocess not launched).")
            return True

        result = subprocess.run(cmd, cwd=str(_KD_ROOT))
        if result.returncode != 0:
            print(f"\n  [ERROR] Year {year} failed with return code {result.returncode}")
            return False

        print(f"\n  [OK] Year {year} complete → {year_out}")
        return True


def main():
    ap = argparse.ArgumentParser(
        description="Prepare Kharif SDP shards for multiple crop years.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--config",     required=True,       help="Path to kharif_ap.yaml")
    ap.add_argument("--year",       type=int, default=None,
                    help="Process only this year (default: all years in config)")
    ap.add_argument("--dry-run",    action="store_true",
                    help="Print commands without executing")
    ap.add_argument("--reprocess",  action="store_true",
                    help="Overwrite existing shards (passed to prepare_sdp_geotiff.py)")
    ap.add_argument("--max-shards", type=int, default=None,
                    help="Cap shards per year per district (passed through)")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    years = [args.year] if args.year else cfg["season"]["years"]

    print(f"\nKharif Multi-Year SDP Preparation")
    print(f"  Config     : {args.config}")
    print(f"  Years      : {years}")
    print(f"  Season     : start_month={cfg['season']['start_month']:02d}, "
          f"n_months={cfg['season']['n_months']}")
    print(f"  Out dir    : {cfg['paths']['out_dir']}")
    enabled = [e["name"] for e in cfg["districts"]["entries"] if e.get("enabled", True)]
    print(f"  Districts  : {enabled}")

    failed = []
    for year in years:
        ok = run_year(year, cfg, args)
        if not ok:
            failed.append(year)

    # --- Per-year per-district shard summary ---
    print(f"\n{'='*70}")
    print(f"  SHARD SUMMARY  (pixels/shard=1024)")
    print(f"{'='*70}")
    out_dir  = Path(cfg["paths"]["out_dir"])
    dist_cfg = cfg["districts"]
    enabled_dists = [e["name"] for e in dist_cfg.get("entries", []) if e.get("enabled", True)]
    total_all = 0
    for yr in years:
        year_root = out_dir / f"{yr}_kh"
        if not year_root.exists():
            print(f"  {yr}: (output dir not found)")
            continue
        yr_total = 0
        yr_lines = []
        for dist in enabled_dists:
            shard_dir = year_root / dist / "sdp_shards"
            n = len(list(shard_dir.glob("*.npz"))) if shard_dir.exists() else 0
            ms = next((e["max_shards"] for e in dist_cfg["entries"] if e["name"] == dist), "?")
            yr_lines.append(f"    {dist:<40}  {n:>4} / {ms} shards  ({n*1024:>8,} px)")
            yr_total += n
        print(f"  Year {yr}:")
        for ln in yr_lines:
            print(ln)
        print(f"    {'subtotal':<40}  {yr_total:>4} shards  ({yr_total*1024:>8,} px)")
        total_all += yr_total
    print(f"\n  {'ALL YEARS TOTAL':<44}  {total_all:>4} shards  ({total_all*1024:>8,} px)")

    print(f"\n{'='*70}")
    if failed:
        print(f"  FAILED years: {failed}")
        sys.exit(1)
    else:
        print(f"  All {len(years)} year(s) completed successfully.")
        print(f"\n  Next step:")
        print(f"    python data/merge_shards.py --config {args.config}")


if __name__ == "__main__":
    main()

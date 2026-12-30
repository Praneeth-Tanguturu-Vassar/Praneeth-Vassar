#!/usr/bin/env python3
"""
merge_shards.py — Rename and merge per-year SDP shards into one directory.

For each year in season.years, copies:
    paths.out_dir/{year}_kh/{district}/sdp_shards/{stem}.npz
  →
    paths.merged_dir/{district}/sdp_shards/{stem}_{year}kh.npz

Adding the year suffix avoids stem collisions when the same spatial tile
(same MGRS position) exists across multiple years. After merging, finetune.py
loads from paths.merged_dir and treats all years as one large dataset.

With dual-drive configured (drives: roots: [...] in kharif_ap.yaml):
  - Skips if the destination already exists on either drive.
  - Writes to drive[0] if it has ≥ min_free_gb free; else drive[1].
  - Writes atomically via .part → rename.

Usage:
    # From inside Seasonal_Finetune/
    python data/merge_shards.py --config configs/kharif_ap.yaml
    python data/merge_shards.py --config configs/kharif_ap.yaml --year 2024
    python data/merge_shards.py --config configs/kharif_ap.yaml --dry-run
    python data/merge_shards.py --config configs/kharif_ap.yaml --reprocess
    python data/merge_shards.py --config configs/kharif_ap.yaml --plan
"""

import argparse
import sys
from pathlib import Path

import yaml

# --- Bootstrap sys.path: SF first (owns utils/drives.py), KD second ---
_SF_ROOT = Path(__file__).resolve().parent.parent   # Seasonal_Finetune/
_KD_ROOT = _SF_ROOT.parent / "GEE_SDP_KD"
if str(_KD_ROOT) not in sys.path:
    sys.path.insert(0, str(_KD_ROOT))
if str(_SF_ROOT) not in sys.path:
    sys.path.insert(0, str(_SF_ROOT))   # SF ahead of KD so utils.drives resolves locally

from utils.drives import load_drives   # noqa: E402  → Seasonal_Finetune/utils/drives.py


def merge_year(year: int, cfg: dict, args, drives=None) -> tuple:
    """
    Copy shards for one year with year suffix added to stem.

    Returns:
        (n_copied, n_skipped, n_errors)
    """
    paths      = cfg["paths"]
    year_root  = Path(paths["out_dir"]) / f"{year}_kh"
    merged_dir = Path(paths["merged_dir"])
    suffix     = f"_{year}kh"

    # Also check mirrored year_root on drive[1] when drives are configured
    if drives is not None:
        all_shards = drives.glob_all_drives(year_root, "*/sdp_shards/*.npz")
    else:
        if not year_root.exists():
            print(f"  [WARN] Year dir not found: {year_root} — skipping year {year}")
            print(f"         Run: python data/prepare_multi_year.py --config configs/kharif_ap.yaml --year {year}")
            return 0, 0, 0
        all_shards = sorted(year_root.glob("*/sdp_shards/*.npz"))

    if not all_shards:
        print(f"  [WARN] No shards found for year {year} (checked {year_root})")
        return 0, 0, 0

    n_copied = n_skipped = n_errors = 0

    for src in all_shards:
        # src: {year_root}/{district}/sdp_shards/{stem}.npz
        # dst: {merged_dir}/{district}/sdp_shards/{stem}_{year}kh.npz

        # Determine the year_root that this src is under (may be on drive[1])
        _src_year_root = year_root
        if drives is not None:
            for i in range(len(drives.roots)):
                try:
                    _candidate = drives.mirror(year_root, i)
                    src.relative_to(_candidate)   # raises ValueError if not rooted here
                    _src_year_root = _candidate
                    break
                except (ValueError, Exception):
                    pass

        rel      = src.relative_to(_src_year_root)   # e.g. Nandyal/sdp_shards/T43PGS__r0012.npz
        new_name = src.stem + suffix + ".npz"         # T43PGS__r0012_2024kh.npz
        dst      = merged_dir / rel.parent / new_name

        # Skip check: look on both drives
        if not args.reprocess:
            _existing = (drives.find_existing(dst) if drives
                         else (dst if dst.exists() else None))
            if _existing is not None:
                n_skipped += 1
                continue

        if args.dry_run:
            _plan_msg = drives.plan(dst) if drives else f"→ {dst}"
            print(f"    [DRY-RUN]  {src.name}  →  {rel.parent / new_name}  {_plan_msg}")
            n_copied += 1
            continue

        try:
            if drives is not None:
                result = drives.atomic_copy(src, dst)
                if result is None:
                    n_skipped += 1   # found on other drive during race
                else:
                    n_copied += 1
            else:
                import shutil as _shutil
                dst.parent.mkdir(parents=True, exist_ok=True)
                _shutil.copy2(src, dst)
                n_copied += 1
        except Exception as e:
            print(f"    [ERROR] {src} → {dst}: {e}")
            n_errors += 1

    return n_copied, n_skipped, n_errors


def print_summary(merged_dir: Path, drives=None) -> None:
    """Print merged shard counts per district (checks both drives)."""
    print(f"\n  Merged shard counts (by district):")
    if drives is not None:
        all_shards = drives.glob_all_drives(merged_dir, "*/sdp_shards/*.npz")
        # Group by district name
        counts: dict = {}
        for f in all_shards:
            dist = f.parent.parent.name
            counts[dist] = counts.get(dist, 0) + 1
        if not counts:
            print(f"    (no shards found across both drives)")
            return
        for dist, n in sorted(counts.items()):
            print(f"    {dist}: {n} shards")
    else:
        if not merged_dir.exists():
            print(f"    (directory not found: {merged_dir})")
            return
        dist_dirs = sorted(d for d in merged_dir.iterdir() if d.is_dir())
        if not dist_dirs:
            print(f"    (no district subdirectories found)")
            return
        for dist_dir in dist_dirs:
            shard_dir = dist_dir / "sdp_shards"
            n = len(list(shard_dir.glob("*.npz"))) if shard_dir.exists() else 0
            print(f"    {dist_dir.name}: {n} shards")


def main():
    ap = argparse.ArgumentParser(
        description="Rename and merge per-year SDP shards into one merged directory.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--config",    required=True,      help="Path to kharif_ap.yaml")
    ap.add_argument("--year",      type=int, default=None,
                    help="Merge only this one year (default: all years in config)")
    ap.add_argument("--dry-run",   action="store_true", help="Print actions without copying")
    ap.add_argument("--reprocess", action="store_true", help="Overwrite existing merged shards")
    ap.add_argument("--plan",      action="store_true",
                    help="Show drive status and where merged shards would go, then exit")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # --- Dual-drive manager ---
    drives = load_drives(cfg, plan_mode=args.dry_run)
    if drives:
        drives.check_mounted()
        drives.print_status()
        if args.plan:
            merged_dir = Path(cfg["paths"]["merged_dir"])
            _ex = merged_dir / "example_district" / "sdp_shards" / "example_2024kh.npz"
            print(f"  [PLAN] Merged shards would be written to:")
            print(f"         {drives.plan(_ex)}")
            return

    years      = [args.year] if args.year else cfg["season"]["years"]
    merged_dir = Path(cfg["paths"]["merged_dir"])

    print(f"\nKharif Shard Merge")
    print(f"  Config     : {args.config}")
    print(f"  Years      : {years}")
    print(f"  Source     : {cfg['paths']['out_dir']}/<year>_kh/")
    print(f"  Merged dir : {merged_dir}")
    print(f"  Reprocess  : {args.reprocess}")
    print()

    total_copied = total_skipped = total_errors = 0

    for year in years:
        print(f"  Year {year} ...")
        n_c, n_s, n_e = merge_year(year, cfg, args, drives=drives)
        total_copied  += n_c
        total_skipped += n_s
        total_errors  += n_e
        action = "would copy" if args.dry_run else "copied"
        print(f"    {action}: {n_c}  skipped: {n_s}  errors: {n_e}")

    print(f"\n  Total — {('would copy' if args.dry_run else 'copied')}: {total_copied}"
          f"  skipped: {total_skipped}  errors: {total_errors}")

    if not args.dry_run:
        print_summary(merged_dir, drives=drives)

    if total_errors:
        print(f"\n  [ERROR] {total_errors} file(s) failed to copy.")
        sys.exit(1)
    else:
        print(f"\n  Merge complete.")
        if not args.dry_run and total_copied > 0:
            print(f"\n  Next step:")
            print(f"    python finetune.py --config {args.config}")


if __name__ == "__main__":
    main()

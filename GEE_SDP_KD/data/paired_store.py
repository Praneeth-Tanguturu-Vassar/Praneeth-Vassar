"""
paired_store.py — Paired SDP + GEE pixel dataset for Knowledge Distillation.

Each sample contains TWO preprocessings of the same geographic pixel:
  - SDP-preprocessed (student input):  SCL cloud masking, local composite
  - GEE-preprocessed (teacher input):  Cloud Score+ masking, GEE dekad composite

The student learns to produce embeddings that match the teacher's GEE embeddings
even though it only has access to SDP data at inference time.

Matching strategy:
  - SDP shards and GEE shards are paired by filename stem (e.g. "tile_001.npz")
  - Within each shard, GEE features have a 'pid' key (original SDP row index)
  - We sort GEE rows by pid to restore the original SDP ordering
  - Only pixels present in BOTH shards are returned (inner join by pid)

Non-optical band handling (ERA5, SRTM, DW):
  Student (SDP) bands at load time:
    - ERA5 (bands 12-13): fetched from Open-Meteo API in prepare_sdp_geotiff.py
      (skip_era5_srtm=false). Same source as the student at inference — no gap.
    - SRTM (bands 14-15): fetched from AWS Terrarium in prepare_sdp_geotiff.py.
      Slope computation (np.gradient) differs slightly from GEE's ee.Terrain.slope()
      (Horn's formula) — an intentional, bridgeable domain gap.
    - DW: SDP always stores 9 (missing) — no open-source real-time DW source exists.
      At load time, DW is overridden with GEE's GOOGLE/DYNAMICWORLD/V1 values so
      the student sees real land-cover signal during KD training.
  S1 (0-1), S2 (2-11), ERA5 (12-13), SRTM (14-15) and NDVI (16) stay from SDP.

Usage:
    from data.paired_store import PairedPixelDataset, paired_collate_fn
    dataset = PairedPixelDataset("data/sdp_shards", "data/gee_shards")
    loader  = DataLoader(dataset, batch_size=128, collate_fn=paired_collate_fn)
    batch   = next(iter(loader))
    # batch keys: 'x', 'dw', 'band_mask',          ← SDP (student, ERA5/SRTM/DW from GEE)
    #             'gee_x', 'gee_dw', 'gee_band_mask' ← GEE (teacher)
    #             'latlon', 'months'                 ← shared metadata

Note: 'x', 'dw', 'band_mask' are ALIASES for the SDP side.
      make_two_view_batch() and evaluate_encoder() use those keys unchanged.
"""
from __future__ import annotations

import glob
from pathlib import Path
from typing import List, Optional, Set

import numpy as np
import torch
from torch.utils.data import Dataset

from vge.constants import normalize, DW_MISSING

try:
    from utils.drives import DriveManager   # noqa: F401
except ImportError:
    DriveManager = None


# ===========================================================================
# Stem scanner — fast metadata scan, no pixel loads
# ===========================================================================

def scan_matched_stems(sdp_dir: str, gee_dir: str,
                       max_shards: Optional[int] = None,
                       drives: Optional["DriveManager"] = None) -> list:
    """
    Return a list of shard stems present in both sdp_dir and gee_dir.
    Does NOT load any pixel data — reads only filenames.
    Use this to split stems 70/30 before constructing PairedPixelDataset
    so the split happens at shard granularity (spatially independent).

    Args:
        sdp_dir     Path to SDP shard folder.
        gee_dir     Path to GEE shard folder.
        max_shards  If set, cap the returned list at this count.
        drives      DriveManager — when provided, searches both drives for shards.

    Returns:
        Sorted list of matched shard stem strings.
    """
    sdp_root = Path(sdp_dir)
    gee_root = Path(gee_dir)

    if drives is not None:
        _sdp_files = drives.glob_all_drives(sdp_root, "*/sdp_shards/**/*.npz")
        _gee_files = drives.glob_all_drives(gee_root, "*/gee_shards/**/*.npz")
        if not _sdp_files:
            _sdp_files = drives.glob_all_drives(sdp_root, "**/*.npz")
            _gee_files = drives.glob_all_drives(gee_root, "**/*.npz")
    else:
        # Auto-detect new district structure: {base}/*/sdp_shards/*.npz + */gee_shards/*.npz
        # Falls back to legacy flat rglob when the new subdir pattern finds nothing.
        _sdp_files = list(sdp_root.glob("*/sdp_shards/**/*.npz"))
        _gee_files = list(gee_root.glob("*/gee_shards/**/*.npz"))
        if not _sdp_files:
            _sdp_files = list(sdp_root.rglob("*.npz"))
            _gee_files = list(gee_root.rglob("*.npz"))

    gee_stems = {p.stem for p in _gee_files}
    matched = sorted(set(p.stem for p in _sdp_files if p.stem in gee_stems))
    if max_shards is not None:
        matched = matched[:max_shards]
    return matched


# ===========================================================================
# Dataset
# ===========================================================================

class PairedPixelDataset(Dataset):
    """
    In-memory dataset of pixel time series loaded from paired SDP + GEE shards.

    Args:
        sdp_dir     Path to folder containing SDP *.npz shards.
        gee_dir     Path to folder containing GEE *.npz shards (same stems as SDP).
        max_shards  If set, only the first N matched shard pairs are loaded.
        verbose     If True, print per-shard loading progress.
    """

    def __init__(self, sdp_dir: str, gee_dir: str,
                 max_shards: Optional[int] = None, verbose: bool = True,
                 include_stems: Optional[Set[str]] = None,
                 disable_era5: bool = False, disable_s2: bool = False,
                 drives: Optional["DriveManager"] = None):
        print(f"\n{'='*60}")
        print(f"[PairedPixelDataset] INITIALIZING PAIRED DATA STORE")
        print(f"{'='*60}")
        print(f"  SDP dir : {sdp_dir}")
        print(f"  GEE dir : {gee_dir}")
        print(f"  ERA5 disabled : {disable_era5}  (bands 12-13 forced to missing on student+teacher)")
        print(f"  S2 disabled   : {disable_s2}  (bands 2-11 + NDVI 16 forced to missing on student+teacher)")

        sdp_root = Path(sdp_dir)
        gee_root = Path(gee_dir)

        # --- Collect matched shard pairs ---
        # Auto-detect new district structure: {base}/*/sdp_shards/*.npz + */gee_shards/*.npz
        # Falls back to legacy flat rglob. When drives= is provided, search both drives.
        if drives is not None:
            sdp_files = drives.glob_all_drives(sdp_root, "*/sdp_shards/**/*.npz")
            if not sdp_files:
                sdp_files = drives.glob_all_drives(sdp_root, "**/*.npz")
            _gee_files = drives.glob_all_drives(gee_root, "*/gee_shards/**/*.npz")
            if not _gee_files:
                _gee_files = drives.glob_all_drives(gee_root, "**/*.npz")
        else:
            sdp_files = sorted(sdp_root.glob("*/sdp_shards/**/*.npz"))
            if not sdp_files:
                sdp_files = sorted(sdp_root.rglob("*.npz"))
            _gee_files = list(gee_root.glob("*/gee_shards/**/*.npz")) or list(gee_root.rglob("*.npz"))

        if not sdp_files:
            raise FileNotFoundError(
                f"\n[PairedPixelDataset] ERROR: No .npz shards found under '{sdp_dir}'.\n"
                f"  Run prepare_sdp_data.py first."
            )

        gee_index = {p.stem: p for p in _gee_files}
        print(f"  GEE shards found : {len(gee_index)}")

        pairs = []
        for sdp_path in sdp_files:
            # Skip shards not in the requested subset (train or val split)
            if include_stems is not None and sdp_path.stem not in include_stems:
                continue
            gee_path = gee_index.get(sdp_path.stem)
            if gee_path is not None:
                pairs.append((sdp_path, gee_path))
            else:
                if verbose:
                    print(f"  [WARN] No GEE shard for {sdp_path.name} — skipping")

        if not pairs:
            raise FileNotFoundError(
                f"\n[PairedPixelDataset] ERROR: No matched SDP/GEE shard pairs found.\n"
                f"  SDP dir  : {sdp_dir}\n"
                f"  GEE dir  : {gee_dir}\n"
                f"  Run gee_extract.py first to create GEE shards."
            )

        if max_shards is not None:
            pairs = pairs[:max_shards]

        print(f"  Matched shard pairs: {len(pairs)}")

        # --- Load all pairs into memory ---
        sdp_xs, sdp_dws, sdp_bms = [], [], []
        gee_xs, gee_dws, gee_bms = [], [], []
        latlons, monthss, gee_monthss = [], [], []
        T_ref = None
        n_total = 0

        for i, (sdp_path, gee_path) in enumerate(pairs):
            if verbose:
                print(f"  Loading pair {i+1}/{len(pairs)}: {sdp_path.name}", end="", flush=True)

            try:
                z_sdp = np.load(sdp_path, allow_pickle=False)
                z_gee = np.load(gee_path, allow_pickle=False)
            except Exception as e:
                print(f"  [WARN] Could not load pair ({sdp_path.name}): {e} — skipping")
                continue

            if "x" not in z_sdp or "x" not in z_gee:
                if verbose:
                    print(f"  — missing 'x' key, skipping")
                continue

            # NPZ decompresses lazily — wrap all data access to catch corrupted shards
            try:
                # --- GEE: sort rows by pid to restore original SDP ordering ---
                pid_gee = z_gee["pid"].astype(np.int64) if "pid" in z_gee else np.arange(z_gee["x"].shape[0])
                sort_idx = np.argsort(pid_gee)
                sorted_pids = pid_gee[sort_idx]

                n_sdp = z_sdp["x"].shape[0]
                n_gee = len(sorted_pids)
                T_sdp = z_sdp["x"].shape[1]
                T_gee = z_gee["x"].shape[1]

                # Warn on T mismatch (GEE and SDP should have same number of timesteps)
                if T_sdp != T_gee:
                    print(f"  [WARN] T mismatch in {sdp_path.name}: "
                          f"SDP T={T_sdp} vs GEE T={T_gee} — skipping")
                    continue

                if T_ref is None:
                    T_ref = T_sdp
                elif T_sdp != T_ref:
                    print(f"  [WARN] T mismatch across shards in {sdp_path.name}: "
                          f"expected {T_ref}, got {T_sdp} — skipping")
                    continue

                # --- Inner join: keep only pixels present in both shards ---
                # sorted_pids are row indices into the SDP shard (0-based)
                # All valid pids must be in [0, n_sdp)
                valid_pids_mask = (sorted_pids >= 0) & (sorted_pids < n_sdp)
                if not valid_pids_mask.all():
                    sorted_pids = sorted_pids[valid_pids_mask]
                    sort_idx    = sort_idx[valid_pids_mask]

                if len(sorted_pids) < n_sdp and verbose:
                    print(f"  [WARN] {sdp_path.name}: GEE has {len(sorted_pids)}/{n_sdp} pixels "
                          f"— using intersection only")

                if len(sorted_pids) == 0:
                    if verbose:
                        print(f"  — 0 paired pixels, skipping")
                    continue

                # SDP rows selected by pid
                sdp_x_raw = z_sdp["x"][sorted_pids].astype(np.float32)   # (M, T, 17)
                sdp_dw    = z_sdp["dw"][sorted_pids].astype(np.int64)     # (M, T)
                sdp_ll    = z_sdp["latlon"][sorted_pids].astype(np.float32)  # (M, 2)

                sdp_mo = z_sdp["months"].astype(np.float32)
                if sdp_mo.ndim == 1:
                    sdp_mo = np.broadcast_to(sdp_mo, (n_sdp, T_ref)).copy()
                sdp_mo = sdp_mo[sorted_pids]

                # GEE rows in sorted order
                gee_x_raw = z_gee["x"][sort_idx].astype(np.float32)      # (M, T, 17)
                gee_dw    = z_gee["dw"][sort_idx].astype(np.int64)        # (M, T)

                gee_mo = z_gee["months"].astype(np.float32)
                if gee_mo.ndim == 1:
                    gee_mo = np.broadcast_to(gee_mo, (n_gee, T_ref)).copy()
                gee_mo = gee_mo[sort_idx]

                # --- Override SDP DW with GEE values ---
                # Bands 12-13 (ERA5): SDP shards now fetch from Open-Meteo API directly
                #   (skip_era5_srtm=false in config). No GEE override needed.
                # Bands 14-15 (SRTM): SDP shards now fetch from AWS Terrarium directly.
                #   Slight slope difference vs GEE ee.Terrain.slope() is an expected
                #   domain gap the KD learns to bridge.
                # DW: SDP always stores 9 (missing) — no open-source real-time DW exists.
                #   Override with GEE's real Dynamic World labels for training signal.
                # NDVI (band 16) stays from SDP — derived from SDP's own S2 bands.
                sdp_dw = gee_dw.copy()

                # --- Band masks (1 = missing) BEFORE normalization ---
                sdp_bm = (~np.isfinite(sdp_x_raw)).astype(np.float32)   # (M, T, 17)
                gee_bm = (~np.isfinite(gee_x_raw)).astype(np.float32)

                # --- Normalize both sides ---
                sdp_x = np.nan_to_num(normalize(sdp_x_raw), nan=0.0).astype(np.float32)
                gee_x = np.nan_to_num(normalize(gee_x_raw), nan=0.0).astype(np.float32)

                # --- ERA5 masking (bands 12-13) ---
                # Forces ERA5_P and ERA5_T to "missing" on both student and teacher.
                # band_mask=1 tells the attention to ignore these bands entirely.
                # NPZ shards are untouched; this is applied only at load time.
                if disable_era5:
                    sdp_bm[:, :, 12:14] = 1.0
                    sdp_x[:, :, 12:14]  = 0.0
                    gee_bm[:, :, 12:14] = 1.0
                    gee_x[:, :, 12:14]  = 0.0

                # --- S2 masking (bands 2-11 + NDVI 16) ---
                # Forces all S2 optical bands and NDVI to "missing" on both sides.
                # Trains an S1+SRTM-only model. NPZ shards are untouched.
                if disable_s2:
                    sdp_bm[:, :, 2:12] = 1.0
                    sdp_x[:, :, 2:12]  = 0.0
                    gee_bm[:, :, 2:12] = 1.0
                    gee_x[:, :, 2:12]  = 0.0
                    sdp_bm[:, :, 16]   = 1.0
                    sdp_x[:, :, 16]    = 0.0
                    gee_bm[:, :, 16]   = 1.0
                    gee_x[:, :, 16]    = 0.0

            except Exception as e:
                print(f"  [WARN] Corrupted shard {sdp_path.name} — skipping ({e})")
                continue

            M = sdp_x.shape[0]
            sdp_xs.append(sdp_x)
            sdp_dws.append(sdp_dw)
            sdp_bms.append(sdp_bm)
            gee_xs.append(gee_x)
            gee_dws.append(gee_dw)
            gee_bms.append(gee_bm)
            latlons.append(sdp_ll)
            monthss.append(sdp_mo)
            gee_monthss.append(gee_mo)
            n_total += M

            if verbose:
                print(f"  — {M:,} paired pixels, T={T_ref}")

        if not sdp_xs:
            raise FileNotFoundError(
                f"[PairedPixelDataset] ERROR: All shard pairs were empty or unreadable."
            )

        print(f"\n[PairedPixelDataset] Concatenating {len(sdp_xs)} pair(s) ...")

        self.sdp_x    = np.concatenate(sdp_xs,  axis=0)   # (N, T, 17)
        self.sdp_dw   = np.concatenate(sdp_dws, axis=0)   # (N, T)
        self.sdp_bm   = np.concatenate(sdp_bms, axis=0)   # (N, T, 17)
        self.gee_x    = np.concatenate(gee_xs,  axis=0)
        self.gee_dw   = np.concatenate(gee_dws, axis=0)
        self.gee_bm   = np.concatenate(gee_bms, axis=0)
        self.latlon      = np.concatenate(latlons,     axis=0)   # (N, 2)
        self.months      = np.concatenate(monthss,     axis=0)   # (N, T) SDP months
        self.gee_months  = np.concatenate(gee_monthss, axis=0)   # (N, T) GEE months (actual DOY)
        self.T        = T_ref
        self.N        = len(self.sdp_x)

        sdp_missing_pct = self.sdp_bm.mean() * 100
        gee_missing_pct = self.gee_bm.mean() * 100

        print(f"[PairedPixelDataset] ✓ Dataset ready")
        print(f"  Paired pixels     : {self.N:,}")
        print(f"  Timesteps (T)     : {self.T}")
        print(f"  SDP missing obs   : {sdp_missing_pct:.1f}% of values are NaN → masked")
        print(f"  GEE missing obs   : {gee_missing_pct:.1f}% of values are NaN → masked")
        print(f"{'='*60}\n")

    def __len__(self) -> int:
        return self.N

    def __getitem__(self, idx: int) -> dict:
        return {
            # SDP side — 'x', 'dw', 'band_mask' are aliased so make_two_view_batch
            # and evaluate_encoder work without any changes.
            "x":             torch.from_numpy(self.sdp_x[idx]),    # (T, 17)
            "dw":            torch.from_numpy(self.sdp_dw[idx]),   # (T,)
            "band_mask":     torch.from_numpy(self.sdp_bm[idx]),   # (T, 17)
            # GEE side — teacher input
            "gee_x":         torch.from_numpy(self.gee_x[idx]),
            "gee_dw":        torch.from_numpy(self.gee_dw[idx]),
            "gee_band_mask": torch.from_numpy(self.gee_bm[idx]),
            # Shared metadata
            "latlon":        torch.from_numpy(self.latlon[idx]),       # (2,)
            "months":        torch.from_numpy(self.months[idx]),       # (T,) SDP months
            "gee_months":    torch.from_numpy(self.gee_months[idx]),   # (T,) GEE months
        }


# ===========================================================================
# Collate function
# ===========================================================================

def paired_collate_fn(samples: list) -> dict:
    """Stack all fields along the batch dimension."""
    keys = samples[0].keys()
    return {k: torch.stack([s[k] for s in samples]) for k in keys}


# ===========================================================================
# Quick sanity check
# ===========================================================================

if __name__ == "__main__":
    import sys
    from torch.utils.data import DataLoader

    sdp_dir = sys.argv[1] if len(sys.argv) > 1 else "data/sdp_shards"
    gee_dir = sys.argv[2] if len(sys.argv) > 2 else "data/gee_shards"
    print(f"[paired_store] Quick sanity check on '{sdp_dir}' + '{gee_dir}'")

    ds     = PairedPixelDataset(sdp_dir, gee_dir, max_shards=2)
    loader = DataLoader(ds, batch_size=16, shuffle=True, collate_fn=paired_collate_fn)
    batch  = next(iter(loader))

    print("[paired_store] Sample batch shapes:")
    for k, v in batch.items():
        print(f"  {k:16s}: {tuple(v.shape)}  dtype={v.dtype}")
    print("[paired_store] ✓ paired_store.py OK")

"""
data/zarr_store.py  —  Zarr-backed paired dataset for KD training.

Two public entry points:

  ensure_zarr_store(zarr_path, sdp_dir, gee_dir, stems)
      Called automatically by kd_train.py at startup.
      Compiles any new NPZ shard pairs into the Zarr store (incremental append).
      First call: ~1 min for 300 shards.
      Subsequent calls: ~2 s (skips already-compiled stems).

  ZarrPairedDataset(zarr_path, stems)
      Drop-in replacement for PairedPixelDataset.
      Returns identical batch dict keys and dtypes.
      Supports num_workers > 0 (DirectoryStore is concurrent-read safe).

Why Zarr over NPZ:
  PairedPixelDataset loads ALL shards into RAM at startup (5-10 min, ~4 GB for 300 shards).
  ZarrPairedDataset opens the store in ~2s and reads one chunk per worker per batch.
  Peak RAM drops from all-pixels-in-memory to one chunk per worker (~835 KB each).
  num_workers goes from 0 (NPZ file-handle contention) to 4+ (safe concurrent reads).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Set
import time

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    import zarr
    import numcodecs
    _ZARR_OK = True
except ImportError:
    _ZARR_OK = False

from vge.constants import normalize


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PIXELS_PER_CHUNK = 512
# 512 rows × T=24 × 17 bands × 4 bytes ≈ 835 KB per chunk.
# Sized so the OS page cache holds dozens of chunks for a shuffled DataLoader.

_INDEX_FILE = "index.json"


def _compressor():
    """LZ4-Blosc with BITSHUFFLE — fast and compact for float32 geophysical arrays."""
    return numcodecs.Blosc(cname="lz4", clevel=3, shuffle=numcodecs.Blosc.BITSHUFFLE)


# ---------------------------------------------------------------------------
# Per-pair processing  (mirrors PairedPixelDataset.__init__ exactly)
# ---------------------------------------------------------------------------

def _process_pair(sdp_path: Path, gee_path: Path):
    """
    Load one matched shard pair and apply the same preprocessing as
    PairedPixelDataset: inner-join by pid, normalize both sides, override
    SDP DW with GEE DW, build band masks.

    Returns a dict of processed numpy arrays, or None on any failure.
    The store will contain exactly these arrays so kd_train.py sees
    byte-identical data whether reading NPZ or Zarr.
    """
    try:
        z_sdp = np.load(sdp_path, allow_pickle=False)
        z_gee = np.load(gee_path, allow_pickle=False)
    except Exception as e:
        print(f"  [zarr_store] WARN: cannot load {sdp_path.name}: {e}")
        return None

    if "x" not in z_sdp or "x" not in z_gee:
        print(f"  [zarr_store] WARN: missing 'x' key in {sdp_path.name} — skipping")
        return None

    # NPZ files decompress lazily — wrap all data access to catch corrupted shards
    try:
        T_sdp, T_gee = z_sdp["x"].shape[1], z_gee["x"].shape[1]
        if T_sdp != T_gee:
            print(f"  [zarr_store] WARN: T mismatch {sdp_path.name}: "
                  f"SDP={T_sdp} GEE={T_gee} — skipping")
            return None

        n_sdp = z_sdp["x"].shape[0]
        pid = (z_gee["pid"].astype(np.int64) if "pid" in z_gee
               else np.arange(z_gee["x"].shape[0]))
        sort_idx    = np.argsort(pid)
        sorted_pids = pid[sort_idx]

        valid = (sorted_pids >= 0) & (sorted_pids < n_sdp)
        sorted_pids = sorted_pids[valid]
        sort_idx    = sort_idx[valid]
        if len(sorted_pids) == 0:
            return None

        sdp_x_raw = z_sdp["x"][sorted_pids].astype(np.float32)
        sdp_ll    = z_sdp["latlon"][sorted_pids].astype(np.float32)
        sdp_mo    = z_sdp["months"].astype(np.float32)
        if sdp_mo.ndim == 1:
            sdp_mo = np.broadcast_to(sdp_mo, (n_sdp, T_sdp)).copy()
        sdp_mo = sdp_mo[sorted_pids]

        n_gee     = z_gee["x"].shape[0]
        gee_x_raw = z_gee["x"][sort_idx].astype(np.float32)
        gee_dw    = z_gee["dw"][sort_idx].astype(np.int64)
        gee_mo    = z_gee["months"].astype(np.float32)
        if gee_mo.ndim == 1:
            gee_mo = np.broadcast_to(gee_mo, (n_gee, T_gee)).copy()
        gee_mo = gee_mo[sort_idx]

        sdp_dw = gee_dw.copy()          # override SDP dw=9 with real GEE DW labels
        sdp_bm = (~np.isfinite(sdp_x_raw))
        gee_bm = (~np.isfinite(gee_x_raw))
        sdp_x  = np.nan_to_num(normalize(sdp_x_raw), nan=0.0).astype(np.float32)
        gee_x  = np.nan_to_num(normalize(gee_x_raw), nan=0.0).astype(np.float32)

        return {
            "sdp_x": sdp_x, "sdp_dw": sdp_dw,
            "sdp_months": sdp_mo, "sdp_band_mask": sdp_bm,
            "gee_x": gee_x, "gee_dw": gee_dw,
            "gee_months": gee_mo, "gee_band_mask": gee_bm,
            "latlon": sdp_ll,
            "T": T_sdp, "M": sdp_x.shape[0],
        }
    except Exception as e:
        print(f"  [zarr_store] WARN: corrupted shard {sdp_path.name} — skipping ({e})")
        return None


# ---------------------------------------------------------------------------
# Zarr store helpers
# ---------------------------------------------------------------------------

def _load_index(zarr_path: Path) -> dict:
    p = zarr_path / _INDEX_FILE
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return {"stems": [], "index": {}, "total_pixels": 0, "T": None}


def _save_index(zarr_path: Path, idx: dict):
    """Atomic write so a crash mid-shard never corrupts the index."""
    tmp = zarr_path / (_INDEX_FILE + ".tmp")
    with open(tmp, "w") as f:
        json.dump(idx, f, indent=2)
    tmp.replace(zarr_path / _INDEX_FILE)


def _create_arrays(zarr_path: Path, T: int) -> zarr.Group:
    """Create a fresh Zarr Group with extensible (axis-0 resizable) arrays."""
    z  = zarr.open(str(zarr_path), mode="w")
    kw = dict(compressor=_compressor())
    C  = PIXELS_PER_CHUNK
    z.create_dataset("sdp_x",         shape=(0, T, 17), chunks=(C, T, 17), dtype="f4", **kw)
    z.create_dataset("sdp_dw",        shape=(0, T),     chunks=(C, T),     dtype="i8", **kw)
    z.create_dataset("sdp_months",    shape=(0, T),     chunks=(C, T),     dtype="f4", **kw)
    z.create_dataset("sdp_band_mask", shape=(0, T, 17), chunks=(C, T, 17), dtype="bool", **kw)
    z.create_dataset("gee_x",         shape=(0, T, 17), chunks=(C, T, 17), dtype="f4", **kw)
    z.create_dataset("gee_dw",        shape=(0, T),     chunks=(C, T),     dtype="i8", **kw)
    z.create_dataset("gee_months",    shape=(0, T),     chunks=(C, T),     dtype="f4", **kw)
    z.create_dataset("gee_band_mask", shape=(0, T, 17), chunks=(C, T, 17), dtype="bool", **kw)
    z.create_dataset("latlon",        shape=(0, 2),     chunks=(C, 2),     dtype="f4", **kw)
    return z


def _append_to_store(z: zarr.Group, data: dict):
    """Append one processed shard's arrays to every dataset in the Zarr Group."""
    M = data["M"]
    for key in ("sdp_x", "sdp_dw", "sdp_months", "sdp_band_mask",
                "gee_x", "gee_dw", "gee_months", "gee_band_mask", "latlon"):
        arr = z[key]
        old = arr.shape[0]
        arr.resize((old + M,) + arr.shape[1:])
        arr[old:old + M] = data[key]


# ---------------------------------------------------------------------------
# Public API — called by kd_train.py and compile_zarr.py
# ---------------------------------------------------------------------------

def ensure_zarr_store(
    zarr_path: str,
    sdp_dir:   str,
    gee_dir:   str,
    stems:     List[str],
    verbose:   bool = True,
) -> bool:
    """
    Ensure the Zarr store at zarr_path contains all stems.
    Compiles only the shards not yet in the store (incremental).
    Called automatically by kd_train.py at startup — the user never needs to
    run compile_zarr.py manually.

    Returns True if the store is ready (newly compiled or already up to date).
    Returns False if zarr/numcodecs is not installed.
    """
    if not _ZARR_OK:
        return False

    zarr_path = Path(zarr_path)
    zarr_path.mkdir(parents=True, exist_ok=True)

    idx      = _load_index(zarr_path)
    existing = set(idx["index"].keys())
    new      = [s for s in stems if s not in existing]

    if verbose:
        print(f"\n  [zarr_store] Store     : {zarr_path}")
        print(f"  [zarr_store] Compiled  : {len(existing)} shards  "
              f"({idx['total_pixels']:,} px)")
        print(f"  [zarr_store] To add    : {len(new)} shards")

    if not new:
        if verbose:
            print(f"  [zarr_store] ✓ Up to date — no compilation needed\n")
        return True

    # Build path lookups
    sdp_root  = Path(sdp_dir)
    gee_root  = Path(gee_dir)
    # Auto-detect new district structure: {base}/*/gee_shards/*.npz
    _gee_files = list(gee_root.glob("*/gee_shards/**/*.npz")) or list(gee_root.rglob("*.npz"))
    _sdp_files = list(sdp_root.glob("*/sdp_shards/**/*.npz")) or list(sdp_root.rglob("*.npz"))
    gee_index = {p.stem: p for p in _gee_files}
    sdp_index = {p.stem: p for p in _sdp_files}

    # Probe first new shard to discover T
    _probe = _process_pair(
        sdp_index.get(new[0], sdp_root / f"{new[0]}.npz"),
        gee_index.get(new[0], gee_root / f"{new[0]}.npz"),
    )
    if _probe is None:
        print(f"  [zarr_store] ERROR: failed to probe '{new[0]}' — cannot compile")
        return False

    T = _probe["T"]
    if verbose:
        print(f"  [zarr_store] T         : {T}")
        print(f"  [zarr_store] Compiling {len(new)} new shards ...")

    if idx["T"] is None:
        z = _create_arrays(zarr_path, T)
    else:
        if idx["T"] != T:
            print(f"  [zarr_store] ERROR: T mismatch — store T={idx['T']}, "
                  f"new shards T={T}. Delete the store and retrain.")
            return False
        z = zarr.open(str(zarr_path), mode="a")

    t0 = time.time()
    n_ok = n_fail = 0
    queue = [(new[0], _probe)] + [(s, None) for s in new[1:]]

    for i, (stem, cached) in enumerate(queue):
        data = cached or _process_pair(
            sdp_index.get(stem, sdp_root / f"{stem}.npz"),
            gee_index.get(stem, gee_root / f"{stem}.npz"),
        )
        if data is None:
            n_fail += 1
            continue

        start = idx["total_pixels"]
        end   = start + data["M"]
        _append_to_store(z, data)

        idx["stems"].append(stem)
        idx["index"][stem] = [start, end]
        idx["total_pixels"] = end
        idx["T"] = T
        _save_index(zarr_path, idx)      # crash-safe: index saved after every shard

        n_ok += 1
        if verbose:
            elapsed = time.time() - t0
            rate    = n_ok / elapsed
            eta     = (len(new) - n_ok) / max(rate, 1e-9)
            print(f"    [{i+1:4d}/{len(new)}] {stem:40s}  "
                  f"+{data['M']:,} px  total={end:,}  ETA={eta:.0f}s")

    elapsed = time.time() - t0
    if verbose:
        print(f"  [zarr_store] ✓ Compiled {n_ok} shards in {elapsed:.1f}s  "
              f"({n_fail} skipped)")
        print(f"  [zarr_store] Total pixels: {idx['total_pixels']:,}\n")

    return True


# ---------------------------------------------------------------------------
# Dataset  —  drop-in replacement for PairedPixelDataset
# ---------------------------------------------------------------------------

class ZarrPairedDataset(Dataset):
    """
    Pixel-level dataset backed by a compiled Zarr store.

    Identical batch-dict interface to PairedPixelDataset:
        x, dw, band_mask            ← SDP (student input)
        gee_x, gee_dw, gee_band_mask ← GEE (teacher input)
        latlon, months, gee_months  ← shared metadata

    Args:
        zarr_path   Path to .zarr directory (created by ensure_zarr_store).
        stems       Shard stems to include (train or val split). None = all.
        verbose     Print summary on init.
    """

    def __init__(self, zarr_path: str,
                 stems: Optional[List[str]] = None,
                 verbose: bool = True,
                 disable_era5: bool = False,
                 disable_s2: bool = False):
        if not _ZARR_OK:
            raise ImportError("zarr is required: pip install zarr numcodecs")

        self._path = Path(zarr_path)
        idx_file   = self._path / _INDEX_FILE
        if not idx_file.exists():
            raise FileNotFoundError(
                f"[ZarrPairedDataset] index.json not found in {zarr_path}. "
                f"ensure_zarr_store() must succeed before creating a dataset."
            )

        with open(idx_file) as f:
            self._idx = json.load(f)

        shard_index = self._idx["index"]
        if stems is None:
            stems = self._idx["stems"]

        # Build flat list of pixel row indices that belong to the requested stems
        pix = []
        missing = 0
        for stem in stems:
            if stem not in shard_index:
                missing += 1
                continue
            s, e = shard_index[stem]
            pix.append(np.arange(s, e, dtype=np.int64))

        if missing and verbose:
            print(f"  [ZarrPairedDataset] WARN: {missing} stems not in store — excluded")

        self._pix = np.concatenate(pix) if pix else np.array([], dtype=np.int64)
        self.T    = self._idx["T"]
        self.N    = len(self._pix)

        # Open read-only — zarr.open on a DirectoryStore is safe for concurrent reads
        self.z            = zarr.open(str(self._path), mode="r")
        self.disable_era5 = disable_era5
        self.disable_s2   = disable_s2

        if verbose:
            print(f"  [ZarrPairedDataset] {self.N:,} pixels from "
                  f"{len(stems)} shards  (T={self.T})")
            print(f"  [ZarrPairedDataset] ERA5 disabled : {disable_era5}  "
                  f"(bands 12-13 forced to missing on student+teacher)")
            print(f"  [ZarrPairedDataset] S2 disabled   : {disable_s2}  "
                  f"(bands 2-11 + NDVI 16 forced to missing on student+teacher)")

    def __len__(self) -> int:
        return self.N

    def __getitem__(self, idx: int) -> dict:
        i = int(self._pix[idx])

        sdp_x  = self.z["sdp_x"][i].astype(np.float32)
        sdp_bm = self.z["sdp_band_mask"][i].astype(np.float32)
        gee_x  = self.z["gee_x"][i].astype(np.float32)
        gee_bm = self.z["gee_band_mask"][i].astype(np.float32)

        # ERA5 masking — applied at item load time so the zarr store stays unchanged.
        # Mirrors the same masking in PairedPixelDataset (paired_store.py).
        if self.disable_era5:
            sdp_bm[:, 12:14] = 1.0
            sdp_x[:, 12:14]  = 0.0
            gee_bm[:, 12:14] = 1.0
            gee_x[:, 12:14]  = 0.0

        # S2 masking — bands 2-11 (S2 optical) + band 16 (NDVI, derived from S2).
        # Zarr store is never modified; masking is load-time only.
        if self.disable_s2:
            sdp_bm[:, 2:12] = 1.0
            sdp_x[:, 2:12]  = 0.0
            gee_bm[:, 2:12] = 1.0
            gee_x[:, 2:12]  = 0.0
            sdp_bm[:, 16]   = 1.0
            sdp_x[:, 16]    = 0.0
            gee_bm[:, 16]   = 1.0
            gee_x[:, 16]    = 0.0

        return {
            "x":             torch.from_numpy(sdp_x),
            "dw":            torch.from_numpy(self.z["sdp_dw"][i].astype(np.int64)),
            "band_mask":     torch.from_numpy(sdp_bm),
            "gee_x":         torch.from_numpy(gee_x),
            "gee_dw":        torch.from_numpy(self.z["gee_dw"][i].astype(np.int64)),
            "gee_band_mask": torch.from_numpy(gee_bm),
            "latlon":        torch.from_numpy(self.z["latlon"][i].astype(np.float32)),
            "months":        torch.from_numpy(self.z["sdp_months"][i].astype(np.float32)),
            "gee_months":    torch.from_numpy(self.z["gee_months"][i].astype(np.float32)),
        }

"""
drives.py — Dual-drive file I/O manager for GEE_SDP_KD and Seasonal_Finetune.

Two physical drives are configured in priority order.  Every file write checks:
  1. Skip if a valid copy already exists on either drive.
  2. Write to drive[0] if it has ≥ min_free_gb free; else write to drive[1].
  3. Write atomically via a .part file — rename on success, delete on failure.

Both drives must be mounted at startup (checked once via check_mounted()).

Config block expected in YAML (kd_sdp.yaml / kharif_ap.yaml):

    drives:
      roots:
        - /media/vassarml/Expansion_1/GeoAI/Ruman/Embeddings
        - /media/vassarml/Data/GeoAI/Ruman/Embeddings
      min_free_gb: 30     # write to drive[0] only if this much space free

Usage:

    from utils.drives import DriveManager

    dm = DriveManager(cfg["drives"])   # pass the drives: block from YAML
    dm.check_mounted()                 # call once at startup; raises on failure

    # Read — returns first copy found (drive[0] priority), or None
    p = dm.find_existing(Path("/media/vassarml/Expansion_1/.../foo.npz"))

    # Scan both drives for all matching files (deduplicated by relative path)
    files = dm.glob_all_drives(base_path, "*/sdp_shards/*.npz")

    # Write NPZ atomically
    written = dm.atomic_save_npz(desired_out_path, x=arr, dw=dw_arr, ...)

    # Write torch checkpoint atomically
    written = dm.atomic_save_pt(desired_ckpt_path, payload_dict)

    # Plan mode — print where a path would go without touching disk
    print(dm.plan(desired_path))
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple


class DriveManager:
    """
    Dual-drive file I/O manager.

    Parameters
    ----------
    cfg : dict
        ``drives`` config block from YAML::

            roots:
              - /media/vassarml/Expansion_1/GeoAI/Ruman/Embeddings
              - /media/vassarml/Data/GeoAI/Ruman/Embeddings
            min_free_gb: 30

    plan_mode : bool
        When True, no files are written; methods just print what would happen.
    """

    def __init__(self, cfg: dict, plan_mode: bool = False):
        roots = cfg.get("roots") or cfg.get("drives") or []
        if not roots or len(roots) < 2:
            raise ValueError(
                "drives.roots must list at least two drive root paths in the config."
            )
        self.roots: List[Path] = [Path(r) for r in roots]
        self.min_free_gb: float = float(cfg.get("min_free_gb", 30))
        self.plan_mode: bool = plan_mode

    # ------------------------------------------------------------------
    # Mount check
    # ------------------------------------------------------------------

    def check_mounted(self) -> None:
        """
        Verify every configured drive root exists.
        Raises EnvironmentError with a clear message on the first failure.
        """
        for i, root in enumerate(self.roots):
            if not root.exists():
                raise EnvironmentError(
                    f"\n{'!'*70}\n"
                    f"  DRIVE NOT MOUNTED — drive[{i}] is missing:\n"
                    f"    {root}\n"
                    f"  Please mount the drive and retry.\n"
                    f"{'!'*70}\n"
                )

    # ------------------------------------------------------------------
    # Drive introspection
    # ------------------------------------------------------------------

    def free_gb(self, path: Path) -> float:
        """Return free space in GB on the filesystem that contains *path*."""
        p = path
        while not p.exists():
            if p.parent == p:
                break
            p = p.parent
        try:
            return shutil.disk_usage(p).free / (1024 ** 3)
        except Exception:
            return 0.0

    def _drive_idx(self, path: Path) -> int:
        """Return the index of the drive that *path* is rooted at, or -1."""
        path = Path(path)
        for i, root in enumerate(self.roots):
            try:
                path.relative_to(root)
                return i
            except ValueError:
                continue
        return -1

    # ------------------------------------------------------------------
    # Path translation
    # ------------------------------------------------------------------

    def mirror(self, path: Path, to_idx: int) -> Path:
        """
        Translate *path* to the drive at index *to_idx*.

        Parameters
        ----------
        path : Path
            Any absolute path that starts with one of the configured roots.
        to_idx : int
            Target drive index (0 = first drive, 1 = second drive).

        Returns the translated path; raises ValueError if *path* is not
        under any configured root.
        """
        path = Path(path)
        from_idx = self._drive_idx(path)
        if from_idx == to_idx:
            return path
        if from_idx < 0:
            raise ValueError(
                f"Path is not under any configured drive root:\n  {path}\n"
                f"  Roots: {self.roots}"
            )
        rel = path.relative_to(self.roots[from_idx])
        return self.roots[to_idx] / rel

    # ------------------------------------------------------------------
    # Read helpers
    # ------------------------------------------------------------------

    def find_existing(self, path: Path) -> Optional[Path]:
        """
        Return the first existing copy of *path* across all drives
        (drive[0] is checked first).  Returns None if not found on any drive.
        """
        path = Path(path)
        for i in range(len(self.roots)):
            try:
                candidate = self.mirror(path, i)
                if candidate.exists():
                    return candidate
            except (ValueError, Exception):
                pass
        return None

    def exists_on_any(self, path: Path) -> bool:
        """True if *path* exists on at least one drive."""
        return self.find_existing(path) is not None

    def glob_all_drives(self, base_path: Path, pattern: str) -> List[Path]:
        """
        Glob *pattern* under *base_path* on every configured drive.

        Files that appear on multiple drives are deduplicated by their relative
        path; the copy from the lower-index drive is returned.

        Returns a sorted list of Path objects.
        """
        base_path = Path(base_path)
        seen_rel: Dict[str, Path] = {}   # rel_str → first found path
        for i in range(len(self.roots)):
            try:
                drive_base = self.mirror(base_path, i)
            except (ValueError, Exception):
                continue
            if not drive_base.exists():
                continue
            for f in sorted(drive_base.glob(pattern)):
                try:
                    rel_str = str(f.relative_to(drive_base))
                except ValueError:
                    rel_str = f.name
                if rel_str not in seen_rel:
                    seen_rel[rel_str] = f
        return sorted(seen_rel.values())

    # ------------------------------------------------------------------
    # Write helpers
    # ------------------------------------------------------------------

    def pick_write(self, desired_path: Path) -> Path:
        """
        Return the actual path to write to.

        Strategy:
          - If drive[0] has ≥ min_free_gb free → use drive[0].
          - Otherwise fall back to drive[1].
        """
        desired_path = Path(desired_path)
        try:
            d0_path = self.mirror(desired_path, 0)
            if self.free_gb(d0_path.parent) >= self.min_free_gb:
                return d0_path
        except (ValueError, Exception):
            pass
        try:
            return self.mirror(desired_path, 1)
        except (ValueError, Exception):
            return desired_path

    @staticmethod
    def part_path(path: Path) -> Path:
        """Return the .part staging path for *path*."""
        return Path(str(path) + ".part")

    @staticmethod
    def _commit(part: Path, final: Path) -> None:
        """Rename .part → final (atomic on POSIX; best-effort on Windows)."""
        final.parent.mkdir(parents=True, exist_ok=True)
        part.rename(final)

    def atomic_save_npz(
        self,
        final_path: Path,
        check_valid=None,
        **arrays,
    ) -> Path:
        """
        Write a compressed NPZ file atomically.

        Steps:
          1. Translate *final_path* to the picked drive.
          2. Write to ``{write_path}.part``.
          3. Optionally validate the .part file with *check_valid(part_path) → bool*.
          4. Rename .part → final.

        Parameters
        ----------
        final_path : Path
            Desired output path (rooted at drive[0]).
        check_valid : callable, optional
            Called with the .part Path; return False to abort.
        **arrays
            Keyword arrays passed to ``numpy.savez_compressed``.

        Returns
        -------
        Path
            The actual path that was written (may be on drive[1]).
        """
        import numpy as np

        write_path = self.pick_write(final_path)

        if self.plan_mode:
            print(f"  [PLAN] Would write NPZ → {write_path}")
            return write_path

        part = self.part_path(write_path)
        part.parent.mkdir(parents=True, exist_ok=True)
        try:
            np.savez_compressed(str(part), **arrays)
            if check_valid is not None and not check_valid(part):
                part.unlink(missing_ok=True)
                raise RuntimeError(
                    f"NPZ validation failed for {part}; file removed."
                )
            self._commit(part, write_path)
        except Exception:
            part.unlink(missing_ok=True)
            raise
        return write_path

    def atomic_save_pt(self, final_path: Path, payload) -> Path:
        """
        Write a PyTorch checkpoint atomically.

        Parameters
        ----------
        final_path : Path
            Desired output path (rooted at drive[0]).
        payload : dict
            Dict passed to ``torch.save``.

        Returns
        -------
        Path
            The actual path that was written (may be on drive[1]).
        """
        import torch

        write_path = self.pick_write(final_path)

        if self.plan_mode:
            print(f"  [PLAN] Would write checkpoint → {write_path}")
            return write_path

        part = self.part_path(write_path)
        part.parent.mkdir(parents=True, exist_ok=True)
        try:
            torch.save(payload, str(part))
            self._commit(part, write_path)
        except Exception:
            part.unlink(missing_ok=True)
            raise
        return write_path

    def atomic_copy(self, src: Path, final_path: Path) -> Optional[Path]:
        """
        Copy *src* to *final_path* atomically via .part.
        Skips if *final_path* (or its mirror) already exists.

        Returns the written path, or None if skipped.
        """
        if self.exists_on_any(final_path):
            return None   # already present on a drive — skip

        write_path = self.pick_write(final_path)

        if self.plan_mode:
            print(f"  [PLAN] Would copy {src.name} → {write_path}")
            return write_path

        part = self.part_path(write_path)
        part.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copy2(src, part)
            self._commit(part, write_path)
        except Exception:
            part.unlink(missing_ok=True)
            raise
        return write_path

    # ------------------------------------------------------------------
    # Plan / status helpers
    # ------------------------------------------------------------------

    def plan(self, desired_path: Path) -> str:
        """Return a one-line description of where *desired_path* would be written."""
        desired_path = Path(desired_path)
        try:
            d0 = self.mirror(desired_path, 0)
            d0_free = self.free_gb(d0.parent)
            d1 = self.mirror(desired_path, 1)
        except (ValueError, Exception) as e:
            return f"[PLAN] Cannot resolve drive for {desired_path}: {e}"

        if d0_free >= self.min_free_gb:
            return (
                f"[PLAN] → drive[0]  {d0}  "
                f"(free: {d0_free:.1f} GB ≥ {self.min_free_gb} GB threshold)"
            )
        d1_free = self.free_gb(d1.parent)
        return (
            f"[PLAN] → drive[1]  {d1}  "
            f"(drive[0] only {d0_free:.1f} GB free < {self.min_free_gb} GB; "
            f"drive[1] free: {d1_free:.1f} GB)"
        )

    def print_status(self) -> None:
        """Print mount status and free space for each configured drive."""
        print(f"\n  Dual-drive status:")
        for i, root in enumerate(self.roots):
            mounted = root.exists()
            free = self.free_gb(root) if mounted else 0.0
            arrow = "← WRITE TARGET" if (
                i == 0 and free >= self.min_free_gb
            ) else ("← FALLBACK" if i == 1 else "")
            status = f"{free:.1f} GB free" if mounted else "NOT MOUNTED"
            print(f"    drive[{i}] {root}  [{status}]  {arrow}")
        print(f"  Threshold: {self.min_free_gb} GB\n")


# ---------------------------------------------------------------------------
# Convenience: load DriveManager from a YAML config block
# ---------------------------------------------------------------------------

def load_drives(cfg: dict, plan_mode: bool = False) -> Optional[DriveManager]:
    """
    Return a DriveManager if ``cfg`` contains a ``drives`` key, else None.

    Parameters
    ----------
    cfg : dict
        Full YAML config (kd_sdp.yaml / kharif_ap.yaml).
    plan_mode : bool
        Pass through to DriveManager.

    Returns
    -------
    DriveManager or None
        None means drives are not configured — caller falls back to single-path I/O.
    """
    drives_cfg = cfg.get("drives")
    if not drives_cfg:
        return None
    return DriveManager(drives_cfg, plan_mode=plan_mode)

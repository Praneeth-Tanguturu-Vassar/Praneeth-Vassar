"""
drive_router.py
===============
Dual-drive routing for the Embeddings-SDP pipeline.

Drives are checked in priority order:
  1. drives[0]  — primary (written to when it has ≥ min_free_gb free)
  2. drives[1]  — fallback

Rules implemented here
----------------------
- validate_mounts()   : hard error if either drive root is not accessible.
- resolve_output_dir(): check both drives for existing work first; fall back
                        to free-space selection (Drive 1 ≥ min_free_gb → Drive 1,
                        else Drive 2).
- alt_dirs()          : return the chips_dir / qual_dir on the *other* drive so
                        the pipeline can skip tiles that are already done there.
- resolve_config_file(): find saved lists (mandals_selected.json, etc.) on
                        Drive 1, then Drive 2.
- plan_job()          : return a formatted human-readable string for --plan mode.
"""
from __future__ import annotations

import shutil
from pathlib import Path


# sister dir name used by embeddings_pipeline.py
def _qual_name(chips_dir: Path) -> str:
    return f"{chips_dir.name}_quality"


class DriveRouter:
    """Route job output between two physical drives."""

    def __init__(self, drives: list[str], min_free_gb: float = 50.0) -> None:
        if len(drives) < 2:
            raise ValueError(
                f"'drives' must list at least 2 paths, got {drives!r}"
            )
        self.drives = [Path(d) for d in drives]
        self.min_free_gb = float(min_free_gb)

    # ------------------------------------------------------------------ mounts
    def validate_mounts(self) -> None:
        """
        Raise RuntimeError with a clear message if either drive root does not
        exist or is not accessible.  Call once at startup — before any job runs.
        """
        for idx, drive in enumerate(self.drives, start=1):
            if not drive.exists():
                raise RuntimeError(
                    f"Drive {idx} is not mounted or does not exist: {drive}\n"
                    "  → Check that the drive is plugged in and the mount point "
                    "is correct in the 'drives' config key."
                )

    # ------------------------------------------------------------------ space
    def free_gb(self, drive: Path) -> float:
        """Free space on *drive* in GiB."""
        return shutil.disk_usage(drive).free / (1024 ** 3)

    # ------------------------------------------------------------------ path helpers
    def _rel_path(self, abs_output_dir: str) -> str:
        """
        Strip whichever drive prefix matches *abs_output_dir* to get the
        relative path.  If none matches, treat the whole string as relative.

        Example
        -------
        drives[0] = /media/vassarml/Expansion_1/GeoAI/Ruman/Embeddings/India
        abs_output_dir = /media/vassarml/Expansion_1/GeoAI/Ruman/Embeddings/India/AP/Nandyal
        → rel_path = AP/Nandyal
        """
        p = Path(abs_output_dir)
        for drive in self.drives:
            try:
                return str(p.relative_to(drive))
            except ValueError:
                continue
        # Not under any drive prefix — return as-is (backward compat / absolute elsewhere)
        return abs_output_dir

    # ------------------------------------------------------------------ resolution
    def resolve_output_dir(self, abs_output_dir: str) -> Path:
        """
        Determine the actual output directory for a job.

        Priority
        --------
        1. If rel_path/embeddings/ already exists (and contains ≥1 tile) on Drive 1
           → keep using Drive 1 (resume).
        2. Elif same on Drive 2 → keep using Drive 2 (resume).
        3. Else select by free space:
              Drive 1 free > min_free_gb  →  Drive 1
              otherwise                  →  Drive 2

        Returns the FULL resolved output_dir Path.
        """
        rel = self._rel_path(abs_output_dir)

        for drive in self.drives:
            chips = drive / rel / "embeddings"
            if chips.is_dir() and any(chips.glob("*_emb.tif")):
                return drive / rel

        # Neither drive has existing work — pick by free space
        if self.free_gb(self.drives[0]) > self.min_free_gb:
            return self.drives[0] / rel
        return self.drives[1] / rel

    # ------------------------------------------------------------------ alt dirs
    def alt_dirs(self, resolved_output_dir: Path) -> tuple[Path, Path] | None:
        """
        Return the (chips_dir, qual_dir) on the *other* drive so the pipeline
        can check whether tiles are already done there.

        Returns None when only one drive is configured or the resolved dir is
        not under any known drive (absolute path not rooted in drives list).
        """
        for idx, drive in enumerate(self.drives):
            try:
                rel = resolved_output_dir.relative_to(drive)
            except ValueError:
                continue
            # Found which drive this job is on; return dirs on the other drive
            other_drives = [d for i, d in enumerate(self.drives) if i != idx]
            if not other_drives:
                return None
            other = other_drives[0] / rel
            chips = other / "embeddings"
            qual  = other / _qual_name(chips)
            return chips, qual
        return None

    # ------------------------------------------------------------------ path resolution
    def resolve_path(self, path_str: str) -> Path:
        """
        Locate a file or directory on either drive.  Works for config files
        (mandals_selected.json), data directories (s1_root, s2_root), and any
        other path that may live on either physical drive.

        Resolution order
        ----------------
        1. If path_str exists as-is → return it unchanged.
        2. If path_str is absolute and starts with one of the drive prefixes,
           strip the prefix to get a relative part, then try every drive root
           with that relative part (Drive 1 first).
        3. If path_str is relative, prepend each drive root and check existence
           (Drive 1 first).
        4. Return the original path as a Path; the caller gets a natural
           FileNotFoundError / NotADirectoryError when it tries to use it.
        """
        p = Path(path_str)
        if p.exists():
            return p

        if p.is_absolute():
            # Try to strip a drive prefix so we can search the other drive
            for drive in self.drives:
                try:
                    rel = p.relative_to(drive)
                except ValueError:
                    continue
                # Found the prefix — now search all drives for the relative part
                for d in self.drives:
                    candidate = d / rel
                    if candidate.exists():
                        return candidate
        else:
            # Relative path — try each drive root
            for d in self.drives:
                candidate = d / path_str
                if candidate.exists():
                    return candidate

        return p  # caller gets a natural error

    # Keep the old name as an alias so existing callers don't break
    def resolve_config_file(self, path_str: str) -> Path:
        return self.resolve_path(path_str)

    def all_data_dirs(self, path_str: str) -> list[Path]:
        """
        Return a list of all drive paths that contain actual data files for
        path_str (checked up to 3 levels deep).  Drive 1 is first if valid.

        Unlike resolve_data_dir() which returns the FIRST match, this returns
        ALL matching paths so the caller can scan every drive and merge results.
        Used for s1_root / s2_root where data may be split across drives.
        """
        def _valid(d: Path) -> bool:
            if not d.is_dir():
                return False
            try:
                for lvl1 in d.iterdir():
                    if lvl1.is_file():
                        return True
                    if lvl1.is_dir():
                        for lvl2 in lvl1.iterdir():
                            if lvl2.is_file():
                                return True
                            if lvl2.is_dir():
                                for lvl3 in lvl2.iterdir():
                                    if lvl3.is_file():
                                        return True
            except PermissionError:
                pass
            return False

        p = Path(path_str)
        results: list[Path] = []

        if p.is_absolute():
            # Strip drive prefix to get relative part, then check all drives
            rel = None
            for drive in self.drives:
                try:
                    rel = p.relative_to(drive)
                    break
                except ValueError:
                    continue
            if rel is not None:
                for d in self.drives:
                    candidate = d / rel
                    if _valid(candidate) and candidate not in results:
                        results.append(candidate)
            else:
                # Path not under any drive — use as-is if valid
                if _valid(p):
                    results.append(p)
        else:
            for d in self.drives:
                candidate = d / path_str
                if _valid(candidate) and candidate not in results:
                    results.append(candidate)

        # Fall back to the original path so the caller always gets something
        if not results:
            results.append(p)
        return results

    def resolve_data_dir(self, path_str: str) -> Path:
        """
        Like resolve_path() but for S1/S2 data directories.

        A directory is considered valid only if it contains at least one actual
        FILE (checked up to 3 levels deep to handle VV/VH/date sub-structures).
        An empty directory, or a directory with only empty sub-directories, is
        skipped so the search continues to the next drive.
        """
        def _valid(d: Path) -> bool:
            """True iff d is a dir that has at least one file within 3 levels."""
            if not d.is_dir():
                return False
            try:
                for lvl1 in d.iterdir():
                    if lvl1.is_file():
                        return True
                    if lvl1.is_dir():
                        for lvl2 in lvl1.iterdir():
                            if lvl2.is_file():
                                return True
                            if lvl2.is_dir():
                                for lvl3 in lvl2.iterdir():
                                    if lvl3.is_file():
                                        return True
            except PermissionError:
                pass
            return False

        p = Path(path_str)
        if _valid(p):
            return p

        if p.is_absolute():
            for drive in self.drives:
                try:
                    rel = p.relative_to(drive)
                except ValueError:
                    continue
                for d in self.drives:
                    candidate = d / rel
                    if _valid(candidate):
                        return candidate
        else:
            for d in self.drives:
                candidate = d / path_str
                if _valid(candidate):
                    return candidate

        return p  # caller gets a natural error

    # ------------------------------------------------------------------ plan
    def plan_job(self, name: str, abs_output_dir: str, tiles: list) -> str:
        """
        Return a formatted plan string for --plan mode.
        Does NOT modify any files.
        """
        rel = self._rel_path(abs_output_dir)
        lines: list[str] = [f"  Job: {name}"]

        for idx, drive in enumerate(self.drives, start=1):
            free = self.free_gb(drive)
            lines.append(f"    Drive {idx}: {drive}  ({free:.1f} GB free)")

        resolved = self.resolve_output_dir(abs_output_dir)
        lines.append(f"    → Selected output : {resolved}")
        lines.append(f"    → Relative path   : {rel}")

        # Count tiles already done on either drive
        n_done = 0
        for t in tiles:
            for drive in self.drives:
                pe = drive / rel / "embeddings"       / f"{t.tid}_emb.tif"
                pq = drive / rel / "embeddings_quality" / f"{t.tid}_q.tif"
                if pe.exists() and pq.exists():
                    n_done += 1
                    break

        n_pending = len(tiles) - n_done
        lines.append(
            f"    Tiles: {len(tiles)} total, "
            f"{n_done} already done (either drive), "
            f"{n_pending} pending"
        )

        d1_free = self.free_gb(self.drives[0])
        if d1_free > self.min_free_gb:
            lines.append(
                f"    Drive 1 has {d1_free:.1f} GB > {self.min_free_gb} GB limit "
                "→ will write to Drive 1"
            )
        else:
            lines.append(
                f"    Drive 1 has only {d1_free:.1f} GB (< {self.min_free_gb} GB limit) "
                "→ will write to Drive 2"
            )
        return "\n".join(lines)

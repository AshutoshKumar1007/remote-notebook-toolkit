"""Current publication state and read-only access to legacy snapshots."""

from __future__ import annotations

import difflib
import hashlib
import json
import logging
import os
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rnt.sync.manifest import IgnoreRules, LocalManifest, SnapshotScan, SyncDiff, atomic_write_text

logger = logging.getLogger(__name__)

_DEFAULT_RETENTION = 100


class SyncLockError(RuntimeError):
    """Raised when the local .rnt/sync.lock cannot be acquired within timeout."""


class SyncLock:
    """Cross-platform advisory file lock on `.rnt/sync.lock`."""

    def __init__(self, rnt_dir: Path, timeout: float = 5.0) -> None:
        self.lock_path = Path(rnt_dir) / "sync.lock"
        self.timeout = timeout
        self._fh = None

    def acquire(self) -> None:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(self.lock_path, "a+b")
        deadline = time.monotonic() + max(0.0, self.timeout)

        while True:
            try:
                _lock_file_nonblocking(fh)
                self._fh = fh
                return
            except OSError:
                if time.monotonic() >= deadline:
                    fh.close()
                    raise SyncLockError(
                        f"Another rnt sync/exec operation holds {self.lock_path}; retry shortly."
                    )
                time.sleep(0.05)

    def release(self) -> None:
        fh = self._fh
        if fh is None:
            return
        self._fh = None
        try:
            _unlock_file(fh)
        finally:
            try:
                fh.close()
            except OSError:
                pass

    def __enter__(self) -> SyncLock:
        self.acquire()
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


def _lock_file_nonblocking(fh) -> None:
    if os.name == "nt":
        import msvcrt
        fh.seek(0)
        if os.fstat(fh.fileno()).st_size == 0:
            fh.write(b"\0")
            fh.flush()
            fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock_file(fh) -> None:
    if os.name == "nt":
        import msvcrt
        try:
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
    else:
        import fcntl
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass


@dataclass
class TargetState:
    """Persisted synchronization binding, stat cache, and in-flight journal."""

    version: int = 2
    run_id: str | None = None
    remote_root: str | None = None
    remote_epoch: str | None = None
    last_rev: str | None = None
    last_sync_id: str | None = None
    cache_saved_ns: int = 0
    files: dict[str, str] = field(default_factory=dict)          # remote-confirmed sha256
    stat_cache: dict[str, dict[str, Any]] = field(default_factory=dict)
    journal: dict[str, Any] | None = None
    stale_paths: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "run_id": self.run_id,
            "remote_root": self.remote_root,
            "remote_epoch": self.remote_epoch,
            "last_rev": self.last_rev,
            "last_sync_id": self.last_sync_id,
            "cache_saved_ns": self.cache_saved_ns,
            "files": self.files,
            "stat_cache": self.stat_cache,
            "journal": self.journal,
            "stale_paths": self.stale_paths,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TargetState:
        return cls(
            version=int(data.get("version", 2)),
            run_id=data.get("run_id"),
            remote_root=data.get("remote_root"),
            remote_epoch=data.get("remote_epoch"),
            last_rev=data.get("last_rev"),
            last_sync_id=data.get("last_sync_id"),
            cache_saved_ns=int(data.get("cache_saved_ns", 0) or 0),
            files=dict(data.get("files") or {}),
            stat_cache=dict(data.get("stat_cache") or {}),
            journal=data.get("journal"),
            stale_paths=list(data.get("stale_paths", [])),
        )


class SyncStateStore:
    """Loads/saves `.rnt/state.json` atomically while syncing `.rnt/manifest.json`."""

    def __init__(self, rnt_dir: Path) -> None:
        self.rnt_dir = Path(rnt_dir).resolve()
        self.state_path = self.rnt_dir / "state.json"
        self.legacy_manifest_path = self.rnt_dir / "manifest.json"

    def load(self) -> TargetState:
        if self.state_path.is_file():
            try:
                raw = json.loads(self.state_path.read_text(encoding="utf-8"))
                return TargetState.from_dict(raw)
            except (json.JSONDecodeError, OSError, ValueError):
                logger.warning("Corrupt state.json at %s; starting fresh", self.state_path)

        # Seed cleanly if legacy v0.3 manifest.json exists without state.json
        if self.legacy_manifest_path.is_file():
            try:
                legacy = json.loads(self.legacy_manifest_path.read_text(encoding="utf-8"))
                if isinstance(legacy, dict):
                    return TargetState(files={k: str(v) for k, v in legacy.items()})
            except (json.JSONDecodeError, OSError):
                pass
        return TargetState()

    def save(self, state: TargetState) -> None:
        state.cache_saved_ns = time.time_ns()
        atomic_write_text(
            self.state_path,
            json.dumps(state.to_dict(), indent=2, sort_keys=True),
        )
        atomic_write_text(
            self.legacy_manifest_path,
            json.dumps(state.files, indent=2, sort_keys=True),
        )

    def begin_journal(self, state: TargetState, *, sync_id: str, rev: str, target_run_id: str | None, remote_root: str) -> None:
        state.journal = {
            "sync_id": sync_id,
            "rev": rev,
            "run_id": target_run_id,
            "remote_root": remote_root,
            "status": "dispatched",
            "started_at": time.time(),
        }
        atomic_write_text(
            self.state_path,
            json.dumps(state.to_dict(), indent=2, sort_keys=True),
        )

    def complete_journal(self, state: TargetState) -> None:
        state.journal = None
        self.save(state)


class SnapshotStore:
    """Read-only compatibility reader for existing v0.4.0 snapshots."""

    def __init__(self, rnt_dir: Path, *, max_snapshots: int = _DEFAULT_RETENTION) -> None:
        self.rnt_dir = Path(rnt_dir).resolve()
        self.objects_dir = self.rnt_dir / "objects"
        self.snapshots_dir = self.rnt_dir / "snapshots"
        self.index_path = self.snapshots_dir / "index.jsonl"
        self.runs_path = self.rnt_dir / "runs.jsonl"
        self.max_snapshots = max(1, max_snapshots)

    def _blob_path(self, sha256_hex: str) -> Path:
        return self.objects_dir / sha256_hex[:2] / f"{sha256_hex[2:]}.zlib"

    def read_blob(self, sha256_hex: str) -> bytes | None:
        bp = self._blob_path(sha256_hex)
        if not bp.is_file():
            return None
        return zlib.decompress(bp.read_bytes())

    def list_snapshots(self, limit: int | None = None) -> list[dict[str, Any]]:
        if not self.index_path.is_file():
            return []
        records: list[dict[str, Any]] = []
        for line in self.index_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        records.reverse()
        return records[:limit] if limit else records

    def resolve_revision(self, prefix: str) -> str:
        """Resolve exact or unambiguous prefix revision ID."""
        if not self.snapshots_dir.is_dir():
            raise FileNotFoundError(f"Snapshot {prefix!r} not found")
        exact = self.snapshots_dir / f"{prefix}.json"
        if exact.is_file():
            return prefix
        matches = [
            p.stem for p in self.snapshots_dir.glob("*.json")
            if p.stem.startswith(prefix)
        ]
        if not matches:
            raise FileNotFoundError(f"Snapshot {prefix!r} not found")
        if len(matches) > 1:
            raise ValueError(f"Ambiguous snapshot prefix {prefix!r}: {matches}")
        return matches[0]

    def get_snapshot(self, rev: str) -> dict[str, Any]:
        resolved = self.resolve_revision(rev)
        snap_file = self.snapshots_dir / f"{resolved}.json"
        return json.loads(snap_file.read_text(encoding="utf-8"))

    def diff_snapshots(
        self,
        rev_a: str,
        rev_b: str | None = None,
        *,
        sync_root: Path | None = None,
        ignore: IgnoreRules | None = None,
    ) -> dict[str, Any]:
        """Compare rev_a against rev_b (or current working tree if rev_b is None)."""
        snap_a = self.get_snapshot(rev_a)
        files_a: dict[str, dict[str, Any]] = snap_a.get("files", {})
        hashes_a = {k: v["sha256"] for k, v in files_a.items()}

        if rev_b is None:
            if sync_root is None:
                raise ValueError("sync_root is required when diffing against working tree")
            scan = LocalManifest(sync_root, self.rnt_dir, ignore).scan()
            hashes_b = scan.manifest
            target_label = "working"
        else:
            snap_b = self.get_snapshot(rev_b)
            files_b: dict[str, dict[str, Any]] = snap_b.get("files", {})
            hashes_b = {k: v["sha256"] for k, v in files_b.items()}
            target_label = snap_b["rev"]

        diff = SyncDiff()
        patches: dict[str, str] = {}

        for p, sha in hashes_b.items():
            if p not in hashes_a:
                diff.added.append(p)
            elif hashes_a[p] != sha:
                diff.modified.append(p)
                a_raw = self.read_blob(hashes_a[p])
                b_raw = (
                    (sync_root / p).read_bytes()
                    if rev_b is None and sync_root
                    else self.read_blob(sha)
                )
                if a_raw is not None and b_raw is not None:
                    try:
                        a_lines = a_raw.decode("utf-8").splitlines(keepends=True)
                        b_lines = b_raw.decode("utf-8").splitlines(keepends=True)
                        patches[p] = "".join(difflib.unified_diff(
                            a_lines, b_lines, fromfile=f"a/{p}", tofile=f"b/{p}"
                        ))
                    except UnicodeDecodeError:
                        patches[p] = f"<binary changed: {p}>\n"

        for p in hashes_a:
            if p not in hashes_b:
                diff.deleted.append(p)

        return {
            "from": snap_a["rev"],
            "to": target_label,
            "summary": diff.summary(),
            "added": sorted(diff.added),
            "modified": sorted(diff.modified),
            "deleted": sorted(diff.deleted),
            "patches": patches,
        }


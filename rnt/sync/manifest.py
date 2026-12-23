"""Local manifest computation, ignore rules, and stat-cached diffing.

Computes deterministic SHA-256 file manifests using an (mtime_ns, size) stat
cache with a racy-mtime safety window, unified ignore semantics (.rntignore +
rnt.toml + auto-ignored output dirs), and atomic state persistence.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import logging
import os
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

logger = logging.getLogger(__name__)

# Nanosecond window matching coarse/same-second filesystem timestamp granularity
# (prevents "racy-clean" misses when rapid same-size edits occur in the same tick).
_RACY_WINDOW_NS = 1_000_000_000


@dataclass
class SyncDiff:
    """Result of diffing local state against the last-synced manifest."""

    added: list[str] = field(default_factory=list)
    modified: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)

    @property
    def has_changes(self) -> bool:
        return bool(self.added or self.modified or self.deleted)

    @property
    def changed_files(self) -> list[str]:
        """Files that need to be transferred (added + modified)."""
        return self.added + self.modified

    def summary(self) -> str:
        parts = []
        if self.added:
            parts.append(f"+{len(self.added)}")
        if self.modified:
            parts.append(f"~{len(self.modified)}")
        if self.deleted:
            parts.append(f"-{len(self.deleted)}")
        return " ".join(parts) if parts else "no changes"


@dataclass
class SnapshotScan:
    """Full result of scanning a local sync_root."""

    manifest: dict[str, str]              # rel_posix_path -> sha256
    entries: dict[str, dict[str, Any]]    # rel_posix_path -> {sha256, size, mtime_ns}
    revision: str                         # 12-char canonical tree digest
    total_bytes: int = 0                  # Sum of eligible non-ignored file bytes
    skipped_oversized: list[str] = field(default_factory=list)
    skipped_symlinks: list[str] = field(default_factory=list)


def compute_revision(manifest: dict[str, str]) -> str:
    """Compute a deterministic 12-hex-char revision ID from {path: sha256}."""
    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def _replace_atomic(src: Path | str, dst: Path | str) -> None:
    """Replace *dst* atomically, retrying only brief Windows filter-driver sharing errors (5/32)."""
    delays = (0.02, 0.04, 0.06) if sys.platform == "win32" else ()
    for idx in range(len(delays) + 1):
        try:
            os.replace(src, dst)
            return
        except PermissionError as exc:
            winerr = getattr(exc, "winerror", None)
            if sys.platform == "win32" and winerr in (5, 32) and idx < len(delays):
                time.sleep(delays[idx])
                continue
            raise


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    """Write text atomically via a temporary sibling file and os.replace()."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding=encoding) as fh:
            fh.write(text)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        _replace_atomic(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class _Rule:
    pattern: str
    negate: bool
    dir_only: bool
    has_slash: bool


def _parse_rule(raw: str) -> _Rule | None:
    p = raw.strip()
    if not p or p.startswith("#"):
        return None
    negate = p.startswith("!")
    if negate:
        p = p[1:].strip()
    if not p:
        return None
    p = p.replace("\\", "/")
    dir_only = p.endswith("/")
    if dir_only:
        p = p.rstrip("/")
    anchored = p.startswith("/")
    if anchored:
        p = p.lstrip("/")
    if not p:
        return None
    return _Rule(
        pattern=p,
        negate=negate,
        dir_only=dir_only,
        has_slash=("/" in p) or anchored,
    )


def _match_rule(rule: _Rule, rel_posix: str, *, is_dir: bool = False) -> bool:
    """Match a parsed ignore rule against a forward-slash relative path."""
    rel = rel_posix.strip("/")
    if not rel:
        return False
    parts = rel.split("/")

    if rule.dir_only and not is_dir:
        # Directory rules still match any ancestor directory component of a file path
        ancestors = ["/".join(parts[:i]) for i in range(1, len(parts))]
        if not ancestors:
            return False
        return any(_match_path_or_segment(rule, a) for a in ancestors)

    if rule.has_slash:
        if _match_path_or_segment(rule, rel):
            return True
        if not is_dir:
            # Check parent prefixes too for anchored/multi-segment dir matches
            for i in range(1, len(parts)):
                if _match_path_or_segment(rule, "/".join(parts[:i])):
                    return True
        return False

    # Basename / single-component rule: match any component for dir/path exclusion
    return any(fnmatch.fnmatchcase(part, rule.pattern) for part in parts)


def _match_path_or_segment(rule: _Rule, candidate: str) -> bool:
    pat = rule.pattern
    if "**" in pat:
        # Support **/prefix and prefix/**/suffix via PurePosixPath.match fallback
        try:
            return PurePosixPath(candidate).match(pat)
        except ValueError:
            return False
    if "/" in pat:
        return fnmatch.fnmatchcase(candidate, pat)
    return fnmatch.fnmatchcase(candidate.split("/")[-1], pat)


class IgnoreRules:
    """Gitignore-style path filtering supporting globs, subpaths, and negations."""

    DEFAULT_PATTERNS = [
        "__pycache__",
        "*.pyc",
        "*.pyo",
        ".git",
        ".git/",
        ".rnt",
        ".rnt/",
        ".rnt-pull-stage-*/",
        ".rnt-stage-*/",
        ".rnt-pull-dest.lock",
        ".env",
        ".venv",
        "venv/",
        "node_modules/",
        "*.egg-info/",
        ".ipynb_checkpoints/",
    ]

    def __init__(self, patterns: list[str] | None = None, *, include_defaults: bool = True) -> None:
        raw_list = list(self.DEFAULT_PATTERNS) if include_defaults else []
        if patterns:
            raw_list.extend(patterns)
        self._rules: list[_Rule] = []
        for raw in raw_list:
            parsed = _parse_rule(raw)
            if parsed is not None:
                self._rules.append(parsed)
        self._has_negations = any(r.negate for r in self._rules)

    def can_prune_dir(self, rel_dir: str) -> bool:
        """True if an ignored directory can be pruned safely during os.walk.

        When negation rules exist (e.g. !data/keep.csv), parent directories must
        still be traversed unless the directory rule has no possible descendant
        rescue. Keeping traversal when negations exist preserves exactness.
        """
        if self._has_negations:
            return False
        return self.should_ignore(rel_dir.rstrip("/") + "/", is_dir=True)

    def should_ignore(self, rel_path: str, *, is_dir: bool | None = None) -> bool:
        """Check whether a relative path should be excluded from sync."""
        norm = rel_path.replace("\\", "/")
        if is_dir is None:
            is_dir = norm.endswith("/")
        norm = norm.strip("/")
        if not norm:
            return False

        ignored = False
        for rule in self._rules:
            if _match_rule(rule, norm, is_dir=is_dir):
                ignored = not rule.negate
        return ignored

    @classmethod
    def from_file(cls, path: Path) -> IgnoreRules:
        """Load patterns from a .rntignore file."""
        if not path.is_file():
            return cls()
        patterns = path.read_text(encoding="utf-8").splitlines()
        return cls(patterns)

    @classmethod
    def merge(
        cls,
        rntignore_path: Path | None = None,
        extra_patterns: list[str] | None = None,
        auto_ignore_dirs: list[str] | None = None,
    ) -> IgnoreRules:
        """Combine defaults + .rntignore + rnt.toml [sync].ignore + auto-ignored dirs."""
        patterns: list[str] = []
        if auto_ignore_dirs:
            for d in auto_ignore_dirs:
                clean = d.replace("\\", "/").lstrip("./").strip("/")
                if clean and clean != ".":
                    patterns.append(clean + "/")
        if rntignore_path and rntignore_path.is_file():
            patterns.extend(rntignore_path.read_text(encoding="utf-8").splitlines())
        if extra_patterns:
            patterns.extend(extra_patterns)
        return cls(patterns)


def _matches(name: str, pattern: str) -> bool:
    """Backward-compatible single-name glob helper."""
    return fnmatch.fnmatchcase(name, pattern)


class LocalManifest:
    """Computes and persists the local file manifest with stat-cache acceleration."""

    def __init__(
        self,
        sync_root: Path,
        rnt_dir: Path,
        ignore: IgnoreRules | None = None,
        size_limit: int = 5 * 1024 * 1024,  # 5MB default
        follow_symlinks: bool = False,
    ) -> None:
        self.sync_root = sync_root.resolve()
        self.rnt_dir = rnt_dir.resolve()
        self.ignore = ignore or IgnoreRules()
        self.size_limit = size_limit
        self.follow_symlinks = follow_symlinks
        self._manifest_path = self.rnt_dir / "manifest.json"
        self._last_synced: dict[str, str] = {}
        self._load()

    def _load(self) -> None:
        """Load the last-synced manifest from disk."""
        if self._manifest_path.is_file():
            try:
                self._last_synced = json.loads(
                    self._manifest_path.read_text(encoding="utf-8")
                )
            except (json.JSONDecodeError, OSError):
                self._last_synced = {}

    @property
    def last_synced(self) -> dict[str, str]:
        """A copy of the current last-known-good (remote-confirmed) manifest."""
        return dict(self._last_synced)

    def save(self, manifest: dict[str, str]) -> None:
        """Persist a manifest atomically as the new last-synced state."""
        atomic_write_text(
            self._manifest_path,
            json.dumps(manifest, indent=2, sort_keys=True),
        )
        self._last_synced = dict(manifest)

    def scan(
        self,
        stat_cache: dict[str, dict[str, Any]] | None = None,
        cache_saved_ns: int = 0,
        *,
        max_total_bytes: int | None = None,
    ) -> SnapshotScan:
        """Walk sync_root using stat caching + racy-mtime guard and compute hashes.

        Sums non-ignored file sizes BEFORE hashing any file; if `max_total_bytes`
        is given and `total_bytes > max_total_bytes`, raises TransferTooLarge
        immediately without wasting local/remote SHA-256 work.
        """
        manifest: dict[str, str] = {}
        entries: dict[str, dict[str, Any]] = {}
        skipped_oversized: list[str] = []
        skipped_symlinks: list[str] = []
        discovered: list[tuple[str, Path, int, int]] = []
        total_bytes = 0

        if not self.sync_root.is_dir():
            raise FileNotFoundError(f"Missing sync root: {self.sync_root}")

        cache = stat_cache or {}

        def _walk(current_dir: Path, rel_prefix: str) -> None:
            nonlocal total_bytes
            with os.scandir(current_dir) as it:
                dir_entries = sorted(it, key=lambda e: e.name)

            for entry in dir_entries:
                rel = f"{rel_prefix}/{entry.name}" if rel_prefix else entry.name
                if entry.name in {".rnt", ".git"}:
                    continue
                is_link = entry.is_symlink()

                if is_link and not self.follow_symlinks:
                    skipped_symlinks.append(rel)
                    continue

                if is_link and self.follow_symlinks:
                    try:
                        resolved = Path(entry.path).resolve()
                        resolved.relative_to(self.sync_root)
                    except (OSError, ValueError):
                        skipped_symlinks.append(rel)
                        continue

                is_dir = entry.is_dir(follow_symlinks=self.follow_symlinks)

                if is_dir:
                    if is_link or getattr(entry, "is_junction", lambda: False)():
                        skipped_symlinks.append(rel)
                        continue
                    if not self.ignore.can_prune_dir(rel):
                        _walk(Path(entry.path), rel)
                    continue

                if self.ignore.should_ignore(rel, is_dir=False):
                    continue

                st = entry.stat(follow_symlinks=self.follow_symlinks)
                if not entry.is_file(follow_symlinks=self.follow_symlinks):
                    raise OSError(f"Unsupported file type: {rel}")

                size = st.st_size
                if size > self.size_limit:
                    skipped_oversized.append(rel)
                    continue

                mtime_ns = getattr(st, "st_mtime_ns", int(st.st_mtime * 1_000_000_000))
                total_bytes += size
                discovered.append((rel, Path(entry.path), size, mtime_ns))

        _walk(self.sync_root, "")

        if max_total_bytes is not None and total_bytes > max_total_bytes:
            from rnt.sync.transfer import TransferTooLarge
            raise TransferTooLarge(
                f"tracked source tree is {total_bytes / 1024 / 1024:.1f}MB "
                f"({len(discovered)} files, cap {max_total_bytes / 1024 / 1024:.0f}MB); "
                f"re-check .rntignore, rnt.toml [sync].ignore, or [sync].root "
                f"to exclude non-code assets."
            )

        for rel, file_path, size, mtime_ns in discovered:
            cached = cache.get(rel)
            use_cached = (
                cached is not None
                and cached.get("size") == size
                and cached.get("mtime_ns") == mtime_ns
                and isinstance(cached.get("sha256"), str)
                and (cache_saved_ns <= 0 or mtime_ns < cache_saved_ns - _RACY_WINDOW_NS)
            )
            sha = cached["sha256"] if use_cached else _sha256_file(file_path)
            manifest[rel] = sha
            entries[rel] = {"sha256": sha, "size": size, "mtime_ns": mtime_ns}

        if skipped_oversized:
            logger.warning(
                "Skipped %d files over %dMB: %s",
                len(skipped_oversized),
                self.size_limit // (1024 * 1024),
                ", ".join(skipped_oversized[:5]),
            )
        if skipped_symlinks:
            logger.debug("Skipped %d symlink(s): %s", len(skipped_symlinks), ", ".join(skipped_symlinks[:5]))

        return SnapshotScan(
            manifest=manifest,
            entries=entries,
            revision=compute_revision(manifest),
            total_bytes=total_bytes,
            skipped_oversized=skipped_oversized,
            skipped_symlinks=skipped_symlinks,
        )

    def compute_current(self) -> dict[str, str]:
        """Walk sync_root and return {rel_path: sha256} for every included file."""
        return self.scan().manifest

    def diff(
        self,
        current: dict[str, str] | None = None,
        baseline: dict[str, str] | None = None,
    ) -> SyncDiff:
        """Compute the diff between current state and last-synced (or supplied baseline)."""
        if current is None:
            current = self.compute_current()
        base = self._last_synced if baseline is None else baseline

        diff = SyncDiff()
        for path, sha in current.items():
            if path not in base:
                diff.added.append(path)
            elif base[path] != sha:
                diff.modified.append(path)

        for path in base:
            if path not in current:
                diff.deleted.append(path)

        return diff

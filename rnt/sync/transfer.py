"""Tar-bundle packaging and chunked framing for file transfer.

Packs added/modified files into an in-memory tar.gz, base64-encodes it, and
either transfers in one execute_request (<= 1 MiB raw) or chunks the base64
stream into bounded slices for remote staging (preventing multi-megabyte Python
AST parser RAM spikes).
"""

from __future__ import annotations

import base64
import hashlib
import io
import logging
import tarfile
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

# Push & verification preflight: refuse tracked trees/pushes exceeding 20 MiB raw
# before spending CPU/network hashing or compressing files.
MAX_PUSH_BYTES = 20 * 1024 * 1024
MAX_TRACKED_BYTES = MAX_PUSH_BYTES
SOFT_WARN_BYTES = 10 * 1024 * 1024
SOFT_WARN_FILES = 250

# Bundles larger than 1 MiB raw (approx 1.33 MiB base64) use chunked staging
# transfer so IPython AST never parses a ~27 MB single-line string literal.
SINGLE_CALL_MAX_BYTES = 1 * 1024 * 1024
CHUNK_B64_SIZE = 512 * 1024


class TransferTooLarge(RuntimeError):
    """Raised by the push preflight when a bundle exceeds MAX_PUSH_BYTES."""


@dataclass
class Bundle:
    """A packed tar.gz bundle plus integrity metadata for SHA-256 verification."""

    b64: str
    sha256: str          # digest of the decoded tar.gz bytes
    raw_size: int
    num_files: int

    @property
    def needs_chunking(self) -> bool:
        return self.raw_size > SINGLE_CALL_MAX_BYTES

    def iter_chunks(self, chunk_size: int = CHUNK_B64_SIZE) -> list[str]:
        return [self.b64[i:i + chunk_size] for i in range(0, len(self.b64), chunk_size)]


def _finalize_tar_bundle(buf: io.BytesIO, packed: int) -> Bundle:
    """Encode an in-memory tar.gz buffer into a verified Bundle."""
    raw = buf.getvalue()
    encoded = base64.b64encode(raw).decode("ascii")
    sha = hashlib.sha256(raw).hexdigest()

    logger.info(
        "Bundle: %d files, %d bytes raw, %d bytes b64 (sha256=%s)",
        packed, len(raw), len(encoded), sha[:12],
    )
    return Bundle(b64=encoded, sha256=sha, raw_size=len(raw), num_files=packed)


def snapshot_file_blobs(
    sync_root: Path,
    file_paths: list[str],
    *,
    follow_symlinks: bool = False,
) -> dict[str, tuple[bytes, int, int]]:
    """Read file bytes + (mode, mtime) into memory to pin a snapshot across waits."""
    import stat as stat_mod

    sync_root_resolved = sync_root.resolve()
    blobs: dict[str, tuple[bytes, int, int]] = {}
    for rel_path in file_paths:
        full_path = sync_root_resolved / rel_path
        if full_path.is_symlink():
            if not follow_symlinks:
                continue
            try:
                full_path.resolve().relative_to(sync_root_resolved)
            except (OSError, ValueError):
                continue
        if not full_path.is_file():
            continue
        st = full_path.stat()
        blobs[rel_path] = (full_path.read_bytes(), stat_mod.S_IMODE(st.st_mode), int(st.st_mtime))
    return blobs


def create_bundle_from_blobs(
    file_paths: list[str],
    blobs: dict[str, tuple[bytes, int, int]],
) -> Bundle:
    """Pack previously pinned in-memory file blobs into a base64 tar.gz Bundle."""
    buf = io.BytesIO()
    packed = 0
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for rel_path in file_paths:
            entry = blobs.get(rel_path)
            if entry is None:
                continue
            data, mode, mtime = entry
            info = tarfile.TarInfo(name=rel_path)
            info.size = len(data)
            info.mode = mode or 0o644
            info.mtime = mtime
            tar.addfile(info, io.BytesIO(data))
            packed += 1
    return _finalize_tar_bundle(buf, packed)


def create_bundle(
    sync_root: Path,
    file_paths: list[str],
    *,
    follow_symlinks: bool = False,
) -> Bundle:
    """Pack files into a base64-encoded tar.gz and compute its SHA-256.

    Args:
        sync_root: Absolute path to the local sync directory.
        file_paths: Relative paths (forward-slash separated) within sync_root.
        follow_symlinks: When False (default), skip symlinks consistently with
            LocalManifest. When True, dereference targets safely inside sync_root.
    """
    sync_root_resolved = sync_root.resolve()
    buf = io.BytesIO()
    packed = 0
    with tarfile.open(fileobj=buf, mode="w:gz", dereference=follow_symlinks) as tar:
        for rel_path in file_paths:
            full_path = sync_root_resolved / rel_path
            if full_path.is_symlink():
                if not follow_symlinks:
                    logger.debug("Skipping symlink in bundle: %s", rel_path)
                    continue
                try:
                    full_path.resolve().relative_to(sync_root_resolved)
                except (OSError, ValueError):
                    logger.warning("Skipping symlink escaping sync_root: %s", rel_path)
                    continue
            if not full_path.is_file():
                logger.warning("Skipping missing file: %s", rel_path)
                continue
            tar.add(str(full_path), arcname=rel_path)
            packed += 1

    return _finalize_tar_bundle(buf, packed)


def estimate_bundle_size(sync_root: Path, file_paths: list[str]) -> int:
    """Estimate the raw size of files to be bundled (before compression)."""
    total = 0
    for rel_path in file_paths:
        full_path = sync_root / rel_path
        try:
            total += full_path.stat().st_size
        except OSError:
            pass
    return total


def preflight_push_size(
    sync_root: Path,
    file_paths: list[str],
    limit: int = MAX_PUSH_BYTES,
) -> int:
    """Raise TransferTooLarge if estimated raw size exceeds `limit`."""
    size = estimate_bundle_size(sync_root, file_paths)
    if size > limit:
        raise TransferTooLarge(
            f"push is {size / 1024 / 1024:.1f}MB (limit {limit / 1024 / 1024:.0f}MB); "
            f"move large files to cloud storage (GCS / Kaggle datasets) or add them to "
            f".rntignore. The interactive WebSocket is for code, not checkpoints."
        )
    return size

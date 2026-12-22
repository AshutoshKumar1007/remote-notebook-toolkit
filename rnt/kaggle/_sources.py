"""Authoritative data-source validation, decoding, planning, and cross-process locking.

All attached-input reads and mutations route through this pipeline so:
  * Kaggle live `GetKernelSessionDataSources` is the sole baseline authority.
  * Unknown envelopes, missing IDs, or unrecognized source variants fail closed cleanly.
  * Multi-dataset CLI adds resolve every reference first and emit <= 1 write RPC.
  * Local cache writes are scoped by account/project/generation and never alter writes.
"""

from __future__ import annotations

import os
import re
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlparse

from rnt.auth._private_store import StateLockTimeoutError, check_no_symlink_or_reparse
from rnt.kaggle.models import _pos_id
from rnt.logging import sanitize_text

KNOWN_WRITE_SOURCE_TYPES = frozenset({
    "DATA_SOURCE_TYPE_DATASET_VERSION",
    "DATA_SOURCE_TYPE_COMPETITION",
    "DATA_SOURCE_TYPE_MODEL_INSTANCE_VERSION",
    "DATA_SOURCE_TYPE_KERNEL_VERSION",
})

_KNOWN_WRITE_KEYS = frozenset({
    "sourceType",
    "sourceId",
    "datasetId",
    "modelId",
    "modelInstanceId",
    "mountSlug",
    "isSourceIdPinned",
})

_SLUG_PART_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class DataSourceSeedError(RuntimeError):
    """Raised when live remote data sources cannot be verified cleanly without risk of wipe."""


@dataclass(frozen=True)
class SourceMutationOutcome:
    """Structured result for single or batched data-source mutations."""

    run_id: int
    kernel_id: int
    status: str                  # "confirmed" | "unchanged" | "unverified"
    sources: list[dict[str, Any]] = field(default_factory=list)
    added_slugs: list[str] = field(default_factory=list)
    removed_slugs: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def normalize_dataset_ref(url_or_slug: str) -> str:
    """Validate owner/slug or canonical Kaggle dataset URL -> clean HTTPS dataset URL."""
    if not isinstance(url_or_slug, str):
        raise ValueError("Dataset reference must be a string.")
    raw = url_or_slug.strip()
    if not raw or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw):
        raise ValueError("Dataset reference is empty or contains invalid characters.")

    if "://" in raw:
        parsed = urlparse(raw)
        host = (parsed.hostname or "").lower().rstrip(".")
        if parsed.scheme != "https" or host not in ("www.kaggle.com", "kaggle.com"):
            raise ValueError(f"Unsupported Kaggle dataset URL host: {sanitize_text(raw, max_len=120)}")
        if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
            raise ValueError("Dataset URL must not contain credentials.")
        if parsed.query or parsed.params or parsed.fragment:
            raise ValueError("Dataset URL must not contain query parameters or fragments.")
        parts = [p for p in parsed.path.strip("/").split("/") if p]
        if len(parts) < 3 or parts[0] != "datasets":
            raise ValueError(f"Invalid dataset URL path: {sanitize_text(parsed.path, max_len=120)}")
        owner, slug = parts[1], parts[2]
    else:
        parts = [p for p in raw.strip("/").split("/") if p]
        if len(parts) != 2:
            raise ValueError(f"Dataset slug must be 'owner/slug', got {sanitize_text(raw, max_len=100)}")
        owner, slug = parts[0], parts[1]

    if ".." in (owner, slug) or not _SLUG_PART_RE.match(owner) or not _SLUG_PART_RE.match(slug):
        raise ValueError(f"Invalid dataset owner/slug format: {sanitize_text(raw, max_len=100)}")
    return f"https://www.kaggle.com/datasets/{owner}/{slug}"


@contextmanager
def source_operation_lock(
    config_dir: Path,
    account_key: str | None,
    kernel_id: int,
    *,
    timeout: float = 5.0,
) -> Iterator[None]:
    """Cross-process lock scoped to `(account_key, remote kernel_id)` across all local checkouts."""
    config_dir.mkdir(parents=True, exist_ok=True)
    check_no_symlink_or_reparse(config_dir)
    acct_tag = re.sub(r"[^A-Za-z0-9_-]", "_", str(account_key or "anon"))[:32]
    lock_path = config_dir / f".ds_op_{acct_tag}_{int(kernel_id)}.lock"
    check_no_symlink_or_reparse(lock_path)

    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        deadline = time.monotonic() + max(0.2, float(timeout))
        while True:
            try:
                if sys.platform == "win32":
                    import msvcrt

                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise StateLockTimeoutError(
                        f"Timed out acquiring data-source lock for notebook {kernel_id}."
                    ) from None
                time.sleep(0.02)
        yield
    finally:
        try:
            if sys.platform == "win32":
                import msvcrt

                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(fd)
        except OSError:
            pass


def _extract_source_list(raw: object) -> list[Any]:
    if not isinstance(raw, dict):
        raise DataSourceSeedError("Unexpected GetKernelSessionDataSources response type.")
    # Live verified empty response for notebooks with zero attached inputs: {}
    if raw == {}:
        return []
    for key in ("dataSources", "sources", "items", "dataSourceList"):
        if key in raw:
            val = raw[key]
            if val is None:
                return []
            if not isinstance(val, list):
                raise DataSourceSeedError(f"GetKernelSessionDataSources field {key!r} is not a list.")
            return val
    raise DataSourceSeedError("Unrecognized GetKernelSessionDataSources envelope structure.")


def convert_one_source(it: object) -> dict[str, Any] | None:
    """Convert one documented GetKernelSessionDataSources element into an UpdateKernelSession payload.

    Rejects unrecognized DATA_SOURCE_TYPE_* enums with extra unknown fields so future
    required metadata cannot be stripped silently before replacement.
    """
    if not isinstance(it, dict):
        return None

    st = it.get("sourceType")
    if isinstance(st, str) and st in KNOWN_WRITE_SOURCE_TYPES:
        sid = _pos_id(it.get("sourceId"))
        if sid is None:
            return None
        extra_unknown = set(it.keys()) - _KNOWN_WRITE_KEYS - {"databundle", "dataBundle", "databundleVersion", "dataBundleVersion", "isPinned", "slug", "mountPath"}
        if extra_unknown:
            return None
        out: dict[str, Any] = {"sourceType": st, "sourceId": sid}
        for k in ("datasetId", "modelId", "modelInstanceId", "mountSlug", "isSourceIdPinned"):
            if it.get(k) is not None:
                if k in ("datasetId", "modelId", "modelInstanceId"):
                    pid = _pos_id(it.get(k))
                    if pid is None:
                        return None
                    out[k] = pid
                elif k == "isSourceIdPinned":
                    out[k] = bool(it[k])
                else:
                    out[k] = it[k]
        return out

    bundle = it.get("databundle") or it.get("dataBundle") or {}
    bundle_ver = it.get("databundleVersion") or it.get("dataBundleVersion") or {}
    if not isinstance(bundle, dict) or not isinstance(bundle_ver, dict):
        return None
    mount_slug = (
        it.get("mountSlug")
        or it.get("slug")
        or (bundle.get("datasetInfo", {}) or {}).get("datasetSlug")
        or it.get("mountPath")
    )
    is_pinned = bool(it.get("isPinned") or it.get("isSourceIdPinned", False))

    # Competition
    comp_info = bundle.get("competitionInfo") or {}
    comp_id = comp_info.get("competitionId") if isinstance(comp_info, dict) else None
    if comp_id is not None or (isinstance(st, str) and "COMPETITION" in st and not st.startswith("DATA_SOURCE_TYPE_")):
        cid = _pos_id(comp_id if comp_id is not None else it.get("sourceId"))
        if cid is not None:
            return {
                "sourceType": "DATA_SOURCE_TYPE_COMPETITION",
                "sourceId": cid,
                "mountSlug": mount_slug,
                "isSourceIdPinned": is_pinned,
            }

    # Model instance
    model_info = bundle.get("modelInstanceInfo") or {}
    model_inst_id = model_info.get("modelInstanceId") if isinstance(model_info, dict) else None
    if model_inst_id is not None or (isinstance(st, str) and "MODEL" in st and not st.startswith("DATA_SOURCE_TYPE_")):
        mid = _pos_id(model_inst_id if model_inst_id is not None else it.get("sourceId"))
        if mid is not None:
            out = {
                "sourceType": "DATA_SOURCE_TYPE_MODEL_INSTANCE_VERSION",
                "sourceId": mid,
                "mountSlug": mount_slug,
                "isSourceIdPinned": is_pinned,
            }
            mod_parent = _pos_id(model_info.get("modelId")) if isinstance(model_info, dict) else None
            if mod_parent is not None:
                out["modelId"] = mod_parent
            return out

    # Dataset version
    info = bundle.get("datasetInfo") or it.get("datasetInfo") or {}
    ver_info = bundle_ver.get("datasetVersionInfo") or {}
    db_info = bundle.get("databundleInfo") or {}
    if not isinstance(info, dict):
        info = {}
    if not isinstance(ver_info, dict):
        ver_info = {}
    if not isinstance(db_info, dict):
        db_info = {}

    dataset_id = _pos_id(info.get("datasetId") if info.get("datasetId") is not None else it.get("datasetId"))
    version_id = _pos_id(
        ver_info.get("datasetVersionId")
        or info.get("datasetVersionId")
        or info.get("currentDatasetVersionId")
        or bundle_ver.get("legacyEntityId")
        or db_info.get("currentDatabundleVersionId")
        or bundle.get("databundleVersionId")
        or (it.get("sourceId") if dataset_id is not None else None)
    )
    if dataset_id and version_id:
        return {
            "sourceType": "DATA_SOURCE_TYPE_DATASET_VERSION",
            "sourceId": version_id,
            "datasetId": dataset_id,
            "mountSlug": mount_slug,
            "isSourceIdPinned": is_pinned,
        }

    # Kernel / notebook output / utility script
    if isinstance(st, str) and not st.startswith("DATA_SOURCE_TYPE_") and ("KERNEL" in st or "NOTEBOOK" in st or "SCRIPT" in st):
        kid = _pos_id(it.get("sourceId"))
        if kid is not None:
            return {
                "sourceType": "DATA_SOURCE_TYPE_KERNEL_VERSION",
                "sourceId": kid,
                "mountSlug": mount_slug,
                "isSourceIdPinned": is_pinned,
            }

    return None


def decode_remote_sources(raw: object) -> list[dict[str, Any]]:
    """Decode live GetKernelSessionDataSources strictly; fail closed on any unknown row/shape."""
    items = _extract_source_list(raw)
    sources: list[dict[str, Any]] = []
    for item in items:
        conv = convert_one_source(item)
        if conv is None:
            raise DataSourceSeedError(
                "Session contains attached data source(s) with an unsupported or unrecognized schema; refusing destructive replace."
            )
        sources.append(conv)
    return sources


def source_identity(src: dict[str, Any]) -> tuple[Any, ...]:
    return (
        src.get("sourceType"),
        _pos_id(src.get("sourceId")),
        _pos_id(src.get("datasetId")),
        _pos_id(src.get("modelId")),
        src.get("mountSlug"),
        bool(src.get("isSourceIdPinned", False)),
    )


def plan_add_sources(
    baseline: list[dict[str, Any]],
    new_sources: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Plan adding one or more validated sources without clobbering colliding mounts."""
    planned = [dict(s) for s in baseline]
    added_slugs: list[str] = []

    for src in new_sources:
        slug = src.get("mountSlug")
        if not isinstance(slug, str) or not slug.strip():
            raise ValueError("Added source is missing a valid mountSlug.")
        existing_idx = [i for i, cur in enumerate(planned) if cur.get("mountSlug") == slug]
        if len(existing_idx) > 1:
            raise ValueError(f"Session already has duplicate mounts for {slug!r}.")
        if len(existing_idx) == 1:
            cur = planned[existing_idx[0]]
            if source_identity(cur) == source_identity(src):
                continue  # Identical item already attached cleanly
            raise ValueError(
                f"Mount conflict for {slug!r}: a different source version/identity is already attached. "
                "Detach it explicitly first."
            )
        planned.append(dict(src))
        added_slugs.append(slug)

    return planned, added_slugs


def plan_remove_source(
    baseline: list[dict[str, Any]],
    mount_slug: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Plan removing an attached source by exact mount slug (fails if absent or ambiguous)."""
    if not isinstance(mount_slug, str) or not mount_slug.strip():
        raise ValueError("mount_slug must be a non-empty string.")
    matches = [i for i, s in enumerate(baseline) if s.get("mountSlug") == mount_slug]
    if not matches:
        raise ValueError(f"Source mount {mount_slug!r} is not attached to this session.")
    if len(matches) > 1:
        raise ValueError(f"Ambiguous duplicate mount {mount_slug!r}; detach cleanly in Kaggle Web.")
    planned = [dict(s) for idx, s in enumerate(baseline) if idx != matches[0]]
    return planned, [mount_slug]

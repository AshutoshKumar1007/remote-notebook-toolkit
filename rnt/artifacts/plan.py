"""Pure artifact discovery, pattern matching, exclusion, and budget planning."""

from __future__ import annotations

import fnmatch
import math
import posixpath
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Sequence

DEFAULT_PULL_BYTES = 25 * 1024 * 1024          # 25 MiB default cap across transports
MAX_WS_PULL_BYTES = 25 * 1024 * 1024           # 25 MiB raw cap (~33.3 MiB b64 < 40 MiB PRIVATE_MAX_BYTES)
MAX_HTTP_PULL_BYTES = 30 * 1024 * 1024         # 30 MiB live-verified Kaggle proxy /files/ cap

DEFAULT_MAX_FILES = 5_000
DEFAULT_MAX_DIRS = 1_000
DEFAULT_MAX_DISCOVERY_ENTRIES = 10_000
DEFAULT_MAX_DEPTH = 32
DEFAULT_MAX_META_BYTES = 8 * 1024 * 1024

WS_CHUNK_RAW_BYTES = 48 * 1024                 # 64 KiB base64 line payload before frame tags
WS_PRIVATE_SAFE_BYTES = 39 * 1024 * 1024       # Headroom under 40 MiB PRIVATE_MAX_BYTES
WS_PRIVATE_SAFE_EVENTS = 30_000                # Headroom under 32,768 PRIVATE_MAX_EVENTS
MAX_EXTRACT_BYTES = 100 * 1024 * 1024

_VALID_OVERWRITE_POLICIES = frozenset({"conflict", "overwrite", "skip_existing"})
_VALID_TRANSPORTS = frozenset({"auto", "http", "ws"})
_STAGING_PREFIX = ".rnt-pull-stage-"


class ArtifactError(RuntimeError):
    """Base error for Stage 5 artifact discovery, planning, transfer, and publication."""

    def __init__(
        self,
        message: str,
        *,
        reason: str = "artifact_error",
        remediation: str | None = None,
        result: "PullResult | None" = None,
        exit_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.remediation = remediation
        self.result = result
        self.exit_code = exit_code


class ArtifactUsageError(ArtifactError, ValueError):
    """Invalid pattern, option combination, remote output root, or budget parameter."""

    def __init__(
        self,
        message: str,
        *,
        reason: str = "invalid_option",
        remediation: str | None = None,
    ) -> None:
        super().__init__(message, reason=reason, remediation=remediation, exit_code=2)


class ArtifactBudgetError(ArtifactError):
    """Selection exceeds file, byte, or WebSocket wire budget."""

    def __init__(
        self,
        message: str,
        *,
        reason: str = "budget_exceeded",
        remediation: str | None = None,
        result: "PullResult | None" = None,
    ) -> None:
        super().__init__(message, reason=reason, remediation=remediation, result=result, exit_code=6)


class ArtifactConflictError(ArtifactError):
    """Busy kernel, sync overlap, changed source file, or local file conflict."""

    def __init__(
        self,
        message: str,
        *,
        reason: str = "destination_conflict",
        remediation: str | None = None,
        result: "PullResult | None" = None,
    ) -> None:
        super().__init__(message, reason=reason, remediation=remediation, result=result, exit_code=6)


class ArtifactPortabilityError(ArtifactError):
    """Non-portable path, Windows reserved name, symlink/junction target, or local filesystem error."""

    def __init__(
        self,
        message: str,
        *,
        reason: str = "non_portable_filename",
        remediation: str | None = None,
        result: "PullResult | None" = None,
    ) -> None:
        super().__init__(message, reason=reason, remediation=remediation, result=result, exit_code=1)


class ArtifactIntegrityError(ArtifactError):
    """Protocol framing error, truncated stream, digest mismatch, incomplete listing, or partial publish."""

    def __init__(
        self,
        message: str,
        *,
        reason: str = "digest_mismatch",
        remediation: str | None = None,
        result: "PullResult | None" = None,
        exit_code: int = 7,
    ) -> None:
        super().__init__(message, reason=reason, remediation=remediation, result=result, exit_code=exit_code)


@dataclass(frozen=True)
class ArtifactItem:
    """Normalized metadata for one remote output file."""

    path: str
    size: int
    mtime_ns: int | None = None
    last_modified: str | None = None
    etag: str | None = None
    source_hash: str | None = None
    hash_algorithm: str | None = None
    source_type: str = "file"

    def to_legacy_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"path": self.path, "size": self.size}
        if self.last_modified is not None:
            out["last_modified"] = self.last_modified
        if self.source_type != "file":
            out["source_type"] = self.source_type
        return out

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "size": self.size,
            "last_modified": self.last_modified,
            "source_hash": self.source_hash,
            "hash_algorithm": self.hash_algorithm,
            "source_type": self.source_type,
        }


@dataclass(frozen=True)
class SkippedArtifact:
    """One matching or candidate artifact omitted with explicit reason."""

    path: str
    size: int
    reason: str
    detail: str = ""

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "size": self.size,
            "reason": self.reason,
            "detail": self.detail,
        }


@dataclass
class PullPlan:
    """Immutable preflight plan shared across HTTP and WebSocket transports."""

    source: str
    run_id: str | None
    remote_root: str
    dest_dir: str
    patterns: tuple[str, ...]
    overwrite_policy: str
    allow_partial: bool
    include_synced: bool
    byte_limit: int
    file_limit: int
    discovery_complete: bool
    symlink_visibility: str
    matched: list[ArtifactItem] = field(default_factory=list)
    selected: list[ArtifactItem] = field(default_factory=list)
    skipped: list[SkippedArtifact] = field(default_factory=list)
    excluded: list[SkippedArtifact] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
    unchanged_candidates: list[str] = field(default_factory=list)
    non_portable: list[tuple[str, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    requested_bytes: int = 0
    selected_bytes: int = 0
    budget_ok: bool = True

    @property
    def can_apply(self) -> bool:
        return (
            self.discovery_complete
            and (self.budget_ok or self.allow_partial)
            and not self.conflicts
            and not self.non_portable
        )

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "run_id": self.run_id,
            "remote_root": self.remote_root,
            "dest_dir": self.dest_dir,
            "patterns": list(self.patterns),
            "overwrite_policy": self.overwrite_policy,
            "allow_partial": self.allow_partial,
            "include_synced": self.include_synced,
            "byte_limit": self.byte_limit,
            "file_limit": self.file_limit,
            "discovery_complete": self.discovery_complete,
            "symlink_visibility": self.symlink_visibility,
            "matched_count": len(self.matched),
            "selected_count": len(self.selected),
            "requested_bytes": self.requested_bytes,
            "selected_bytes": self.selected_bytes,
            "budget_ok": self.budget_ok,
            "can_apply": self.can_apply,
            "selected": [x.to_public_dict() for x in self.selected],
            "skipped": [x.to_public_dict() for x in self.skipped],
            "excluded": [x.to_public_dict() for x in self.excluded],
            "conflicts": list(self.conflicts),
            "unchanged_candidates": list(self.unchanged_candidates),
            "non_portable": [{"path": p, "reason": r} for p, r in self.non_portable],
            "warnings": list(self.warnings),
        }


@dataclass
class PullResult:
    """Structured result for every artifact pull attempt (full, partial, dry-run, or failed)."""

    source: str
    run_id: str | None
    remote_root: str
    dest_dir: str
    files: list[str] = field(default_factory=list)
    written: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    matched: list[str] = field(default_factory=list)
    skipped: list[SkippedArtifact] = field(default_factory=list)
    excluded: list[SkippedArtifact] = field(default_factory=list)
    failures: list[dict[str, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    bytes_received: int = 0
    bytes_published: int = 0
    verification: dict[str, str] = field(default_factory=dict)
    symlink_visibility: str = "unknown"
    complete: bool = True
    partial: bool = False
    dry_run: bool = False
    phase: str = "complete"
    reason: str = "ok"
    plan: PullPlan | None = None

    def to_public_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "files": list(self.files),
            "count": len(self.files),
            "source": self.source,
            "run_id": self.run_id,
            "remote_root": self.remote_root,
            "dest_dir": self.dest_dir,
            "matched": list(self.matched),
            "written": list(self.written),
            "unchanged": list(self.unchanged),
            "skipped": [s.to_public_dict() for s in self.skipped],
            "excluded": [e.to_public_dict() for e in self.excluded],
            "failures": list(self.failures),
            "warnings": list(self.warnings),
            "total_bytes": self.bytes_published,
            "bytes_received": self.bytes_received,
            "bytes_published": self.bytes_published,
            "verification": dict(self.verification),
            "symlink_visibility": self.symlink_visibility,
            "complete": self.complete,
            "partial": self.partial,
            "dry_run": self.dry_run,
            "phase": self.phase,
            "reason": self.reason,
        }
        if self.plan is not None:
            out["can_apply"] = self.plan.can_apply
            out["conflicts"] = list(self.plan.conflicts)
            out["non_portable"] = [{"path": p, "reason": r} for p, r in self.plan.non_portable]
        return out


def validate_nonneg_int(val: Any, *, field_name: str = "size") -> int:
    """Strictly parse a non-negative integer size (rejecting bool, float, negative, NaN)."""
    if isinstance(val, bool) or not isinstance(val, int):
        raise ArtifactIntegrityError(
            f"Invalid {field_name} metadata: expected integer, got {type(val).__name__}.",
            reason="incomplete_listing",
        )
    if val < 0:
        raise ArtifactIntegrityError(
            f"Invalid {field_name} metadata: negative value {val}.",
            reason="incomplete_listing",
        )
    return val


def normalize_remote_output_root(raw: str | None) -> str:
    """Validate and normalize remote_output_dir as a canonical POSIX absolute path."""
    text = (raw or "").strip()
    if not text:
        raise ArtifactUsageError(
            "remote_output_dir must not be empty.",
            reason="invalid_option",
        )
    if "\\" in text or "\x00" in text:
        raise ArtifactUsageError(
            f"Invalid remote_output_dir {text!r}: backslashes and NUL bytes are forbidden.",
            reason="invalid_option",
        )
    if not text.startswith("/"):
        raise ArtifactUsageError(
            f"remote_output_dir must be an absolute POSIX path, got {text!r}.",
            reason="invalid_option",
        )
    parts = [p for p in text.split("/") if p]
    if any(p in (".", "..") for p in parts):
        raise ArtifactUsageError(
            f"remote_output_dir must not contain '.' or '..' segments: {text!r}.",
            reason="invalid_option",
        )
    norm = posixpath.normpath(text)
    if not norm.startswith("/"):
        norm = "/" + norm
    return norm


def is_kaggle_working_subpath(remote_root: str) -> tuple[bool, str]:
    """Return (is_under_working, rel_posix_from_working) for normalized *remote_root*."""
    norm = normalize_remote_output_root(remote_root)
    if norm == "/kaggle/working":
        return True, ""
    if norm.startswith("/kaggle/working/"):
        return True, norm[len("/kaggle/working/"):]
    return False, ""


def compute_excluded_subtrees(remote_output_root: str, remote_sync_roots: Sequence[str]) -> tuple[tuple[str, ...], str | None]:
    """Determine normalized subtrees strictly beneath *remote_output_root* and warn on overlap."""
    out_root = normalize_remote_output_root(remote_output_root)
    prefix = "/" if out_root == "/" else out_root + "/"
    subtrees: list[str] = []
    overlap_error: str | None = None

    for raw_sync in remote_sync_roots:
        if not raw_sync or not raw_sync.strip():
            continue
        s_root = normalize_remote_output_root(raw_sync)
        if s_root == out_root:
            overlap_error = (
                f"remote_output_dir ({out_root}) equals remote_root ({s_root}); synced source code "
                "and outputs share the same directory. Use a dedicated output root or pass `--include-synced`."
            )
            continue
        if out_root.startswith(s_root.rstrip("/") + "/"):
            overlap_error = (
                f"remote_output_dir ({out_root}) is nested inside remote_root ({s_root}). "
                "Use a separate output root or pass `--include-synced` explicitly."
            )
            continue
        if s_root.startswith(prefix):
            rel = s_root[len(prefix):].strip("/")
            if rel and rel not in subtrees:
                subtrees.append(rel)

    return tuple(sorted(subtrees)), overlap_error


def normalize_relative_posix_path(raw: str) -> str:
    """Normalize and strictly validate a remote POSIX relative path without resolving traversals."""
    if not isinstance(raw, str) or not raw:
        raise ArtifactPortabilityError("Empty remote artifact path.", reason="non_portable_filename")
    if "\\" in raw or "\x00" in raw:
        raise ArtifactPortabilityError(
            f"Remote path contains disallowed backslash or NUL byte: {raw!r}",
            reason="non_portable_filename",
        )
    if raw.startswith("/") or (len(raw) >= 2 and raw[1] == ":" and raw[0].isalpha()):
        raise ArtifactPortabilityError(
            f"Remote path must be relative, got {raw!r}",
            reason="non_portable_filename",
        )
    parts = raw.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise ArtifactPortabilityError(
            f"Remote path contains invalid segment (empty, '.', or '..'): {raw!r}",
            reason="non_portable_filename",
        )
    return "/".join(parts)


def parse_patterns(pattern: str | Sequence[str] | None) -> tuple[str, ...]:
    """Normalize comma-separated CLI string or SDK sequence into validated glob tokens."""
    if pattern is None:
        return ("*",)

    if isinstance(pattern, str):
        stripped = pattern.strip()
        if not stripped:
            raise ArtifactUsageError("Pull pattern must not be empty.", reason="invalid_pattern")
        raw_tokens = [tok.strip() for tok in stripped.split(",")]
        if any(tok == "" for tok in raw_tokens):
            raise ArtifactUsageError(
                f"Invalid pattern {pattern!r}: empty pattern token (check leading/trailing or doubled commas).",
                reason="invalid_pattern",
            )
    elif isinstance(pattern, Sequence):
        if not pattern:
            raise ArtifactUsageError("Pull pattern sequence must not be empty.", reason="invalid_pattern")
        raw_tokens = []
        for idx, tok in enumerate(pattern):
            if not isinstance(tok, str) or not tok.strip():
                raise ArtifactUsageError(
                    f"Pattern sequence entry {idx} must be a non-empty string.",
                    reason="invalid_pattern",
                )
            raw_tokens.append(tok.strip())
    else:
        raise ArtifactUsageError(f"Unsupported pattern type: {type(pattern).__name__}", reason="invalid_pattern")

    if len(raw_tokens) > 64:
        raise ArtifactUsageError("Too many pull patterns (max 64).", reason="invalid_pattern")

    validated: list[str] = []
    for tok in raw_tokens:
        if len(tok) > 512:
            raise ArtifactUsageError("Pull pattern exceeds 512 character limit.", reason="invalid_pattern")
        if "\\" in tok or "\x00" in tok:
            raise ArtifactUsageError(
                f"Invalid pull pattern {tok!r}: use forward slashes '/' only.",
                reason="invalid_pattern",
            )
        if tok.startswith("/"):
            raise ArtifactUsageError(
                f"Invalid pull pattern {tok!r}: patterns must be relative to remote_output_dir.",
                reason="invalid_pattern",
            )
        parts = tok.split("/")
        if any(p == "" or p == "." or p == ".." for p in parts):
            raise ArtifactUsageError(
                f"Invalid pull pattern {tok!r}: empty, '.', or '..' path segments are rejected.",
                reason="invalid_pattern",
            )
        for p in parts:
            if "**" in p and p != "**":
                raise ArtifactUsageError(
                    f"Invalid pull pattern {tok!r}: '**' must occupy an entire path segment.",
                    reason="invalid_pattern",
                )
        # Deduplicate preserving order
        if tok not in validated:
            validated.append(tok)

    return tuple(validated)


def _match_segments(pat_parts: tuple[str, ...], path_parts: tuple[str, ...]) -> bool:
    """Bounded memoized POSIX component matcher where '*' never crosses '/' and '**' matches >=0 dirs."""

    @lru_cache(maxsize=256)
    def _dp(i: int, j: int) -> bool:
        if i == len(pat_parts) and j == len(path_parts):
            return True
        if i == len(pat_parts):
            return False
        seg = pat_parts[i]
        if seg == "**":
            if _dp(i + 1, j):
                return True
            return j < len(path_parts) and _dp(i, j + 1)
        if j == len(path_parts):
            return False
        return fnmatch.fnmatchcase(path_parts[j], seg) and _dp(i + 1, j + 1)

    return _dp(0, 0)


def compile_pattern_matcher(patterns: tuple[str, ...]) -> Callable[[str], bool]:
    """Compile validated pattern tokens into a relative POSIX path matcher."""
    slash_free: list[str] = []
    anchored: list[tuple[str, ...]] = []
    for pat in patterns:
        if "/" in pat:
            anchored.append(tuple(pat.split("/")))
        else:
            slash_free.append(pat)

    def _matches(rel_posix: str) -> bool:
        if rel_posix == "" or "/" not in rel_posix:
            parts = (rel_posix,)
            name = rel_posix
        else:
            parts = tuple(rel_posix.split("/"))
            name = parts[-1]
        for sf in slash_free:
            if sf == "**" or fnmatch.fnmatchcase(name, sf):
                return True
        for anch in anchored:
            if _match_segments(anch, parts):
                return True
        return False

    return _matches


def default_exclusion_reason(
    rel_posix: str,
    *,
    excluded_subtrees: tuple[str, ...],
    include_synced: bool,
) -> str | None:
    """Return exclusion reason if *rel_posix* belongs to internal/bytecode/synced trees."""
    parts = rel_posix.split("/")
    for seg in parts:
        if seg == ".rnt" or seg.startswith(_STAGING_PREFIX):
            return "rnt_internal"
        if seg == "__pycache__" or seg.endswith((".pyc", ".pyo")):
            return "bytecode_cache"

    if not include_synced:
        for sub in excluded_subtrees:
            if rel_posix == sub or rel_posix.startswith(sub + "/"):
                return "synced_source"
    return None


def select_within_budget(
    files: Sequence[dict[str, Any] | ArtifactItem],
    limit: int = DEFAULT_PULL_BYTES,
) -> tuple[list[Any], list[dict[str, Any]]]:
    """Greedily pick files whose *cumulative* size fits `limit` (5.3 #1).

    Preserves input order; items exceeding remaining budget are skipped deterministically.
    """
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError(f"limit must be a non-negative integer, got {limit!r}")

    selected: list[Any] = []
    skipped: list[dict[str, Any]] = []
    total = 0
    for f in files:
        if isinstance(f, ArtifactItem):
            size = validate_nonneg_int(f.size, field_name="size")
            raw_repr: dict[str, Any] = f.to_legacy_dict()
        else:
            size = validate_nonneg_int(f.get("size", 0), field_name="size")
            raw_repr = dict(f)
        if total + size <= limit:
            selected.append(f)
            total += size
        else:
            skipped.append(raw_repr)
    return selected, skipped


def estimate_ws_wire_bytes(item: ArtifactItem) -> tuple[int, int]:
    """Estimate base64 stream bytes and event count emitted for one file under _RNT_PULL_V2."""
    sz = validate_nonneg_int(item.size, field_name="size")
    if sz == 0:
        # __rnt_p2_file__ + __rnt_p2_fend__
        return 320, 2
    n_chunks = (sz + WS_CHUNK_RAW_BYTES - 1) // WS_CHUNK_RAW_BYTES
    b64_len = ((sz + 2) // 3) * 4
    tag_overhead = n_chunks * 24 + 320
    # Worst case assumes each 64 KiB chunk line arrives in 2 StreamOutput fragments plus headers
    worst_events = n_chunks * 2 + 2
    return b64_len + tag_overhead, worst_events


def build_pull_plan(
    *,
    items: Sequence[ArtifactItem],
    pattern: str | Sequence[str] | None,
    remote_root: str,
    dest_dir: Path,
    transport: str,
    run_id: str | None = None,
    excluded_subtrees: Sequence[str] = (),
    include_synced: bool = False,
    max_bytes: int | None = None,
    max_files: int = DEFAULT_MAX_FILES,
    allow_partial: bool = False,
    overwrite_policy: str = "conflict",
    discovery_complete: bool = True,
    symlink_visibility: str = "unknown",
    overlap_error: str | None = None,
) -> PullPlan:
    """Validate inputs and produce a deterministic immutable PullPlan."""
    if transport not in _VALID_TRANSPORTS or transport == "auto":
        raise ArtifactUsageError(f"Resolved transport must be 'http' or 'ws', got {transport!r}")
    if overwrite_policy not in _VALID_OVERWRITE_POLICIES:
        raise ArtifactUsageError(
            f"Unsupported overwrite policy {overwrite_policy!r}",
            reason="invalid_option",
        )
    if isinstance(max_files, bool) or not isinstance(max_files, int) or max_files <= 0:
        raise ArtifactUsageError(f"max_files must be a positive integer, got {max_files!r}")

    norm_root = normalize_remote_output_root(remote_root)
    patterns = parse_patterns(pattern)

    max_allowed = MAX_HTTP_PULL_BYTES if transport == "http" else MAX_WS_PULL_BYTES
    if max_bytes is None:
        eff_limit = DEFAULT_PULL_BYTES
    else:
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
            raise ArtifactUsageError("max_bytes must be a positive integer.", reason="invalid_option")
        if max_bytes > max_allowed:
            raise ArtifactUsageError(
                f"Requested max_bytes ({max_bytes} B) exceeds qualified {transport.upper()} limit "
                f"({max_allowed} B / {max_allowed // (1024 * 1024)} MiB).",
                reason="invalid_option",
                remediation=(
                    "For artifacts exceeding verified limits, use `kaggle kernels output` or cloud storage."
                ),
            )
        eff_limit = max_bytes

    subtrees, computed_overlap = compute_excluded_subtrees(norm_root, excluded_subtrees)
    eff_overlap = overlap_error or computed_overlap
    warnings: list[str] = []
    if eff_overlap and not include_synced:
        raise ArtifactConflictError(
            eff_overlap,
            reason="sync_overlap",
            remediation="Configure separate `remote_output_dir` or pass `--include-synced` explicitly.",
        )
    if eff_overlap and include_synced:
        warnings.append(eff_overlap)

    # Deduplicate and normalize remote items deterministically.
    by_path: dict[str, ArtifactItem] = {}
    for item in items:
        rel = normalize_relative_posix_path(item.path)
        size = validate_nonneg_int(item.size, field_name="size")
        norm_item = ArtifactItem(
            path=rel,
            size=size,
            mtime_ns=item.mtime_ns,
            last_modified=item.last_modified,
            etag=item.etag,
            source_hash=item.source_hash,
            hash_algorithm=item.hash_algorithm,
            source_type=item.source_type,
        )
        prev = by_path.get(rel)
        if prev is not None:
            if prev.size != norm_item.size or prev.last_modified != norm_item.last_modified:
                raise ArtifactIntegrityError(
                    f"Duplicate conflicting remote discovery entry for {rel!r}.",
                    reason="incomplete_listing",
                )
            continue
        by_path[rel] = norm_item

    matcher = compile_pattern_matcher(patterns)
    excluded: list[SkippedArtifact] = []
    matched: list[ArtifactItem] = []
    for rel in sorted(by_path):
        it = by_path[rel]
        excl = default_exclusion_reason(rel, excluded_subtrees=subtrees, include_synced=include_synced)
        if excl is not None:
            excluded.append(SkippedArtifact(path=rel, size=it.size, reason=excl))
            continue
        if matcher(rel):
            matched.append(it)

    requested_bytes = sum(m.size for m in matched)
    selected: list[ArtifactItem] = []
    skipped: list[SkippedArtifact] = []
    total_raw = 0
    total_wire = 320  # start + end framing
    total_events = 4
    budget_ok = True

    for m in matched:
        if len(selected) >= max_files:
            budget_ok = False
            skipped.append(SkippedArtifact(
                path=m.path, size=m.size, reason="file_limit_exceeded",
                detail=f"exceeds max_files={max_files}",
            ))
            continue
        if total_raw + m.size > eff_limit:
            budget_ok = False
            skipped.append(SkippedArtifact(
                path=m.path, size=m.size, reason="budget_exceeded",
                detail=f"exceeds {eff_limit} B pull limit",
            ))
            continue
        if transport == "ws":
            w_bytes, w_ev = estimate_ws_wire_bytes(m)
            if total_wire + w_bytes > WS_PRIVATE_SAFE_BYTES or total_events + w_ev > WS_PRIVATE_SAFE_EVENTS:
                budget_ok = False
                skipped.append(SkippedArtifact(
                    path=m.path, size=m.size, reason="ws_wire_budget_exceeded",
                    detail="exceeds private WebSocket wire/event ceiling",
                ))
                continue
            total_wire += w_bytes
            total_events += w_ev

        selected.append(m)
        total_raw += m.size

    if not budget_ok and not allow_partial:
        # Strict default contract: nothing selected when preflight budget fails unless --allow-partial
        selected_final: list[ArtifactItem] = []
        selected_bytes = 0
        if matched and all(s.reason in ("budget_exceeded", "ws_wire_budget_exceeded", "file_limit_exceeded") for s in skipped):
            warnings.append(
                f"Matched {len(matched)} file(s) ({requested_bytes} B total) exceeding budget ({eff_limit} B); "
                "pass `--allow-partial` for bounded subset retrieval."
            )
    else:
        selected_final = selected
        selected_bytes = total_raw

    return PullPlan(
        source=transport,
        run_id=run_id,
        remote_root=norm_root,
        dest_dir=str(dest_dir),
        patterns=patterns,
        overwrite_policy=overwrite_policy,
        allow_partial=allow_partial,
        include_synced=include_synced,
        byte_limit=eff_limit,
        file_limit=max_files,
        discovery_complete=discovery_complete,
        symlink_visibility=symlink_visibility,
        matched=matched,
        selected=selected_final,
        skipped=skipped,
        excluded=excluded,
        warnings=warnings,
        requested_bytes=requested_bytes,
        selected_bytes=selected_bytes,
        budget_ok=budget_ok,
    )

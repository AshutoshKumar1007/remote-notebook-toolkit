"""One-way overlay with live target comparison and scoped activation."""

from __future__ import annotations

import json
import logging
import hashlib
import math
from contextlib import contextmanager
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from rnt.sync.manifest import IgnoreRules, LocalManifest, SnapshotScan, SyncDiff
from rnt.sync.remote_helper import (
    HELPER_CHECK,
    make_apply_sync_code,
    make_get_manifest_code,
    make_inject_helper_code,
    make_stage_begin_code,
    make_stage_chunk_code,
    make_stage_commit_code,
)
from rnt.sync.state import SyncLock, SyncStateStore
from rnt.sync.transfer import (
    MAX_PUSH_BYTES,
    MAX_TRACKED_BYTES,
    SOFT_WARN_BYTES,
    SOFT_WARN_FILES,
    create_bundle_from_blobs,
    estimate_bundle_size,
    preflight_push_size,
    snapshot_file_blobs,
)

if TYPE_CHECKING:
    from rnt.kernel.connection import KaggleKernel

logger = logging.getLogger(__name__)


class SyncError(RuntimeError):
    """Base error for sync subsystem failures."""


class SyncAckError(SyncError):
    """Raised when remote __rnt_ack__ is missing, invalid, or hash-mismatched."""


class KernelBusyError(SyncError):
    """Raised when the remote kernel is busy and cannot accept sync immediately."""


class StaleModuleError(SyncError):
    """Raised under `check` policy when modified modules are already loaded."""

    def __init__(self, message: str, *, stale_modules: list[str] | None = None,
                 shadow_modules: list[dict[str, Any]] | None = None) -> None:
        super().__init__(message)
        self.stale_modules = stale_modules or []
        self.shadow_modules = shadow_modules or []


class ReloadError(SyncError):
    """Raised under `reload` policy when scoped reload fails or leaves stale state."""

    def __init__(self, message: str, *, activation: "ActivationResult | None" = None) -> None:
        super().__init__(message)
        self.activation = activation


class InterruptError_(SyncError):
    """Raised when `sync --interrupt` is refused or fails to reach idle cleanly."""


@dataclass
class SyncOptions:
    """Structured options controlling a `SyncEngine.publish()` operation."""

    full: bool = False
    clean: bool = False  # Reject legacy destructive options explicitly.
    wait: float = 0.0                    # Seconds to wait if kernel busy (0 = fail fast)
    policy: str = "files"                # "files" | "check" | "reload"
    reload_modules: list[str] = field(default_factory=list)
    verify_only: bool = False
    interrupt: bool = False
    allow_external_interrupt: bool = False
    dry_run: bool = False
    target_run_id: str | None = None
    record_snapshot: bool = False


@dataclass
class ActivationResult:
    """Structured outcome of runtime module visibility/activation pass."""

    policy: str = "files"
    ok: bool = True
    checked: bool = False
    on_sys_path: bool = True
    reloaded: list[str] = field(default_factory=list)
    not_loaded: list[str] = field(default_factory=list)
    stale_loaded: list[str] = field(default_factory=list)
    shadow_modules: list[dict[str, Any]] = field(default_factory=list)
    hazards: list[dict[str, Any]] = field(default_factory=list)
    failed: dict[str, Any] | None = None
    partial: bool = False

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> ActivationResult:
        if not d:
            return cls()
        return cls(
            policy=str(d.get("policy", "files")),
            ok=bool(d.get("ok", True)),
            checked=bool(d.get("checked", False)),
            on_sys_path=bool(d.get("on_sys_path", True)),
            reloaded=list(d.get("reloaded") or []),
            not_loaded=list(d.get("not_loaded") or []),
            stale_loaded=list(d.get("stale_loaded") or []),
            shadow_modules=list(d.get("shadow_modules") or []),
            hazards=list(d.get("hazards") or []),
            failed=d.get("failed"),
            partial=bool(d.get("partial", False)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "ok": self.ok,
            "checked": self.checked,
            "on_sys_path": self.on_sys_path,
            "reloaded": self.reloaded,
            "not_loaded": self.not_loaded,
            "stale_loaded": self.stale_loaded,
            "shadow_modules": self.shadow_modules,
            "hazards": self.hazards,
            "failed": self.failed,
            "partial": self.partial,
        }


@dataclass
class PublicationResult:
    """Structured outcome of the remote disk replication phase."""

    status: str                          # verified | unchanged_verified | verified_reconciled | interrupted_and_verified | dry_run | verify_only
    sync_id: str | None
    revision: str
    remote_epoch: str | None
    remote_root: str
    run_id: str | None
    diff: SyncDiff
    bytes_sent: int = 0
    files_synced: int = 0
    files_deleted: int = 0
    reconciled: bool = False
    idempotent_replay: bool = False
    chunked: bool = False
    skipped_oversized: list[str] = field(default_factory=list)
    skipped_symlinks: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def summary(self) -> str:
        return self.diff.summary()

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "sync_id": self.sync_id,
            "revision": self.revision,
            "remote_epoch": self.remote_epoch,
            "remote_root": self.remote_root,
            "run_id": self.run_id,
            "summary": self.summary,
            "files_synced": self.files_synced,
            "files_deleted": self.files_deleted,
            "bytes_sent": self.bytes_sent,
            "reconciled": self.reconciled,
            "idempotent_replay": self.idempotent_replay,
            "chunked": self.chunked,
            "skipped_oversized": self.skipped_oversized,
            "skipped_symlinks": self.skipped_symlinks,
            "warnings": self.warnings,
        }


@dataclass
class SyncResult:
    """Unified return object separating publication from runtime activation."""

    publication: PublicationResult
    activation: ActivationResult
    diff: SyncDiff

    @property
    def ok(self) -> bool:
        return self.activation.ok and self.publication.status != "drift"

    def to_dict(self) -> dict[str, Any]:
        pub = self.publication.to_dict()
        return {
            "ok": self.ok,
            "summary": self.publication.summary,
            "revision": self.publication.revision,
            "sync_id": self.publication.sync_id,
            "remote_epoch": self.publication.remote_epoch,
            "files_synced": self.publication.files_synced,
            "files_deleted": self.publication.files_deleted,
            "bytes_sent": self.publication.bytes_sent,
            "publication": pub,
            "activation": self.activation.to_dict(),
        }


@dataclass
class SyncPlan:
    """Local preview produced by `rnt sync --dry-run` (zero network calls)."""

    revision: str
    remote_root: str
    target_run_id: str | None
    baseline_run_id: str | None
    baseline_epoch: str | None
    diff: SyncDiff
    estimated_bytes: int
    skipped_oversized: list[str]
    skipped_symlinks: list[str]
    will_chunk: bool
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "revision": self.revision,
            "remote_root": self.remote_root,
            "target_run_id": self.target_run_id,
            "baseline_run_id": self.baseline_run_id,
            "baseline_epoch": self.baseline_epoch,
            "summary": self.diff.summary(),
            "added": self.diff.added,
            "modified": self.diff.modified,
            "deleted": self.diff.deleted,
            "estimated_bytes": self.estimated_bytes,
            "will_chunk": self.will_chunk,
            "skipped_oversized": self.skipped_oversized,
            "skipped_symlinks": self.skipped_symlinks,
            "warnings": self.warnings,
        }


@dataclass
class SyncStatusReport:
    """Non-blocking, out-of-band status report for `rnt sync-status`."""

    target_run_id: str | None
    kernel_id: str | None
    remote_root: str
    execution_state: str                 # idle | busy | starting | dead | unavailable | local_only
    observed_at: float
    observation_source: str              # proxy_rest | local_only | kernel_fake
    local_rev: str
    local_diff: SyncDiff
    last_synced_rev: str | None
    last_sync_id: str | None
    remote_epoch: str | None
    baseline_run_id: str | None
    target_mismatch: bool
    journal_pending: bool
    skipped_oversized: list[str] = field(default_factory=list)
    observation_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_run_id": self.target_run_id,
            "kernel_id": self.kernel_id,
            "remote_root": self.remote_root,
            "execution_state": self.execution_state,
            "observed_at": self.observed_at,
            "observation_source": self.observation_source,
            "local_rev": self.local_rev,
            "local_dirty": self.local_diff.has_changes,
            "local_summary": self.local_diff.summary(),
            "added": self.local_diff.added,
            "modified": self.local_diff.modified,
            "deleted": self.local_diff.deleted,
            "last_synced_rev": self.last_synced_rev,
            "last_sync_id": self.last_sync_id,
            "remote_epoch": self.remote_epoch,
            "baseline_run_id": self.baseline_run_id,
            "target_mismatch": self.target_mismatch,
            "journal_pending": self.journal_pending,
            "skipped_oversized": self.skipped_oversized,
            "observation_error": self.observation_error,
        }


class SyncEngine:
    """One-way local -> remote sync engine with verified delivery and snapshots."""

    def __init__(
        self,
        kernel: KaggleKernel | None,
        sync_root: Path,
        remote_root: str = "/kaggle/working/src",
        rnt_dir: Path | None = None,
        ignore: IgnoreRules | None = None,
        *,
        follow_symlinks: bool = False,
        target_run_id: str | None = None,
        proxy_base: str | None = None,
        kernel_id: str | None = None,
        probe_fn: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        self.kernel = kernel
        self.sync_root = sync_root.resolve()
        self.remote_root = remote_root
        self.rnt_dir = (rnt_dir or self.sync_root / ".rnt").resolve()
        self.follow_symlinks = follow_symlinks
        self.target_run_id = target_run_id
        self.proxy_base = proxy_base.rstrip("/") if proxy_base else None
        self.kernel_id = kernel_id
        self._probe_fn = probe_fn

        self._ignore = ignore or IgnoreRules.from_file(self.sync_root / ".rntignore")
        self._manifest = LocalManifest(
            self.sync_root, self.rnt_dir, self._ignore, follow_symlinks=follow_symlinks
        )
        self.state_store = SyncStateStore(self.rnt_dir)
        self._lock = threading.Lock()

    # ── Helper lifecycle ────────────────────────────────────────────────────

    def _internal(self, code: str, *, timeout: float = 60):
        # A separate namespace prevents wrapper names from overwriting notebook variables.
        wrapped = f"exec({code!r}, {{}})"
        internal = getattr(self.kernel, "execute_internal", self.kernel.execute_silent)
        return internal(wrapped, timeout=timeout)

    def ensure_helper(self) -> bool:
        """Ensure isolated `_rnt_sync` agent is loaded on the kernel.

        Returns True if the helper was already present, False if freshly injected.
        """
        if self.kernel is None:
            raise RuntimeError("No kernel connected")

        check = self._internal(HELPER_CHECK)
        if "__rnt_helper_present__" in check.stdout:
            logger.info("Remote helper already present")
            return True

        logger.info("Injecting isolated _rnt_sync agent into kernel")
        result = self._internal(make_inject_helper_code())
        if "__rnt_helper_ready__" in result.stdout:
            logger.info("Remote _rnt_sync agent injected successfully")
            return False
        raise RuntimeError(
            f"Failed to inject remote helper: {result.stderr or result.plain_text()}"
        )

    # ── Dry-run / Status (Non-blocking) ─────────────────────────────────────

    def plan(self, *, full: bool = False, target_run_id: str | None = None) -> SyncPlan:
        """Preview sync delta and warnings without network or kernel calls."""
        state = self.state_store.load()
        scan = self._manifest.scan(state.stat_cache, state.cache_saved_ns)
        baseline = state.files if state.files else self._manifest.last_synced
        diff = SyncDiff(added=list(scan.manifest.keys())) if full else self._manifest.diff(scan.manifest, baseline=baseline)

        from rnt.sync.transfer import SINGLE_CALL_MAX_BYTES, estimate_bundle_size
        est_bytes = estimate_bundle_size(self.sync_root, diff.changed_files)
        warnings: list[str] = []
        if diff.deleted:
            ignored_gone = [p for p in diff.deleted if self._ignore.should_ignore(p, is_dir=False)]
            diff.deleted = [p for p in diff.deleted if not self._ignore.should_ignore(p, is_dir=False)]
            if diff.deleted:
                warnings.append(
                    f"Unusual package update: deleted/renamed tracked path(s) will be removed remotely: {diff.deleted[:5]}"
                )
            if ignored_gone:
                warnings.append(
                    f"Preserving newly ignored path(s) remotely (outside sync scope): {ignored_gone[:5]}"
                )
        if scan.total_bytes > MAX_TRACKED_BYTES:
            warnings.append(
                f"Tracked source tree is {scan.total_bytes / 1024 / 1024:.1f}MB "
                f"(exceeds {MAX_TRACKED_BYTES // (1024 * 1024)}MB cap); update .rntignore or [sync].root before syncing."
            )
        elif scan.total_bytes >= SOFT_WARN_BYTES or len(scan.manifest) >= SOFT_WARN_FILES:
            warnings.append(
                f"Tracked source tree is {scan.total_bytes / 1024 / 1024:.1f}MB "
                f"({len(scan.manifest)} files; cap {MAX_TRACKED_BYTES // (1024 * 1024)}MB). "
                "Re-check .rntignore, [sync].ignore, or [sync].root to keep verification fast."
            )
        if scan.skipped_oversized:
            warnings.append(
                f"Files exceed the 5MB per-file limit ({scan.skipped_oversized[:5]}); exclude via .rntignore or [sync].ignore."
            )
        run_id = target_run_id or self.target_run_id
        if run_id and state.run_id and str(run_id) != str(state.run_id):
            warnings.append(
                f"Target run_id changed ({state.run_id} -> {run_id}); live sync will reconcile remote tree."
            )
        if state.remote_root and state.remote_root != self.remote_root:
            warnings.append(
                f"Target remote_root changed ({state.remote_root} -> {self.remote_root}); live sync will reconcile."
            )
        if state.journal is not None:
            warnings.append(
                f"Previous sync {state.journal.get('sync_id')} left unfinished journal; next sync will reconcile."
            )
        if not baseline:
            warnings.append("No prior sync baseline; remote workspace assumed empty unless reconciled.")
        else:
            warnings.append("Dry run assumes remote matches last verified snapshot; use --verify-only to inspect remote.")

        return SyncPlan(
            revision=scan.revision,
            remote_root=self.remote_root,
            target_run_id=run_id,
            baseline_run_id=state.run_id,
            baseline_epoch=state.remote_epoch,
            diff=diff,
            estimated_bytes=est_bytes,
            skipped_oversized=scan.skipped_oversized,
            skipped_symlinks=scan.skipped_symlinks,
            will_chunk=est_bytes > SINGLE_CALL_MAX_BYTES,
            warnings=warnings,
        )

    def _probe_kernel_state(self) -> dict[str, Any]:
        """Non-blocking kernel state probe using REST /api/kernels or injected hook."""
        if self._probe_fn is not None:
            return self._probe_fn()
        proxy_base = self.proxy_base or getattr(self.kernel, "proxy_base", None)
        kernel_id = self.kernel_id or getattr(self.kernel, "kernel_id", None)
        if proxy_base:
            from rnt.kernel.connection import KaggleKernel
            if self.kernel is None or hasattr(self.kernel, "probe_kernel_state"):
                return KaggleKernel.probe_kernel_state(proxy_base, kernel_id, timeout=3.0)
        if self.kernel is None:
            return {"state": "unavailable", "source": "no_kernel", "observed_at": time.time()}

        # Explicit local adapters may report their own execution state.
        es = getattr(self.kernel, "exec_state", None)
        val = getattr(es, "value", es) or "unknown"
        state = "busy" if str(val).lower() == "running" else str(val).lower()
        return {
            "state": state,
            "kernel_id": kernel_id,
            "source": "adapter",
            "observed_at": time.time(),
        }

    def status(self, *, local_only: bool = False, target_run_id: str | None = None) -> SyncStatusReport:
        """Compute non-blocking, out-of-band sync status (never uses kernel shell)."""
        state = self.state_store.load()
        scan = self._manifest.scan(state.stat_cache, state.cache_saved_ns)
        baseline = state.files if state.files else self._manifest.last_synced
        diff = self._manifest.diff(scan.manifest, baseline=baseline)

        run_id = target_run_id or self.target_run_id
        mismatch = bool(
            (run_id and state.run_id and str(run_id) != str(state.run_id))
            or (state.remote_root and state.remote_root != self.remote_root)
        )

        if local_only:
            obs = {
                "state": "local_only",
                "kernel_id": getattr(self.kernel, "kernel_id", None),
                "source": "local_only",
                "observed_at": time.time(),
            }
        else:
            obs = self._probe_kernel_state()

        return SyncStatusReport(
            target_run_id=run_id,
            kernel_id=obs.get("kernel_id") or getattr(self.kernel, "kernel_id", None),
            remote_root=self.remote_root,
            execution_state=str(obs.get("state") or "unknown"),
            observed_at=float(obs.get("observed_at") or time.time()),
            observation_source=str(obs.get("source") or "unknown"),
            local_rev=scan.revision,
            local_diff=diff,
            last_synced_rev=state.last_rev,
            last_sync_id=state.last_sync_id,
            remote_epoch=state.remote_epoch,
            baseline_run_id=state.run_id,
            target_mismatch=mismatch,
            journal_pending=state.journal is not None,
            skipped_oversized=scan.skipped_oversized,
            observation_error=obs.get("error"),
        )

    async def status_async(self, *, local_only: bool = False, target_run_id: str | None = None) -> SyncStatusReport:
        """Awaitable non-blocking wrapper running `status()` off the event loop."""
        import asyncio
        return await asyncio.to_thread(self.status, local_only=local_only, target_run_id=target_run_id)

    # ── Remote inspection / reconciliation ──────────────────────────────────

    def get_remote_manifest_and_epoch(self, paths=None) -> tuple[dict[str, str], str | None]:
        """Query remote kernel for current files under `remote_root` and `_RNT_EPOCH`."""
        self.ensure_helper()
        code = make_get_manifest_code(self.remote_root, paths)
        result = self._internal(code, timeout=30)
        if not result.success:
            raise SyncAckError(
                f"Failed to query remote manifest: {result.stderr or result.plain_text()}"
            )
        manifest = self._parse_prefixed_json(result.stdout, "__rnt_manifest__")
        if manifest is None:
            raise SyncAckError("Remote get_manifest did not emit __rnt_manifest__")
        epoch_obj = self._parse_prefixed_json(result.stdout, "__rnt_epoch__")
        epoch = epoch_obj.get("remote_epoch") if isinstance(epoch_obj, dict) else None
        if not isinstance(manifest, dict) or not isinstance(epoch, str) or not epoch:
            raise SyncAckError("Invalid remote inventory or helper generation")
        return manifest, epoch

    def get_remote_manifest(self) -> dict[str, str]:
        manifest, _ = self.get_remote_manifest_and_epoch()
        return manifest

    @contextmanager
    def reservation(self):
        """Serialize cooperating processes in this project through command submission."""
        with self._lock, SyncLock(self.rnt_dir):
            yield

    def _wait_idle(self, timeout: float) -> None:
        if not math.isfinite(timeout) or timeout < 0:
            raise ValueError("wait must be finite and non-negative")
        deadline = time.monotonic() + timeout
        while True:
            status = self._probe_kernel_state().get("state")
            if status == "idle":
                return
            if status != "busy":
                raise SyncError(f"Cannot establish kernel readiness ({status})")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise KernelBusyError("Kernel busy. Use --wait SECONDS.")
            time.sleep(min(0.5, remaining))

    def _scan(self):
        try:
            # Cap check runs inside scan BEFORE hashing local or remote bytes.
            scan = self._manifest.scan(max_total_bytes=MAX_TRACKED_BYTES)
        except OSError as exc:
            raise SyncError(f"Incomplete source scan: {exc}") from exc
        if scan.skipped_oversized:
            raise SyncError(
                f"Files exceed the 5MB per-file limit: {scan.skipped_oversized[:5]}. "
                "Re-check .rntignore or [sync].ignore to exclude non-code assets."
            )
        return scan

    def _capture(self, scan, paths):
        preflight_push_size(self.sync_root, paths)
        blobs = snapshot_file_blobs(self.sync_root, paths, follow_symlinks=self.follow_symlinks)
        for path in paths:
            if path not in blobs or hashlib.sha256(blobs[path][0]).hexdigest() != scan.manifest[path]:
                raise SyncError(f"Source changed during capture: {path}. Retry when saved.")
        return blobs

    def verify(self, *, target_run_id: str | None = None) -> dict[str, Any]:
        with self.reservation():
            if target_run_id and self.target_run_id and target_run_id != self.target_run_id:
                raise SyncError("Target run differs from connected run")
            scan = self._scan()
            self._wait_idle(0)
            remote, epoch = self.get_remote_manifest_and_epoch(sorted(scan.manifest))
            diff = self._manifest.diff(scan.manifest, baseline=remote)
            return dict(ok=not diff.changed_files, local_rev=scan.revision, remote_epoch=epoch,
                        missing_remotely=diff.added, mismatched_remotely=diff.modified,
                        extra_remotely=diff.deleted, remote_file_count=len(remote),
                        local_file_count=len(scan.manifest))

    def publish(self, options: SyncOptions | None = None, **kwargs: Any) -> SyncResult:
        opts = options or SyncOptions(**kwargs)
        if opts.dry_run:
            plan = self.plan(full=opts.full, target_run_id=opts.target_run_id)
            pub = PublicationResult("dry_run", None, plan.revision, plan.baseline_epoch,
                                    self.remote_root, plan.target_run_id, plan.diff, warnings=plan.warnings)
            return SyncResult(pub, ActivationResult(), plan.diff)
        if opts.verify_only:
            result = self.verify(target_run_id=opts.target_run_id)
            diff = SyncDiff(added=result["missing_remotely"], modified=result["mismatched_remotely"])
            pub = PublicationResult("verify_only" if result["ok"] else "drift", None,
                                    result["local_rev"], result["remote_epoch"], self.remote_root,
                                    opts.target_run_id or self.target_run_id, diff)
            return SyncResult(pub, ActivationResult(), diff)
        with self.reservation():
            return self._publish_locked(opts)

    def _publish_locked(self, opts: SyncOptions) -> SyncResult:
        if opts.interrupt or opts.allow_external_interrupt:
            raise InterruptError_("Interrupt disabled. Stop the cell explicitly or use --wait.")
        if opts.clean or opts.record_snapshot:
            raise SyncError("Only non-destructive publication is supported. Use Git for history.")
        if opts.policy not in {"files", "check", "reload"}:
            raise SyncError("Unknown activation policy")
        if opts.target_run_id and self.target_run_id and opts.target_run_id != self.target_run_id:
            raise SyncError("Target run differs from connected run")
        run_id = opts.target_run_id or self.target_run_id
        state = self.state_store.load()
        scan = self._scan()
        # A wait must preserve every potentially required byte across target changes.
        pinned = self._capture(scan, sorted(scan.manifest)) if opts.wait else None
        self._wait_idle(opts.wait)
        same_target_base = (
            state.files
            if (state.run_id == run_id and state.remote_root == self.remote_root)
            else {}
        )
        scope = set(scan.manifest) | set(same_target_base) | set(state.stale_paths)
        remote, epoch = self.get_remote_manifest_and_epoch(sorted(scope))
        diff = self._manifest.diff(scan.manifest, baseline=remote)

        # Only files previously tracked on THIS target (and NOT matching IgnoreRules)
        # are eligible for tracked deletion/rename cleanup remotely.
        tracked_deletes = [
            p for p in sorted(same_target_base)
            if p not in scan.manifest and p in remote and not self._ignore.should_ignore(p, is_dir=False)
        ]
        ignored_retained = [
            p for p in sorted(same_target_base)
            if p not in scan.manifest and p in remote and self._ignore.should_ignore(p, is_dir=False)
        ]
        unowned_extras = sorted(
            p for p in (set(remote) - set(scan.manifest) - set(tracked_deletes) - set(ignored_retained))
            if not self._ignore.should_ignore(p, is_dir=False)
        )
        if opts.full:
            diff = SyncDiff(added=sorted(scan.manifest), deleted=tracked_deletes)
        else:
            diff.deleted = tracked_deletes
        changed = diff.changed_files
        warnings = []
        if pinned is not None and self._scan().revision != scan.revision:
            warnings.append("Newer local edits detected during wait. Publishing captured bytes.")
        if scan.total_bytes >= SOFT_WARN_BYTES or len(scan.manifest) >= SOFT_WARN_FILES:
            msg = (
                f"Tracked source tree is {scan.total_bytes / 1024 / 1024:.1f}MB "
                f"({len(scan.manifest)} files; cap {MAX_TRACKED_BYTES // (1024 * 1024)}MB). "
                "Re-check .rntignore, [sync].ignore, or [sync].root to keep verification fast."
            )
            logger.warning(msg)
            warnings.append(msg)
        if diff.deleted:
            warnings.append(
                f"Unusual package update: removing deleted/renamed tracked path(s): {diff.deleted[:5]}"
            )
        if ignored_retained:
            warnings.append(
                f"Preserving newly ignored path(s) remotely (outside sync scope): {ignored_retained[:5]}"
            )
        same_target = (state.run_id == run_id and state.remote_root == self.remote_root
                       and state.remote_epoch == epoch)
        if unowned_extras:
            warnings.append(
                f"Retained unowned remote path(s): {unowned_extras[:5]}. Use a fresh remote root if unrelated code remains."
            )
        if opts.policy != "files" and any(path.endswith(".py") for path in unowned_extras):
            raise StaleModuleError("Former unowned Python sources still exist remotely. Use a fresh remote root.")
        blobs = pinned if pinned is not None else self._capture(scan, changed)
        bundle = create_bundle_from_blobs(changed, blobs) if changed else None
        op = uuid.uuid4().hex
        self.state_store.begin_journal(state, sync_id=op, rev=scan.revision,
                                       target_run_id=run_id, remote_root=self.remote_root)
        ack = self._dispatch_apply(sync_id=op, bundle=bundle, expected_epoch=epoch,
                                   expected_hashes={p: scan.manifest[p] for p in changed},
                                   selected=scan.manifest, delete_paths=diff.deleted,
                                   policy=opts.policy, reload_modules=opts.reload_modules)
        self._validate_ack(ack, sync_id=op, expected_hashes=scan.manifest,
                           expected_deletes=diff.deleted, epoch=epoch, policy=opts.policy)
        activation = ActivationResult.from_dict(ack["runtime"])
        state.run_id, state.remote_root, state.remote_epoch = run_id, self.remote_root, epoch
        state.files, state.stat_cache, state.last_rev = scan.manifest, scan.entries, scan.revision
        state.stale_paths = unowned_extras
        state.last_sync_id = op
        self.state_store.complete_journal(state)
        pub = PublicationResult("verified" if (changed or diff.deleted) else "unchanged_verified", op,
                                scan.revision, epoch, self.remote_root, run_id, diff,
                                reconciled=not same_target, files_synced=len(changed),
                                files_deleted=len(diff.deleted),
                                bytes_sent=len(bundle.b64) if bundle else 0,
                                chunked=bool(bundle and bundle.needs_chunking),
                                warnings=warnings, skipped_symlinks=scan.skipped_symlinks)
        if not activation.ok:
            if opts.policy == "check":
                raise StaleModuleError(f"Stale modules: {activation.stale_loaded or activation.shadow_modules}",
                                       stale_modules=activation.stale_loaded,
                                       shadow_modules=activation.shadow_modules)
            raise ReloadError(f"Activation incomplete: {activation.failed or activation.stale_loaded}",
                              activation=activation)
        return SyncResult(pub, activation, diff)

    def _dispatch_apply(
        self,
        *,
        sync_id: str,
        bundle,
        expected_hashes: dict[str, str],
        selected: dict[str, str],
        delete_paths: list[str],
        expected_epoch: str | None,
        policy: str,
        reload_modules: list[str],
    ) -> dict[str, Any]:
        req: dict[str, Any] = {
            "sync_id": sync_id,
            "remote_root": self.remote_root,
            "expected_epoch": expected_epoch,
            "selected": selected,
            "expected_hashes": expected_hashes,
            "reload_policy": policy,
            "reload_modules": list(reload_modules or []),
        }
        if delete_paths:
            req["delete_paths"] = list(delete_paths)
        if bundle is not None:
            req["expected_archive_sha"] = bundle.sha256

        if bundle is not None and bundle.needs_chunking:
            stage_id = uuid.uuid4().hex[:10]
            try:
                res_begin = self._internal(make_stage_begin_code(stage_id), timeout=30)
                if not res_begin.success or "__rnt_stage_ok__" not in res_begin.stdout:
                    raise SyncAckError("Chunked stage begin failed")
                for chunk in bundle.iter_chunks():
                    res_chunk = self._internal(make_stage_chunk_code(stage_id, chunk), timeout=60)
                    if not res_chunk.success or "__rnt_chunk_ok__" not in res_chunk.stdout:
                        raise SyncAckError("Chunked upload failed")
            except Exception:
                # Only discard uncommitted input. Never submit a second apply.
                try:
                    self._internal(f"__import__('sys').modules['_rnt_sync']._rnt_stage_abort({stage_id!r})",
                                   timeout=5)
                except Exception:
                    logger.warning("Unconfirmed cleanup for upload %s", stage_id)
                raise
            result = self._internal(make_stage_commit_code(stage_id, req), timeout=120)
        else:
            if bundle is not None:
                req["b64_tar"] = bundle.b64
            result = self._internal(make_apply_sync_code(req), timeout=120)

        if not result.success:
            raise SyncAckError(
                f"Remote apply failed: {result.stderr or result.plain_text()}"
            )

        ack = self._parse_prefixed_json(result.stdout, "__rnt_ack__")
        if not isinstance(ack, dict):
            raise SyncAckError(
                "Remote kernel returned ok status without mandatory __rnt_ack__ confirmation"
            )
        return ack

    def _validate_ack(self, ack, *, sync_id, expected_hashes, expected_deletes=None, epoch, policy):
        runtime = ack.get("runtime")
        if ack.get("ok") is not True:
            raise SyncAckError(f"Remote sync rejected: {ack.get('reason')}")
        if ack.get("remote_epoch") != epoch or ack.get("remote_root") != self.remote_root:
            raise SyncAckError("Unexpected target or interpreter generation")
        if (not isinstance(runtime, dict) or runtime.get("policy") != policy
                or type(runtime.get("ok")) is not bool
                or (policy != "files" and runtime.get("checked") is not True)):
            raise SyncAckError("Missing or invalid activation receipt")
        if not isinstance(ack.get("verified_files"), dict) or ack.get("failed_deletes"):
            raise SyncAckError("Missing verified files")
        if expected_deletes:
            deleted = set(ack.get("deleted_files") or [])
            if not set(expected_deletes) <= deleted:
                raise SyncAckError("Missing deleted file confirmation in SyncAck")
        if ack.get("sync_id") != sync_id:
            raise SyncAckError(
                f"SyncAck sync_id mismatch (expected {sync_id!r}, got {ack.get('sync_id')!r})"
            )
        verified = ack.get("verified_files") or {}
        for rel, exp_sha in expected_hashes.items():
            got = verified.get(rel)
            if got != exp_sha:
                raise SyncAckError(
                    f"SyncAck verification failed for {rel}: expected {exp_sha}, got {got!r}"
                )

    @staticmethod
    def _parse_prefixed_json(stdout: str, prefix: str) -> Any | None:
        for line in stdout.splitlines():
            if line.startswith(prefix):
                try:
                    return json.loads(line[len(prefix):])
                except json.JSONDecodeError:
                    return None
        return None

    # ── Legacy / simple convenience adapters ────────────────────────────────

    def sync(self, *, full: bool = False) -> SyncDiff:
        """One-way verified file sync returning SyncDiff."""
        return self.publish(SyncOptions(full=full, policy="files")).diff

    def full_sync(self) -> SyncDiff:
        """Force a full verified sync (used after kernel restart or first setup)."""
        return self.sync(full=True)

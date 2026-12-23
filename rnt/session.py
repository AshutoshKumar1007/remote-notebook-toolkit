"""InteractiveSession: the top-level orchestration layer.

Ties together kernel connection, sync engine, artifact pulling,
bootstrap, and autoreload into a single coherent developer workflow.
"""

from __future__ import annotations

import inspect
import keyword
import logging
import threading
from pathlib import Path
from typing import Callable

from rnt.auth.credentials import CredentialStore, KaggleSession
from rnt.config import ProjectConfig
from rnt.kernel.connection import KaggleKernel
from rnt.kernel.execution import BootstrapError, ExecutionResult, OutputRecord
from rnt.logging import sanitize_text
from rnt.sync.engine import (
    SyncEngine,
    SyncOptions,
    SyncPlan,
    SyncResult,
    SyncStatusReport,
)
from rnt.sync.manifest import IgnoreRules
from rnt.artifacts.plan import (
    ArtifactConflictError,
    PullPlan,
    PullResult,
)
from rnt.artifacts.pull import ArtifactPuller

logger = logging.getLogger(__name__)

# Autoreload injection code.
#
# Issue 8: Python 3.12+ removed the stdlib `imp` module, which older IPython
# autoreload imports — `%load_ext autoreload` then dies with
# "ModuleNotFoundError: No module named 'imp'". We install a minimal `imp`
# shim backed by importlib BEFORE loading the extension so autoreload works on
# modern Kaggle container images.
_IMP_POLYFILL = """\
import sys as _sys, importlib as _il, types as _types
if 'imp' not in _sys.modules:
    try:
        import imp as _imp  # noqa: F401
    except ModuleNotFoundError:
        _shim = _types.ModuleType('imp')
        _shim.reload = _il.reload
        _shim.acquire_lock = lambda: None
        _shim.release_lock = lambda: None
        _shim.new_module = lambda name: _types.ModuleType(name)
        _sys.modules['imp'] = _shim
"""

_AUTORELOAD_SETUP = _IMP_POLYFILL + """\
try:
    get_ipython().run_line_magic('load_ext', 'autoreload')
    get_ipython().run_line_magic('autoreload', '2')
    print("__rnt_autoreload_ok__")
except Exception as e:
    print(f"__rnt_autoreload_fail__{e}")
"""


class InteractiveSession:
    """A connected session to a Kaggle kernel.

    Manages the full lifecycle:
      1. Connect (from URL)
      2. Optional bootstrap
      3. Explicit publication
      4. Development loop (execute, sync, pull)
      5. Disconnect

    Usage:
        session = InteractiveSession.connect(url, project_dir=Path("."))
        result = session.execute("print('hello')")
        session.sync()
        session.pull("*.csv")
        session.disconnect()
    """

    def __init__(
        self,
        kernel: KaggleKernel,
        config: ProjectConfig,
        project_dir: Path | str,
        *,
        run_id: str | None = None,
    ) -> None:
        self.kernel = kernel
        self.config = config
        self.project_dir = Path(project_dir).resolve()
        self.run_id = run_id
        self._creds = CredentialStore()
        self._exec_lock = threading.Lock()

        # Sync engine (merges defaults + .rntignore + rnt.toml [sync].ignore + output_dir)
        sync_root = (self.project_dir / config.sync_root).resolve()
        auto_ignore: list[str] = []
        try:
            out_rel = (self.project_dir / config.output_dir).resolve().relative_to(sync_root)
            auto_ignore.append(str(out_rel))
        except ValueError:
            pass

        ignore = IgnoreRules.merge(
            rntignore_path=sync_root / ".rntignore",
            extra_patterns=config.ignore_patterns,
            auto_ignore_dirs=auto_ignore,
        )

        self._sync = SyncEngine(
            kernel,
            sync_root=sync_root,
            remote_root=config.remote_root,
            rnt_dir=self.project_dir / ".rnt",
            ignore=ignore,
            follow_symlinks=config.follow_symlinks,
            target_run_id=run_id,
        )

        # Artifact puller. Issue 11: pull from the configured remote output dir
        # (default /kaggle/working), NOT a path derived from the local
        # output_dir, so pulled files don't gain a redundant nested prefix.
        self._sync_root = sync_root
        self._ignore_rules = ignore
        self._puller = ArtifactPuller(
            kernel,
            remote_output_root=config.remote_output_dir,
            local_output_dir=(self.project_dir / config.output_dir).resolve(),
            run_id=run_id,
            sync_root=sync_root,
            remote_sync_roots=(config.remote_root,),
            ignore_rules=ignore,
            rnt_dir=self.project_dir / ".rnt",
        )


    @classmethod
    def connect(
        cls,
        url: str,
        *,
        project_dir: Path | str | None = None,
        on_output: Callable[[str, str], None] | None = None,
        bootstrap: bool = False,
    ) -> InteractiveSession:
        """Connect to a Kaggle kernel and optionally run explicit bootstrap setup.

        Args:
            url: VS Code Compatible URL from Kaggle.
            project_dir: Local project directory (default: cwd).
            on_output: Optional streaming output callback.
            bootstrap: Disabled by default on reconnect (08 §Bootstrap policy) so
                attaching executes zero user/setup code unless requested explicitly.

        Returns:
            A connected InteractiveSession, ready for use.
        """
        raw_dir = Path(project_dir) if (project_dir is not None and project_dir != "") else Path.cwd()
        resolved_dir = raw_dir.resolve()
        config = ProjectConfig.load(resolved_dir)

        # Parse and validate URL
        session_info = KaggleSession.from_url(url)
        logger.info("Connecting to kernel run %s", session_info.run_id)

        # Create kernel and connect; clean up owned socket if post-connect save/bootstrap fails.
        kernel = KaggleKernel.from_url(session_info.proxy_url)
        kernel.on_output = on_output
        kernel.connect()

        try:
            # Cache route scoped to this project directory (respecting test monkeypatches).
            creds = CredentialStore()
            if "project_root" in inspect.signature(creds.save_session).parameters:
                creds.save_session(
                    session_info,
                    project_root=resolved_dir,
                    kernel_id=kernel.kernel_id,
                )
            else:
                creds.save_session(session_info)

            session = cls(kernel, config, resolved_dir, run_id=session_info.run_id)

            # Run bootstrap ONLY when explicitly requested.
            if bootstrap:
                session._bootstrap()
        except Exception:
            try:
                kernel.disconnect()
            except Exception:
                pass
            raise

        return session

    def run_bootstrap(self) -> None:
        """Execute configured project bootstrap setup intentionally."""
        self._bootstrap()

    def _bootstrap(self) -> None:
        """Validate and execute explicit project bootstrap setup cleanly."""
        script_code: str | None = None
        if self.config.bootstrap_script:
            script_path = (self.project_dir / self.config.bootstrap_script).resolve()
            if not script_path.is_file():
                raise BootstrapError(
                    f"Configured bootstrap script not found: {self.config.bootstrap_script}",
                    stage="script",
                )
            script_code = script_path.read_text(encoding="utf-8")

        # Enable autoreload if configured (non-IPython kernels warn clearly without aborting)
        if self.config.autoreload:
            result = self.kernel.execute_silent(_AUTORELOAD_SETUP)
            if result.success and "__rnt_autoreload_ok__" in result.stdout:
                logger.info("Autoreload enabled")
            else:
                logger.warning("Autoreload setup unavailable in current kernel runtime")

        # Run bootstrap commands
        for idx, cmd in enumerate(self.config.bootstrap_commands):
            logger.debug("Bootstrap command step %d", idx + 1)
            result = self.kernel.execute_silent(cmd)
            if not result.success:
                err_detail = sanitize_text(result.stderr or result.plain_text() or result.status, max_len=240)
                raise BootstrapError(
                    f"Bootstrap command step {idx + 1} failed: {err_detail}",
                    stage="command",
                    step_index=idx,
                )

        # Run bootstrap script if specified
        if script_code is not None:
            logger.info("Running bootstrap script: %s", self.config.bootstrap_script)
            result = self.kernel.execute_silent(script_code)
            if not result.success:
                err_detail = sanitize_text(result.stderr or result.plain_text() or result.status, max_len=240)
                raise BootstrapError(
                    f"Bootstrap script {self.config.bootstrap_script!r} failed: {err_detail}",
                    stage="script",
                )

    # ── Execution ─────────────────────────────────────────────

    def execute(
        self,
        code: str,
        *,
        timeout: float = 600,
        on_output: Callable[[str, str], None] | None = None,
        on_event: Callable[[OutputRecord], None] | None = None,
    ) -> ExecutionResult:
        """Execute code without publishing local edits."""
        with self._exec_lock:
            if on_event is not None and "on_event" in inspect.signature(self.kernel.execute).parameters:
                return self.kernel.execute(code, timeout=timeout, on_output=on_output, on_event=on_event)
            result = self.kernel.execute(code, timeout=timeout, on_output=on_output)
            if on_event is not None:
                for rec in getattr(result, "outputs", ()):
                    on_event(rec)
            return result

    # ── Sync (V2 structured + legacy summary adapters) ────────

    def plan_sync(self, *, full: bool = False) -> SyncPlan:
        """Preview sync changes locally without network or kernel execution."""
        return self._sync.plan(full=full, target_run_id=self.run_id)

    def publish(self, options: SyncOptions | None = None, **kwargs) -> SyncResult:
        """Publish verified local changes to remote kernel."""
        if options is None and "target_run_id" not in kwargs:
            kwargs["target_run_id"] = self.run_id
        return self._sync.publish(options, **kwargs)

    def verify_sync(self) -> dict:
        """Compare remote workspace against pinned local snapshot (read-only)."""
        return self._sync.verify(target_run_id=self.run_id)

    def sync_status(self, *, local_only: bool = False) -> SyncStatusReport:
        """Non-blocking, out-of-band sync & kernel readiness status."""
        return self._sync.status(local_only=local_only, target_run_id=self.run_id)

    async def sync_status_async(self, *, local_only: bool = False) -> SyncStatusReport:
        """Awaitable non-blocking sync status."""
        return await self._sync.status_async(local_only=local_only, target_run_id=self.run_id)

    def execute_synced(
        self,
        code: str | None = None,
        *,
        call_target: str | None = None,
        timeout: float = 600,
        on_output: Callable[[str, str], None] | None = None,
        on_event: Callable[[OutputRecord], None] | None = None,
        wait: float = 0.0,
        reload_modules: list[str] | None = None,
        full: bool = False,
        clean: bool = False,
    ) -> tuple[SyncResult, ExecutionResult]:
        """Publish + verify/check runtime activation + submit user code once."""
        policy = "reload" if reload_modules else "check"
        run_code = code
        if call_target:
            mod_name, _, attr = call_target.partition(":")
            if (
                not mod_name
                or not attr
                or not all(p.isidentifier() for p in mod_name.split("."))
                or not attr.isidentifier() or keyword.iskeyword(attr)
            ):
                raise ValueError(f"call_target must be 'package.module:callable', got {call_target!r}")
            prelude = (
                f"{attr} = __import__('sys').modules['_rnt_sync']._rnt_callable({mod_name!r}, {attr!r})\n"
            )
            run_code = prelude + (code if code else f"{attr}()")
        if not run_code:
            raise ValueError("Provide `code` or `call_target` to execute_synced()")

        options = SyncOptions(full=full, clean=clean, wait=wait, policy=policy,
                              reload_modules=list(reload_modules or []), target_run_id=self.run_id)
        with self._exec_lock:
            with self._sync.reservation():
                sync_res = self._sync._publish_locked(options)
                operation = sync_res.publication.sync_id
                guard = f"__import__('sys').modules['_rnt_sync']._rnt_require({operation!r})\n"
                if on_event is not None and "on_event" in inspect.signature(self.kernel.execute).parameters:
                    exec_res = self.kernel.execute(
                        guard + run_code, timeout=timeout, on_output=on_output, on_event=on_event
                    )
                else:
                    exec_res = self.kernel.execute(guard + run_code, timeout=timeout, on_output=on_output)
                    if on_event is not None:
                        for rec in getattr(exec_res, "outputs", ()):
                            on_event(rec)
        return sync_res, exec_res

    def sync(self) -> str:
        """One-shot verified delta sync. Returns a summary string."""
        diff = self._sync.sync()
        return diff.summary()

    def full_sync(self) -> str:
        """Force a full verified sync. Returns a summary string."""
        diff = self._sync.full_sync()
        return diff.summary()

    # ── Artifacts ─────────────────────────────────────────────

    def _pull_lock_needed(self, *, remote_root: str | None = None, transport: str | None = None) -> bool:
        orig_root = self._puller.remote_root
        try:
            if remote_root:
                self._puller.remote_root = remote_root
            return self._puller._resolve_transport(transport) == "ws"
        finally:
            self._puller.remote_root = orig_root

    def _acquire_pull_exec_lock(self, *, wait: float = 0.0) -> bool:
        deadline = __import__("time").monotonic() + max(0.0, float(wait or 0.0))
        while True:
            if self._exec_lock.acquire(blocking=False):
                return True
            rem = deadline - __import__("time").monotonic()
            if rem <= 0:
                raise ArtifactConflictError(
                    "Session is currently executing another cell; retry when idle, pass `--wait <sec>`, or use HTTP proxy transport.",
                    reason="kernel_busy",
                )
            __import__("time").sleep(min(0.1, rem))

    def plan_pull(
        self,
        pattern: str | list[str] | tuple[str, ...] = "*",
        *,
        remote_root: str | None = None,
        output_dir: Path | None = None,
        include_synced: bool = False,
        max_bytes: int | None = None,
        allow_partial: bool = False,
        overwrite: bool = False,
        skip_existing: bool = False,
        transport: str | None = None,
        wait: float = 0.0,
    ) -> PullPlan:
        """Preview artifact retrieval plan without downloading or modifying disk."""
        need_lock = self._pull_lock_needed(remote_root=remote_root, transport=transport)
        if not need_lock:
            return self._puller.plan_pull(
                pattern,
                remote_root=remote_root,
                output_dir=output_dir,
                include_synced=include_synced,
                max_bytes=max_bytes,
                allow_partial=allow_partial,
                overwrite=overwrite,
                skip_existing=skip_existing,
                transport=transport,
                wait=wait,
            )
        self._acquire_pull_exec_lock(wait=wait)
        try:
            return self._puller.plan_pull(
                pattern,
                remote_root=remote_root,
                output_dir=output_dir,
                include_synced=include_synced,
                max_bytes=max_bytes,
                allow_partial=allow_partial,
                overwrite=overwrite,
                skip_existing=skip_existing,
                transport=transport,
                wait=wait,
            )
        finally:
            self._exec_lock.release()

    def pull_report(
        self,
        pattern: str | list[str] | tuple[str, ...] = "*",
        *,
        remote_root: str | None = None,
        output_dir: Path | None = None,
        include_synced: bool = False,
        max_bytes: int | None = None,
        allow_partial: bool = False,
        overwrite: bool = False,
        skip_existing: bool = False,
        dry_run: bool = False,
        transport: str | None = None,
        wait: float = 0.0,
    ) -> PullResult:
        """Execute (or dry-run) an artifact pull and return a complete PullResult."""
        need_lock = self._pull_lock_needed(remote_root=remote_root, transport=transport)
        if not need_lock:
            return self._puller.pull_report(
                pattern,
                remote_root=remote_root,
                output_dir=output_dir,
                include_synced=include_synced,
                max_bytes=max_bytes,
                allow_partial=allow_partial,
                overwrite=overwrite,
                skip_existing=skip_existing,
                dry_run=dry_run,
                transport=transport,
                wait=wait,
            )
        self._acquire_pull_exec_lock(wait=wait)
        try:
            return self._puller.pull_report(
                pattern,
                remote_root=remote_root,
                output_dir=output_dir,
                include_synced=include_synced,
                max_bytes=max_bytes,
                allow_partial=allow_partial,
                overwrite=overwrite,
                skip_existing=skip_existing,
                dry_run=dry_run,
                transport=transport,
                wait=wait,
            )
        finally:
            self._exec_lock.release()

    def pull(
        self,
        pattern: str | list[str] | tuple[str, ...] = "*",
        *,
        output_dir: Path | None = None,
        include_synced: bool = False,
        max_bytes: int | None = None,
        allow_partial: bool = False,
        overwrite: bool = False,
        skip_existing: bool = False,
        transport: str | None = None,
        wait: float = 0.0,
    ) -> list[str]:
        """Pull verified output files from the kernel cleanly."""
        res = self.pull_report(
            pattern,
            output_dir=output_dir,
            include_synced=include_synced,
            max_bytes=max_bytes,
            allow_partial=allow_partial,
            overwrite=overwrite,
            skip_existing=skip_existing,
            transport=transport,
            wait=wait,
        )
        return res.files

    def list_outputs(
        self,
        pattern: str | list[str] | tuple[str, ...] = "*",
        *,
        include_synced: bool = False,
        transport: str | None = None,
        wait: float = 0.0,
    ) -> list[dict]:
        """List available output files on the kernel."""
        need_lock = self._pull_lock_needed(transport=transport)
        if not need_lock:
            return self._puller.list_files(
                pattern,
                include_synced=include_synced,
                transport=transport,
                wait=wait,
            )
        self._acquire_pull_exec_lock(wait=wait)
        try:
            return self._puller.list_files(
                pattern,
                include_synced=include_synced,
                transport=transport,
                wait=wait,
            )
        finally:
            self._exec_lock.release()

    # ── Lifecycle ─────────────────────────────────────────────

    def interrupt(self, *, wait: bool = True, timeout: float = 30.0) -> dict:
        """Interrupt active execution out-of-band without waiting behind session execution lock."""
        int_fn = getattr(self.kernel, "interrupt")
        params = inspect.signature(int_fn).parameters
        if "wait" in params or "timeout" in params:
            info = int_fn(wait=wait, timeout=timeout)
        else:
            info = int_fn()
        return info if isinstance(info, dict) else {"interrupted": True, "kernel_id": getattr(self.kernel, "kernel_id", None)}

    def restart(self, *, timeout: float = 60.0) -> dict:
        """Restart the kernel cleanly, perform a full verified sync, and re-bootstrap.

        Performs: kernel restart -> full sync -> bootstrap.
        """
        with self._exec_lock:
            logger.info("Restarting kernel...")
            rst_fn = getattr(self.kernel, "restart")
            if "timeout" in inspect.signature(rst_fn).parameters:
                info = rst_fn(timeout=timeout)
            else:
                info = rst_fn()
            if isinstance(info, dict) and (info.get("restarted") is False or info.get("session_changed") is False):
                from rnt.kernel.connection import ConnectionError_
                from rnt.kernel.execution import OutcomeDetails

                raise ConnectionError_(
                    "Kernel restart did not confirm a rotated runtime identity.",
                    reason="restart_unverified",
                    outcome=OutcomeDetails(
                        phase="restart",
                        dispatched="confirmed",
                        outcome_unknown=True,
                        reason="restart_unverified",
                        remediation="Inspect `rnt status` / `rnt sync-status` before retrying or syncing.",
                    ),
                )
            self.full_sync()
            self._bootstrap()
            logger.info("Kernel restarted, synced, and bootstrapped")
            return info if isinstance(info, dict) else {"restarted": True}

    def health(self, *, timeout: float = 3.0) -> dict:
        """Return out-of-band kernel + project status without executing on shell."""
        health_fn = getattr(self.kernel, "health", None)
        base = health_fn(timeout=timeout) if callable(health_fn) else self.status()
        out = dict(base)
        out.setdefault("project", self.config.name)
        out.setdefault("run_id", self.run_id)
        out.setdefault("sync_root", str(self.project_dir / self.config.sync_root))
        return out

    def disconnect(self) -> None:
        """Clean up and disconnect."""
        self.kernel.disconnect()
        logger.info("Disconnected")

    @property
    def connected(self) -> bool:
        return self.kernel.connected

    def status(self) -> dict:
        """Return current session status."""
        return {
            "connected": self.kernel.connected,
            "conn_state": self.kernel.conn_state.value,
            "exec_state": self.kernel.exec_state.value,
            "kernel_id": self.kernel.kernel_id,
            "project": self.config.name,
            "sync_root": str(self.project_dir / self.config.sync_root),
            "watching": False,
        }

    def __repr__(self) -> str:
        return (
            f"InteractiveSession(project={self.config.name!r}, "
            f"kernel={self.kernel!r})"
        )

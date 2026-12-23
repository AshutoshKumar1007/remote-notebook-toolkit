"""Project binding, session discovery, reconnection state machine, and 4-fact status.

Design contract (Plan 07 §3–4D / Doc 08):
  * Separates four distinct facts:
      1. ``local``  — private state schema, account record, binding, cached route.
      2. ``web``    — authenticated ``GetCurrentUser`` verification over ``KaggleRPC``.
      3. ``target`` — project binding, matching Kaggle run, proxy kernel reachability,
                      and runtime continuity.
      4. ``setup``  — explicit-only bootstrap readiness (reconnects run zero code).
  * Enforces strict bidirectional project-to-notebook uniqueness per verified account.
  * Never falls back to another project's session or promotes unbound manual URLs.
  * Failure to reach a cached proxy route never infers container death or replaces runs.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from rnt.auth import credentials as _creds_mod
from rnt.auth._private_store import (
    BindingConflictError,
    CachedRoute,
    PrivateStateStore,
    ProjectBinding,
    StateStoreError,
    VerifiedAccount,
    canonical_project_root,
)
from rnt.auth.credentials import CredentialStore, KaggleSession
from rnt.auth.launcher import KernelProvisionError, parse_notebook_url
from rnt.auth.session_store import SessionStore
from rnt.client import resolve_accelerator
from rnt.kaggle.control import ControlPlane
from rnt.kaggle.models import UserProfile
from rnt.kaggle.rpc import (
    AuthExpired,
    CloudflareChallenge,
    ForbiddenError,
    KaggleRPC,
    OutcomeUnknownError,
    ProtocolError,
    RateLimitError,
    RpcError,
)
from rnt.kernel.connection import KaggleKernel
from rnt.logging import sanitize_text

logger = logging.getLogger(__name__)


class LifecycleError(RuntimeError):
    """Typed control-flow error carrying stable machine reason + exit hint."""

    def __init__(
        self,
        error_type: str,
        message: str,
        *,
        reason: str,
        code: int,
        remediation: str | None = None,
    ) -> None:
        super().__init__(sanitize_text(message, max_len=300))
        self.error_type = error_type
        self.reason = reason
        self.code = code
        self.remediation = sanitize_text(remediation, max_len=240) if remediation else None


@dataclass(frozen=True)
class LocalStateFact:
    state_file_present: bool
    generation: str
    logged_out: bool
    account_cached: VerifiedAccount | None
    project_root: str | None
    binding: ProjectBinding | None
    route: CachedRoute | None
    legacy_auth_present: bool
    legacy_session_present: bool
    error: str | None = None

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "state_file_present": self.state_file_present,
            "generation": self.generation,
            "logged_out": self.logged_out,
            "account_cached": self.account_cached.to_public_dict() if self.account_cached else None,
            "project_root": self.project_root,
            "binding": self.binding.to_public_dict() if self.binding else None,
            "route": self.route.to_public_dict() if self.route else None,
            "legacy_auth_present": self.legacy_auth_present,
            "legacy_session_present": self.legacy_session_present,
            "error": self.error,
        }


@dataclass(frozen=True)
class WebAuthFact:
    checked: bool
    ready: bool | None
    reason: str
    account: VerifiedAccount | None
    quota_gpu_remaining_h: float | None = None
    quota_gpu_total_h: float | None = None
    refresh_time: str | None = None
    observation_source: str = "none"
    observed_at: float | None = None

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "checked": self.checked,
            "ready": self.ready,
            "reason": self.reason,
            "account": self.account.to_public_dict() if self.account else None,
            "quota_gpu_remaining_h": self.quota_gpu_remaining_h,
            "quota_gpu_total_h": self.quota_gpu_total_h,
            "refresh_time": self.refresh_time,
            "observation_source": self.observation_source,
            "observed_at": self.observed_at,
        }


@dataclass(frozen=True)
class TargetConnectionFact:
    bound: bool
    notebook_id: int | None
    notebook_url: str | None
    run_id: str | None
    kernel_id: str | None
    execution_state: str
    connected: bool
    runtime_continuity: str
    management_verified: bool | None
    reason: str
    observation_source: str

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "bound": self.bound,
            "notebook_id": self.notebook_id,
            "notebook_url": self.notebook_url,
            "run_id": self.run_id,
            "kernel_id": self.kernel_id,
            "execution_state": self.execution_state,
            "connected": self.connected,
            "runtime_continuity": self.runtime_continuity,
            "management_verified": self.management_verified,
            "reason": self.reason,
            "observation_source": self.observation_source,
        }


@dataclass(frozen=True)
class ProjectSetupFact:
    ready: bool | None
    mode: str = "explicit_only"
    reason: str = "not_run_on_reconnect"

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "ready": self.ready,
            "mode": self.mode,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ProjectStatusReport:
    local: LocalStateFact
    web: WebAuthFact
    target: TargetConnectionFact
    setup: ProjectSetupFact
    failures: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.failures

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "local": self.local.to_public_dict(),
            "web": self.web.to_public_dict(),
            "target": self.target.to_public_dict(),
            "setup": self.setup.to_public_dict(),
            "failures": list(self.failures),
        }


def resolve_config_dir(config_dir: Path | None = None) -> Path:
    return Path(config_dir or _creds_mod.default_config_dir())


def resolve_project_root(
    project_dir: Path | str | None = None,
    *,
    require_toml: bool = False,
) -> Path:
    """Resolve the nearest ancestor directory containing ``rnt.toml``."""
    raw = Path(project_dir) if (project_dir is not None and project_dir != "") else Path.cwd()
    base = raw.resolve(strict=False)
    for candidate in (base, *base.parents):
        if (candidate / "rnt.toml").is_file():
            return candidate
    if require_toml:
        raise LifecycleError(
            "not_initialized",
            "No rnt.toml found in this directory or its ancestors.",
            reason="project_uninitialized",
            code=5,
            remediation="Run `rnt init` inside your project directory first.",
        )
    return base


def _make_control(config_dir: Path, rpc: Any = None) -> ControlPlane:
    if rpc is not None:
        return ControlPlane(rpc=rpc)
    store = SessionStore(config_dir=config_dir)
    return ControlPlane(rpc=KaggleRPC(store=store))


def inspect_local_fact(
    project_root: Path,
    *,
    config_dir: Path | None = None,
) -> LocalStateFact:
    cfg = resolve_config_dir(config_dir)
    state = PrivateStateStore(cfg)
    canon = canonical_project_root(project_root)
    try:
        raw_state, existed = state.load_state()
        account = state.get_verified_account()
        binding = state.get_binding(project_root, account_key=account.account_key if account else None)
        if binding is None:
            # Also report dormant binding from last account cleanly for visibility.
            binding = state.get_binding(project_root)
        route = state.get_route(project_root, allow_unbound=True)
        legacy = state.legacy_status()
        return LocalStateFact(
            state_file_present=existed,
            generation=str(raw_state.get("generation") or ""),
            logged_out=bool(raw_state.get("logged_out")),
            account_cached=account,
            project_root=canon,
            binding=binding,
            route=route,
            legacy_auth_present=legacy["legacy_auth_present"],
            legacy_session_present=legacy["legacy_session_present"],
            error=None,
        )
    except (StateStoreError, PermissionError, OSError) as exc:
        raise LifecycleError(
            "state_error",
            str(exc),
            reason=getattr(exc, "reason", "state_unreadable"),
            code=1,
            remediation=getattr(exc, "remediation", None),
        ) from exc


def check_web_auth(
    *,
    config_dir: Path | None = None,
    local_only: bool = False,
    include_quota: bool = False,
    rpc: Any = None,
) -> WebAuthFact:
    """Inspect web authentication state without ever launching a browser or compute."""
    cfg = resolve_config_dir(config_dir)
    store = SessionStore(config_dir=cfg)
    state = PrivateStateStore(cfg)
    now = time.time()

    try:
        snap = store.snapshot()
        cached_account = state.get_verified_account()
    except (StateStoreError, PermissionError, OSError) as exc:
        return WebAuthFact(
            checked=not local_only,
            ready=False,
            reason=getattr(exc, "reason", "state_unreadable"),
            account=None,
            observation_source="local_state",
            observed_at=now,
        )

    if snap is None:
        return WebAuthFact(
            checked=not local_only,
            ready=False if not local_only else None,
            reason="no_local_credentials",
            account=cached_account,
            observation_source="local_state",
            observed_at=now,
        )

    if local_only:
        return WebAuthFact(
            checked=False,
            ready=None,
            reason="local_material_present",
            account=cached_account,
            observation_source="local_state",
            observed_at=snap.harvested_at or now,
        )

    cp = _make_control(cfg, rpc=rpc)
    try:
        profile: UserProfile = cp.get_current_user()
    except AuthExpired as exc:
        return WebAuthFact(
            checked=True,
            ready=False,
            reason=exc.error_code,
            account=cached_account,
            observation_source="kaggle_rpc:GetCurrentUser",
            observed_at=time.time(),
        )
    except CloudflareChallenge as exc:
        return WebAuthFact(
            checked=True,
            ready=False,
            reason=exc.error_code,
            account=cached_account,
            observation_source="kaggle_rpc:GetCurrentUser",
            observed_at=time.time(),
        )
    except (ForbiddenError, ProtocolError, RateLimitError, OutcomeUnknownError, RpcError) as exc:
        return WebAuthFact(
            checked=True,
            ready=False,
            reason=exc.error_code,
            account=cached_account,
            observation_source="kaggle_rpc:GetCurrentUser",
            observed_at=time.time(),
        )

    verified = VerifiedAccount(
        user_id=profile.user_id,
        username=profile.username,
        display_name=profile.display_name,
        verified_at=time.time(),
    )
    gpu_rem = gpu_tot = refresh = None
    if include_quota:
        try:
            q = cp.get_quota()
            gpu_rem = q.gpu.remaining_h
            gpu_tot = q.gpu.total_h
            refresh = q.refresh_time
        except RpcError:
            pass

    return WebAuthFact(
        checked=True,
        ready=True,
        reason="web_ready",
        account=verified,
        quota_gpu_remaining_h=gpu_rem,
        quota_gpu_total_h=gpu_tot,
        refresh_time=refresh,
        observation_source="kaggle_rpc:GetCurrentUser",
        observed_at=verified.verified_at,
    )


def bind_project_notebook(
    *,
    project_dir: Path | str | None = None,
    notebook_url: str,
    rebind: bool = False,
    accelerator: str | None = None,
    config_dir: Path | None = None,
    rpc: Any = None,
) -> tuple[ProjectBinding, ProjectBinding | None]:
    """Resolve and persistently bind a canonical project root to an existing Kaggle notebook."""
    project_root = resolve_project_root(project_dir, require_toml=True)
    cfg = resolve_config_dir(config_dir)

    try:
        ref = parse_notebook_url(notebook_url)
    except ValueError as exc:
        raise LifecycleError("usage", str(exc), reason="invalid_notebook_url", code=2) from None

    pref_accel = None
    if accelerator is not None:
        try:
            pref_accel = resolve_accelerator(accelerator)
        except ValueError as exc:
            raise LifecycleError("usage", str(exc), reason="invalid_accelerator", code=2) from None

    cp = _make_control(cfg, rpc=rpc)
    profile = cp.get_current_user()
    nb = cp.resolve_kernel(ref.owner, ref.slug)
    nb_id = nb.get("id")
    if not isinstance(nb_id, int) or isinstance(nb_id, bool) or nb_id <= 0:
        raise LifecycleError(
            "not_found",
            f"Notebook {ref.owner}/{ref.slug} could not be resolved to an existing Kaggle notebook ID.",
            reason="notebook_not_found",
            code=5,
        )

    state = PrivateStateStore(cfg)
    starting_gen = state.get_generation()
    try:
        binding, previous = state.bind_project(
            project_root=project_root,
            account_key=str(profile.user_id),
            notebook_id=int(nb_id),
            owner=ref.owner,
            slug=ref.slug,
            notebook_url=ref.canonical_url,
            preferred_accelerator=pref_accel,
            rebind=rebind,
            expected_generation=starting_gen,
        )
    except BindingConflictError as exc:
        raise LifecycleError(
            "conflict",
            str(exc),
            reason=exc.reason,
            code=6,
            remediation=exc.remediation,
        ) from exc
    return binding, previous


def unbind_project_notebook(
    *,
    project_dir: Path | str | None = None,
    config_dir: Path | None = None,
) -> ProjectBinding | None:
    """Clear local project binding + cached route cleanly without cancelling remote compute."""
    project_root = resolve_project_root(project_dir, require_toml=False)
    state = PrivateStateStore(resolve_config_dir(config_dir))
    return state.unbind_project(project_root)


def status_report(
    *,
    project_dir: Path | str | None = None,
    config_dir: Path | None = None,
    local_only: bool = False,
    attached_session: Any = None,
    rpc: Any = None,
) -> ProjectStatusReport:
    """Collect all four status facts cleanly without mutating remote state or shell execution."""
    cfg = resolve_config_dir(config_dir)
    project_root = resolve_project_root(project_dir, require_toml=False)
    local = inspect_local_fact(project_root, config_dir=cfg)
    web = check_web_auth(config_dir=cfg, local_only=local_only, include_quota=not local_only, rpc=rpc)

    failures: list[str] = []
    if not local_only and web.ready is False:
        failures.append(f"web:{web.reason}")

    binding = local.binding
    route = local.route
    bound = binding is not None

    attached_matches = (
        attached_session is not None
        and getattr(attached_session, "connected", False)
        and getattr(attached_session, "project_dir", None) is not None
        and Path(attached_session.project_dir).resolve() == project_root.resolve()
    )
    if attached_matches:
        st = attached_session.status()
        target = TargetConnectionFact(
            bound=bound,
            notebook_id=binding.notebook_id if binding else None,
            notebook_url=binding.notebook_url if binding else None,
            run_id=getattr(attached_session, "run_id", None) or (route.run_id if route else None),
            kernel_id=str(st.get("kernel_id") or "") or None,
            execution_state=str(st.get("exec_state") or "unknown"),
            connected=True,
            runtime_continuity="preserved",
            management_verified=web.ready if web.checked else None,
            reason="attached_in_process",
            observation_source="in_process_websocket",
        )
    elif local_only:
        target = TargetConnectionFact(
            bound=bound,
            notebook_id=binding.notebook_id if binding else None,
            notebook_url=binding.notebook_url if binding else None,
            run_id=route.run_id if route else None,
            kernel_id=route.kernel_id if route else None,
            execution_state="unknown",
            connected=False,
            runtime_continuity="unknown",
            management_verified=None,
            reason="local_only_cached_route" if route else ("bound_no_cached_route" if bound else "unbound"),
            observation_source="local_state",
        )
    else:
        # Live target inspection: never execute shell code; probe HTTP REST /api/kernels + ListKernelSessions.
        exec_state = "unknown"
        run_id = route.run_id if route else None
        kernel_id = route.kernel_id if route else None
        continuity = "unknown"
        reason = "unbound"
        obs_src = "local_state"
        mgmt_verified = web.ready

        if route is not None:
            probe = KaggleKernel.probe_kernel_state(route.proxy_url, route.kernel_id, timeout=3.0)
            p_state = str(probe.get("state") or "unknown")
            obs_src = str(probe.get("source") or "proxy_rest")
            if p_state in ("idle", "busy", "starting"):
                exec_state = p_state
                kernel_id = probe.get("kernel_id") or kernel_id
                continuity = "preserved"
                reason = "cached_route_reachable"
            elif bound and web.ready:
                # Route unreachable; check active inventory before calling it dead.
                reason = _reconcile_bound_inventory(
                    cfg=cfg,
                    binding=binding,
                    prior_route=route,
                    rpc=rpc,
                )
                if reason == "inactive":
                    continuity = "inactive"
                    exec_state = "inactive"
                elif reason == "proxy_recovery_required":
                    exec_state = "active_route_expired"
                obs_src = "kaggle_rpc:ListKernelSessions"
            else:
                reason = f"proxy_{p_state}"
                failures.append(f"target:{reason}")
        elif bound and web.ready:
            cp = _make_control(cfg, rpc=rpc)
            sl = cp.list_sessions()
            matches = [s for s in sl.sessions if s.kernel_id == binding.notebook_id]
            obs_src = "kaggle_rpc:ListKernelSessions"
            if not sl.is_complete:
                reason = "inventory_incomplete"
                failures.append("target:inventory_incomplete")
            elif len(matches) > 1:
                reason = "multiple_active_runs"
                failures.append("target:multiple_active_runs")
            elif len(matches) == 1:
                run_id = str(matches[0].run_id)
                exec_state = "active_route_missing"
                continuity = "unknown"
                reason = "proxy_recovery_required"
            else:
                exec_state = "inactive"
                continuity = "inactive"
                reason = "inactive"
        elif bound:
            reason = "web_auth_required"

        target = TargetConnectionFact(
            bound=bound,
            notebook_id=binding.notebook_id if binding else None,
            notebook_url=binding.notebook_url if binding else None,
            run_id=run_id,
            kernel_id=kernel_id,
            execution_state=exec_state,
            connected=False,
            runtime_continuity=continuity,
            management_verified=mgmt_verified,
            reason=reason,
            observation_source=obs_src,
        )

    setup = ProjectSetupFact(ready=None, mode="explicit_only", reason="not_run_on_reconnect")
    return ProjectStatusReport(
        local=local,
        web=web,
        target=target,
        setup=setup,
        failures=tuple(failures),
    )


def _reconcile_bound_inventory(
    *,
    cfg: Path,
    binding: ProjectBinding,
    prior_route: CachedRoute,
    rpc: Any = None,
) -> str:
    cp = _make_control(cfg, rpc=rpc)
    try:
        sl = cp.list_sessions()
    except RpcError:
        return "inventory_unavailable"
    if not sl.is_complete:
        return "inventory_incomplete"
    matches = [s for s in sl.sessions if s.kernel_id == binding.notebook_id]
    if len(matches) > 1:
        return "multiple_active_runs"
    if len(matches) == 1:
        return "proxy_recovery_required"
    # Active session confirmed absent -> clear stale route for that run_id only.
    PrivateStateStore(cfg).clear_route(binding.project_root, expected_run_id=prior_route.run_id)
    return "inactive"


@dataclass
class ReconnectResult:
    action: str
    session: Any
    binding: ProjectBinding
    run_id: str
    kernel_id: str | None
    runtime_changed: bool
    management_verified: bool | None
    setup_ran: bool
    warnings: list[str]

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "run_id": self.run_id,
            "kernel_id": self.kernel_id,
            "notebook_id": self.binding.notebook_id,
            "owner": self.binding.owner,
            "slug": self.binding.slug,
            "runtime_changed": self.runtime_changed,
            "management_verified": self.management_verified,
            "setup_ran": self.setup_ran,
            "warnings": list(self.warnings),
            "session": self.session.status(),
        }


def reconnect_project(
    *,
    project_dir: Path | str | None = None,
    notebook_url: str | None = None,
    rebind: bool = False,
    start: bool = False,
    setup: bool = False,
    accelerator: str | None = None,
    wait: float = 0.0,
    config_dir: Path | None = None,
    rpc: Any = None,
    on_output: Callable[[str, str], None] | None = None,
) -> ReconnectResult:
    """Resolve bound project notebook and safely reconnect WITHOUT executing bootstrap code."""
    from rnt.session import InteractiveSession

    if isinstance(wait, bool) or not isinstance(wait, (int, float)) or not math.isfinite(float(wait)) or float(wait) < 0:
        raise LifecycleError(
            "usage",
            "Invalid `wait`: expected a finite non-negative number of seconds.",
            reason="invalid_option",
            code=2,
        )
    wait_s = float(wait)

    cfg = resolve_config_dir(config_dir)
    project_root = resolve_project_root(project_dir, require_toml=True)

    req_accel = None
    if accelerator is not None:
        try:
            req_accel = resolve_accelerator(accelerator)
        except ValueError as exc:
            raise LifecycleError("usage", str(exc), reason="invalid_accelerator", code=2) from None

    warnings: list[str] = []
    if notebook_url is not None:
        binding, previous = bind_project_notebook(
            project_dir=project_root,
            notebook_url=notebook_url,
            rebind=rebind,
            accelerator=accelerator,
            config_dir=cfg,
            rpc=rpc,
        )
        if previous is not None and previous.notebook_id != binding.notebook_id:
            warnings.append(
                f"Rebound locally from {previous.owner}/{previous.slug} (id={previous.notebook_id}) "
                f"to {binding.owner}/{binding.slug} (id={binding.notebook_id}). Previous remote runs were untouched."
            )
    else:
        if rebind:
            raise LifecycleError(
                "usage",
                "`--rebind` requires `--notebook-url`.",
                reason="missing_notebook_url",
                code=2,
            )
        state = PrivateStateStore(cfg)
        account = state.get_verified_account()
        binding = state.get_binding(project_root, account_key=account.account_key if account else None)
        if binding is None:
            binding = state.get_binding(project_root)

    if binding is None:
        raise LifecycleError(
            "not_connected",
            "This project is not bound to a Kaggle notebook yet.",
            reason="unbound_project",
            code=3,
            remediation="Run `rnt up --notebook-url https://www.kaggle.com/code/<owner>/<slug>` (after `rnt auth login`).",
        )

    state = PrivateStateStore(cfg)
    raw_start, _ = state.load_state()
    start_gen = str(raw_start["generation"])
    route = state.get_route(
        project_root,
        allow_unbound=False,
        expected_account_key=binding.account_key,
        expected_notebook_id=binding.notebook_id,
    )

    if route is not None:
        deadline = time.monotonic() + wait_s

        def _probe_once(timeout_cap: float) -> str:
            probe = KaggleKernel.probe_kernel_state(route.proxy_url, route.kernel_id, timeout=timeout_cap)
            return str(probe.get("state") or "unknown")

        p_state = _probe_once(3.0)
        while wait_s > 0 and (p_state == "starting" or (setup and p_state == "busy")):
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            time.sleep(min(0.5, rem))
            rem_after = deadline - time.monotonic()
            if rem_after <= 0:
                # One final readiness observation after waiting
                p_state = _probe_once(1.0)
                break
            p_state = _probe_once(max(0.5, min(3.0, rem_after)))

        if p_state in ("idle", "busy", "starting"):
            mgmt_verified: bool | None = None
            cp = _make_control(cfg, rpc=rpc)
            try:
                user = cp.get_current_user()
                if str(user.user_id) != binding.account_key:
                    raise LifecycleError(
                        "conflict",
                        f"Active account ({user.username}) does not match project binding account ({binding.account_key}).",
                        reason="account_mismatch",
                        code=6,
                        remediation="Log back into the bound account or run `rnt up --notebook-url URL --rebind`.",
                    )
                mgmt_verified = True
            except (AuthExpired, CloudflareChallenge):
                mgmt_verified = False
                warnings.append("Web login lapsed; reused cached proxy connection with management identity unverified.")
            except RpcError:
                mgmt_verified = None

            if setup and p_state != "idle":
                raise LifecycleError(
                    "conflict",
                    f"Kernel is currently {p_state}; refusing to execute `--setup` while active work may be running.",
                    reason="kernel_busy_for_setup",
                    code=6,
                )

            sess = InteractiveSession.connect(
                route.proxy_url,
                project_dir=project_root,
                on_output=on_output,
                bootstrap=False,
            )
            try:
                state.save_route(
                    project_root=project_root,
                    account_key=binding.account_key,
                    notebook_id=binding.notebook_id,
                    run_id=route.run_id,
                    host=route.host,
                    proxy_url=route.proxy_url,
                    kernel_id=sess.kernel.kernel_id,
                    bound_mode="bound",
                    expected_generation=start_gen,
                )
                if setup:
                    sess.run_bootstrap()
            except Exception:
                try:
                    sess.disconnect()
                except Exception:
                    pass
                raise
            return ReconnectResult(
                action="reconnected",
                session=sess,
                binding=binding,
                run_id=route.run_id,
                kernel_id=sess.kernel.kernel_id,
                runtime_changed=False,
                management_verified=mgmt_verified,
                setup_ran=setup,
                warnings=warnings,
            )

    # Cached route absent or unreachable -> reconcile via read-only inventory.
    cp = _make_control(cfg, rpc=rpc)
    profile = cp.get_current_user()
    if str(profile.user_id) != binding.account_key:
        raise LifecycleError(
            "conflict",
            f"Signed-in account ({profile.username}) differs from project binding account ({binding.account_key}).",
            reason="account_mismatch",
            code=6,
            remediation="Switch to the bound account or pass `--notebook-url <url> --rebind`.",
        )

    sl = cp.list_sessions()
    if not sl.is_complete:
        raise LifecycleError(
            "remote_error",
            "Session inventory response was incomplete; cannot safely determine whether a run is active.",
            reason="inventory_incomplete",
            code=7,
        )

    matches = [s for s in sl.sessions if s.kernel_id == binding.notebook_id]
    if len(matches) > 1:
        raise LifecycleError(
            "conflict",
            f"Multiple active runs exist for bound notebook {binding.owner}/{binding.slug}; inspect with `rnt ps`.",
            reason="multiple_active_runs",
            code=6,
        )
    if len(matches) == 1:
        active = matches[0]
        runtime_changed = route is not None and str(route.run_id) != str(active.run_id)
        if route is not None:
            state.clear_route(project_root, expected_run_id=route.run_id)
        msg = (
            f"Active run {active.run_id} is running for {binding.owner}/{binding.slug}, "
            f"but no valid local proxy URL is cached."
        )
        if runtime_changed:
            msg = (
                f"Bound notebook {binding.owner}/{binding.slug} has a new active run {active.run_id} "
                f"(prior run {route.run_id} ended), and needs a fresh proxy URL."
            )
        raise LifecycleError(
            "proxy_recovery_required",
            msg,
            reason="runtime_changed" if runtime_changed else "proxy_recovery_required",
            code=3,
            remediation=f"Open {binding.notebook_url}/edit in Kaggle and attach its VS Code proxy URL via `rnt connect --url-stdin`.",
        )

    # Confirmed absent (len(matches) == 0 and sl.is_complete is True) -> inactive!
    if route is not None:
        state.clear_route(project_root, expected_run_id=route.run_id)

    if not start:
        raise LifecycleError(
            "inactive",
            f"Notebook {binding.owner}/{binding.slug} has no active session (inactive).",
            reason="inactive",
            code=3,
            remediation=f"Start the session in Kaggle Web ({binding.notebook_url}/edit) and attach with `rnt connect --url-stdin`, or run `rnt up --start`.",
        )

    # Explicit --start preflight check (automated start stays gated until Step 6 live proof).
    is_gpu_req = req_accel is not None and req_accel.startswith("NVIDIA_")
    is_tpu_req = req_accel is not None and req_accel.startswith("TPU_")
    active_interactive = sum(
        1 for s in sl.sessions if (s.type or "").upper().startswith(("INTERACTIVE", "QUICK"))
    )
    if is_gpu_req and sl.limits.gpu_interactive is not None:
        if sl.limits.gpu_interactive <= 0 or active_interactive >= sl.limits.gpu_interactive:
            raise LifecycleError(
                "conflict",
                f"GPU interactive session capacity reached ({active_interactive}/{sl.limits.gpu_interactive}).",
                reason="capacity_reached",
                code=6,
                remediation="Inspect active sessions with `rnt ps` and stop an explicit run with `rnt down --run-id <id>`.",
            )
    if is_tpu_req and sl.limits.tpu_interactive is not None:
        if sl.limits.tpu_interactive <= 0 or active_interactive >= sl.limits.tpu_interactive:
            raise LifecycleError(
                "conflict",
                f"TPU interactive session capacity reached ({active_interactive}/{sl.limits.tpu_interactive}).",
                reason="capacity_reached",
                code=6,
                remediation="Inspect active sessions with `rnt ps` and stop an explicit run with `rnt down --run-id <id>`.",
            )

    raise LifecycleError(
        "provisioning_manual_only",
        f"Automated start for {binding.owner}/{binding.slug} is disabled pending live provisioning verification.",
        reason="provisioning_manual_only",
        code=6,
        remediation=f"Start {binding.notebook_url}/edit manually in Kaggle Web, then run `rnt connect --url-stdin`.",
    )


def attach_proxy_url(
    url: str,
    *,
    project_dir: Path | str | None = None,
    config_dir: Path | None = None,
    setup: bool = False,
    on_output: Callable[[str, str], None] | None = None,
    rpc: Any = None,
) -> tuple[Any, CachedRoute]:
    """Attach manually to a validated VS Code proxy URL, correlating against project binding if verified."""
    from rnt.session import InteractiveSession

    cfg = resolve_config_dir(config_dir)
    project_root = resolve_project_root(project_dir, require_toml=False)
    try:
        sess_info = KaggleSession.from_url(url)
    except ValueError as exc:
        raise LifecycleError("usage", str(exc), reason="invalid_proxy_url", code=2) from None

    state = PrivateStateStore(cfg)
    raw_start, _ = state.load_state()
    start_gen = str(raw_start["generation"])
    binding = state.get_binding(project_root)

    bound_mode = "manual_unbound"
    account_key: str | None = None
    notebook_id: int | None = None

    # Attempt read-only correlation if web session is present, never failing manual attach on auth lapse.
    try:
        cp = _make_control(cfg, rpc=rpc)
        user = cp.get_current_user()
        sl = cp.list_sessions()
        match = next((s for s in sl.sessions if s.run_id is not None and str(s.run_id) == sess_info.run_id), None)
        if match is not None and match.kernel_id is not None:
            # Verify no conflicting project binding owns this notebook/run.
            raw_state, _ = state.load_state()
            canon = canonical_project_root(project_root)
            for other_root, other_b in raw_state.get("bindings", {}).items():
                if (
                    other_root != canon
                    and isinstance(other_b, dict)
                    and str(other_b.get("account_key")) == str(user.user_id)
                    and int(other_b.get("notebook_id", -1)) == int(match.kernel_id)
                ):
                    raise LifecycleError(
                        "conflict",
                        f"Run {sess_info.run_id} belongs to notebook {match.kernel_id}, which is bound to another project ({other_root}).",
                        reason="binding_conflict",
                        code=6,
                    )
            if binding is not None:
                if str(user.user_id) == binding.account_key and int(match.kernel_id) == binding.notebook_id:
                    bound_mode = "bound"
                    account_key = binding.account_key
                    notebook_id = binding.notebook_id
                elif str(user.user_id) == binding.account_key:
                    raise LifecycleError(
                        "conflict",
                        f"Run {sess_info.run_id} belongs to notebook {match.kernel_id}, not this project's bound notebook ({binding.notebook_id}).",
                        reason="target_mismatch",
                        code=6,
                    )
    except LifecycleError:
        raise
    except RpcError:
        pass

    session = InteractiveSession.connect(
        sess_info.proxy_url,
        project_dir=project_root,
        on_output=on_output,
        bootstrap=False,
    )
    try:
        if setup:
            session.run_bootstrap()

        saved = state.save_route(
            project_root=project_root,
            account_key=account_key,
            notebook_id=notebook_id,
            run_id=sess_info.run_id,
            host=sess_info.host,
            proxy_url=sess_info.proxy_url,
            kernel_id=session.kernel.kernel_id,
            bound_mode=bound_mode,
            expected_generation=start_gen,
        )
    except Exception:
        try:
            session.disconnect()
        except Exception:
            pass
        raise
    return session, saved

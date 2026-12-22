"""Shared target-resolution context across ControlPlane, SDK, and headless CLI.

Distinguishes account-level, bound-notebook (works even when stopped), active-run,
and historical-run operations cleanly while preventing cross-project or cross-account
mutations and rejecting contradictory `--kernel-id` / `--run-id` combinations.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rnt.auth._private_store import CachedRoute, PrivateStateStore, ProjectBinding
import rnt.auth.lifecycle as _lifecycle_mod
from rnt.auth.lifecycle import LifecycleError
from rnt.cli._io import EXIT
from rnt.kaggle.models import _pos_id


def parse_positive_id(value: object, label: str = "id") -> int:
    """Validate strictly positive integer entity IDs (rejects bool, float, 0, negative)."""
    parsed = _pos_id(value)
    if parsed is None:
        raise LifecycleError(
            "usage",
            f"Invalid {label}: expected a positive integer.",
            reason="invalid_id",
            code=EXIT.USAGE,
        )
    return parsed


@dataclass(frozen=True)
class TargetContext:
    account_key: str | None
    generation: str | None
    project_root: Path | None
    binding: ProjectBinding | None
    route: CachedRoute | None
    kernel_id: int | None
    run_id: int | None
    source: str


def _load_local_context(project_dir: Path | None = None) -> tuple[
    str | None, str | None, Path, ProjectBinding | None, CachedRoute | None
]:
    cfg = _lifecycle_mod.resolve_config_dir()
    state = PrivateStateStore(cfg)
    root = _lifecycle_mod.resolve_project_root(project_dir, require_toml=False)
    account = state.get_verified_account()
    acct_key = str(account.user_id) if account is not None else None
    gen = state.get_generation() if account is not None else None
    binding = state.get_binding(root, account_key=acct_key)
    route = state.get_route(
        root,
        allow_unbound=False,
        expected_account_key=acct_key,
        expected_notebook_id=binding.notebook_id if binding is not None else None,
    )
    return acct_key, gen, root, binding, route


def resolve_notebook_target(
    cp: Any,
    *,
    kernel_id: object = None,
    run_id: object = None,
    project_dir: Path | None = None,
) -> TargetContext:
    """Resolve notebook identity (`kernel_id`) cleanly — works even when container is stopped."""
    exp_kid = parse_positive_id(kernel_id, "--kernel-id") if kernel_id is not None else None
    exp_rid = parse_positive_id(run_id, "--run-id") if run_id is not None else None
    acct_key, gen, root, binding, route = _load_local_context(project_dir)

    if exp_kid is not None and binding is not None and exp_kid != binding.notebook_id:
        raise LifecycleError(
            "conflict",
            f"Explicit --kernel-id {exp_kid} conflicts with bound notebook {binding.notebook_id} ({binding.owner}/{binding.slug}).",
            reason="binding_conflict",
            code=EXIT.CONFLICT,
        )

    if exp_kid is not None and exp_rid is not None:
        if hasattr(cp, "list_sessions"):
            sl = cp.list_sessions()
            if not sl.is_complete:
                raise LifecycleError(
                    "remote_error",
                    "Incomplete session inventory; cannot verify --kernel-id and --run-id agreement.",
                    reason="inventory_incomplete",
                    code=EXIT.REMOTE,
                )
            matching = [s for s in sl.sessions if s.run_id == exp_rid]
            if matching:
                if matching[0].kernel_id is not None and matching[0].kernel_id != exp_kid:
                    raise LifecycleError(
                        "conflict",
                        f"--run-id {exp_rid} belongs to kernel {matching[0].kernel_id}, not {exp_kid}.",
                        reason="target_mismatch",
                        code=EXIT.CONFLICT,
                    )
            elif route is not None and str(route.run_id) == str(exp_rid) and route.notebook_id not in (None, exp_kid):
                raise LifecycleError(
                    "conflict",
                    f"--run-id {exp_rid} does not match kernel {exp_kid}.",
                    reason="target_mismatch",
                    code=EXIT.CONFLICT,
                )
        return TargetContext(acct_key, gen, root, binding, route, exp_kid, exp_rid, "explicit")

    if exp_kid is not None:
        return TargetContext(acct_key, gen, root, binding, route, exp_kid, None, "explicit")

    if exp_rid is not None:
        if route is not None and str(route.run_id) == str(exp_rid) and route.notebook_id is not None:
            return TargetContext(acct_key, gen, root, binding, route, route.notebook_id, exp_rid, "bound_route")
        if hasattr(cp, "list_sessions"):
            sl = cp.list_sessions()
            if not sl.is_complete:
                raise LifecycleError(
                    "remote_error",
                    "Incomplete session inventory; cannot resolve notebook from --run-id.",
                    reason="inventory_incomplete",
                    code=EXIT.REMOTE,
                )
            matching = [s for s in sl.sessions if s.run_id == exp_rid]
            if matching and matching[0].kernel_id is not None:
                if binding is not None and matching[0].kernel_id != binding.notebook_id:
                    raise LifecycleError(
                        "conflict",
                        f"--run-id {exp_rid} belongs to notebook {matching[0].kernel_id}, not bound notebook {binding.notebook_id}.",
                        reason="binding_conflict",
                        code=EXIT.CONFLICT,
                    )
                return TargetContext(acct_key, gen, root, binding, route, matching[0].kernel_id, exp_rid, "active_inventory")
        if hasattr(cp, "_kernel_id_for_session"):
            kid = cp._kernel_id_for_session(exp_rid)
            if kid is not None:
                return TargetContext(acct_key, gen, root, binding, route, int(kid), exp_rid, "active_inventory")
        raise LifecycleError(
            "not_found",
            f"Could not resolve a notebook id for run {exp_rid}; pass `--kernel-id`.",
            reason="not_found",
            code=EXIT.NOT_FOUND,
        )

    if binding is not None:
        cached_rid = _pos_id(route.run_id) if route is not None else None
        return TargetContext(acct_key, gen, root, binding, route, binding.notebook_id, cached_rid, "bound")

    raise LifecycleError(
        "not_connected",
        "No bound project notebook. Pass `--kernel-id <id>` or bind via `rnt up --notebook-url <url>`.",
        reason="not_connected",
        code=EXIT.NOT_CONNECTED,
    )


def resolve_active_run_target(
    cp: Any,
    *,
    run_id: object = None,
    project_dir: Path | None = None,
    allow_cross_project_explicit: bool = False,
) -> TargetContext:
    """Resolve a live active run ID safely using complete inventory and binding isolation."""
    exp_rid = parse_positive_id(run_id, "--run-id") if run_id is not None else None
    acct_key, gen, root, binding, route = _load_local_context(project_dir)

    if exp_rid is not None:
        if hasattr(cp, "list_sessions"):
            sl = cp.list_sessions()
            if not sl.is_complete:
                raise LifecycleError(
                    "remote_error",
                    "Incomplete session inventory; cannot verify target run.",
                    reason="inventory_incomplete",
                    code=EXIT.REMOTE,
                )
            matching = [s for s in sl.sessions if s.run_id == exp_rid]
            if not matching:
                raise LifecycleError(
                    "not_connected",
                    f"Session {exp_rid} is not an active running session.",
                    reason="not_connected",
                    code=EXIT.NOT_CONNECTED,
                )
            mkid = matching[0].kernel_id
            if not allow_cross_project_explicit and binding is not None and mkid is not None and mkid != binding.notebook_id:
                raise LifecycleError(
                    "conflict",
                    f"--run-id {exp_rid} belongs to notebook {mkid}, outside this bound project ({binding.notebook_id}).",
                    reason="binding_conflict",
                    code=EXIT.CONFLICT,
                )
            return TargetContext(acct_key, gen, root, binding, route, mkid, exp_rid, "explicit")
        return TargetContext(acct_key, gen, root, binding, route, binding.notebook_id if binding else None, exp_rid, "explicit")

    if binding is None:
        raise LifecycleError(
            "not_connected",
            "No bound project session. Pass `--run-id <id>` explicitly or bind via `rnt up --notebook-url <url>`.",
            reason="not_connected",
            code=EXIT.NOT_CONNECTED,
        )

    if hasattr(cp, "list_sessions"):
        sl = cp.list_sessions()
        if not sl.is_complete:
            raise LifecycleError(
                "remote_error",
                "Incomplete session inventory; cannot verify bound active run.",
                reason="inventory_incomplete",
                code=EXIT.REMOTE,
            )
        matches = [s for s in sl.sessions if s.kernel_id == binding.notebook_id]
        if len(matches) > 1:
            raise LifecycleError(
                "conflict",
                f"Multiple active runs exist for {binding.owner}/{binding.slug}; pass `--run-id` explicitly.",
                reason="multiple_active_runs",
                code=EXIT.CONFLICT,
            )
        if not matches:
            raise LifecycleError(
                "not_connected",
                f"Bound notebook {binding.owner}/{binding.slug} has no active session.",
                reason="inactive",
                code=EXIT.NOT_CONNECTED,
            )
        active_rid = matches[0].run_id
        if route is not None and str(route.run_id) != str(active_rid):
            raise LifecycleError(
                "conflict",
                f"Cached run {route.run_id} ended and notebook {binding.owner}/{binding.slug} now runs {active_rid}; run `rnt up` before mutating.",
                reason="runtime_changed",
                code=EXIT.CONFLICT,
            )
        return TargetContext(acct_key, gen, root, binding, route, binding.notebook_id, active_rid, "bound")

    if route is not None and _pos_id(route.run_id):
        return TargetContext(acct_key, gen, root, binding, route, binding.notebook_id, _pos_id(route.run_id), "cached_route")

    raise LifecycleError(
        "not_connected",
        "No bound project session cached. Pass `--run-id <id>` explicitly.",
        reason="not_connected",
        code=EXIT.NOT_CONNECTED,
    )


def resolve_historical_run_target(
    cp: Any,
    *,
    run_id: object = None,
    project_dir: Path | None = None,
) -> TargetContext:
    """Resolve an explicit historical run ID or active/cached bound run for output reads."""
    if run_id is not None:
        exp_rid = parse_positive_id(run_id, "--run-id")
        acct_key, gen, root, binding, route = _load_local_context(project_dir)
        return TargetContext(acct_key, gen, root, binding, route, binding.notebook_id if binding else None, exp_rid, "explicit")

    acct_key, gen, root, binding, route = _load_local_context(project_dir)
    if route is not None and _pos_id(route.run_id):
        return TargetContext(acct_key, gen, root, binding, route, binding.notebook_id if binding else route.notebook_id, _pos_id(route.run_id), "cached_route")

    return resolve_active_run_target(cp, run_id=None, project_dir=project_dir)

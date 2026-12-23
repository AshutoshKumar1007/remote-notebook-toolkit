"""Headless control-plane CLI: top, ps, down, keepalive, input, versions,
output, rules. Registered into the main group via register_control_commands().

Every command supports the uniform ``--json`` mode (see rnt.cli._io): JSON
envelope on stdout, diagnostics on stderr, stable exit codes.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import click

from rnt.cli._io import (
    EXIT,
    CliError,
    RntCommand,
    RntGroup,
    emit,
    fail,
    guard,
    jsonable,
    json_enabled,
    parse_finite_float_opt,
    parse_positive_int_opt,
    progress,
)
from rnt.kaggle._target import (
    parse_positive_id,
    resolve_active_run_target,
    resolve_historical_run_target,
    resolve_notebook_target,
)
from rnt.kaggle.control import ControlPlane


def _control() -> ControlPlane:
    return ControlPlane()


def _ctx() -> click.Context:
    return click.get_current_context()


def _fmt_h(h: float) -> str:
    return f"{h:.1f}h"


def _bar(used: float, total: float, width: int = 24) -> str:
    frac = 0 if total <= 0 else min(1.0, used / total)
    filled = int(frac * width)
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def _cached_run_id() -> int | None:
    """Return ONLY a verified project-bound run_id; manual unbound URLs never imply a target."""
    from rnt.auth.credentials import CredentialStore
    from rnt.auth.lifecycle import resolve_project_root

    root = resolve_project_root(require_toml=False)
    route = CredentialStore().load_route(project_root=root, allow_unbound=False)
    rid = getattr(route, "run_id", None) if route else None
    try:
        return int(rid) if rid is not None else None
    except (TypeError, ValueError):
        return None


def _need_sid(run_id: int | None) -> int:
    if run_id is not None:
        return parse_positive_id(run_id, "--run-id")
    sid = _cached_run_id()
    if sid is None:
        raise CliError(
            "not_connected",
            "No bound project session. Pass `--run-id <id>` explicitly or check `rnt ps`.",
            EXIT.NOT_CONNECTED,
        )
    return parse_positive_id(sid, "cached run_id")


def _need_kernel_id(cp: ControlPlane, kernel_id: int | None, run_id: int | None) -> int:
    from rnt.auth.lifecycle import LifecycleError

    try:
        ctx_target = resolve_notebook_target(cp, kernel_id=kernel_id, run_id=run_id)
        if ctx_target.kernel_id is not None:
            return ctx_target.kernel_id
    except LifecycleError as exc:
        if exc.reason != "not_connected" or kernel_id is not None or run_id is not None:
            raise
        # Support test doubles that monkeypatch _cached_run_id/_need_sid without a bound project
        try:
            sid = _need_sid(run_id)
        except CliError:
            raise exc from None
        kid = cp._kernel_id_for_session(sid)
        if kid is None:
            raise CliError("not_found", "Could not resolve a notebook id; pass --kernel-id.", EXIT.NOT_FOUND)
        return parse_positive_id(kid, "kernel_id")
    raise CliError("not_found", "Could not resolve a notebook id; pass --kernel-id.", EXIT.NOT_FOUND)


def _need_active_sid(cp: ControlPlane, run_id: int | None) -> int:
    from rnt.auth.lifecycle import LifecycleError

    try:
        ctx_target = resolve_active_run_target(cp, run_id=run_id)
        if ctx_target.run_id is not None:
            return ctx_target.run_id
    except LifecycleError as exc:
        if exc.reason != "not_connected" or run_id is not None:
            raise
        # Preserve test doubles that patch _need_sid / _cached_run_id directly
        return _need_sid(run_id)
    raise CliError("not_connected", "No active session run resolved.", EXIT.NOT_CONNECTED)


def _need_historical_sid(cp: ControlPlane, run_id: int | None) -> int:
    from rnt.auth.lifecycle import LifecycleError

    try:
        ctx_target = resolve_historical_run_target(cp, run_id=run_id)
        if ctx_target.run_id is not None:
            return ctx_target.run_id
    except LifecycleError as exc:
        if exc.reason != "not_connected" or run_id is not None:
            raise
        return _need_sid(run_id)
    raise CliError("not_connected", "Pass `--run-id <id>` or connect a session first.", EXIT.NOT_CONNECTED)


def _quota_dict(q) -> dict:
    return {
        "gpu": {"remaining_h": q.gpu.remaining_h, "used_h": q.gpu.used_h,
                "total_h": q.gpu.total_h, "present": getattr(q.gpu, "present", True)},
        "tpu": {"remaining_h": q.tpu.remaining_h, "total_h": q.tpu.total_h,
                "present": getattr(q.tpu, "present", True)},
        "refresh_time": q.refresh_time,
    }


# ── top ────────────────────────────────────────────────────────
@click.command(cls=RntCommand)
def top() -> None:
    """GPU/TPU quota and active remote sessions."""
    ctx = _ctx()
    with guard(ctx):
        cp = _control()
        q = cp.get_quota()
        sl = cp.list_sessions()

        def human() -> None:
            click.secho("GPU quota", bold=True)
            if not getattr(q.gpu, "present", True):
                click.echo("  unavailable")
            else:
                click.echo(f"  {_bar(q.gpu.used_h + q.gpu.reserved_h, q.gpu.total_h)}  "
                           f"{_fmt_h(q.gpu.remaining_h)} left "
                           f"({_fmt_h(q.gpu.used_h)}/{_fmt_h(q.gpu.total_h)})")
            if getattr(q.tpu, "present", True) and q.tpu.total_h:
                click.echo(f"  TPU: {_fmt_h(q.tpu.remaining_h)} left / {_fmt_h(q.tpu.total_h)}")
            if q.refresh_time:
                click.echo(f"  resets {q.refresh_time}")
            click.secho(f"\nActive sessions ({len(sl.sessions)}; gpuInteractive "
                        f"{sl.limits.gpu_interactive}, gpuBatch {sl.limits.gpu_batch})", bold=True)
            if not sl.is_complete:
                click.secho(
                    f"  warning: inventory incomplete ({sl.incomplete_reason or 'truncated'})",
                    fg="yellow",
                    err=True,
                )
            for s in sl.sessions:
                click.echo(f"  run {s.run_id}  {s.type or ''}  {s.title or ''}")
            if not sl.sessions:
                click.echo("  none")

        data = {
            "quota": _quota_dict(q),
            "sessions": jsonable(sl.sessions),
            "limits": jsonable(sl.limits),
            "complete": sl.is_complete,
        }
        if sl.incomplete_reason:
            data["incomplete_reason"] = sl.incomplete_reason
        emit(ctx, data, human)


# ── ps ─────────────────────────────────────────────────────────
@click.command(cls=RntCommand)
def ps() -> None:
    """List active remote sessions (containers burning quota)."""
    ctx = _ctx()
    with guard(ctx):
        sl = _control().list_sessions()

        def human() -> None:
            if not sl.is_complete:
                click.secho(
                    f"warning: session inventory incomplete ({sl.incomplete_reason or 'truncated'})",
                    fg="yellow",
                    err=True,
                )
            for s in sl.sessions:
                click.echo(f"{s.run_id}\t{s.type or ''}\t{s.title or ''}")
            if not sl.sessions:
                click.echo("No active sessions.")

        data: dict = {"sessions": jsonable(sl.sessions), "complete": sl.is_complete}
        if sl.incomplete_reason:
            data["incomplete_reason"] = sl.incomplete_reason
        emit(ctx, data, human)


# ── down ───────────────────────────────────────────────────────
def _require_verified_account_for_down(state: PrivateStateStore) -> tuple[str, str]:
    """Require a verified Kaggle account before allowing remote session cancellation."""
    acct = state.get_verified_account()
    if acct is None:
        raise CliError(
            "auth",
            "Verified Kaggle account identity is required before cancelling remote sessions.",
            EXIT.AUTH,
            reason="identity_unknown",
            remediation="Run `rnt auth login` to verify your account before using `rnt down`.",
        )
    return str(acct.user_id), state.get_generation()


def _reverify_down_identity(state: PrivateStateStore, expected_account_key: str, expected_gen: str) -> None:
    """Confirm auth identity and generation have not changed before dispatching cancellation."""
    cur_acct = state.get_verified_account()
    if cur_acct is None or str(cur_acct.user_id) != expected_account_key or state.get_generation() != expected_gen:
        raise CliError(
            "auth",
            "Authentication identity or generation changed before session cancellation; refusing to dispatch.",
            EXIT.AUTH,
            reason="auth_required",
            remediation="Inspect `rnt auth status` and `rnt ps` before retrying `rnt down`.",
        )


@click.command(cls=RntCommand)
@click.option("--all", "all_", is_flag=True, help="Cancel all active sessions after explicit target preview")
@click.option("--run-id", type=int, default=None, help="Explicit session/run id")
@click.option("-y", "--yes", is_flag=True, help="Skip confirmation")
def down(all_: bool, run_id: int | None, yes: bool) -> None:
    """Terminate the selected remote container (retains local project binding)."""
    ctx = _ctx()
    with guard(ctx):
        cp = _control()
        if all_ and run_id is not None:
            raise CliError("usage", "Cannot combine `--all` with `--run-id`.", EXIT.USAGE, reason="invalid_option")
        sid_explicit = parse_positive_id(run_id, "--run-id") if run_id is not None else None
        if not yes and json_enabled(ctx):
            raise CliError("usage", "refusing to cancel without --yes in --json mode", EXIT.USAGE, reason="missing_parameter")

        from rnt.auth._private_store import PrivateStateStore
        from rnt.auth.lifecycle import resolve_config_dir, resolve_project_root

        cfg = resolve_config_dir()
        state = PrivateStateStore(cfg)
        acct_key, gen = _require_verified_account_for_down(state)

        if all_:
            sl = cp.list_sessions()
            if not sl.is_complete:
                raise CliError(
                    "remote_error",
                    "Incomplete session inventory; refusing bulk cancellation.",
                    EXIT.REMOTE,
                    reason="inventory_incomplete",
                )
            targets = [s.run_id for s in sl.sessions if s.run_id is not None]
            if not targets:
                emit(
                    ctx,
                    {
                        "cancelled": [],
                        "failed": {},
                        "unattempted": [],
                        "reconciled": None,
                        "cleanup_failures": {},
                        "auth_lost": False,
                        "outcome_unknown": False,
                    },
                    "No active sessions to cancel.",
                )
                return
            if not yes and not click.confirm(f"Cancel ALL {len(targets)} active session(s): {targets}?"):
                emit(ctx, {"cancelled": []}, "Aborted.")
                return
            _reverify_down_identity(state, acct_key, gen)
            summary = cp.cancel_sessions_checked(targets)
            cleanup_failures: dict[int, str] = {}
            for cancelled_id in summary["succeeded"]:
                try:
                    state.clear_routes_for_run(
                        cancelled_id,
                        expected_account_key=acct_key,
                        expected_generation=gen,
                    )
                except Exception as exc:
                    cleanup_failures[cancelled_id] = type(exc).__name__
            out_data = {
                "cancelled": summary["succeeded"],
                "failed": summary["failed"],
                "unattempted": summary["unattempted"],
                "reconciled": summary.get("reconciled"),
                "cleanup_failures": cleanup_failures,
                "auth_lost": bool(summary.get("auth_lost")),
                "outcome_unknown": bool(summary.get("outcome_unknown")),
            }
            has_failure = bool(
                summary["auth_lost"]
                or summary["failed"]
                or summary.get("outcome_unknown")
                or cleanup_failures
            )
            if has_failure:
                if summary["auth_lost"]:
                    code = EXIT.AUTH
                    err_type = "auth"
                    reason = "auth_lost"
                    msg = "Bulk cancellation stopped because authentication expired."
                    rem = "Run `rnt auth login` and inspect remaining sessions with `rnt ps`."
                elif summary.get("outcome_unknown"):
                    code = EXIT.REMOTE
                    err_type = "partial_failure"
                    reason = "outcome_unknown"
                    msg = "One or more cancellations had unknown remote outcomes."
                    rem = "Inspect active sessions with `rnt ps` before retrying cancellation."
                elif summary["failed"]:
                    code = EXIT.REMOTE
                    err_type = "partial_failure"
                    reason = "bulk_cancel_failed"
                    msg = f"Cancelled {len(summary['succeeded'])} session(s), but {len(summary['failed'])} failed."
                    rem = "Inspect active sessions with `rnt ps` before retrying."
                else:
                    code = EXIT.ERROR
                    err_type = "partial_failure"
                    reason = "local_cleanup_failed"
                    msg = "Remote cancellation succeeded, but local route cleanup failed."
                    rem = "Verify local route state via `rnt status --local-only`."

                def _human_partial() -> None:
                    if summary["succeeded"]:
                        click.secho(
                            f"Cancelled {len(summary['succeeded'])} session(s): {summary['succeeded']}",
                            fg="yellow",
                        )

                fail(
                    ctx,
                    err_type,
                    msg,
                    code,
                    reason=reason,
                    remediation=rem,
                    data=out_data,
                    human=_human_partial,
                )
            emit(
                ctx,
                out_data,
                lambda: click.secho(f"Cancelled {len(summary['succeeded'])} session(s): {summary['succeeded']}", fg="green"),
            )
            return

        if sid_explicit is not None:
            sid = sid_explicit
            if not yes and not click.confirm(f"Cancel remote session {sid}?"):
                emit(ctx, {"cancelled": []}, "Aborted.")
                return
            _reverify_down_identity(state, acct_key, gen)
            cp.cancel_session(sid)
            state.clear_routes_for_run(sid, expected_account_key=acct_key, expected_generation=gen)
            emit(ctx, {"cancelled": [sid]}, lambda: click.secho("Cancelled. Quota freed (binding retained).", fg="green"))
            return

        # Bound-project implicit target: require verified binding + matching cached route + recheck active inventory.
        root = resolve_project_root(require_toml=False)
        binding = state.get_binding(root, account_key=acct_key)
        route = state.get_route(root, allow_unbound=False, expected_account_key=acct_key)
        if binding is None or route is None:
            raise CliError(
                "not_connected",
                "No verified bound project session cached. Pass `--run-id <id>` explicitly or check `rnt ps`.",
                EXIT.NOT_CONNECTED,
                reason="not_connected",
            )

        sid = parse_positive_id(route.run_id, "cached run_id")
        sl = cp.list_sessions()
        if not sl.is_complete:
            raise CliError(
                "remote_error",
                "Incomplete session inventory; refusing unverified shutdown.",
                EXIT.REMOTE,
                reason="inventory_incomplete",
            )
        matching = [s for s in sl.sessions if s.run_id == sid]
        if not matching:
            other_for_nb = [s for s in sl.sessions if s.kernel_id == binding.notebook_id]
            state.clear_route(root, expected_run_id=str(sid), include_unbound=True)
            if other_for_nb:
                raise CliError(
                    "conflict",
                    f"Cached run {sid} has already ended; notebook {binding.owner}/{binding.slug} now has replacement run {other_for_nb[0].run_id}. Refusing to follow implicitly — pass `--run-id {other_for_nb[0].run_id}`.",
                    EXIT.CONFLICT,
                    reason="runtime_changed",
                )
            raise CliError("not_connected", f"Run {sid} is no longer active.", EXIT.NOT_CONNECTED, reason="not_connected")
        if matching[0].kernel_id != binding.notebook_id:
            raise CliError(
                "conflict",
                f"Run {sid} cannot be verified to belong to bound notebook {binding.notebook_id} (reported kernelId={matching[0].kernel_id!r}).",
                EXIT.CONFLICT,
                reason="target_mismatch",
            )

        if not yes and not click.confirm(f"Cancel bound remote session {sid} ({binding.owner}/{binding.slug})?"):
            emit(ctx, {"cancelled": []}, "Aborted.")
            return

        _reverify_down_identity(state, acct_key, gen)
        cp.cancel_session(sid)
        state.clear_routes_for_run(sid, expected_account_key=acct_key, expected_generation=gen)
        emit(ctx, {"cancelled": [sid]}, lambda: click.secho("Cancelled. Quota freed (binding retained).", fg="green"))


# ── keepalive ──────────────────────────────────────────────────
@click.command(cls=RntCommand)
@click.option("--run-id", type=int, default=None)
@click.option("--interval", type=float, default=300.0, show_default=True,
              help="Seconds between pings (stay well under the ~40–60m idle limit)")
@click.option("--once", is_flag=True, help="Send one keepalive and exit")
def keepalive(run_id: int | None, interval: float, once: bool) -> None:
    """Hold a session open by resetting its idle timer."""
    ctx = _ctx()
    with guard(ctx):
        parse_finite_float_opt(interval, "--interval", allow_zero=False)
        cp = _control()
        sid = _need_active_sid(cp, run_id)
        if not once and json_enabled(ctx):
            raise CliError("usage", "use --once in --json mode (the loop is interactive)",
                           EXIT.USAGE)
        if once:
            cp.keepalive(sid)
            emit(ctx, {"pinged": sid}, lambda: click.secho(f"Pinged {sid}.", fg="green"))
            return
        progress(ctx, f"Keeping {sid} alive every {interval:.0f}s (Ctrl+C to stop)...")
        while True:
            cp.keepalive(sid)
            time.sleep(interval)


# ── input ──────────────────────────────────────────────────────
@click.group(cls=RntGroup)
def input_() -> None:
    """Manage dataset/competition inputs on a running session."""


@input_.command("add")
@click.argument("datasets", nargs=-1, required=True)
@click.option("--run-id", type=int, default=None, help="Target session id (defaults to active bound)")
def input_add(datasets: tuple[str, ...], run_id: int | None) -> None:
    """Attach dataset(s) atomically in one replacement after resolving every slug."""
    ctx = _ctx()
    with guard(ctx):
        cp = _control()
        sid = _need_active_sid(cp, run_id)
        try:
            infos, outcome = cp.attach_datasets(sid, list(datasets))
        except ValueError as exc:
            raise CliError("conflict" if "conflict" in str(exc).lower() else "not_found", str(exc),
                           EXIT.CONFLICT if "conflict" in str(exc).lower() else EXIT.NOT_FOUND)
        attached = [
            {"ref": ref, "mountSlug": info.mount_slug,
             "datasetId": info.dataset_id, "versionId": info.version_id}
            for ref, info in zip(datasets, infos)
        ]
        for a in attached:
            progress(ctx, f"mounted /kaggle/input/{a['mountSlug']}", suppress_in_json=True)
        emit(
            ctx,
            {"run_id": sid, "attached": attached, "verification": outcome.status},
            lambda: [click.secho(f"  mounted /kaggle/input/{a['mountSlug']} ({outcome.status})", fg="green")
                     for a in attached],
        )


@input_.command("rm")
@click.argument("mount_slug")
@click.option("--run-id", type=int, default=None)
def input_rm(mount_slug: str, run_id: int | None) -> None:
    """Detach an existing data source by its mount slug."""
    ctx = _ctx()
    with guard(ctx):
        cp = _control()
        sid = _need_active_sid(cp, run_id)
        try:
            outcome = cp.detach_dataset(sid, mount_slug)
        except ValueError as exc:
            raise CliError("not_found" if "not attached" in str(exc).lower() else "conflict", str(exc),
                           EXIT.NOT_FOUND if "not attached" in str(exc).lower() else EXIT.CONFLICT)
        if outcome.warnings and not json_enabled(ctx):
            for w in outcome.warnings:
                progress(ctx, f"warning: {w}")
        emit(
            ctx,
            {"run_id": sid, "detached": mount_slug, "verification": outcome.status, "warnings": outcome.warnings},
            lambda: click.secho(f"Detached {mount_slug} ({outcome.status}).", fg="green"),
        )


@input_.command("add-competition")
@click.option("--run-id", type=int, default=None)
@click.option("--competition-id", type=int, required=True)
@click.option("--mount-slug", required=True)
def input_add_competition(run_id: int | None, competition_id: int, mount_slug: str) -> None:
    """Attach competition data (verified remote baseline, non-destructive)."""
    ctx = _ctx()
    with guard(ctx):
        cp = _control()
        sid = _need_active_sid(cp, run_id)
        try:
            cp.attach_competition(sid, parse_positive_id(competition_id, "--competition-id"), mount_slug)
        except ValueError as exc:
            raise CliError("conflict", str(exc), EXIT.CONFLICT)
        emit(ctx, {"run_id": sid, "competitionId": competition_id, "mountSlug": mount_slug},
             lambda: click.secho(f"Attached competition (mount /kaggle/input/{mount_slug}).",
                                 fg="green"))


@input_.command("list")
@click.option("--run-id", type=int, default=None)
def input_list(run_id: int | None) -> None:
    """List the live data sources currently attached to an active session."""
    ctx = _ctx()
    with guard(ctx):
        cp = _control()
        sid = _need_active_sid(cp, run_id)
        sources = cp.list_sources(sid)
        emit(ctx, {"run_id": sid, "dataSources": sources},
             lambda: ([click.echo(f"{s.get('sourceType','?')}\t{s.get('mountSlug','')}")
                       for s in sources] or [click.echo("No inputs attached.")]))


@input_.command("search")
@click.argument("query")
@click.option("--limit", type=int, default=10, show_default=True)
@click.option("--page", type=int, default=1, show_default=True)
@click.option("--sort", default="RELEVANCE", show_default=True,
              help="RELEVANCE | VOTES | UPDATED | CREATED | HOTTEST")
def input_search(query: str, limit: int, page: int, sort: str) -> None:
    """Search the Kaggle dataset catalog (for the 'Add Input' flow)."""
    from rnt.kaggle.models import SearchPage

    ctx = _ctx()
    with guard(ctx):
        parse_positive_int_opt(limit, "--limit")
        parse_positive_int_opt(page, "--page")
        cp = _control()
        try:
            if hasattr(cp, "search_datasets_page"):
                page_obj = cp.search_datasets_page(query, page=page, page_size=limit, sort_by=sort)
            else:
                hits = cp.search_datasets(query, page_size=limit, sort_by=sort)
                page_obj = SearchPage(items=hits, page=page, total_results=None, has_more=False)
        except ValueError as exc:
            raise CliError("usage", str(exc), EXIT.USAGE)
        shown = page_obj.items[:limit]
        truncated = len(page_obj.items) > limit

        def human() -> None:
            if not shown:
                click.echo("No datasets found.")
                return
            for h in shown:
                size = f"{(h.total_bytes or 0) / 1_048_576:.1f}MB" if h.total_bytes else "?"
                click.echo(f"{h.ref or '?'}\t{size}\t{h.title or ''}")
            if page_obj.has_more or truncated:
                total_str = str(page_obj.total_results) if page_obj.total_results is not None else "many"
                click.echo(f"--- page {page_obj.page} (showing {len(shown)} of ~{total_str}; hasMore={page_obj.has_more or truncated}) ---")

        emit(
            ctx,
            {
                "query": query,
                "page": page_obj.page,
                "totalResults": page_obj.total_results,
                "hasMore": page_obj.has_more,
                "clientTruncated": truncated,
                "results": jsonable(shown),
            },
            human,
        )


# ── versions ───────────────────────────────────────────────────
@click.command(cls=RntCommand)
@click.option("--kernel-id", type=int, default=None, help="Notebook id (else resolved from project binding)")
@click.option("--run-id", type=int, default=None)
def versions(kernel_id: int | None, run_id: int | None) -> None:
    """List notebook versions (QUICK/BATCH, status, runtime)."""
    ctx = _ctx()
    with guard(ctx):
        cp = _control()
        kid = _need_kernel_id(cp, kernel_id, run_id)
        vs = cp.list_versions(kid)

        def human() -> None:
            if not vs:
                click.echo("No versions.")
                return
            for v in vs:
                click.echo(f"v{v.version_number}\t{v.version_type or ''}\t{v.status or ''}\t"
                           f"{v.version_name or ''}")

        emit(ctx, {"kernelId": kid, "versions": jsonable(vs)}, human)


# ── diff ───────────────────────────────────────────────────────
@click.command(cls=RntCommand)
@click.option("--kernel-id", type=int, default=None)
@click.option("--run-id", type=int, default=None)
@click.option("--version", "version_number", type=int, required=True, help="Version to diff against")
def diff(kernel_id: int | None, run_id: int | None, version_number: int) -> None:
    """Diff the draft against a previous version (restricted on Kaggle public API)."""
    from rnt.kaggle.rpc import ForbiddenError

    ctx = _ctx()
    with guard(ctx):
        ver = parse_positive_id(version_number, "--version")
        cp = _control()
        kid = _need_kernel_id(cp, kernel_id, run_id)
        try:
            result = cp.compute_diff(kid, ver)
        except ForbiddenError:
            raise CliError(
                "restricted_endpoint",
                "ComputeKernelDiff is restricted on Kaggle's public API (HTTP 403 PERMISSION_DENIED).",
                EXIT.REMOTE,
                reason="restricted_endpoint",
                remediation="Compare notebook changes locally with git diff until Kaggle exposes a public diff RPC.",
            ) from None
        emit(ctx, {"kernelId": kid, "version": version_number, "diff": result},
             lambda: click.echo(result))


# ── logs ───────────────────────────────────────────────────────
@click.command(cls=RntCommand)
@click.option("--run-id", type=int, default=None)
def logs(run_id: int | None) -> None:
    """Fetch batch-run console logs for a session (restricted on Kaggle public API)."""
    from rnt.kaggle.rpc import ForbiddenError

    ctx = _ctx()
    with guard(ctx):
        cp = _control()
        sid = _need_historical_sid(cp, run_id)
        try:
            result = cp.get_session_log(sid)
        except ForbiddenError:
            raise CliError(
                "restricted_endpoint",
                "GetKernelSessionLog is restricted on Kaggle's public API (HTTP 403 PERMISSION_DENIED; Kaggle Web uses Firebase Firestore).",
                EXIT.REMOTE,
                reason="restricted_endpoint",
                remediation="Inspect batch run output files via `rnt output ls --run-id <id>` or Kaggle Web.",
            ) from None
        emit(ctx, {"run_id": sid, "log": result}, lambda: click.echo(result))


# ── commit ─────────────────────────────────────────────────────
@click.command(cls=RntCommand)
@click.option("--quick", is_flag=True, help="Quick Save (frozen snapshot, no re-exec)")
@click.option("--run-all", is_flag=True, help="Save & Run All (cloud BATCH) — disabled in CLI")
@click.option("--run-id", type=int, default=None)
def commit(quick: bool, run_all: bool, run_id: int | None) -> None:
    """Create a notebook version.

    `--quick` runs CompleteQuickSession on an active session (`requested` state).
    `--run-all` stays experimental SDK-only because full notebook text assembly
    cannot be guaranteed headlessly without notebook source synchronization."""
    ctx = _ctx()
    with guard(ctx):
        cp = _control()
        if run_all:
            raise CliError(
                "unsupported",
                "`--run-all` (CommitAndRun) requires script text + sequence + compute; use experimental SDK `Rnt().versions.commit(...)`.",
                EXIT.USAGE,
            )
        if not quick:
            raise CliError("usage", "pass --quick", EXIT.USAGE)
        sid = _need_active_sid(cp, run_id)
        cp.quick_save(sid)
        emit(ctx, {"run_id": sid, "mode": "quick", "status": "requested"},
             lambda: click.secho("Quick Save requested.", fg="green"))


# ── output ls [--tree] ─────────────────────────────────────────
@click.group(cls=RntGroup)
def output() -> None:
    """Inspect remote /kaggle/working outputs (list; use `rnt pull` to fetch)."""


@output.command("ls")
@click.option("--tree", is_flag=True, help="Hierarchical listing")
@click.option("--run-id", type=int, default=None, help="Session id (defaults to active/cached)")
@click.option("--live", is_flag=True, help="List live files in remote_output_dir (out-of-band via HTTP proxy)")
@click.option("--include-synced", is_flag=True, help="With --live, include files under synced remote_root")
@click.option("--project-dir", type=click.Path(exists=True, path_type=Path), default=None)
def output_ls(
    tree: bool,
    run_id: int | None,
    live: bool,
    include_synced: bool,
    project_dir: Path | None,
) -> None:
    """List persisted session outputs (or live /kaggle/working files with `--live`)."""
    ctx = _ctx()
    with guard(ctx):
        if live and run_id is not None:
            raise CliError(
                "usage",
                "Cannot combine `--live` with `--run-id`; `--live` inspects the active project route.",
                EXIT.USAGE,
            )

        if live:
            from rnt.cli.main import _build_cli_puller

            puller, sess = _build_cli_puller(project_dir, transport="auto", allow_ws_fallback=True)
            if sess is not None:
                plan = sess.plan_pull("*", include_synced=include_synced, allow_partial=True)
            else:
                plan = puller.plan_pull("*", include_synced=include_synced, allow_partial=True)

            live_files = [
                {
                    "path": it.path,
                    "size": it.size,
                    "url": None,
                    "file_type": it.source_type,
                    "last_modified": it.last_modified,
                }
                for it in plan.matched
            ]

            def human_live() -> None:
                if not live_files:
                    click.echo(f"No live output files in {plan.remote_root} (source={plan.source}).")
                    return
                for f in live_files:
                    sz = f"{(f['size'] or 0) / 1024:.1f}KB" if f["size"] is not None else ""
                    click.echo(f"{f['path']}\t{sz}")
                if plan.excluded:
                    click.secho(f"  ({len(plan.excluded)} excluded synced/internal file(s); pass --include-synced to view)", fg="yellow")

            emit(
                ctx,
                {
                    "run_id": plan.run_id,
                    "source": f"live_{plan.source}",
                    "remote_root": plan.remote_root,
                    "complete": plan.discovery_complete,
                    "symlink_visibility": plan.symlink_visibility,
                    "excluded_count": len(plan.excluded),
                    "warnings": plan.warnings,
                    "files": live_files,
                },
                human_live,
            )
            return

        cp = _control()
        sid = _need_historical_sid(cp, run_id)   # persisted outputs require kernelSessionId, not notebook id
        complete: bool = True
        inc_reason: str | None = None
        if tree:
            files = cp.list_output_tree(sid)
        elif callable(getattr(cp, "list_session_output_checked", None)):
            page = cp.list_session_output_checked(sid)
            files = page.files
            complete = page.complete
            inc_reason = page.incomplete_reason
        else:
            files = cp.list_session_output(sid)

        def human() -> None:
            if not files:
                click.echo("No persisted session output files (note: use `rnt output ls --live` for unsaved `/kaggle/working` files).")
            else:
                for f in files:
                    size = f"{(f.size or 0) / 1024:.1f}KB" if f.size else ""
                    click.echo(f"{f.path}\t{size}")
            if not complete:
                click.secho(f"Warning: persisted output listing may be incomplete ({inc_reason}).", fg="yellow")

        payload: dict[str, Any] = {
            "run_id": sid,
            "source": "control_plane_persisted",
            "complete": complete,
            "files": jsonable(files),
        }
        if inc_reason:
            payload["incomplete_reason"] = inc_reason
        emit(ctx, payload, human)


# ── rules status/accept ────────────────────────────────────────
@click.group(cls=RntGroup)
def rules() -> None:
    """Competition rules acceptance (per notebook)."""


def _resolve_rules_target(cp: ControlPlane, kernel_id: int | None, run_id: int | None) -> dict[str, int]:
    """Resolve explicit or bound rules target BEFORE dispatching any competition read/consent RPC."""
    from rnt.auth.lifecycle import LifecycleError

    if kernel_id is not None:
        return {"kernel_id": _need_kernel_id(cp, kernel_id, run_id)}
    if run_id is not None:
        return {"session_id": parse_positive_id(run_id, "--run-id")}

    # Resolve bound notebook first (works even when stopped); only fall back to `_need_sid` when
    # notebook resolution failed because no bound/cached kernel exists (never after RPC dispatch).
    try:
        kid = _need_kernel_id(cp, None, None)
        return {"kernel_id": kid}
    except LifecycleError as exc:
        if exc.reason not in ("not_connected", "unbound_project", "not_found"):
            raise
    except CliError as exc:
        if exc.error_type not in ("not_connected", "not_found"):
            raise
    return {"session_id": _need_sid(None)}


@rules.command("status")
@click.option("--kernel-id", type=int, default=None, help="Notebook id")
@click.option("--run-id", type=int, default=None, help="Session id (defaults to cached)")
def rules_status(kernel_id: int | None, run_id: int | None) -> None:
    """Show which competition rules this notebook still needs accepted."""
    ctx = _ctx()
    with guard(ctx):
        cp = _control()
        target = _resolve_rules_target(cp, kernel_id, run_id)
        pending = cp.competitions_requiring_acceptance(**target)

        def human() -> None:
            if not pending:
                click.secho("All competition rules accepted.", fg="green")
            else:
                click.secho(f"{len(pending)} competition(s) need acceptance:", fg="yellow")
                for c in pending:
                    click.echo(f"  {c}")

        emit(ctx, {"accepted": not pending, "pending": pending}, human)


@rules.command("accept")
@click.option("--competition-id", type=int, required=True)
@click.option("--kernel-id", type=int, default=None)
@click.option("--run-id", type=int, default=None)
def rules_accept(competition_id: int, kernel_id: int | None, run_id: int | None) -> None:
    """Accept competition rules (requires explicit/bound target)."""
    ctx = _ctx()
    with guard(ctx):
        cp = _control()
        cid = parse_positive_id(competition_id, "--competition-id")
        target = _resolve_rules_target(cp, kernel_id, run_id)
        cp.accept_rules(cid, **target)
        emit(ctx, {"competitionId": cid, "accepted": True},
             lambda: click.secho("Accepted.", fg="green"))


# ── session show/set (read-only metadata; opt-in --draft) ─────
@click.group(cls=RntGroup)
def session() -> None:
    """Inspect or change a notebook's draft compute settings."""


def _draft_settings(cp: ControlPlane, kernel_id: int) -> dict:
    draft = (cp.get_session(kernel_id) or {}).get("draft", {}) or {}
    return (draft.get("blob", {}) or {}).get("settings", {}) or {}


@session.command("show")
@click.option("--kernel-id", type=int, default=None)
@click.option("--run-id", type=int, default=None)
@click.option("--draft", "include_draft", is_flag=True,
              help="Also query GetOrCreateKernelSession for draft compute settings")
def session_show(kernel_id: int | None, run_id: int | None, include_draft: bool) -> None:
    """Show read-only notebook & active session info (pass --draft for draft settings)."""
    ctx = _ctx()
    with guard(ctx):
        cp = _control()
        kid = _need_kernel_id(cp, kernel_id, run_id)
        meta = cp.resolve_kernel_by_id(kid) if hasattr(cp, "resolve_kernel_by_id") else {}
        sl = cp.list_sessions() if hasattr(cp, "list_sessions") else None
        active = [s for s in (sl.sessions if sl else []) if s.kernel_id == kid]

        draft_settings: dict = {}
        if include_draft:
            draft_settings = _draft_settings(cp, kid)

        data = {
            "kernelId": kid,
            "slug": meta.get("slug"),
            "mostRecentRunId": meta.get("mostRecentRunId"),
            "dockerImagePinningType": meta.get("dockerImagePinningType"),
            "originalDockerImageId": meta.get("originalDockerImageId"),
            "activeRuns": jsonable(active),
            "inventoryComplete": sl.is_complete if sl is not None else None,
            "draftIncluded": include_draft,
            "accelerator": draft_settings.get("accelerator"),
            "isGpuEnabled": draft_settings.get("isGpuEnabled"),
            "isInternetEnabled": draft_settings.get("isInternetEnabled"),
            "dockerImageVersionId": draft_settings.get("dockerImageVersionId"),
            "language": draft_settings.get("language"),
        }

        def human() -> None:
            click.echo(f"notebook:     {kid} ({data['slug'] or '?'})")
            click.echo(f"active runs:  {[s.run_id for s in active] if active else 'none'}")
            click.echo(f"docker pin:   {data['dockerImagePinningType'] or 'unknown'}")
            if include_draft:
                click.echo(f"accelerator:  {data['accelerator']}")
                click.echo(f"internet:     {data['isInternetEnabled']}")
                click.echo(f"docker image: {data['dockerImageVersionId']}")
            else:
                click.echo("draft:        not fetched (read-only; pass --draft to inspect draft settings)")

        emit(ctx, data, human)


@session.command("set")
@click.option("--kernel-id", type=int, default=None)
@click.option("--run-id", type=int, default=None)
@click.option("--accelerator", default=None, help="gpu, p100, tpu_v3, cpu, ...")
@click.option("--internet/--no-internet", "internet", default=None,
              help="Toggle internet on the draft")
@click.option("--persist/--no-persist", "persist", default=None,
              help="Toggle variables+files persistence")
@click.option("--docker-image", type=int, default=None, help="dockerImageVersionId to pin (experimental)")
@click.option("--experimental", is_flag=True, help="Explicitly allow unverified --docker-image mutation")
def session_set(kernel_id, run_id, accelerator, internet, persist, docker_image, experimental) -> None:
    """Change draft compute settings (atomic UpdateKernelDraft or standalone --persist)."""
    ctx = _ctx()
    with guard(ctx):
        from rnt.client import resolve_accelerator

        has_draft_flags = (accelerator is not None or internet is not None or docker_image is not None)
        if persist is not None and has_draft_flags:
            raise CliError(
                "usage",
                "Cannot combine `--persist` with `--accelerator`/`--internet`/`--docker-image` in one call (separate RPCs).",
                EXIT.USAGE,
            )
        if docker_image is not None and not experimental:
            raise CliError(
                "unsupported",
                "`--docker-image` is gated behind `--experimental` (ListDockerImages exposes pinning types without selectable version IDs).",
                EXIT.USAGE,
            )
        if not has_draft_flags and persist is None:
            raise CliError(
                "usage",
                "nothing to set; pass --accelerator/--internet or --persist",
                EXIT.USAGE,
            )
        if docker_image is not None:
            parse_positive_id(docker_image, "--docker-image")

        cp = _control()
        kid = _need_kernel_id(cp, kernel_id, run_id)
        changed: dict = {}

        if persist is not None:
            cp.set_persistence(kid, files_and_variables=persist)
            changed["persistence"] = persist
        else:
            enum = None
            if accelerator is not None:
                try:
                    enum = resolve_accelerator(accelerator)
                except ValueError as exc:
                    raise CliError("usage", str(exc), EXIT.USAGE)
            cp.update_draft_settings(
                kid,
                accelerator=enum,
                internet=internet,
                docker_image_version_id=docker_image,
            )
            if enum is not None:
                changed["accelerator"] = enum
            if internet is not None:
                changed["isInternetEnabled"] = internet
            if docker_image is not None:
                changed["dockerImageVersionId"] = docker_image

        emit(ctx, {"kernelId": kid, "changed": changed},
             lambda: click.secho(f"Updated: {changed}", fg="green"))


def register_control_commands(cli_group) -> None:
    for cmd in (top, ps, down, keepalive, versions, diff, logs, commit):
        cli_group.add_command(cmd)
    cli_group.add_command(input_, name="input")
    cli_group.add_command(output, name="output")
    cli_group.add_command(rules, name="rules")
    cli_group.add_command(session, name="session")

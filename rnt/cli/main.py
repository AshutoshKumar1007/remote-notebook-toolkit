"""Click CLI for rnt — Local-first Kaggle development toolkit.

Session lifecycle:
  rnt auth / up / connect / status / disconnect / url
Development loop:
  rnt sync / sync-status / snapshot / exec / interrupt / pull / restart / repl
Control plane (headless):
  rnt top / ps / down / keepalive / input / versions / diff / logs / commit /
  output / rules / session

`--json` emits one strict JSON envelope on stdout across every command, parse
error, `--version`, and `--help` (diagnostics/progress go to stderr). Only `repl`
is interactive and rejects `--json` cleanly with `EXIT.USAGE`.
"""

from __future__ import annotations

import codeop
import sys
from pathlib import Path

import click

from rnt import __version__
from rnt.cli._io import (
    EXIT,
    CliError,
    RntRootGroup,
    emit,
    fail,
    guard,
    json_enabled,
    parse_finite_float_opt,
    parse_positive_int_opt,
    progress,
    rnt_version_option,
)
from rnt.logging import configure_cli_logging

_session = None
_session_scope: tuple[Path, str] | None = None


def _current_scope() -> tuple[Path, str]:
    from rnt.auth._private_store import PrivateStateStore
    from rnt.auth.lifecycle import resolve_config_dir

    cfg = resolve_config_dir().resolve(strict=False)
    try:
        gen = PrivateStateStore(cfg).get_generation()
    except Exception:
        gen = ""
    return (cfg, gen)


def _ctx() -> click.Context:
    return click.get_current_context()


def _print_output(name: str, text: str) -> None:
    if name == "stderr":
        click.secho(text, fg="red", nl=False, err=True)
    else:
        click.echo(text, nl=False)


def _render_non_stream_event(rec, seen: set[int] | None = None) -> None:
    from rnt.kernel.execution import DisplayOutput

    if isinstance(rec, DisplayOutput):
        if seen is not None:
            if id(rec) in seen:
                return
            seen.add(id(rec))
        plain = rec.plain_text()
        if plain:
            click.echo(plain if plain.endswith("\n") else f"{plain}\n", nl=False)
        elif rec.data:
            click.echo(f"[display_data: {rec.mime_summary()}]")


def _flush_unrendered_displays(result, seen: set[int]) -> None:
    for rec in getattr(result, "outputs", ()):
        _render_non_stream_event(rec, seen)


def _execution_payload(result, extra: dict | None = None) -> dict:
    to_dict = getattr(result, "to_public_dict", None)
    data = to_dict() if callable(to_dict) else {
        "success": result.success,
        "status": result.status,
        "stdout": result.stdout,
        "stderr": result.stderr,
    }
    if extra:
        data.update(extra)
    return data


_STALE_RECONNECT_REASONS = frozenset({"proxy_not_found", "ws_handshake_failed", "proxy_unreachable"})


def _get_session(project_dir: Path | None = None, *, bootstrap: bool = False):
    """Return the live session scoped strictly to this project root and active config scope.

    Reconnect executes zero setup/bootstrap code by default (`bootstrap=False`).
    Propagates config, state-store, auth, redirect, and bootstrap errors
    cleanly while treating dead/unreachable cached routes as disconnected.
    """
    global _session, _session_scope
    from rnt.auth.credentials import CredentialStore
    from rnt.auth.lifecycle import resolve_project_root
    from rnt.kernel.connection import ConnectionError_
    from rnt.session import InteractiveSession

    root = resolve_project_root(project_dir, require_toml=False)
    cur_scope = _current_scope()
    if _session is not None and _session.connected:
        if Path(_session.project_dir).resolve() == root.resolve() and _session_scope == cur_scope:
            return _session
        _session.disconnect()
        _session = None
        _session_scope = None

    cached = CredentialStore().load_session(project_root=root, allow_unbound=True)
    if cached and cached.proxy_url:
        try:
            on_out = None if json_enabled(_ctx()) else _print_output
            _session = InteractiveSession.connect(
                cached.proxy_url, project_dir=root, on_output=on_out, bootstrap=bootstrap
            )
            _session_scope = cur_scope
            return _session
        except ConnectionError_ as exc:
            if exc.reason not in _STALE_RECONNECT_REASONS:
                raise
            progress(_ctx(), f"Cached session reconnect skipped ({exc.reason})", suppress_in_json=True)
        except TimeoutError:
            progress(_ctx(), "Cached session reconnect timed out", suppress_in_json=True)

    raise CliError(
        "not_connected",
        "Not connected for this project. Run `rnt up` or `rnt connect --url-stdin`.",
        EXIT.NOT_CONNECTED,
        reason="not_connected",
    )


def _print_session(session) -> None:
    st = session.status()
    kid = str(st.get("kernel_id") or "")
    click.echo(f"  Kernel:  {kid[:12]}{'...' if len(kid) > 12 else ''}")
    click.echo(f"  Project: {st['project']}")
    click.echo(f"  Sync:    {st['sync_root']}")


@click.group(cls=RntRootGroup)
@rnt_version_option(__version__, prog_name="rnt")
@click.option("-v", "--verbose", count=True, help="Increase diagnostic verbosity (-v INFO, -vv DEBUG, to stderr)")
@click.option("--json", "json_", is_flag=True, help="Machine-readable JSON on stdout")
@click.pass_context
def cli(ctx: click.Context, verbose: int, json_: bool) -> None:
    """rnt — Local-first remote notebook development toolkit for Kaggle."""
    obj = ctx.ensure_object(dict)
    obj["verbose"] = verbose
    obj["json"] = bool(obj.get("json") or json_)
    configure_cli_logging(verbose)


# ── init ──────────────────────────────────────────────────────
@cli.command()
@click.option("--name", default="", help="Project name")
@click.option("--notebook-url", default=None, help="Optional default Kaggle notebook URL hint")
def init(name: str, notebook_url: str | None) -> None:
    """Initialize a new rnt project (creates rnt.toml without overwriting existing bindings)."""
    ctx = _ctx()
    with guard(ctx):
        from rnt.config import init_config

        try:
            path = init_config(Path.cwd(), name, notebook_url=notebook_url)
        except ValueError as exc:
            raise CliError("usage", str(exc), EXIT.USAGE) from None
        (Path.cwd() / ".rnt").mkdir(exist_ok=True)
        emit(
            ctx,
            {"config": str(path)},
            lambda: (
                click.secho(f"Created {path.name}", fg="green"),
                click.echo("Next: `rnt auth login`, then `rnt up --notebook-url <kaggle-notebook-url>`."),
            ),
        )


# ── auth ──────────────────────────────────────────────────────
@cli.group()
def auth() -> None:
    """Manage explicit browser authentication (`login`, `status`, `logout`)."""


@auth.command("login")
@click.option("--timeout", default=180.0, type=float, help="Seconds to wait for interactive sign-in")
@click.option("--channel", default=None, help="Optional Playwright browser channel (e.g. chrome)")
def auth_login_cmd(timeout: float, channel: str | None) -> None:
    """Sign in explicitly through visible Chromium and verify Kaggle identity."""
    ctx = _ctx()
    with guard(ctx):
        parse_finite_float_opt(timeout, "--timeout", allow_zero=False)
        from rnt.auth.launcher import auth_login

        acc = auth_login(
            timeout=timeout,
            channel=channel,
            progress=lambda m: progress(ctx, m, suppress_in_json=True),
        )
        emit(
            ctx,
            {"authenticated": True, "account": acc.to_public_dict()},
            lambda: click.secho(f"Authenticated as {acc.username} (id={acc.user_id}).", fg="green"),
        )


@auth.command("status")
@click.option("--local-only", is_flag=True, help="Inspect local credentials only without network requests")
def auth_status_cmd(local_only: bool) -> None:
    """Inspect Kaggle web authentication readiness cleanly."""
    ctx = _ctx()
    with guard(ctx):
        from rnt.auth.lifecycle import check_web_auth

        fact = check_web_auth(local_only=local_only)
        failed = (not local_only) and (fact.ready is False)

        def human() -> None:
            status_lbl = "not checked (local-only)" if not fact.checked else ("ready" if fact.ready else "unavailable")
            click.echo(f"Web auth:  {status_lbl} ({fact.reason})")
            if fact.account:
                click.echo(f"Account:   {fact.account.username} (id={fact.account.user_id})")
            click.echo(f"Source:    {fact.observation_source}")

        if failed:
            err_type = (
                "auth"
                if fact.reason in ("auth_required", "no_local_credentials", "login_redirect", "login_interstitial")
                else ("state_error" if fact.reason in ("state_corrupt", "state_busy", "unsupported_state_version") else "remote_error")
            )
            code = EXIT.ERROR if err_type == "state_error" else EXIT.AUTH
            remediation = (
                "Run `rnt auth login` to authenticate in a browser."
                if err_type == "auth"
                else None
            )
            fail(
                ctx,
                err_type,
                f"Web authentication unavailable ({fact.reason}).",
                code,
                reason=fact.reason,
                remediation=remediation,
                data=fact,
                human=human,
                suppress_human_error=True,
            )

        emit(ctx, fact, human)


@auth.command("logout")
@click.option("--purge-profile", is_flag=True, help="Also delete RNT's dedicated browser profile directory")
@click.option("-y", "--yes", is_flag=True, help="Confirm destructive profile purge")
def auth_logout_cmd(purge_profile: bool, yes: bool) -> None:
    """Invalidate local RNT credentials and cached routes cleanly."""
    ctx = _ctx()
    with guard(ctx):
        from rnt.auth.launcher import auth_logout

        if purge_profile and not yes:
            if json_enabled(ctx):
                raise CliError("usage", "pass --yes with --purge-profile in --json mode", EXIT.USAGE)
            yes = click.confirm("Delete RNT's dedicated browser profile directory?")
            if not yes:
                raise CliError("aborted", "Logout cancelled before purging profile.", EXIT.CONFLICT)

        res = auth_logout(purge_profile=purge_profile, yes=yes)
        emit(
            ctx,
            res,
            lambda: (
                click.secho("Logged out of local RNT state.", fg="green"),
                click.echo(f"  Note: {res['note']}"),
            ),
        )


# ── up (project-bound reconnect / bind / gated start) ─────────
@cli.command()
@click.option("--notebook-url", default=None, help="Bind this project to an existing Kaggle notebook URL")
@click.option("--rebind", is_flag=True, help="Change an existing project binding cleanly")
@click.option("--unbind", is_flag=True, help="Remove local project binding without stopping remote compute")
@click.option("--start", is_flag=True, help="Request container provisioning when confirmed inactive")
@click.option("--setup", is_flag=True, help="Explicitly run configured bootstrap commands (only if idle)")
@click.option("--wait", default=0.0, type=float, help="Wait timeout seconds where supported")
@click.option("--accelerator", default=None, help="Requested accelerator: gpu, p100, tpu_v3, cpu, ...")
@click.option("--project-dir", type=click.Path(exists=True, path_type=Path), default=None)
@click.option("--headful", is_flag=True, hidden=True)
@click.option("--force-new", is_flag=True, hidden=True)
@click.option("--teardown-orphans", is_flag=True, hidden=True)
def up(
    notebook_url: str | None,
    rebind: bool,
    unbind: bool,
    start: bool,
    setup: bool,
    wait: float,
    accelerator: str | None,
    project_dir: Path | None,
    headful: bool,
    force_new: bool,
    teardown_orphans: bool,
) -> None:
    """Attach a bound project safely to its existing Kaggle session (zero code on reconnect)."""
    ctx = _ctx()
    global _session, _session_scope
    with guard(ctx):
        parse_finite_float_opt(wait, "--wait", allow_zero=True)
        if force_new:
            raise CliError(
                "usage",
                "`--force-new` has been retired. Use `rnt up` to reconnect, `rnt restart` to reset Python memory, or `rnt up --notebook-url URL --rebind` to switch notebooks.",
                EXIT.USAGE,
            )
        if teardown_orphans:
            raise CliError(
                "usage",
                "`--teardown-orphans` has been retired. Inspect active runs with `rnt ps` and cancel explicitly via `rnt down --run-id <id>`.",
                EXIT.USAGE,
            )
        if headful:
            raise CliError(
                "usage",
                "`--headful` is deprecated; authenticate first with `rnt auth login`, then run `rnt up`.",
                EXIT.USAGE,
            )

        from rnt.auth.lifecycle import reconnect_project, resolve_project_root, unbind_project_notebook
        from rnt.config import ProjectConfig

        if unbind:
            if notebook_url or rebind or start or setup:
                raise CliError("usage", "`--unbind` cannot be combined with bind/connect options.", EXIT.USAGE)
            root = resolve_project_root(project_dir, require_toml=False)
            removed = unbind_project_notebook(project_dir=root)
            if _session is not None and Path(_session.project_dir).resolve() == root.resolve():
                _session.disconnect()
                _session = None
                _session_scope = None
            emit(
                ctx,
                {"unbound": removed is not None, "project_root": str(root)},
                lambda: click.echo(
                    f"Unbound project locally ({removed.owner}/{removed.slug}). Remote runs untouched."
                    if removed
                    else "Project had no local binding."
                ),
            )
            return

        # If unbound and no --notebook-url supplied, surface rnt.toml hint cleanly instead of auto-binding.
        if not notebook_url:
            try:
                root_hint = resolve_project_root(project_dir, require_toml=False)
                cfg_hint = ProjectConfig.load(root_hint)
                from rnt.auth._private_store import PrivateStateStore
                from rnt.auth.lifecycle import resolve_config_dir

                if PrivateStateStore(resolve_config_dir()).get_binding(root_hint) is None and cfg_hint.notebook_url:
                    raise CliError(
                        "not_connected",
                        f"Project is not bound yet (rnt.toml hints at {cfg_hint.notebook_url}). Confirm binding with `rnt up --notebook-url {cfg_hint.notebook_url}`.",
                        EXIT.NOT_CONNECTED,
                        reason="unbound_project",
                    )
            except CliError:
                raise
            except Exception:
                pass

        on_out = None if json_enabled(ctx) else _print_output
        outcome = reconnect_project(
            project_dir=project_dir,
            notebook_url=notebook_url,
            rebind=rebind,
            start=start,
            setup=setup,
            accelerator=accelerator,
            wait=wait,
            on_output=on_out,
        )
        _session = outcome.session
        _session_scope = _current_scope()

        def human() -> None:
            click.secho(
                f"Reconnected to {outcome.binding.owner}/{outcome.binding.slug} (run {outcome.run_id}).",
                fg="green",
            )
            for w in outcome.warnings:
                click.secho(f"  Warning: {w}", fg="yellow")
            _print_session(_session)

        emit(ctx, outcome, human)


# ── connect ───────────────────────────────────────────────────
@cli.command()
@click.option("--cached", is_flag=True, help="Attach to the project's bound cached proxy route")
@click.option("--url-stdin", is_flag=True, help="Read VS Code proxy URL cleanly from stdin")
@click.option("--url", default=None, help="Deprecated: exposes token in process args; prefer --url-stdin")
@click.option("--setup", is_flag=True, help="Run configured bootstrap setup after connecting")
@click.option("--project-dir", type=click.Path(exists=True, path_type=Path), default=None,
              help="Project directory (default: nearest rnt.toml / cwd)")
def connect(
    cached: bool,
    url_stdin: bool,
    url: str | None,
    setup: bool,
    project_dir: Path | None,
) -> None:
    """Attach manually to a Kaggle kernel without executing surprise setup code."""
    ctx = _ctx()
    global _session, _session_scope
    with guard(ctx):
        if cached and (url_stdin or url is not None):
            raise CliError("usage", "Cannot combine `--cached` with `--url-stdin` or `--url`.", EXIT.USAGE)
        if url_stdin and url is not None:
            raise CliError("usage", "Cannot combine `--url-stdin` with `--url`.", EXIT.USAGE)

        from rnt.auth.lifecycle import attach_proxy_url, reconnect_project

        on_out = None if json_enabled(ctx) else _print_output

        if cached:
            outcome = reconnect_project(
                project_dir=project_dir,
                setup=setup,
                on_output=on_out,
            )
            _session = outcome.session
            _session_scope = _current_scope()
            emit(ctx, outcome, lambda: (click.secho("Attached from cached bound route.", fg="green"), _print_session(_session)))
            return

        if url_stdin:
            raw_url = sys.stdin.read().strip()
            if not raw_url:
                raise CliError("usage", "Empty proxy URL on stdin.", EXIT.USAGE)
        elif url is not None:
            progress(ctx, "Warning: `--url` places proxy capability in process args; prefer `--url-stdin`.", suppress_in_json=True)
            raw_url = url
        else:
            if json_enabled(ctx) or not sys.stdin.isatty():
                raise CliError("usage", "Specify `--cached` or pipe the proxy URL via `--url-stdin`.", EXIT.USAGE)
            raw_url = click.prompt("Kaggle VS Code Compatible URL", hide_input=True)

        progress(ctx, "Connecting...", suppress_in_json=False)
        sess, route = attach_proxy_url(
            raw_url,
            project_dir=project_dir,
            setup=setup,
            on_output=on_out,
        )

        _session = sess
        _session_scope = _current_scope()
        emit(
            ctx,
            {"attached": True, "bound_mode": route.bound_mode, "run_id": route.run_id, "session": _session.status()},
            lambda: (click.secho("Connected!", fg="green"), _print_session(_session)),
        )


# ── status ────────────────────────────────────────────────────
@cli.command()
@click.option("--local-only", is_flag=True, help="Report cached local state without network probes")
@click.option("--project-dir", type=click.Path(exists=True, path_type=Path), default=None)
def status(local_only: bool, project_dir: Path | None) -> None:
    """Show separated local, web-auth, bound-target, and setup status facts."""
    ctx = _ctx()
    with guard(ctx):
        from rnt.auth.lifecycle import status_report

        active_sess = _session if (_session is not None and _session_scope == _current_scope()) else None
        rep = status_report(
            project_dir=project_dir,
            local_only=local_only,
            attached_session=active_sess,
        )

        def human() -> None:
            b = rep.local.binding
            w = rep.web
            t = rep.target
            click.echo(f"Project:    {rep.local.project_root}")
            click.echo(f"Binding:    {f'{b.owner}/{b.slug} (id={b.notebook_id})' if b else 'unbound'}")
            if w.checked:
                q_str = (
                    f" | GPU {w.quota_gpu_remaining_h:.1f}h/{w.quota_gpu_total_h:.1f}h"
                    if w.quota_gpu_remaining_h is not None and w.quota_gpu_total_h is not None
                    else ""
                )
                acct = f"{w.account.username} " if w.account else ""
                click.echo(f"Web auth:   {'ready' if w.ready else 'unavailable'} {acct}({w.reason}){q_str}")
            else:
                click.echo(f"Web auth:   not checked ({w.reason})")
            click.echo(
                f"Target:     run={t.run_id or 'none'} kernel={t.kernel_id or 'unknown'} "
                f"state={t.execution_state} continuity={t.runtime_continuity} ({t.reason})"
            )
            click.echo(f"Setup:      {rep.setup.mode} ({rep.setup.reason})")
            if rep.local.legacy_auth_present or rep.local.legacy_session_present:
                click.secho("Legacy state detected (auth.json / session.json); run `rnt auth login` cleanly.", fg="yellow")

        if rep.failures:
            # Precedence (Plan 07 §4E / Plan 23 §3B): local > conflict > auth > remote > missing > disconnected
            if rep.local.error or any(f.startswith("local:") for f in rep.failures):
                code = EXIT.ERROR
                err_type = "state_error"
                reason = rep.local.error or "local_state_error"
            elif any(f.startswith("target:multiple") or "conflict" in f for f in rep.failures):
                code = EXIT.CONFLICT
                err_type = "conflict"
                reason = rep.target.reason or "conflict"
            elif any(f.startswith(("web:auth", "web:no_local", "web:interaction")) for f in rep.failures):
                code = EXIT.AUTH
                err_type = "auth"
                reason = rep.web.reason or "auth_required"
            elif any(f.startswith("web:") or f.startswith("target:inventory") or f == "target:remote_error" for f in rep.failures):
                code = EXIT.REMOTE
                err_type = "remote_error"
                reason = rep.failures[0].split(":", 1)[1] if ":" in rep.failures[0] else "remote_error"
            else:
                code = EXIT.NOT_CONNECTED
                err_type = "not_connected"
                reason = rep.target.reason or "not_connected"

            remediation = "Run `rnt auth login` to authenticate in a browser." if code == EXIT.AUTH else None
            fail(
                ctx,
                err_type,
                "; ".join(rep.failures),
                code,
                reason=reason,
                remediation=remediation,
                data=rep,
                human=human,
                suppress_human_error=True,
            )

        emit(ctx, rep, human)


# ── sync ──────────────────────────────────────────────────────
def _build_local_sync_engine(project_dir: Path | None = None):
    """Build a standalone SyncEngine without attaching a WebSocket or running bootstrap."""
    from rnt.auth.credentials import CredentialStore
    from rnt.auth.lifecycle import resolve_project_root
    from rnt.config import ProjectConfig
    from rnt.sync.engine import SyncEngine
    from rnt.sync.manifest import IgnoreRules

    root = resolve_project_root(project_dir, require_toml=False)
    cfg = ProjectConfig.load(root)
    sync_root = (root / cfg.sync_root).resolve()
    auto_ignore: list[str] = []
    try:
        auto_ignore.append(str((root / cfg.output_dir).resolve().relative_to(sync_root)))
    except ValueError:
        pass
    ignore = IgnoreRules.merge(
        rntignore_path=sync_root / ".rntignore",
        extra_patterns=cfg.ignore_patterns,
        auto_ignore_dirs=auto_ignore,
    )
    cached = CredentialStore().load_session(project_root=root, allow_unbound=True)
    return SyncEngine(
        None,
        sync_root=sync_root,
        remote_root=cfg.remote_root,
        rnt_dir=root / ".rnt",
        ignore=ignore,
        follow_symlinks=cfg.follow_symlinks,
        target_run_id=getattr(cached, "run_id", None) if cached else None,
        proxy_base=getattr(cached, "proxy_url", None) if cached else None,
    )


@cli.command()
@click.option("--full", is_flag=True, help="Re-send all selected files cleanly")
@click.option("--dry-run", is_flag=True, help="Preview local delta and assumptions without connecting")
@click.option("--verify-only", is_flag=True, help="Compare remote hashes read-only against local snapshot")
@click.option("--wait", default=0.0, type=float, help="Wait up to N seconds if kernel is busy")
@click.option("--reload", "reload_modules", multiple=True,
              help="Opt-in pure-Python module to reload after publish (repeatable)")
def sync(
    full: bool,
    dry_run: bool,
    verify_only: bool,
    wait: float,
    reload_modules: tuple[str, ...],
) -> None:
    """Verify and publish local files to the Kaggle kernel (no bootstrap side effects)."""
    ctx = _ctx()
    with guard(ctx):
        parse_finite_float_opt(wait, "--wait", allow_zero=True)
        if dry_run:
            engine = _build_local_sync_engine()
            plan = engine.plan(full=full)

            def human_dry() -> None:
                click.secho(f"Dry run (rev {plan.revision}) -> {plan.remote_root}", fg="cyan")
                click.echo(f"  Changes:   {plan.diff.summary()} (~{plan.estimated_bytes} B)")
                for w in plan.warnings:
                    click.secho(f"  Note:      {w}", fg="yellow")

            emit(ctx, plan.to_dict(), human_dry)
            return

        session = _get_session(bootstrap=False)
        progress(ctx, "Syncing...")

        from rnt.sync.engine import SyncOptions
        policy = "reload" if reload_modules else "files"
        opts = SyncOptions(
            full=full,
            wait=wait,
            policy=policy,
            reload_modules=list(reload_modules),
            verify_only=verify_only,
        )
        res = session.publish(opts)
        if not res.ok:
            raise CliError("drift", f"Remote files differ: {res.diff.summary()}", EXIT.CONFLICT)

        def human() -> None:
            pub = res.publication
            click.secho(
                f"Sync ({pub.status}, rev {pub.revision}): {pub.summary}",
                fg="green",
            )
            for w in pub.warnings:
                click.secho(f"  Warning: {w}", fg="yellow")
            for hz in res.activation.hazards:
                click.secho(f"  Runtime hazard: {hz.get('advice')}", fg="yellow")

        emit(ctx, res.to_dict(), human)


# ── sync-status (non-blocking, out-of-band) ──────────────────
@cli.command("sync-status")
@click.option("--local-only", is_flag=True, help="Report local snapshot state without network calls")
def sync_status(local_only: bool) -> None:
    """Non-blocking, out-of-band sync & kernel readiness status (never touches shell)."""
    ctx = _ctx()
    with guard(ctx):
        engine = _build_local_sync_engine()
        rep = engine.status(local_only=local_only)

        def human() -> None:
            click.echo(f"Target run:    {rep.target_run_id or 'none'}  ({rep.remote_root})")
            click.echo(f"Kernel:        {rep.kernel_id or 'unknown'}  [{rep.execution_state}] ({rep.observation_source})")
            if rep.observation_error:
                click.secho(f"Probe note:    {rep.observation_error}", fg="yellow")
            click.echo(f"Local rev:     {rep.local_rev}  ({rep.local_summary})")
            click.echo(f"Last synced:   {rep.last_synced_rev or 'never'}  (sync_id={rep.last_sync_id or 'none'})")
            if rep.target_mismatch:
                click.secho("Target mismatch: local manifest belongs to a different run/root", fg="yellow")
            if rep.journal_pending:
                click.secho("Pending journal: previous sync did not finish cleanly; run `rnt sync`", fg="yellow")

        emit(ctx, rep.to_dict(), human)


# ── exec ──────────────────────────────────────────────────────
@cli.command("exec")
@click.argument("code", required=False, default="")
@click.option("--timeout", default=600, type=float, help="Timeout in seconds")
@click.option("--sync", "do_sync", is_flag=True, help="Publish & check module freshness before executing")
@click.option("--wait", default=0.0, type=float, help="With --sync, wait up to N seconds if kernel is busy")
@click.option("--reload", "reload_modules", multiple=True,
              help="With --sync, opt-in module(s) to reload cleanly before executing")
@click.option("--call", "call_target", default=None,
              help="With --sync, invoke freshly resolved module:callable (e.g. mypkg.train:fit)")
def exec_code(
    code: str,
    timeout: float,
    do_sync: bool,
    wait: float,
    reload_modules: tuple[str, ...],
    call_target: str | None,
) -> None:
    """Execute Python code on the Kaggle kernel."""
    ctx = _ctx()
    with guard(ctx):
        parse_finite_float_opt(timeout, "--timeout", allow_zero=False)
        parse_finite_float_opt(wait, "--wait", allow_zero=True)
        if not code and not call_target:
            raise CliError("usage", "Provide Python CODE or --call module:func.", EXIT.USAGE)

        session = _get_session(bootstrap=False)
        on_out = None if json_enabled(ctx) else _print_output
        seen_displays: set[int] = set()
        on_ev = None if json_enabled(ctx) else (lambda rec: _render_non_stream_event(rec, seen_displays))

        if do_sync or call_target or reload_modules:
            try:
                sync_res, result = session.execute_synced(
                    code or None,
                    call_target=call_target,
                    timeout=timeout,
                    on_output=on_out,
                    on_event=on_ev,
                    wait=wait,
                    reload_modules=list(reload_modules),
                )
            except ValueError as exc:
                raise CliError("usage", str(exc), EXIT.USAGE)
            data = _execution_payload(result, {"sync": sync_res.to_dict()})
        else:
            result = session.execute(code, timeout=timeout, on_output=on_out, on_event=on_ev)
            data = _execution_payload(result)

        if not json_enabled(ctx):
            _flush_unrendered_displays(result, seen_displays)

        if result.success:
            if getattr(result, "truncated", False) and not json_enabled(ctx):
                click.secho(
                    f"[output truncated: dropped {getattr(result, 'dropped_bytes', 0)} bytes]",
                    fg="yellow",
                    err=True,
                )
            emit(ctx, data, lambda: click.echo())
            return

        err_obj = getattr(result, "error", None)
        err_msg = (
            f"{err_obj.ename}: {err_obj.evalue}".strip(": ")
            if err_obj is not None
            else f"Cell execution ended with status {result.status!r}"
        )

        def _human_cell_err() -> None:
            if getattr(result, "truncated", False):
                click.secho(
                    f"[output truncated: dropped {getattr(result, 'dropped_bytes', 0)} bytes]",
                    fg="yellow",
                    err=True,
                )
            click.echo()
            click.secho(f"[{result.status}]", fg="red")

        fail(
            ctx,
            "cell_error",
            err_msg,
            EXIT.REMOTE,
            reason="cell_error",
            data=data,
            human=_human_cell_err,
            suppress_human_error=True,
        )


# ── pull ──────────────────────────────────────────────────────
def _build_cli_puller(project_dir: Path | None, *, transport: str, allow_ws_fallback: bool = True):
    """Build an ArtifactPuller directly via HTTP route when eligible (zero WS attach), else via _get_session."""
    from rnt.artifacts.plan import ArtifactError, is_kaggle_working_subpath
    from rnt.artifacts.pull import ArtifactPuller
    import rnt.auth.lifecycle as life_mod
    from rnt.auth._private_store import PrivateStateStore
    from rnt.config import ProjectConfig
    from rnt.sync.manifest import IgnoreRules

    root = life_mod.resolve_project_root(project_dir, require_toml=False)
    config = ProjectConfig.load(root)
    sync_root = (root / config.sync_root).resolve()
    auto_ignore: list[str] = []
    try:
        out_rel = (root / config.output_dir).resolve().relative_to(sync_root)
        auto_ignore.append(str(out_rel))
    except ValueError:
        pass
    ignore = IgnoreRules.merge(
        rntignore_path=sync_root / ".rntignore",
        extra_patterns=config.ignore_patterns,
        auto_ignore_dirs=auto_ignore,
    )

    under_working, _ = is_kaggle_working_subpath(config.remote_output_dir)
    if transport in ("auto", "http") and under_working and _session is None:
        cfg_dir = life_mod.resolve_config_dir()
        state = PrivateStateStore(cfg_dir)
        acct = state.get_verified_account()
        acct_key = str(acct.user_id) if acct is not None else None
        binding = state.get_binding(root, account_key=acct_key) if acct_key else None
        route = state.get_route(
            root,
            allow_unbound=True,
            expected_account_key=acct_key,
            expected_notebook_id=binding.notebook_id if binding is not None else None,
        )
        if route and route.proxy_url:
            start_gen = state.get_generation()
            expected_run = str(route.run_id)
            expected_nb = route.notebook_id

            def _revalidate() -> None:
                st_cur = PrivateStateStore(life_mod.resolve_config_dir())
                if st_cur.get_generation() != start_gen:
                    raise ArtifactError(
                        "Credentials or login state changed during artifact retrieval.",
                        reason="not_connected",
                        exit_code=3,
                    )
                cur_acct = st_cur.get_verified_account()
                cur_key = str(cur_acct.user_id) if cur_acct is not None else None
                cur_bind = st_cur.get_binding(root, account_key=cur_key) if cur_key else None
                cur_route = st_cur.get_route(
                    root,
                    allow_unbound=True,
                    expected_account_key=cur_key,
                    expected_notebook_id=cur_bind.notebook_id if cur_bind is not None else None,
                )
                if cur_route is None or str(cur_route.run_id) != expected_run or cur_route.notebook_id != expected_nb:
                    raise ArtifactError(
                        "Cached project route changed or was cleared during artifact retrieval.",
                        reason="not_connected",
                        exit_code=3,
                    )

            return (
                ArtifactPuller.from_route(
                    route.proxy_url,
                    remote_output_root=config.remote_output_dir,
                    local_output_dir=(root / config.output_dir).resolve(),
                    run_id=str(route.run_id),
                    sync_root=sync_root,
                    remote_sync_roots=(config.remote_root,),
                    ignore_rules=ignore,
                    rnt_dir=root / ".rnt",
                    route_validator=_revalidate,
                ),
                None,
            )
        if not allow_ws_fallback or transport == "http":
            raise ArtifactError(
                "No valid proxy route cached for this project. Run `rnt up` or `rnt connect --url-stdin`.",
                reason="not_connected",
                exit_code=3,
            )

    session = _get_session(project_dir=root, bootstrap=False)
    return session._puller, session


@cli.command()
@click.argument("pattern", default="*")
@click.option("--output-dir", "-o", type=click.Path(path_type=Path), default=None)
@click.option("--dry-run", is_flag=True, help="Preview matches, budgets, and conflicts without downloading")
@click.option("--include-synced", is_flag=True, help="Include synced source tree under remote_root")
@click.option("--max-bytes", type=int, default=None, help="Maximum cumulative bytes to pull")
@click.option("--wait", default=0.0, type=float, help="Seconds to wait if kernel is busy (WS fallback)")
@click.option("--allow-partial", is_flag=True, help="Pull deterministic subset when over budget")
@click.option("--overwrite", is_flag=True, help="Overwrite differing existing local destination files")
@click.option("--skip-existing", is_flag=True, help="Skip differing existing local destination files")
@click.option(
    "--transport",
    type=click.Choice(["auto", "http", "ws"], case_sensitive=False),
    default="auto",
    help="Transfer channel (auto prefers out-of-band proxy HTTP for /kaggle/working)",
)
@click.option("--project-dir", type=click.Path(exists=True, path_type=Path), default=None)
def pull(
    pattern: str,
    output_dir: Path | None,
    dry_run: bool,
    include_synced: bool,
    max_bytes: int | None,
    wait: float,
    allow_partial: bool,
    overwrite: bool,
    skip_existing: bool,
    transport: str,
    project_dir: Path | None,
) -> None:
    """Pull output files from the Kaggle kernel safely."""
    ctx = _ctx()
    with guard(ctx):
        parse_positive_int_opt(max_bytes, "--max-bytes")
        parse_finite_float_opt(wait, "--wait", allow_zero=True)
        t_mode = transport.lower()
        puller, sess = _build_cli_puller(project_dir, transport=t_mode)
        if sess is not None:
            res = sess.pull_report(
                pattern,
                output_dir=output_dir,
                include_synced=include_synced,
                max_bytes=max_bytes,
                allow_partial=allow_partial,
                overwrite=overwrite,
                skip_existing=skip_existing,
                dry_run=dry_run,
                transport=t_mode,
                wait=wait,
            )
        else:
            res = puller.pull_report(
                pattern,
                output_dir=output_dir,
                include_synced=include_synced,
                max_bytes=max_bytes,
                allow_partial=allow_partial,
                overwrite=overwrite,
                skip_existing=skip_existing,
                dry_run=dry_run,
                transport=t_mode,
                wait=wait,
            )

        def human() -> None:
            if dry_run:
                plan = res.plan
                click.echo(
                    f"Dry run ({res.source}): matched {len(res.matched)} file(s)"
                    + (f" ({plan.requested_bytes} B)" if plan else "")
                    + f" -> {res.dest_dir}"
                )
                if plan and plan.conflicts:
                    click.secho(f"  Conflicts: {plan.conflicts}", fg="yellow")
                if plan and plan.non_portable:
                    click.secho(f"  Non-portable: {plan.non_portable}", fg="red")
                for w in res.warnings:
                    click.secho(f"  Warning: {w}", fg="yellow")
                return
            if res.files:
                click.secho(
                    f"Pulled {len(res.written)} new/updated, {len(res.unchanged)} unchanged ({res.source}):",
                    fg="green",
                )
                for f in res.files:
                    click.echo(f"  {f}")
            else:
                click.echo("No matching files found.")
            for s in res.skipped:
                click.secho(f"  Skipped ({s.reason}): {s.path} ({s.size} B)", fg="yellow")
            for w in res.warnings:
                click.secho(f"  Warning: {w}", fg="yellow")

        emit(ctx, res.to_public_dict(), human)


# ── url (safe metadata default; deliberate --reveal) ──────────
@cli.command()
@click.option("--reveal", is_flag=True, help="Explicitly emit raw capability proxy URL for Jupyter handoff")
@click.option("--project-dir", type=click.Path(exists=True, path_type=Path), default=None)
def url(reveal: bool, project_dir: Path | None) -> None:
    """Print cached route metadata (or raw URL with explicit `--reveal`)."""
    ctx = _ctx()
    with guard(ctx):
        from rnt.auth.credentials import CredentialStore
        from rnt.auth.lifecycle import resolve_project_root

        root = resolve_project_root(project_dir, require_toml=False)
        route = CredentialStore().load_route(project_root=root, allow_unbound=True)
        if not route:
            raise CliError(
                "not_connected",
                "No cached session. Run `rnt up` or `rnt connect --url-stdin`.",
                EXIT.NOT_CONNECTED,
                reason="not_connected",
            )
        if reveal:
            if not json_enabled(ctx):
                click.echo(route.proxy_url)
                return
            emit(
                ctx,
                {
                    "url": route.proxy_url,
                    "host": route.host,
                    "run_id": route.run_id,
                    "bound_mode": route.bound_mode,
                },
            )
            return

        meta = {
            "host": route.host,
            "run_id": route.run_id,
            "kernel_id": route.kernel_id,
            "bound_mode": route.bound_mode,
            "proxy_configured": True,
        }
        emit(
            ctx,
            meta,
            lambda: click.echo(
                f"host={route.host} run_id={route.run_id} mode={route.bound_mode} (pass --reveal for URL)"
            ),
        )


# ── interrupt ─────────────────────────────────────────────────
@cli.command()
@click.option("--no-wait", is_flag=True, help="Return immediately after proxy accepts interrupt signal")
@click.option("--timeout", default=30.0, type=float, help="Seconds to wait for kernel to become idle")
@click.option("--project-dir", type=click.Path(exists=True, path_type=Path), default=None)
def interrupt(no_wait: bool, timeout: float, project_dir: Path | None) -> None:
    """Interrupt active execution on the connected kernel (preserves Python memory)."""
    ctx = _ctx()
    with guard(ctx):
        parse_finite_float_opt(timeout, "--timeout", allow_zero=False)
        session = _get_session(project_dir=project_dir, bootstrap=False)
        progress(ctx, "Sending interrupt signal to kernel...", suppress_in_json=True)
        info = session.interrupt(wait=not no_wait, timeout=timeout)
        emit(
            ctx,
            info,
            lambda: click.secho(
                f"Kernel interrupted (state={info.get('state', 'accepted')}).",
                fg="green",
            ),
        )


# ── restart ───────────────────────────────────────────────────
@cli.command()
@click.option("--timeout", default=60.0, type=float, help="Timeout waiting for restarted kernel idle")
@click.option("--project-dir", type=click.Path(exists=True, path_type=Path), default=None)
def restart(timeout: float, project_dir: Path | None) -> None:
    """Restart the kernel (destroys in-memory Python variables; full sync + bootstrap)."""
    ctx = _ctx()
    with guard(ctx):
        parse_finite_float_opt(timeout, "--timeout", allow_zero=False)
        session = _get_session(project_dir=project_dir, bootstrap=False)
        progress(ctx, "Restarting kernel (in-memory variables will be cleared)...", suppress_in_json=True)
        info = session.restart(timeout=timeout)
        emit(ctx, info,
             lambda: click.secho("Kernel restarted and bootstrapped.", fg="green"))


# ── disconnect ────────────────────────────────────────────────
@cli.command()
@click.option("--forget", is_flag=True, help="Also clear this project's cached proxy route (keeps binding)")
@click.option("--project-dir", type=click.Path(exists=True, path_type=Path), default=None)
def disconnect(forget: bool, project_dir: Path | None) -> None:
    """Close the local connection (does NOT stop the remote container — use `rnt down`)."""
    ctx = _ctx()
    global _session, _session_scope
    with guard(ctx):
        from rnt.auth.lifecycle import resolve_project_root

        root = resolve_project_root(project_dir, require_toml=False)
        if _session:
            _session.disconnect()
            _session = None
            _session_scope = None
        if forget:
            from rnt.auth.credentials import CredentialStore
            CredentialStore().clear(project_root=root)
        emit(ctx, {"disconnected": True, "forgot": forget},
             lambda: click.echo("Disconnected." + (" Cached project route cleared." if forget else "")))


# ── repl ──────────────────────────────────────────────────────
@cli.command()
def repl() -> None:
    """Interactive REPL connected to the kernel ('exit' or Ctrl+D to quit)."""
    ctx = _ctx()
    with guard(ctx):
        if json_enabled(ctx):
            raise CliError("usage", "REPL is interactive and does not support `--json`.", EXIT.USAGE)

        from rnt.kernel.execution import KernelError

        session = _get_session(bootstrap=False)
        click.secho("rnt REPL — connected to Kaggle kernel", fg="cyan")
        click.echo("Type Python code. 'exit' or Ctrl+D to quit; Ctrl+C clears current buffer.\n")
        while True:
            try:
                first_line = click.prompt(">>> ", prompt_suffix="", default="", show_default=False)
            except EOFError:
                click.echo("\nExiting REPL.")
                break
            except KeyboardInterrupt:
                click.echo("\nKeyboardInterrupt")
                continue

            stripped = first_line.strip()
            if stripped in ("exit", "quit", "exit()", "quit()"):
                click.echo("Exiting REPL.")
                break
            if not stripped:
                continue

            lines = [first_line]
            is_magic = stripped.startswith(("%", "!", "?")) or stripped.endswith("?")
            cancelled = False
            while not is_magic:
                source = "\n".join(lines)
                try:
                    compiled = codeop.compile_command(source, "<repl>", "single")
                except (SyntaxError, OverflowError, ValueError):
                    break  # Let remote IPython report or execute magics cleanly
                if compiled is not None:
                    break
                try:
                    cont = click.prompt("... ", prompt_suffix="", default="", show_default=False)
                except EOFError:
                    break
                except KeyboardInterrupt:
                    click.echo("\nKeyboardInterrupt (buffer cleared)")
                    cancelled = True
                    break
                lines.append(cont)

            if cancelled:
                continue

            code = "\n".join(lines)
            try:
                seen_displays: set[int] = set()
                result = session.execute(
                    code,
                    on_output=_print_output,
                    on_event=lambda rec: _render_non_stream_event(rec, seen_displays),
                )
                _flush_unrendered_displays(result, seen_displays)
                click.echo()
                if getattr(result, "truncated", False):
                    click.secho(
                        f"[output truncated: dropped {getattr(result, 'dropped_bytes', 0)} bytes]",
                        fg="yellow",
                        err=True,
                    )
                if not result.success:
                    click.secho(f"[{result.status}]", fg="red")
            except KeyboardInterrupt:
                click.echo("\nLocal wait cancelled; execution may still be running remotely.")
            except KernelError as exc:
                click.secho(f"Error: {exc}", fg="red")
                if exc.remediation:
                    click.echo(f"hint:  {exc.remediation}", err=True)


# ── register headless control-plane + snapshot commands ───────
from rnt.cli.control import register_control_commands  # noqa: E402
from rnt.cli.snapshot import register_snapshot_commands  # noqa: E402

register_control_commands(cli)
register_snapshot_commands(cli)


if __name__ == "__main__":
    cli()

"""Shared CLI output plumbing and Click root invocation contract for ``--json`` mode.

Contract (`schema_version: 1`):
  * In --json mode, stdout carries EXACTLY ONE strict JSON envelope (``allow_nan=False``):
      success: {"schema_version": 1, "ok": true, "command": <leaf>, "command_path": <path>, "data": <obj>}
      error:   {"schema_version": 1, "ok": false, "command": <leaf>, "command_path": <path>,
                "error": {"type","message","code"[,"reason","remediation"]}, ["data": <obj>]}
  * Pre-callback Click parse errors, missing args, unknown options/commands, ``--version``,
    and ``--help`` obey the same JSON contract when machine mode is unambiguously active.
  * All progress/diagnostic text goes to stderr (so scripts/IDEs can parse stdout safely).
  * Exit codes are stable and defined in EXIT (plus 130 on local Ctrl+C interruption).
  * Interactive (non-JSON) mode stays human-friendly and coloured.
"""

from __future__ import annotations

import contextvars
import dataclasses
import enum
import errno
import json as _json
import logging
import math
import os
import re
import sys
from contextlib import contextmanager
from typing import Any, Callable, Sequence

import click

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1


class EXIT:
    OK = 0
    ERROR = 1          # generic / local failure
    USAGE = 2          # Click usage / CLI validation errors
    NOT_CONNECTED = 3  # no live/cached session
    AUTH = 4           # web session expired / unauthorized
    NOT_FOUND = 5      # resource not found / unresolved id
    CONFLICT = 6       # refused to avoid a destructive/unsafe action
    REMOTE = 7         # remote operation failed (RPC / transfer / cell error)


class CliError(Exception):
    """A command-level failure carrying a stable error type + exit code."""

    def __init__(
        self,
        error_type: str,
        message: str,
        code: int = EXIT.ERROR,
        *,
        reason: str | None = None,
        remediation: str | None = None,
    ) -> None:
        super().__init__(message)
        self.error_type = error_type
        self.code = code
        self.reason = reason or error_type
        self.remediation = remediation


@dataclasses.dataclass
class _InvocationState:
    json_mode: bool = False
    command: str = ""
    command_path: str = ""
    emitted: bool = False
    exit_code: int | None = None


_INVOCATION_STATE: contextvars.ContextVar[_InvocationState | None] = contextvars.ContextVar(
    "rnt_cli_invocation_state",
    default=None,
)


def json_enabled(ctx: click.Context | None = None) -> bool:
    if ctx is not None:
        if (ctx.obj or {}).get("json"):
            return True
        try:
            root = ctx.find_root()
            if (root.obj or {}).get("json"):
                return True
        except Exception:
            pass
    st = _INVOCATION_STATE.get()
    return bool(st.json_mode) if st is not None else False


def command_identity(
    ctx: click.Context | None = None,
    *,
    fallback_command: str | None = None,
    fallback_path: str | None = None,
) -> tuple[str, str]:
    """Return ``(leaf_command, canonical_command_path)`` independent of executable name."""
    if ctx is not None:
        parts: list[str] = []
        cur: click.Context | None = ctx
        while cur is not None:
            if cur.parent is not None and cur.info_name:
                parts.append(cur.info_name)
            cur = cur.parent
        parts.reverse()
        if parts:
            return parts[-1], " ".join(parts)
        if ctx.parent is None:
            st = _INVOCATION_STATE.get()
            if st is not None and (st.command or st.command_path):
                return st.command, st.command_path
            return "", ""
        if ctx.command and ctx.command.name:
            name = str(ctx.command.name)
            return name, name
    st = _INVOCATION_STATE.get()
    cmd = fallback_command if fallback_command is not None else (st.command if st is not None else "")
    cpath = fallback_path if fallback_path is not None else (st.command_path if st is not None else cmd)
    return cmd, cpath


_SECRET_KEY_NORMS = frozenset({
    "proxyurl",
    "jwetoken",
    "xsrftoken",
    "cookies",
    "cookiejar",
    "cookie",
    "authorization",
    "useragent",
    "bearer",
    "password",
    "secret",
})
_INTERNAL_SENSITIVE_CLASSES = frozenset({"ScopedCookie", "PrivateState", "_PrivateRecord"})
_NORM_RE = re.compile(r"[^a-z0-9]")


def _norm_key(key: str) -> str:
    return _NORM_RE.sub("", key.lower())


def _is_secret_key(key: str) -> bool:
    return _norm_key(key) in _SECRET_KEY_NORMS


def _json_key_str(key: Any) -> str:
    if isinstance(key, str):
        return key
    if isinstance(key, bool):
        return "true" if key else "false"
    if isinstance(key, int):
        return str(key)
    if isinstance(key, float):
        if not math.isfinite(key):
            raise ValueError("Non-finite float dictionary key not allowed in JSON.")
        return str(key)
    if key is None:
        return "null"
    raise TypeError(f"Unsupported dictionary key type in JSON output: {type(key).__name__}")


def jsonable(obj: Any, *, _seen: set[int] | None = None) -> Any:
    """Convert models/dataclasses to strict JSON-safe structures.

    Applies nested ``to_public_dict()`` projections before traversing fields (never
    calling ``dataclasses.asdict`` on enclosing objects), strips dataclass ``.raw`` blobs
    and normalized sensitive keys, rejects internal credential-bearing types lacking
    ``to_public_dict()``, and enforces strict JSON scalars cleanly.
    """
    from pathlib import Path

    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError("Non-finite float not allowed in JSON output.")
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, enum.Enum):
        return jsonable(obj.value, _seen=_seen)
    if isinstance(obj, (bytes, bytearray, memoryview)):
        raise TypeError("Raw binary bytes cannot be serialized directly to JSON.")

    seen = set() if _seen is None else _seen
    obj_id = id(obj)
    if obj_id in seen:
        raise ValueError("Cyclic reference detected in JSON output.")

    to_pub = getattr(obj, "to_public_dict", None)
    if callable(to_pub):
        seen.add(obj_id)
        try:
            return jsonable(to_pub(), _seen=seen)
        finally:
            seen.discard(obj_id)

    if hasattr(obj, "to_reveal_dict") or type(obj).__name__ in _INTERNAL_SENSITIVE_CLASSES:
        raise TypeError(f"Refusing to serialize sensitive object {type(obj).__name__} without public projection.")

    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        seen.add(obj_id)
        try:
            out: dict[str, Any] = {}
            for f in dataclasses.fields(obj):
                if f.name == "raw" or _is_secret_key(f.name):
                    continue
                val = getattr(obj, f.name)
                out[f.name] = jsonable(val, _seen=seen)
            return out
        finally:
            seen.discard(obj_id)

    if isinstance(obj, (list, tuple)):
        seen.add(obj_id)
        try:
            return [jsonable(x, _seen=seen) for x in obj]
        finally:
            seen.discard(obj_id)

    if isinstance(obj, dict):
        seen.add(obj_id)
        try:
            out_dict: dict[str, Any] = {}
            for raw_k, raw_v in obj.items():
                k = _json_key_str(raw_k)
                if _is_secret_key(k):
                    continue
                if k in out_dict:
                    raise ValueError(f"Colliding JSON dictionary keys after coercion: {k!r}")
                out_dict[k] = jsonable(raw_v, _seen=seen)
            return out_dict
        finally:
            seen.discard(obj_id)

    raise TypeError(f"Unsupported type in JSON output: {type(obj).__name__}")


def _is_broken_stdout_error(exc: BaseException) -> bool:
    """Return True if *exc* came from writing/flushing a closed OS stdout pipe (e.g. Windows EINVAL/EPIPE)."""
    if isinstance(exc, BrokenPipeError):
        return True
    if not isinstance(exc, OSError) or getattr(exc, "errno", None) not in (errno.EPIPE, errno.EINVAL):
        return False
    out = sys.stdout
    if out is None or out is not sys.__stdout__:
        return False
    try:
        out.flush()
    except OSError:
        return True
    return False


def _neutralize_broken_stdout(stream: Any | None = None) -> None:
    """Redirect/detach dead OS stdout handles so CPython finalization never exits 120 on Windows."""
    import io as _stdlib_io

    old = sys.stdout if stream is None else stream
    # Never detach embedded test/capture streams (pytest capture, CliRunner); only handle the real OS stdout.
    if old is None or old is not sys.__stdout__ or not isinstance(old, _stdlib_io.TextIOBase):
        return
    try:
        old.fileno()
    except (OSError, ValueError, _stdlib_io.UnsupportedOperation):
        return

    try:
        devnull = open(os.devnull, "w", encoding="utf-8")
    except OSError:
        devnull = None
    if devnull is not None:
        sys.stdout = devnull
    if old is not sys.stdout:
        try:
            buf = old.detach()
            if hasattr(buf, "detach"):
                raw = buf.detach()
                try:
                    raw.close()
                except OSError:
                    pass
        except Exception:
            try:
                old.close()
            except OSError:
                pass


def _configure_stdio_utf8() -> None:
    """Configure real OS stdout/stderr streams to UTF-8 on CLI invocations (Windows cp1252 safety)."""
    for stream, real_stream in ((sys.stdout, sys.__stdout__), (sys.stderr, sys.__stderr__)):
        if stream is not None and stream is real_stream and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _flush_or_neutralize_stdout() -> None:
    out = sys.stdout
    if out is None:
        return
    try:
        out.flush()
    except (BrokenPipeError, OSError):
        _neutralize_broken_stdout(out)


def _write_json_envelope(
    envelope_fn: Callable[[], dict[str, Any]],
    *,
    command: str = "",
    command_path: str = "",
    code: int = 0,
) -> int:
    """Serialize strictly before touching stdout and write at most one JSON document."""
    st = _INVOCATION_STATE.get()
    if st is not None and st.emitted:
        return st.exit_code if st.exit_code is not None else code

    actual_code = code
    try:
        envelope = envelope_fn()
        clean_env = jsonable(envelope)
        encoded = _json.dumps(clean_env, allow_nan=False, ensure_ascii=True)
    except Exception:
        actual_code = EXIT.ERROR if code == 0 else code
        fallback = {
            "schema_version": SCHEMA_VERSION,
            "ok": False,
            "command": command,
            "command_path": command_path,
            "error": {
                "type": "serialization_error",
                "reason": "serialization_failed",
                "message": "Failed to serialize command output safely.",
                "code": actual_code,
            },
        }
        encoded = _json.dumps(fallback, allow_nan=False, ensure_ascii=True)

    if st is not None:
        st.emitted = True
        st.exit_code = actual_code

    try:
        click.echo(encoded)
        sys.stdout.flush()
    except (BrokenPipeError, OSError):
        _neutralize_broken_stdout()
    return actual_code


def emit(ctx: click.Context, data: Any, human: Callable[[], None] | str | None = None) -> None:
    """Render a successful result. JSON envelope to stdout, or the human form."""
    if json_enabled(ctx):
        cmd, cpath = command_identity(ctx)
        _write_json_envelope(
            lambda: {
                "schema_version": SCHEMA_VERSION,
                "ok": True,
                "command": cmd,
                "command_path": cpath,
                "data": data,
            },
            command=cmd,
            command_path=cpath,
            code=EXIT.OK,
        )
        return
    if callable(human) or isinstance(human, str):
        try:
            if callable(human):
                human()
            else:
                click.echo(human)
            sys.stdout.flush()
        except (BrokenPipeError, OSError) as exc:
            if _is_broken_stdout_error(exc):
                _neutralize_broken_stdout()
                return
            raise


def fail(
    ctx: click.Context,
    error_type: str,
    message: str,
    code: int = EXIT.ERROR,
    *,
    reason: str | None = None,
    remediation: str | None = None,
    data: Any = None,
    human: Callable[[], None] | str | None = None,
    suppress_human_error: bool = False,
) -> None:
    """Render a structured error once and exit with a stable code."""
    from rnt.logging import sanitize_text

    safe_msg = sanitize_text(message, max_len=400)
    cmd, cpath = command_identity(ctx)
    if json_enabled(ctx):
        def _build_env() -> dict[str, Any]:
            err_payload: dict[str, Any] = {
                "type": error_type,
                "reason": reason or error_type,
                "message": safe_msg,
                "code": code,
            }
            if remediation:
                err_payload["remediation"] = sanitize_text(remediation, max_len=240)
            envelope: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "ok": False,
                "command": cmd,
                "command_path": cpath,
                "error": err_payload,
            }
            if data is not None:
                envelope["data"] = data
            return envelope

        actual = _write_json_envelope(_build_env, command=cmd, command_path=cpath, code=code)
        raise SystemExit(actual)

    if callable(human) or isinstance(human, str):
        try:
            if callable(human):
                human()
            else:
                click.echo(human)
            sys.stdout.flush()
        except (BrokenPipeError, OSError) as exc:
            if _is_broken_stdout_error(exc):
                _neutralize_broken_stdout()
                return
            raise
    if not suppress_human_error:
        click.secho(f"error: {safe_msg}", fg="red", err=True)
        if remediation:
            click.echo(f"hint:  {sanitize_text(remediation, max_len=240)}", err=True)
    raise SystemExit(code)


def progress(ctx: click.Context, message: str, *, suppress_in_json: bool = False) -> None:
    """Progress/diagnostic line — always sanitized and sent to stderr."""
    if suppress_in_json and json_enabled(ctx):
        return
    from rnt.logging import sanitize_text
    click.echo(sanitize_text(message, max_len=300), err=True)


@contextmanager
def guard(ctx: click.Context):
    """Wrap a command body so known failures become structured errors.

    Keeps stdout clean in JSON mode even when an auth/RPC/seed error fires."""
    # Imported lazily so this module stays importable without the kaggle deps.
    from rnt.artifacts.plan import (
        ArtifactBudgetError,
        ArtifactConflictError,
        ArtifactError,
        ArtifactIntegrityError,
        ArtifactPortabilityError,
        ArtifactUsageError,
    )
    from rnt.auth._private_store import (
        BindingConflictError,
        GenerationConflictError,
        StateLockTimeoutError,
        StatePermissionError,
        StateStoreError,
    )
    from rnt.auth.launcher import AuthFlowError, BrowserProfileBusyError, KernelProvisionError
    from rnt.auth.lifecycle import LifecycleError
    from rnt.kaggle.control import DataSourceSeedError
    from rnt.kaggle.rpc import (
        AuthExpired,
        CloudflareChallenge,
        ForbiddenError,
        OutcomeUnknownError,
        ProtocolError,
        RateLimitError,
        RpcError,
    )
    from rnt.kernel.connection import ConnectionError_
    from rnt.kernel.execution import (
        BootstrapError,
        DeliveryError,
        KernelConnectionLost,
        KernelDiedError,
        KernelError,
        KernelTimeoutError,
    )
    from rnt.sync.engine import (
        InterruptError_,
        KernelBusyError,
        ReloadError,
        StaleModuleError,
        SyncAckError,
        SyncError,
    )
    from rnt.sync.state import SyncLockError
    from rnt.sync.transfer import TransferTooLarge
    try:
        yield
    except CliError as e:
        fail(ctx, e.error_type, str(e), e.code, reason=e.reason, remediation=e.remediation)
    except KeyboardInterrupt:
        fail(
            ctx,
            "cancelled",
            "Local wait cancelled; execution may still be running remotely.",
            130,
            reason="cancelled",
            remediation="Inspect `rnt status` or `rnt sync-status` before retrying.",
        )
    except KernelTimeoutError as e:
        fail(ctx, "timeout", str(e), EXIT.REMOTE, reason=e.reason, remediation=e.remediation)
    except KernelDiedError as e:
        fail(ctx, "kernel_died", str(e), EXIT.REMOTE, reason=e.reason, remediation=e.remediation)
    except KernelConnectionLost as e:
        fail(ctx, "connection_lost", str(e), EXIT.REMOTE, reason=e.reason, remediation=e.remediation)
    except ConnectionError_ as e:
        code = (
            EXIT.AUTH if e.reason == "proxy_unauthorized"
            else (EXIT.NOT_CONNECTED if e.reason == "not_connected" else EXIT.REMOTE)
        )
        fail(ctx, "connection_error", str(e), code, reason=e.reason, remediation=e.remediation)
    except BootstrapError as e:
        fail(ctx, "bootstrap_failed", str(e), EXIT.REMOTE, reason=e.reason, remediation=e.remediation)
    except DeliveryError as e:
        fail(ctx, "delivery_error", str(e), EXIT.REMOTE, reason=e.reason)
    except KernelError as e:
        fail(ctx, "kernel_error", str(e), EXIT.REMOTE, reason=e.reason, remediation=e.remediation)
    except LifecycleError as e:
        fail(ctx, e.error_type, str(e), e.code, reason=e.reason, remediation=e.remediation)
    except BrowserProfileBusyError as e:
        fail(ctx, "conflict", str(e), EXIT.CONFLICT, reason=e.reason, remediation=e.remediation)
    except AuthFlowError as e:
        fail(ctx, "auth", str(e), EXIT.AUTH, reason=e.reason, remediation=e.remediation)
    except KernelProvisionError as e:
        fail(ctx, "provision_failed", str(e), EXIT.CONFLICT, reason=e.reason, remediation=e.remediation)
    except (BindingConflictError, GenerationConflictError) as e:
        fail(ctx, "conflict", str(e), EXIT.CONFLICT, reason=e.reason, remediation=e.remediation)
    except StatePermissionError as e:
        fail(ctx, "permission_error", str(e), EXIT.ERROR, reason=e.reason, remediation=e.remediation)
    except StateStoreError as e:
        fail(ctx, "state_error", str(e), EXIT.ERROR, reason=e.reason, remediation=e.remediation)
    except StateLockTimeoutError as e:
        fail(ctx, "conflict", str(e), EXIT.CONFLICT, reason=e.reason)
    except AuthExpired as e:
        fail(
            ctx,
            "auth",
            "Web authentication required or expired.",
            EXIT.AUTH,
            reason=e.error_code,
            remediation="Run `rnt auth login` to authenticate in a browser.",
        )
    except CloudflareChallenge as e:
        fail(
            ctx,
            "cloudflare",
            "Interactive browser verification required.",
            EXIT.AUTH,
            reason=e.error_code,
            remediation="Run `rnt auth login` to refresh verification.",
        )
    except DataSourceSeedError as e:
        fail(
            ctx,
            "conflict",
            str(e),
            EXIT.CONFLICT,
            reason="datasource_schema_error",
            remediation="Inspect attached inputs with `rnt input list` before retrying.",
        )
    except (ArtifactBudgetError, ArtifactConflictError) as e:
        fail(ctx, e.reason, str(e), EXIT.CONFLICT, reason=e.reason, remediation=e.remediation, data=e.result)
    except ArtifactUsageError as e:
        fail(ctx, e.reason, str(e), EXIT.USAGE, reason=e.reason, remediation=e.remediation, data=e.result)
    except ArtifactPortabilityError as e:
        fail(ctx, e.reason, str(e), EXIT.ERROR, reason=e.reason, remediation=e.remediation, data=e.result)
    except ArtifactIntegrityError as e:
        code = e.exit_code if e.exit_code is not None else (
            EXIT.CONFLICT if e.reason == "source_changed" else EXIT.REMOTE
        )
        fail(ctx, e.reason, str(e), code, reason=e.reason, remediation=e.remediation, data=e.result)
    except ArtifactError as e:
        code = e.exit_code if e.exit_code is not None else (
            EXIT.NOT_CONNECTED if e.reason == "not_connected" else EXIT.REMOTE
        )
        fail(ctx, e.reason, str(e), code, reason=e.reason, remediation=e.remediation, data=e.result)
    except KernelBusyError as e:
        fail(
            ctx,
            "conflict",
            str(e),
            EXIT.CONFLICT,
            reason="kernel_busy",
            remediation="Wait for the running cell or pass `--wait <seconds>`.",
        )
    except SyncLockError as e:
        fail(
            ctx,
            "conflict",
            str(e),
            EXIT.CONFLICT,
            reason="sync_lock_busy",
            remediation="Another RNT process is modifying sync state; retry shortly.",
        )
    except StaleModuleError as e:
        fail(
            ctx,
            "conflict",
            str(e),
            EXIT.CONFLICT,
            reason="stale_module",
            remediation="Pass `--reload <module>` or run `rnt restart` before executing updated code.",
        )
    except SyncAckError as e:
        fail(
            ctx,
            "sync_failed",
            str(e),
            EXIT.REMOTE,
            reason="sync_ack_failed",
            remediation="Re-run `rnt sync` to confirm remote workspace checksums.",
        )
    except ReloadError as e:
        fail(
            ctx,
            "sync_failed",
            str(e),
            EXIT.REMOTE,
            reason="reload_failed",
            remediation="Inspect import errors or run `rnt restart` for a clean interpreter.",
        )
    except InterruptError_ as e:
        fail(
            ctx,
            "sync_failed",
            str(e),
            EXIT.REMOTE,
            reason="interrupt_failed",
            remediation="Inspect `rnt sync-status` before retrying.",
        )
    except TransferTooLarge as e:
        fail(
            ctx,
            "conflict",
            str(e),
            EXIT.CONFLICT,
            reason="transfer_too_large",
            remediation="Add large artifacts or datasets to `.rntignore` to fit under the 20 MiB cap.",
        )
    except SyncError as e:
        fail(ctx, "sync_failed", str(e), EXIT.REMOTE, reason="sync_failed")
    except OutcomeUnknownError as e:
        fail(
            ctx,
            "outcome_unknown",
            str(e),
            EXIT.REMOTE,
            reason=e.error_code,
            remediation="Read back current state (`rnt status` / `rnt top`) before retrying.",
        )
    except ForbiddenError as e:
        fail(ctx, "forbidden", str(e), EXIT.REMOTE, reason=e.error_code)
    except RateLimitError as e:
        fail(ctx, "rate_limited", str(e), EXIT.REMOTE, reason=e.error_code)
    except ProtocolError as e:
        fail(ctx, "protocol_error", str(e), EXIT.REMOTE, reason=e.error_code)
    except TimeoutError as e:
        fail(ctx, "timeout", f"Timed out. Completion may be unknown: {e}", EXIT.REMOTE, reason="timeout")
    except PermissionError as e:
        fail(ctx, "permission_error", str(e), EXIT.ERROR, reason="permission_error")
    except OSError as e:
        if _is_broken_stdout_error(e):
            _neutralize_broken_stdout()
            return
        fail(ctx, "io_error", str(e), EXIT.ERROR, reason="io_error")
    except RpcError as e:
        fail(ctx, "rpc", str(e), EXIT.REMOTE, reason=e.error_code)
    except Exception as e:
        if isinstance(e, (click.ClickException, click.Abort, click.exceptions.Exit)):
            raise
        logger.debug("Unhandled exception in CLI command: %s", type(e).__name__)
        fail(
            ctx,
            "internal_error",
            f"{type(e).__name__}: {e}",
            EXIT.ERROR,
            reason="unexpected_exception",
        )


# ---------------------------------------------------------------------------
# Strict CLI parameter validators & shared Click Group/Command adapter
# ---------------------------------------------------------------------------

def parse_positive_int_opt(value: int | None, flag: str) -> int | None:
    """Validate optional CLI positive integer (>= 1) before opening sessions/network."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise CliError(
            "usage",
            f"Invalid value for `{flag}`: expected a positive integer >= 1.",
            EXIT.USAGE,
            reason="invalid_option",
        )
    return value


def parse_finite_float_opt(value: float | None, flag: str, *, allow_zero: bool = False) -> float | None:
    """Validate finite CLI numeric timeouts/intervals/waits (rejects NaN, Inf, negatives)."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CliError("usage", f"Invalid numeric value for `{flag}`.", EXIT.USAGE, reason="invalid_option")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0 or (not allow_zero and fval == 0):
        cmp = "finite >= 0" if allow_zero else "finite > 0"
        raise CliError("usage", f"Invalid value for `{flag}`: expected a {cmp} number.", EXIT.USAGE, reason="invalid_option")
    return fval


def _shared_json_callback(ctx: click.Context, _param: click.Parameter, value: bool) -> None:
    if value:
        root = ctx.find_root()
        root.ensure_object(dict)["json"] = True
        ctx.ensure_object(dict)["json"] = True


def _ensure_shared_json_option(cmd: click.Command) -> None:
    for p in cmd.params:
        if isinstance(p, click.Option) and ("--json" in p.opts or "--json" in p.secondary_opts):
            return
    cmd.params.append(
        click.Option(
            ["--json"],
            is_flag=True,
            expose_value=False,
            hidden=True,
            help="Emit strict JSON envelope on stdout.",
            callback=_shared_json_callback,
        )
    )


def _rnt_help_callback(ctx: click.Context, _param: click.Parameter, value: bool) -> None:
    if not value or ctx.resilient_parsing:
        return
    if json_enabled(ctx):
        target_leaf, target_path = command_identity(ctx)
        if not target_path and ctx.parent is not None and ctx.info_name:
            target_path = ctx.info_name
        help_path = f"{target_path} help".strip() if target_path else "help"
        code = _write_json_envelope(
            lambda: {
                "schema_version": SCHEMA_VERSION,
                "ok": True,
                "command": "help",
                "command_path": help_path,
                "data": {
                    "target_command": target_path,
                    "text": ctx.get_help(),
                },
            },
            command="help",
            command_path=help_path,
            code=EXIT.OK,
        )
        ctx.exit(code)
    try:
        click.echo(ctx.get_help(), color=ctx.color)
        sys.stdout.flush()
    except (BrokenPipeError, OSError) as exc:
        if _is_broken_stdout_error(exc):
            _neutralize_broken_stdout()
        else:
            raise
    ctx.exit(EXIT.OK)


def rnt_version_option(version: str, *, prog_name: str = "rnt"):
    """Attach --version supporting both human text and `--json --version`."""

    def _cb(ctx: click.Context, _param: click.Parameter, value: bool) -> None:
        if not value or ctx.resilient_parsing:
            return
        if json_enabled(ctx):
            code = _write_json_envelope(
                lambda: {
                    "schema_version": SCHEMA_VERSION,
                    "ok": True,
                    "command": "version",
                    "command_path": "version",
                    "data": {"version": version},
                },
                command="version",
                command_path="version",
                code=EXIT.OK,
            )
            ctx.exit(code)
        try:
            click.echo(f"{prog_name}, version {version}", color=ctx.color)
            sys.stdout.flush()
        except (BrokenPipeError, OSError) as exc:
            if _is_broken_stdout_error(exc):
                _neutralize_broken_stdout()
            else:
                raise
        ctx.exit(EXIT.OK)

    return click.option(
        "--version",
        is_flag=True,
        expose_value=False,
        is_eager=True,
        help="Show the version and exit.",
        callback=_cb,
    )


class _RntHelpMixin:
    def get_help_option(self, ctx: click.Context) -> click.Option | None:
        help_options = self.get_help_option_names(ctx)  # type: ignore[attr-defined]
        if not help_options:
            return None
        return click.Option(
            list(help_options),
            is_flag=True,
            is_eager=True,
            expose_value=False,
            callback=_rnt_help_callback,
            help="Show this message and exit.",
        )


class RntCommand(_RntHelpMixin, click.Command):
    """Leaf CLI command accepting `--json` and emitting structured JSON help."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        _ensure_shared_json_option(self)

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        if not args and self.no_args_is_help and not ctx.resilient_parsing and json_enabled(ctx):
            raise click.UsageError("Missing command.", ctx=ctx)
        return super().parse_args(ctx, args)


class RntGroup(_RntHelpMixin, click.Group):
    """Subgroup CLI node accepting `--json` at group level and defaulting child commands."""

    command_class = RntCommand
    group_class = None  # resolved cleanly after class definition

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        _ensure_shared_json_option(self)

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        if not args and self.no_args_is_help and not ctx.resilient_parsing and json_enabled(ctx):
            raise click.UsageError("Missing command.", ctx=ctx)
        return super().parse_args(ctx, args)


RntGroup.group_class = RntGroup


def _opt_map_for(cmd: click.Command) -> dict[str, click.Option]:
    opts: dict[str, click.Option] = {}
    for p in cmd.params:
        if isinstance(p, click.Option):
            for name in (*p.opts, *p.secondary_opts):
                opts[name] = p
    opts.setdefault("--help", click.Option(["--help"], is_flag=True, expose_value=False))
    return opts


def _inspect_json_intent(root_cmd: click.Group, args: Sequence[str]) -> tuple[bool, str, str]:
    """Infer unambiguous `--json` intent + deepest matched canonical `(leaf, path)` before Click parsing."""
    cur: click.Command = root_cmd
    path: list[str] = []
    json_req = False
    i = 0
    while i < len(args):
        tok = args[i]
        if tok == "--":
            break
        if tok.startswith("-") and tok != "-":
            opt_name = tok.split("=", 1)[0] if "=" in tok else tok
            if opt_name == "--json" and "=" not in tok:
                json_req = True
                i += 1
                continue
            opt_map = _opt_map_for(cur)
            opt = opt_map.get(opt_name)
            if opt is None:
                if not tok.startswith("--") and len(tok) > 2:
                    first = opt_map.get(tok[:2])
                    if first is not None and (first.is_flag or first.count):
                        i += 1
                        continue
                # Unknown option makes subsequent tokens ambiguous (might take a value).
                break
            if "=" in tok or opt.is_flag or getattr(opt, "count", False):
                i += 1
                continue
            nargs = opt.nargs if opt.nargs and opt.nargs > 0 else 1
            i += 1 + nargs
            continue
        if isinstance(cur, click.Group):
            sub = cur.commands.get(tok)
            if sub is not None:
                path.append(tok)
                cur = sub
                i += 1
                continue
            # Unknown subcommand: stop walking trailing options safely.
            break
        i += 1

    leaf = path[-1] if path else ""
    cpath = " ".join(path)
    return json_req, leaf, cpath


def _sanitize_click_exception(exc: click.ClickException) -> tuple[str, str, str, int]:
    from rnt.logging import sanitize_text

    if isinstance(exc, click.NoSuchOption):
        opt = (exc.option_name or "").split("=", 1)[0]
        return (
            "usage",
            "unknown_option",
            f"No such option: {sanitize_text(opt, max_len=64)}.",
            EXIT.USAGE,
        )
    if isinstance(exc, click.MissingParameter):
        param = exc.param
        if param is not None and exc.ctx is not None:
            hint = param.get_error_hint(exc.ctx)
        elif param is not None:
            hint = (param.opts[0] if param.opts else param.name) or "parameter"
        else:
            hint = "parameter"
        kind = exc.param_type or "parameter"
        return (
            "usage",
            "missing_parameter",
            f"Missing required {sanitize_text(kind, max_len=24)} {sanitize_text(hint, max_len=64)}.",
            EXIT.USAGE,
        )
    if isinstance(exc, click.BadParameter):
        param = exc.param
        if param is not None and exc.ctx is not None:
            hint = param.get_error_hint(exc.ctx)
        elif param is not None:
            hint = (param.opts[0] if param.opts else param.name) or "parameter"
        else:
            hint = "parameter"
        ptype = param.type if param is not None else None
        if isinstance(ptype, (click.types.IntParamType, click.IntRange)):
            detail = "expected integer"
        elif isinstance(ptype, (click.types.FloatParamType, click.FloatRange)):
            detail = "expected number"
        elif isinstance(ptype, click.Choice):
            choices = ", ".join(str(c) for c in ptype.choices)
            detail = f"invalid choice (choose from {choices})"
        elif isinstance(ptype, click.Path):
            detail = "invalid path or missing target"
        else:
            detail = "invalid value"
        return (
            "usage",
            "invalid_parameter",
            f"Invalid value for {sanitize_text(hint, max_len=64)}: {detail}.",
            EXIT.USAGE,
        )
    if isinstance(exc, click.UsageError):
        raw_msg = str(exc.format_message() or "")
        if "Missing command" in raw_msg or (
            exc.ctx is not None
            and isinstance(exc.ctx.command, click.Group)
            and raw_msg.lstrip().startswith("Usage:")
        ):
            return ("usage", "missing_command", "Missing command.", EXIT.USAGE)
        if "No such command" in raw_msg:
            return ("usage", "unknown_command", "Unknown command.", EXIT.USAGE)
        if "unexpected extra argument" in raw_msg.lower():
            return ("usage", "unexpected_arguments", "Unexpected extra argument(s).", EXIT.USAGE)
        return ("usage", "usage_error", sanitize_text(raw_msg, max_len=240), EXIT.USAGE)

    code = int(getattr(exc, "exit_code", EXIT.ERROR) or EXIT.ERROR)
    return (
        "usage" if code == EXIT.USAGE else "cli_error",
        "cli_error",
        sanitize_text(exc.format_message(), max_len=240),
        code,
    )


class RntRootGroup(RntGroup):
    """Top-level Click Group enforcing strict single-envelope `--json` terminal handling."""

    def main(
        self,
        args: Sequence[str] | None = None,
        prog_name: str | None = None,
        complete_var: str | None = None,
        standalone_mode: bool = True,
        **extra: Any,
    ) -> Any:
        args_list = list(sys.argv[1:] if args is None else args)
        comp_env = complete_var or "_RNT_COMPLETE"
        if comp_env in os.environ:
            return super().main(
                args=args_list,
                prog_name=prog_name,
                complete_var=complete_var,
                standalone_mode=standalone_mode,
                **extra,
            )

        _configure_stdio_utf8()
        json_req, leaf, cpath = _inspect_json_intent(self, args_list)
        st = _InvocationState(json_mode=json_req, command=leaf, command_path=cpath)
        token = _INVOCATION_STATE.set(st)
        try:
            try:
                rv = super().main(
                    args=args_list,
                    prog_name=prog_name,
                    complete_var=complete_var,
                    standalone_mode=False,
                    **extra,
                )
                if st.emitted and st.exit_code:
                    raise SystemExit(st.exit_code)
                return rv
            except click.exceptions.Exit as exc:
                code = st.exit_code if (st.emitted and st.exit_code is not None) else int(exc.exit_code)
                if code != 0:
                    raise SystemExit(code)
                return None
            except SystemExit as exc:
                if st.emitted and st.exit_code is not None and exc.code != st.exit_code:
                    raise SystemExit(st.exit_code)
                raise
            except (click.Abort, KeyboardInterrupt):
                if st.json_mode and not st.emitted:
                    code = _write_json_envelope(
                        lambda: {
                            "schema_version": SCHEMA_VERSION,
                            "ok": False,
                            "command": st.command,
                            "command_path": st.command_path,
                            "error": {
                                "type": "cancelled",
                                "reason": "cancelled",
                                "message": "Local execution cancelled by user.",
                                "code": 130,
                            },
                        },
                        command=st.command,
                        command_path=st.command_path,
                        code=130,
                    )
                    raise SystemExit(code)
                if standalone_mode:
                    click.echo("Aborted!", err=True)
                    raise SystemExit(1)
                raise
            except click.ClickException as exc:
                if st.json_mode and not st.emitted:
                    ecmd, ecpath = command_identity(
                        getattr(exc, "ctx", None),
                        fallback_command=st.command,
                        fallback_path=st.command_path,
                    )
                    etype, reason, msg, code = _sanitize_click_exception(exc)
                    actual = _write_json_envelope(
                        lambda: {
                            "schema_version": SCHEMA_VERSION,
                            "ok": False,
                            "command": ecmd,
                            "command_path": ecpath,
                            "error": {
                                "type": etype,
                                "reason": reason,
                                "message": msg,
                                "code": code,
                            },
                        },
                        command=ecmd,
                        command_path=ecpath,
                        code=code,
                    )
                    raise SystemExit(actual)
                if standalone_mode:
                    exc.show()
                    raise SystemExit(exc.exit_code)
                raise
            except Exception as exc:
                from rnt.logging import sanitize_text

                if isinstance(exc, OSError) and _is_broken_stdout_error(exc):
                    _neutralize_broken_stdout()
                    if st.emitted and st.exit_code:
                        raise SystemExit(st.exit_code)
                    return None
                if st.json_mode and not st.emitted:
                    msg = sanitize_text(f"{type(exc).__name__}: {exc}", max_len=240)
                    actual = _write_json_envelope(
                        lambda: {
                            "schema_version": SCHEMA_VERSION,
                            "ok": False,
                            "command": st.command,
                            "command_path": st.command_path,
                            "error": {
                                "type": "internal_error",
                                "reason": "unexpected_exception",
                                "message": msg,
                                "code": EXIT.ERROR,
                            },
                        },
                        command=st.command,
                        command_path=st.command_path,
                        code=EXIT.ERROR,
                    )
                    raise SystemExit(actual)
                raise
        finally:
            _flush_or_neutralize_stdout()
            _INVOCATION_STATE.reset(token)

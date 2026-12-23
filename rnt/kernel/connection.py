"""WebSocket connection to a Kaggle kernel and non-blocking proxy HTTP client.

Design contract (Stage 3 Plan 12 §2):
  * Single background reader thread per active connection generation owns
    ``ws.recv()`` exclusively and routes validated frames cleanly.
  * Caller threads never execute ``on_output`` inside the reader thread; output
    events drain via a cursor outside locks.
  * Shared ``ws.settimeout()`` manipulation is removed: the socket uses a fixed
    5s I/O timeout, monotonic deadlines clamp waits, and ``disconnect()`` wakes
    the reader cleanly via ``ws.abort()`` before joining and ``ws.shutdown()``.
  * Discovery and health probing use ``httpx.Client(follow_redirects=False)``
    matching explicit loopback or HTTPS proxy origin checks without inheriting
    Kaggle web auth cookies.
"""

from __future__ import annotations

import enum
import ipaddress
import logging
import re
import threading
import time
from typing import Any, Callable
from urllib.parse import urlparse

import httpx
import websocket  # websocket-client

from rnt.kernel.execution import (
    CONN_MAX_RETAINED_BYTES,
    DEAD_EXECUTION_STATES,
    MAX_PENDING_REQUESTS,
    PRIVATE_MAX_BYTES,
    PRIVATE_MAX_EVENTS,
    USER_MAX_BYTES,
    USER_MAX_EVENTS,
    ClearOutputEvent,
    DisplayOutput,
    ErrorOutput,
    ExecState,
    ExecutionCollector,
    ExecutionResult,
    KernelConnectionLost,
    KernelDiedError,
    KernelError,
    KernelTimeoutError,
    OutcomeDetails,
    OutputRecord,
    StreamOutput,
    DeliveryError,
)
from rnt.kernel.messages import (
    ProtocolFrameError,
    get_channel,
    get_kernel_session,
    get_msg_type,
    get_parent_msg_id,
    MessageBuilder,
    parse_message,
    validate_message_structure,
)
from rnt.logging import sanitize_text

logger = logging.getLogger(__name__)

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)
_ORIGIN = "https://www.kaggle.com"

_EXECUTE_TIMEOUT = 600.0
_INFO_TIMEOUT = 15.0
_SOCKET_IO_TIMEOUT = 5.0
_MAX_DISCOVERY_BYTES = 1024 * 1024
_KERNEL_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
_KNOWN_PROXY_EXEC_STATES = frozenset({
    "starting",
    "idle",
    "busy",
    "restarting",
    "autorestarting",
    "dead",
    "unknown",
})


class ConnState(enum.Enum):
    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    CLOSING = "closing"
    RECONNECTING = "reconnecting"


class ConnectionError_(KernelError):
    """Raised when proxy discovery, validation, or WebSocket handshake fails."""

    def __init__(
        self,
        message: str,
        *,
        reason: str = "connection_failed",
        status_code: int | None = None,
        outcome: OutcomeDetails | None = None,
        remediation: str | None = None,
    ) -> None:
        super().__init__(message, reason=reason, outcome=outcome, remediation=remediation)
        self.status_code = status_code


def _is_loopback_host(hostname: str | None) -> bool:
    if not hostname:
        return False
    clean = hostname.strip().lower().strip("[]")
    if clean == "localhost":
        return True
    try:
        return ipaddress.ip_address(clean).is_loopback
    except ValueError:
        return False


def validate_proxy_base_url(proxy_base: str) -> str:
    """Validate proxy base URL, blocking non-loopback HTTP, userinfo, queries, and fragments."""
    raw = (proxy_base or "").strip().rstrip("/")
    if not raw:
        raise ConnectionError_("Empty proxy URL.", reason="invalid_proxy_url")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw):
        raise ConnectionError_("Proxy URL contains invalid control characters.", reason="invalid_proxy_url")
    parsed = urlparse(raw)
    scheme = parsed.scheme.lower()
    if scheme not in ("https", "http") or not parsed.netloc:
        raise ConnectionError_("Proxy URL must include scheme and host.", reason="invalid_proxy_url")
    if scheme == "http" and not _is_loopback_host(parsed.hostname):
        raise ConnectionError_("Unencrypted http:// proxy URL is permitted only for local loopback tests.", reason="insecure_proxy_url")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ConnectionError_("Proxy URL must not contain userinfo.", reason="invalid_proxy_url")
    if parsed.query or parsed.params or parsed.fragment:
        raise ConnectionError_("Proxy URL must not contain query parameters or fragments.", reason="invalid_proxy_url")
    base = f"{scheme}://{parsed.netloc}{parsed.path}".rstrip("/")
    if not base.endswith("/proxy"):
        base = base + "/proxy"
    return base


def is_kernel_dead_status(msg: dict[str, Any]) -> str | None:
    """If `msg` is an IOPub status frame announcing kernel death/restart, return state."""
    if not isinstance(msg, dict) or get_msg_type(msg) != "status":
        return None
    ch = get_channel(msg)
    if ch != "iopub":
        return None
    content = msg.get("content")
    if not isinstance(content, dict):
        return None
    state = content.get("execution_state", "")
    return state if isinstance(state, str) and state in DEAD_EXECUTION_STATES else None


class _InfoCollector:
    """Lightweight synchronized collector for a single kernel_info_request reply."""

    def __init__(self, msg_id: str) -> None:
        self.msg_id = msg_id
        self.content: dict[str, Any] | None = None
        self.kernel_session: str | None = None
        self._lock = threading.Lock()
        self.cond = threading.Condition(self._lock)
        self.done = threading.Event()
        self.error_exc: Exception | None = None
        self.dispatched = False
        self._frozen = False

    def feed(self, msg: dict[str, Any]) -> None:
        with self._lock:
            if self._frozen:
                return
            if get_msg_type(msg) != "kernel_info_reply":
                return
            ch = get_channel(msg)
            if ch != "shell":
                return
            content = msg.get("content")
            if not isinstance(content, dict):
                return
            ksess = get_kernel_session(msg)
            if ksess:
                self.kernel_session = ksess
            self.content = content
            self._frozen = True
            self.done.set()
            self.cond.notify_all()

    def abort(self, exc: Exception, *, stop_reason: str | None = None) -> None:
        with self._lock:
            if self._frozen:
                return
            self.error_exc = exc
            self._frozen = True
            self.done.set()
            self.cond.notify_all()

    def finish_local(self, *, stop_reason: str) -> None:
        with self._lock:
            if self._frozen:
                return
            self._frozen = True
            self.done.set()
            self.cond.notify_all()


class _ProxyHttpClient:
    """Shared HTTP client for Jupyter proxy REST discovery/probe with redirects disabled."""

    @staticmethod
    def _headers() -> dict[str, str]:
        return {
            "User-Agent": _USER_AGENT,
            "Origin": _ORIGIN,
            "Accept": "application/json",
        }

    @classmethod
    def get_kernels(
        cls,
        proxy_base: str,
        *,
        timeout: float = 3.0,
        transport: httpx.BaseTransport | None = None,
        retries: int = 1,
    ) -> list[dict[str, Any]]:
        base = validate_proxy_base_url(proxy_base)
        url = f"{base}/api/kernels"
        deadline = time.monotonic() + max(0.5, float(timeout))
        attempts = max(1, 1 + int(retries))
        last_exc: Exception | None = None

        for attempt in range(attempts):
            remaining = max(0.1, deadline - time.monotonic())
            kwargs: dict[str, Any] = {
                "timeout": remaining,
                "follow_redirects": False,
                "verify": True,
                "headers": cls._headers(),
            }
            if transport is not None:
                kwargs["transport"] = transport
            try:
                with httpx.Client(**kwargs) as client:
                    resp = client.get(url)
            except (httpx.TimeoutException, httpx.TransportError, httpx.RequestError) as exc:
                last_exc = exc
                if attempt + 1 < attempts and time.monotonic() + 0.15 < deadline:
                    time.sleep(0.1)
                    continue
                raise ConnectionError_(
                    f"Proxy probe failed ({type(exc).__name__})",
                    reason="proxy_unreachable",
                ) from None

            st = resp.status_code
            if 300 <= st < 400:
                raise ConnectionError_(
                    f"Proxy unexpectedly redirected (HTTP {st})",
                    reason="unexpected_redirect",
                    status_code=st,
                )
            if st in (401, 403):
                raise ConnectionError_(
                    f"Proxy denied access (HTTP {st})",
                    reason="proxy_unauthorized",
                    status_code=st,
                )
            if st in (404, 410):
                raise ConnectionError_(
                    f"Proxy route not found (HTTP {st})",
                    reason="proxy_not_found",
                    status_code=st,
                )
            if 500 <= st < 600:
                last_exc = ConnectionError_(
                    f"Proxy server error (HTTP {st})",
                    reason="proxy_remote_error",
                    status_code=st,
                )
                if attempt + 1 < attempts and time.monotonic() + 0.15 < deadline:
                    time.sleep(0.1)
                    continue
                raise last_exc
            if st != 200:
                raise ConnectionError_(
                    f"Unexpected proxy HTTP status {st}",
                    reason="protocol_error",
                    status_code=st,
                )

            content_bytes = resp.content or b""
            if len(content_bytes) > _MAX_DISCOVERY_BYTES:
                raise ConnectionError_("Proxy /api/kernels response exceeded size budget.", reason="protocol_error")
            try:
                data = resp.json()
            except ValueError:
                raise ConnectionError_("Malformed JSON from proxy /api/kernels.", reason="protocol_error") from None
            if not isinstance(data, list):
                raise ConnectionError_("Expected list envelope from proxy /api/kernels.", reason="protocol_error")

            seen_ids: set[str] = set()
            validated: list[dict[str, Any]] = []
            for entry in data:
                if not isinstance(entry, dict):
                    raise ConnectionError_("Malformed kernel entry in proxy /api/kernels.", reason="protocol_error")
                kid = entry.get("id")
                if not isinstance(kid, str) or not _KERNEL_ID_RE.match(kid):
                    raise ConnectionError_("Kernel response missing valid 'id'.", reason="protocol_error")
                if kid in seen_ids:
                    raise ConnectionError_("Duplicate kernel ID returned by /api/kernels.", reason="protocol_error")
                seen_ids.add(kid)
                validated.append(entry)
            return validated

        raise ConnectionError_(
            f"Proxy unreachable ({type(last_exc).__name__ if last_exc else 'unknown'})",
            reason="proxy_unreachable",
        )

    @classmethod
    def post_control(
        cls,
        proxy_base: str,
        kernel_id: str,
        action: str,
        *,
        timeout: float = 10.0,
        transport: httpx.BaseTransport | None = None,
    ) -> tuple[int, dict[str, Any] | None]:
        """Execute non-idempotent POST /api/kernels/{id}/(interrupt|restart) without blind retries."""
        if action not in ("interrupt", "restart"):
            raise ValueError(f"Unsupported kernel control action: {action!r}")
        if not isinstance(kernel_id, str) or not _KERNEL_ID_RE.match(kernel_id):
            raise ConnectionError_("Invalid kernel identifier for control action.", reason="invalid_kernel_id")

        base = validate_proxy_base_url(proxy_base)
        url = f"{base}/api/kernels/{kernel_id}/{action}"
        headers = dict(cls._headers())
        kwargs: dict[str, Any] = {
            "timeout": max(0.5, float(timeout)),
            "follow_redirects": False,
            "verify": True,
            "headers": headers,
        }
        if transport is not None:
            kwargs["transport"] = transport

        try:
            with httpx.Client(**kwargs) as client:
                resp = client.post(url)
        except (httpx.TimeoutException, httpx.TransportError, httpx.RequestError) as exc:
            raise ConnectionError_(
                f"Kernel {action} request outcome unknown ({type(exc).__name__})",
                reason="outcome_unknown",
                outcome=OutcomeDetails(
                    phase=action,
                    dispatched="possibly_sent",
                    outcome_unknown=True,
                    reason="outcome_unknown",
                    remediation="Inspect `rnt status` / `rnt sync-status` before retrying.",
                ),
            ) from None

        st = resp.status_code
        if 300 <= st < 400:
            raise ConnectionError_(
                f"Proxy unexpectedly redirected on {action} (HTTP {st})",
                reason="unexpected_redirect",
                status_code=st,
            )
        if st in (401, 403):
            raise ConnectionError_(
                f"Proxy denied kernel {action} (HTTP {st})",
                reason="proxy_unauthorized",
                status_code=st,
            )
        if st in (404, 410):
            raise ConnectionError_(
                f"Proxy kernel not found on {action} (HTTP {st})",
                reason="proxy_not_found",
                status_code=st,
            )
        if 500 <= st < 600:
            raise ConnectionError_(
                f"Proxy server error on {action} (HTTP {st})",
                reason="outcome_unknown",
                status_code=st,
                outcome=OutcomeDetails(
                    phase=action,
                    dispatched="confirmed",
                    outcome_unknown=True,
                    reason="outcome_unknown",
                    remediation="Inspect `rnt status` before repeating control operation.",
                ),
            )

        if action == "interrupt":
            if st not in (200, 204):
                raise ConnectionError_(
                    f"Unexpected HTTP {st} from kernel interrupt.",
                    reason="protocol_error",
                    status_code=st,
                )
            return st, None

        # action == "restart"
        if st not in (200, 201):
            raise ConnectionError_(
                f"Unexpected HTTP {st} from kernel restart.",
                reason="protocol_error",
                status_code=st,
            )
        if len(resp.content or b"") > _MAX_DISCOVERY_BYTES:
            raise ConnectionError_("Kernel restart response exceeded size limit.", reason="protocol_error")
        try:
            payload = resp.json()
        except ValueError:
            raise ConnectionError_("Malformed JSON from kernel restart endpoint.", reason="protocol_error") from None
        if not isinstance(payload, dict) or payload.get("id") != kernel_id:
            raise ConnectionError_(
                "Kernel restart response did not confirm matching kernel ID.",
                reason="protocol_error",
            )
        return st, payload


def _deliver_callback_batch(
    batch: list[OutputRecord],
    on_output: Callable[[str, str], None] | None,
    on_event: Callable[[OutputRecord], None] | None,
) -> Exception | None:
    """Invoke caller callbacks outside all locks; return first exception without crashing."""
    for rec in batch:
        try:
            if on_event is not None:
                on_event(rec)
            if on_output is not None:
                if isinstance(rec, StreamOutput):
                    on_output(rec.name, rec.text)
                elif isinstance(rec, ErrorOutput):
                    if rec.traceback:
                        on_output("stderr", "\n".join(rec.traceback))
                    elif rec.ename or rec.evalue:
                        on_output("stderr", f"{rec.ename}: {rec.evalue}\n")
        except Exception as exc:
            return exc
    return None


class KaggleKernel:
    """Manages a generation-isolated WebSocket connection to a single Kaggle kernel."""

    def __init__(self, proxy_base: str, kernel_id: str) -> None:
        self.proxy_base = validate_proxy_base_url(proxy_base) if proxy_base else ""
        self.kernel_id = kernel_id

        self._msg = MessageBuilder()
        self._ws: Any = None
        self._conn_state = ConnState.DISCONNECTED
        self._exec_state = ExecState.UNKNOWN

        self._lifecycle_lock = threading.Lock()
        self._state_cond = threading.Condition(self._lifecycle_lock)
        self._send_lock = threading.Lock()

        self._collectors: dict[str, Any] = {}
        self._retained_bytes = 0
        self._generation = 0
        self._reader: threading.Thread | None = None
        self._stop = threading.Event()
        self._kernel_dead: str | None = None
        self._kernel_session: str | None = None
        self._in_callback_threads: set[int] = set()

        self.on_output: Callable[[str, str], None] | None = None

    # ── Construction & Proxy HTTP ─────────────────────────────

    @classmethod
    def from_url(
        cls,
        vscode_url: str,
        *,
        expected_kernel_id: str | None = None,
        http_transport: httpx.BaseTransport | None = None,
    ) -> "KaggleKernel":
        """Validate proxy URL and discover active Jupyter kernel ID unambiguously."""
        proxy_base = validate_proxy_base_url(vscode_url)
        kernel_id = cls._discover_kernel(
            proxy_base,
            expected_kernel_id=expected_kernel_id,
            http_transport=http_transport,
        )
        return cls(proxy_base, kernel_id)

    @staticmethod
    def _discover_kernel(
        proxy_base: str,
        *,
        expected_kernel_id: str | None = None,
        http_transport: httpx.BaseTransport | None = None,
    ) -> str:
        """GET /api/kernels using httpx(follow_redirects=False) with strict schema validation."""
        data = _ProxyHttpClient.get_kernels(proxy_base, timeout=15.0, transport=http_transport, retries=1)
        if not data:
            raise ConnectionError_("No kernels found on this proxy", reason="proxy_not_found")
        if expected_kernel_id is not None:
            for item in data:
                if item.get("id") == expected_kernel_id:
                    logger.info("Matched expected kernel: %s (state: %s)", expected_kernel_id, item.get("execution_state", "unknown"))
                    return expected_kernel_id
            raise ConnectionError_(
                f"Expected kernel {expected_kernel_id!r} absent from proxy /api/kernels.",
                reason="kernel_target_changed",
            )
        if len(data) != 1:
            raise ConnectionError_("Ambiguous target: multiple Jupyter kernels", reason="ambiguous_kernels")
        kernel_id = str(data[0]["id"])
        logger.info("Discovered kernel: %s (state: %s)", kernel_id, data[0].get("execution_state", "unknown"))
        return kernel_id

    @staticmethod
    def probe_kernels(
        proxy_base: str,
        *,
        timeout: float = 3.0,
        http_transport: httpx.BaseTransport | None = None,
    ) -> list[dict[str, Any]]:
        """Non-blocking REST read of active Jupyter kernels at GET /api/kernels."""
        return _ProxyHttpClient.get_kernels(proxy_base, timeout=timeout, transport=http_transport, retries=0)

    @classmethod
    def probe_kernel_state(
        cls,
        proxy_base: str,
        kernel_id: str | None = None,
        *,
        timeout: float = 3.0,
        http_transport: httpx.BaseTransport | None = None,
    ) -> dict[str, Any]:
        """Probe execution_state out-of-band without queueing behind shell execution."""
        now = time.time()
        try:
            if http_transport is None:
                kernels = cls.probe_kernels(proxy_base, timeout=timeout)
            else:
                kernels = cls.probe_kernels(proxy_base, timeout=timeout, http_transport=http_transport)
        except ConnectionError_ as exc:
            return {
                "state": "unavailable",
                "reason": exc.reason,
                "status_code": exc.status_code,
                "kernel_id": kernel_id,
                "source": "proxy_rest",
                "observed_at": now,
                "error": sanitize_text(exc),
            }
        except Exception as exc:
            return {
                "state": "unavailable",
                "reason": "proxy_unreachable",
                "kernel_id": kernel_id,
                "source": "proxy_rest",
                "observed_at": now,
                "error": sanitize_text(exc),
            }

        if not kernels:
            return {
                "state": "not_found",
                "reason": "no_kernels",
                "kernel_id": kernel_id,
                "source": "proxy_rest",
                "observed_at": now,
                "error": "No kernels returned by /api/kernels",
            }

        match = None
        if kernel_id:
            for item in kernels:
                if item.get("id") == kernel_id:
                    match = item
                    break
            if match is None:
                return {
                    "state": "not_found",
                    "reason": "kernel_target_changed",
                    "kernel_id": kernel_id,
                    "source": "proxy_rest",
                    "observed_at": now,
                    "error": f"Kernel {kernel_id!r} absent from /api/kernels",
                }
        elif len(kernels) == 1:
            match = kernels[0]
        else:
            return {
                "state": "unknown",
                "reason": "ambiguous_kernels",
                "kernel_id": None,
                "source": "proxy_rest",
                "observed_at": now,
                "error": f"Multiple kernels ({len(kernels)}) present without explicit kernel_id",
            }

        raw_state = str(match.get("execution_state") or "unknown").lower()
        norm_state = raw_state if raw_state in _KNOWN_PROXY_EXEC_STATES else "unknown"
        return {
            "state": norm_state,
            "kernel_id": match.get("id"),
            "source": "proxy_rest",
            "observed_at": now,
            "last_activity": match.get("last_activity"),
            "connections": match.get("connections"),
        }

    # ── WebSocket Connection & Teardown ───────────────────────

    def connect(self, *, timeout: float = 30.0) -> None:
        """Establish a generation-isolated WebSocket connection and start reader."""
        with self._lifecycle_lock:
            if self._conn_state == ConnState.CONNECTED and self._ws is not None:
                return
            self._conn_state = ConnState.CONNECTING

        validated_base = validate_proxy_base_url(self.proxy_base)
        parsed = urlparse(validated_base)
        ws_scheme = "wss" if parsed.scheme == "https" else "ws"
        ws_url = f"{ws_scheme}://{parsed.netloc}{parsed.path}/api/kernels/{self.kernel_id}/channels"
        logger.info("Connecting to kernel %s", self.kernel_id)

        deadline = time.monotonic() + max(1.0, float(timeout))
        ws_conn = None
        last_exc: Exception | None = None
        last_status: int | None = None
        max_attempts = 2

        for attempt in range(max_attempts):
            remaining = max(0.5, deadline - time.monotonic())
            try:
                ws_conn = websocket.create_connection(
                    ws_url,
                    header={"User-Agent": _USER_AGENT},
                    origin=_ORIGIN,
                    timeout=min(15.0, remaining),
                    redirect_limit=0,
                )
                break
            except websocket.WebSocketBadStatusException as exc:
                st = getattr(exc, "status_code", None)
                last_status = st
                last_exc = exc
                if st in (401, 403):
                    with self._lifecycle_lock:
                        self._conn_state = ConnState.DISCONNECTED
                    raise ConnectionError_(
                        f"Proxy rejected WebSocket handshake (HTTP {st})",
                        reason="proxy_unauthorized",
                        status_code=st,
                    ) from None
                if st in (404, 410):
                    with self._lifecycle_lock:
                        self._conn_state = ConnState.DISCONNECTED
                    raise ConnectionError_(
                        f"Proxy kernel channel not found (HTTP {st})",
                        reason="proxy_not_found",
                        status_code=st,
                    ) from None
                if st is not None and 300 <= st < 400:
                    with self._lifecycle_lock:
                        self._conn_state = ConnState.DISCONNECTED
                    raise ConnectionError_(
                        f"Proxy WebSocket attempted redirect (HTTP {st})",
                        reason="unexpected_redirect",
                        status_code=st,
                    ) from None
                if attempt + 1 < max_attempts and time.monotonic() + 0.3 < deadline:
                    time.sleep(0.25)
                    continue
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < max_attempts and time.monotonic() + 0.3 < deadline:
                    time.sleep(0.25)
                    continue

        if ws_conn is None:
            with self._lifecycle_lock:
                self._conn_state = ConnState.DISCONNECTED
            raise ConnectionError_(
                f"WebSocket connection failed ({type(last_exc).__name__})",
                reason="ws_handshake_failed",
                status_code=last_status,
            ) from None

        try:
            ws_conn.settimeout(_SOCKET_IO_TIMEOUT)
        except Exception:
            pass

        with self._lifecycle_lock:
            self._generation += 1
            gen = self._generation
            stop_ev = threading.Event()
            self._stop = stop_ev
            self._ws = ws_conn
            self._kernel_dead = None
            self._kernel_session = None
            self._conn_state = ConnState.CONNECTED
            self._exec_state = ExecState.UNKNOWN
            reader = self._spawn_reader_locked(ws_conn, stop_ev, gen)
            self._reader = reader

        logger.info("Connected to kernel %s (gen=%d)", self.kernel_id, gen)

    def _spawn_reader_locked(self, ws: Any, stop_ev: threading.Event, gen: int) -> threading.Thread:
        t = threading.Thread(
            target=self._reader_loop,
            args=(ws, stop_ev, gen),
            name=f"rnt-ws-reader-{gen}",
            daemon=True,
        )
        t.start()
        return t

    def _start_reader(self) -> None:
        """Start or bind reader thread cleanly (supports direct socket injection in unit tests)."""
        with self._lifecycle_lock:
            if self._ws is None:
                return
            if self._reader is not None and self._reader.is_alive():
                return
            self._generation += 1
            gen = self._generation
            stop_ev = threading.Event()
            self._stop = stop_ev
            try:
                self._ws.settimeout(_SOCKET_IO_TIMEOUT)
            except Exception:
                pass
            self._reader = self._spawn_reader_locked(self._ws, stop_ev, gen)

    def disconnect(self) -> None:
        """Wake reader thread cleanly, abort pending callers, join, and release socket."""
        with self._lifecycle_lock:
            ws = self._ws
            reader = self._reader
            stop_ev = self._stop
            already_clean = (self._conn_state == ConnState.DISCONNECTED and ws is None and reader is None)
            if already_clean:
                return
            self._conn_state = ConnState.CLOSING
            self._exec_state = ExecState.UNKNOWN
            self._generation += 1  # Retire current generation immediately
            stop_ev.set()

            pending = list(self._collectors.values())
            self._collectors.clear()
            self._retained_bytes = 0
            for c in pending:
                c.abort(
                    KernelConnectionLost(
                        "Disconnected before completion.",
                        reason="disconnected",
                        outcome=OutcomeDetails(
                            request_id=c.msg_id,
                            phase="wait",
                            dispatched="possibly_sent" if c.dispatched else "not_sent",
                            outcome_unknown=bool(c.dispatched),
                            reason="disconnected",
                            remediation="Reconnect and verify kernel state if work was already dispatched.",
                        ),
                    ),
                    stop_reason="disconnected",
                )
            self._state_cond.notify_all()

        # Perform socket wake-up and thread join strictly OUTSIDE locks.
        if ws is not None:
            abort_fn = getattr(ws, "abort", None)
            if callable(abort_fn):
                try:
                    abort_fn()
                except Exception:
                    pass
            else:
                close_fn = getattr(ws, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass

        if reader is not None and reader.is_alive() and threading.current_thread() is not reader:
            reader.join(timeout=3.0)

        if ws is not None:
            shut_fn = getattr(ws, "shutdown", None)
            if callable(shut_fn):
                try:
                    shut_fn()
                except Exception:
                    pass

        with self._lifecycle_lock:
            if self._ws is ws:
                self._ws = None
            if self._reader is reader:
                self._reader = None
            self._conn_state = ConnState.DISCONNECTED

    @property
    def connected(self) -> bool:
        with self._lifecycle_lock:
            return self._conn_state == ConnState.CONNECTED and self._ws is not None

    @property
    def conn_state(self) -> ConnState:
        with self._lifecycle_lock:
            return self._conn_state

    @property
    def exec_state(self) -> ExecState:
        with self._lifecycle_lock:
            return self._exec_state

    @property
    def generation(self) -> int:
        with self._lifecycle_lock:
            return self._generation

    @property
    def kernel_session(self) -> str | None:
        with self._lifecycle_lock:
            return self._kernel_session

    def pending_count(self) -> int:
        with self._lifecycle_lock:
            return len(self._collectors)

    # ── Reader / Demultiplexer ────────────────────────────────

    def _reader_loop(self, ws: Any, stop_ev: threading.Event, gen: int) -> None:
        bad_frames = 0
        while not stop_ev.is_set():
            try:
                raw = ws.recv()
            except websocket.WebSocketTimeoutException:
                continue
            except (websocket.WebSocketConnectionClosedException, OSError, ValueError):
                self._on_connection_lost(gen, stop_ev, "WebSocket closed during a request", "connection_lost")
                break
            except Exception as exc:
                self._on_connection_lost(gen, stop_ev, f"WebSocket read failed ({type(exc).__name__})", "connection_lost")
                break

            if raw is None or raw == "":
                # Unexpected EOF on closed/empty recv must not spin forever.
                if stop_ev.is_set():
                    break
                self._on_connection_lost(gen, stop_ev, "WebSocket reached unexpected EOF", "connection_lost")
                break

            try:
                msg = parse_message(raw)
                bad_frames = 0
            except ProtocolFrameError as exc:
                bad_frames += 1
                logger.warning("Ignoring malformed kernel frame (%s)", exc)
                if bad_frames >= 32:
                    self._on_connection_lost(gen, stop_ev, str(exc), "protocol_error")
                    break
                continue

            try:
                self._handle_frame(msg, gen)
            except ProtocolFrameError as exc:
                self._on_connection_lost(gen, stop_ev, str(exc), "protocol_error")
                break
            except Exception as exc:
                self._on_connection_lost(gen, stop_ev, f"Reader dispatch fault ({type(exc).__name__})", "protocol_error")
                break

    def _handle_frame(self, msg: dict[str, Any], gen: int = -1) -> None:
        if not isinstance(msg, dict):
            raise ProtocolFrameError("Non-object frame reached _handle_frame.")

        if gen >= 0:
            with self._lifecycle_lock:
                if gen != self._generation:
                    return

        if not validate_message_structure(msg, require_channel=True):
            return

        ksess = get_kernel_session(msg)
        if ksess:
            with self._lifecycle_lock:
                if gen < 0 or gen == self._generation:
                    self._kernel_session = ksess

        dead = is_kernel_dead_status(msg)
        if dead is not None:
            with self._lifecycle_lock:
                if gen >= 0 and gen != self._generation:
                    return
                self._kernel_dead = dead
                self._exec_state = ExecState.ERRORED
                collectors = list(self._collectors.values())
                self._collectors.clear()
                self._retained_bytes = 0
                for c in collectors:
                    c.abort(
                        KernelDiedError(
                            dead,
                            outcome=OutcomeDetails(
                                request_id=c.msg_id,
                                phase="wait",
                                dispatched="possibly_sent" if c.dispatched else "not_sent",
                                got_reply=getattr(getattr(c, "result", None), "got_reply", False),
                                got_idle=getattr(getattr(c, "result", None), "got_idle", False),
                                outcome_unknown=bool(c.dispatched),
                                reason="kernel_died",
                                remediation="Run `rnt restart` to reset kernel state cleanly.",
                            ),
                        ),
                        stop_reason="kernel_died",
                    )
                self._state_cond.notify_all()
            return

        self._dispatch_to_collectors(msg)

    def _dispatch_to_collectors(self, msg: dict[str, Any]) -> None:
        parent_id = get_parent_msg_id(msg)
        with self._lifecycle_lock:
            collector = self._collectors.get(parent_id) if parent_id else None
        if collector is not None:
            collector.feed(msg)

    def _on_connection_lost(
        self,
        gen: int,
        stop_ev: threading.Event,
        message: str,
        reason: str,
    ) -> None:
        with self._lifecycle_lock:
            # Intentional shutdown or retired generation must NEVER emit false disconnect warnings.
            if stop_ev.is_set() or gen != self._generation or self._conn_state == ConnState.CLOSING:
                return
            self._conn_state = ConnState.DISCONNECTED
            self._exec_state = ExecState.UNKNOWN
            self._generation += 1
            collectors = list(self._collectors.values())
            self._collectors.clear()
            self._retained_bytes = 0
            for c in collectors:
                c.abort(
                    KernelConnectionLost(
                        message,
                        reason=reason,
                        outcome=OutcomeDetails(
                            request_id=c.msg_id,
                            phase="wait",
                            dispatched="possibly_sent" if c.dispatched else "not_sent",
                            got_reply=getattr(getattr(c, "result", None), "got_reply", False),
                            got_idle=getattr(getattr(c, "result", None), "got_idle", False),
                            outcome_unknown=bool(c.dispatched),
                            reason=reason,
                            remediation="Inspect kernel state (`rnt status` / `rnt sync-status`) before retrying.",
                        ),
                    ),
                    stop_reason=reason,
                )
            self._state_cond.notify_all()
        logger.warning("WebSocket connection to kernel %s lost (%s)", self.kernel_id, reason)

    # ── Synchronized Send & Monotonic Wait ────────────────────

    def _available_conn_budget(self, current_req_bytes: int) -> int:
        # Leave private transfers unblocked against user connection cap unless exhausted cleanly.
        return max(0, CONN_MAX_RETAINED_BYTES - current_req_bytes)

    def _send_and_wait(
        self,
        msg_id: str,
        collector: Any,
        payload: str,
        timeout: float,
    ) -> None:
        import math

        if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a finite positive number of seconds")

        deadline = time.monotonic() + float(timeout)
        tid = threading.get_ident()

        with self._lifecycle_lock:
            if tid in self._in_callback_threads:
                raise RuntimeError("Recursive kernel execution inside an output callback is not allowed.")
            if self._conn_state != ConnState.CONNECTED or self._ws is None:
                raise ConnectionError_("Not connected to kernel", reason="not_connected")
            if self._kernel_dead is not None:
                raise KernelDiedError(self._kernel_dead)
            if len(self._collectors) >= MAX_PENDING_REQUESTS:
                raise ConnectionError_(
                    f"Too many concurrent pending kernel requests (limit {MAX_PENDING_REQUESTS}).",
                    reason="too_many_pending",
                )
            active_gen = self._generation
            self._collectors[msg_id] = collector
            self._exec_state = ExecState.RUNNING

        def _cleanup_after(stop_reason: str | None) -> None:
            with self._lifecycle_lock:
                self._collectors.pop(msg_id, None)
                remaining = len(self._collectors)
                if self._kernel_dead is None and self._conn_state == ConnState.CONNECTED:
                    if remaining == 0:
                        if stop_reason in ("timeout", "cancelled", "disconnected"):
                            self._exec_state = ExecState.UNKNOWN
                        else:
                            res = getattr(collector, "result", None)
                            self._exec_state = ExecState.IDLE if (res is None or res.success) else ExecState.ERRORED
                self._state_cond.notify_all()

        stop_reason_recorded: str | None = None
        cursor = 0
        on_output_cb = getattr(collector, "on_output", None)
        on_event_cb = getattr(collector, "on_event", None)

        try:
            # 1. Serialize socket write strictly under _send_lock without holding _lifecycle_lock.
            with self._send_lock:
                with self._lifecycle_lock:
                    if (
                        active_gen != self._generation
                        or self._conn_state != ConnState.CONNECTED
                        or self._ws is None
                    ):
                        raise KernelConnectionLost(
                            "WebSocket closed before dispatch.",
                            reason="disconnected",
                            outcome=OutcomeDetails(
                                request_id=msg_id,
                                phase="send",
                                dispatched="not_sent",
                                outcome_unknown=False,
                                reason="disconnected",
                            ),
                        )
                    if self._kernel_dead is not None:
                        raise KernelDiedError(
                            self._kernel_dead,
                            outcome=OutcomeDetails(
                                request_id=msg_id,
                                phase="send",
                                dispatched="not_sent",
                                outcome_unknown=False,
                                reason="kernel_died",
                            ),
                        )
                    ws_target = self._ws
                    if time.monotonic() >= deadline:
                        raise KernelTimeoutError(
                            f"request timed out before dispatch ({timeout}s)",
                            outcome=OutcomeDetails(
                                request_id=msg_id,
                                phase="send",
                                dispatched="not_sent",
                                outcome_unknown=False,
                                reason="timeout",
                            ),
                        )
                    collector.dispatched = True

                try:
                    ws_target.send(payload)
                except Exception as exc:
                    err_cls = type(exc).__name__
                    outcome = OutcomeDetails(
                        request_id=msg_id,
                        phase="send",
                        dispatched="possibly_sent",
                        outcome_unknown=True,
                        reason="send_failed",
                        remediation="Observe kernel health (`rnt status` / `rnt sync-status`) before retrying.",
                    )
                    # Retire failed transport generation safely cleanly without raw exception leak.
                    with self._lifecycle_lock:
                        if active_gen == self._generation and self._conn_state == ConnState.CONNECTED:
                            self._conn_state = ConnState.DISCONNECTED
                            self._exec_state = ExecState.UNKNOWN
                            self._generation += 1
                            self._state_cond.notify_all()
                    raise KernelConnectionLost(
                        f"send failed ({err_cls})",
                        outcome=outcome,
                        reason="send_failed",
                    ) from None

            # 2. Wait on Condition + deliver ordered callbacks safely outside locks.
            while True:
                if hasattr(collector, "drain_events") and (on_output_cb is not None or on_event_cb is not None):
                    cursor, batch = collector.drain_events(cursor)
                    if batch and collector.callback_error is None:
                        with self._lifecycle_lock:
                            self._in_callback_threads.add(tid)
                        try:
                            cb_err = _deliver_callback_batch(batch, on_output_cb, on_event_cb)
                        finally:
                            with self._lifecycle_lock:
                                self._in_callback_threads.discard(tid)
                        if cb_err is not None:
                            collector.callback_error = cb_err
                            on_output_cb = None
                            on_event_cb = None

                if collector.done.is_set():
                    break

                remaining_s = deadline - time.monotonic()
                if remaining_s <= 0:
                    stop_reason_recorded = "timeout"
                    collector.finish_local(stop_reason="timeout")
                    res = getattr(collector, "result", None)
                    raise KernelTimeoutError(
                        f"request timed out after {timeout}s",
                        outcome=OutcomeDetails(
                            request_id=msg_id,
                            phase="wait",
                            dispatched="confirmed" if collector.dispatched else "not_sent",
                            got_reply=bool(getattr(res, "got_reply", False)),
                            got_idle=bool(getattr(res, "got_idle", False)),
                            outcome_unknown=True,
                            partial_output=bool(getattr(res, "outputs", None)),
                            reason="timeout",
                            remediation="Execution may still be running remotely; inspect `rnt status` or `rnt sync-status`.",
                        ),
                    )

                # Poll Condition wait in short slices so event callbacks stream interactively.
                wait_slice = min(remaining_s, 0.05) if (on_output_cb is not None or on_event_cb is not None) else remaining_s
                if hasattr(collector, "wait_for_done"):
                    collector.wait_for_done(wait_slice)
                else:
                    collector.done.wait(wait_slice)

            # Drain any trailing output frames emitted right before final idle.
            if hasattr(collector, "drain_events") and (on_output_cb is not None or on_event_cb is not None) and collector.callback_error is None:
                cursor, batch = collector.drain_events(cursor)
                if batch:
                    with self._lifecycle_lock:
                        self._in_callback_threads.add(tid)
                    try:
                        cb_err = _deliver_callback_batch(batch, on_output_cb, on_event_cb)
                    finally:
                        with self._lifecycle_lock:
                            self._in_callback_threads.discard(tid)
                    if cb_err is not None:
                        collector.callback_error = cb_err

            if collector.error_exc is not None:
                stop_reason_recorded = getattr(collector.error_exc, "reason", "aborted")
                raise collector.error_exc

            if getattr(collector, "callback_error", None) is not None:
                res = getattr(collector, "result", None)
                if res is not None:
                    raise DeliveryError(
                        "Output callback failed after cell execution completed cleanly.",
                        result=res,
                    ) from collector.callback_error
                raise RuntimeError("Output callback failed.") from collector.callback_error

        except KeyboardInterrupt:
            stop_reason_recorded = "cancelled"
            if hasattr(collector, "finish_local"):
                collector.finish_local(stop_reason="cancelled")
            raise
        finally:
            _cleanup_after(stop_reason_recorded)

    # ── Execution ─────────────────────────────────────────────

    def execute(
        self,
        code: str,
        *,
        timeout: float = _EXECUTE_TIMEOUT,
        silent: bool = False,
        on_output: Callable[[str, str], None] | None = None,
        on_event: Callable[[OutputRecord], None] | None = None,
    ) -> ExecutionResult:
        """Execute user code on the kernel under bounded retention & monotonic deadline."""
        msg_id, payload = self._msg.execute_request(code, silent=silent)
        eff_out = None if silent else (on_output or self.on_output)
        eff_ev = None if silent else on_event
        collector = ExecutionCollector(
            msg_id,
            on_output=eff_out,
            on_event=eff_ev,
            max_bytes=USER_MAX_BYTES,
            max_events=USER_MAX_EVENTS,
            conn_budget_fn=self._available_conn_budget,
        )
        self._send_and_wait(msg_id, collector, payload, timeout)
        return collector.result

    def execute_internal(
        self,
        code: str,
        *,
        timeout: float = 60.0,
        max_output_bytes: int = PRIVATE_MAX_BYTES,
    ) -> ExecutionResult:
        """Execute internal sync/artifact helpers cleanly with private non-history budget."""
        msg_id, payload = self._msg.execute_request(code, silent=False, store_history=False)
        collector = ExecutionCollector(
            msg_id,
            on_output=None,
            on_event=None,
            max_bytes=max_output_bytes,
            max_events=PRIVATE_MAX_EVENTS,
            conn_budget_fn=None,
        )
        self._send_and_wait(msg_id, collector, payload, timeout)
        return collector.result

    def execute_silent(self, code: str, *, timeout: float = 60.0) -> ExecutionResult:
        """Execute code silently (no history, no streaming callbacks)."""
        return self.execute(code, timeout=timeout, silent=True)

    # ── Health & Control ──────────────────────────────────────

    def kernel_info(self, *, timeout: float = _INFO_TIMEOUT) -> dict[str, Any]:
        """Send kernel_info_request on shell and update observed server header.session."""
        msg_id, payload = self._msg.kernel_info_request()
        collector = _InfoCollector(msg_id)
        self._send_and_wait(msg_id, collector, payload, timeout)
        if collector.kernel_session:
            with self._lifecycle_lock:
                self._kernel_session = collector.kernel_session
        return collector.content or {}

    def health(
        self,
        *,
        timeout: float = 3.0,
        http_transport: httpx.BaseTransport | None = None,
    ) -> dict[str, Any]:
        """Out-of-band connection + proxy REST observation (never uses shell execution)."""
        probe = (
            self.probe_kernel_state(self.proxy_base, self.kernel_id, timeout=timeout)
            if http_transport is None
            else self.probe_kernel_state(
                self.proxy_base,
                self.kernel_id,
                timeout=timeout,
                http_transport=http_transport,
            )
        )
        with self._lifecycle_lock:
            return {
                "connected": self._conn_state == ConnState.CONNECTED and self._ws is not None,
                "conn_state": self._conn_state.value,
                "local_exec_hint": self._exec_state.value,
                "generation": self._generation,
                "pending_requests": len(self._collectors),
                "kernel_id": self.kernel_id,
                "kernel_session": self._kernel_session,
                "kernel_dead": self._kernel_dead,
                "remote_state": probe.get("state", "unknown"),
                "remote_observed_at": probe.get("observed_at"),
                "remote_source": probe.get("source", "proxy_rest"),
                "remote_error": probe.get("error"),
            }

    def interrupt(
        self,
        *,
        wait: bool = True,
        timeout: float = 30.0,
        http_transport: httpx.BaseTransport | None = None,
    ) -> dict[str, Any]:
        """Interrupt active kernel execution via live-verified POST /api/kernels/{id}/interrupt.

        Verified live against Kaggle Jupyter proxy (HTTP 204, preserves WS and memory).
        Bypasses ``_send_lock`` and execution locks cleanly so concurrent callers can interrupt.
        """
        import math

        if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a finite positive number of seconds")

        deadline = time.monotonic() + float(timeout)
        with self._lifecycle_lock:
            had_local_pending = len(self._collectors) > 0

        http_status, _ = _ProxyHttpClient.post_control(
            self.proxy_base,
            self.kernel_id,
            "interrupt",
            timeout=min(10.0, float(timeout)),
            transport=http_transport,
        )

        observed_state = "accepted"
        if wait:
            if had_local_pending:
                with self._lifecycle_lock:
                    while len(self._collectors) > 0 and self._conn_state == ConnState.CONNECTED:
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            break
                        self._state_cond.wait(timeout=min(rem, 0.25))

            while True:
                probe = (
                    self.probe_kernel_state(self.proxy_base, self.kernel_id, timeout=min(3.0, max(0.5, deadline - time.monotonic())))
                    if http_transport is None
                    else self.probe_kernel_state(
                        self.proxy_base,
                        self.kernel_id,
                        timeout=min(3.0, max(0.5, deadline - time.monotonic())),
                        http_transport=http_transport,
                    )
                )
                st = probe.get("state", "unknown")
                if st == "idle":
                    observed_state = "idle"
                    break
                if st == "not_found":
                    raise ConnectionError_(
                        f"Kernel {self.kernel_id!r} disappeared during interrupt.",
                        reason="kernel_target_changed",
                    )
                if st in ("dead", "restarting", "autorestarting"):
                    observed_state = st
                    break
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise KernelTimeoutError(
                        f"Interrupt signal accepted (HTTP {http_status}), but kernel stayed {st!r} after {timeout}s.",
                        reason="interrupt_unknown",
                        outcome=OutcomeDetails(
                            phase="interrupt",
                            dispatched="confirmed",
                            outcome_unknown=True,
                            reason="interrupt_unknown",
                            remediation="Inspect `rnt status` / `rnt sync-status` before retrying or interrupting again.",
                        ),
                    )
                time.sleep(min(0.25, rem))

        return {
            "interrupted": True,
            "kernel_id": self.kernel_id,
            "http_status": http_status,
            "state": observed_state,
            "was_local_pending": had_local_pending,
        }

    def restart(
        self,
        *,
        timeout: float = 60.0,
        http_transport: httpx.BaseTransport | None = None,
    ) -> dict[str, Any]:
        """Restart the Python kernel via POST /api/kernels/{id}/restart and verify new runtime identity.

        Verified live against Kaggle Jupyter proxy: REST restart resets runtime memory cleanly and
        rotates ``header.session`` across kernel_info checks. Disconnects stale WS first so IOPub
        ``restarting`` transitions cannot poison the replacement socket generation.
        """
        import math

        if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a finite positive number of seconds")

        deadline = time.monotonic() + float(timeout)
        if self.pending_count() > 0:
            raise ConnectionError_(
                "Cannot restart kernel while local executions are pending; interrupt or wait first.",
                reason="kernel_busy",
            )

        prev_session = self.kernel_session
        if prev_session is None and self.connected:
            try:
                self.kernel_info(timeout=min(5.0, max(1.0, deadline - time.monotonic())))
                prev_session = self.kernel_session
            except Exception:
                pass

        # Retire active WebSocket cleanly before triggering restart so IOPub 'restarting'
        # broadcasts never poison the fresh socket generation.
        self.disconnect()

        rem = max(1.0, deadline - time.monotonic())
        http_status, _ = _ProxyHttpClient.post_control(
            self.proxy_base,
            self.kernel_id,
            "restart",
            timeout=min(15.0, rem),
            transport=http_transport,
        )

        # Wait for kernel proxy REST model to settle back to idle
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise KernelTimeoutError(
                    f"Kernel restart requested (HTTP {http_status}) did not reach idle within {timeout}s.",
                    reason="restart_timeout",
                    outcome=OutcomeDetails(
                        phase="restart",
                        dispatched="confirmed",
                        outcome_unknown=True,
                        reason="restart_timeout",
                        remediation="Inspect `rnt status` / `rnt sync-status` before connecting.",
                    ),
                )
            probe = (
                self.probe_kernel_state(self.proxy_base, self.kernel_id, timeout=min(3.0, rem))
                if http_transport is None
                else self.probe_kernel_state(
                    self.proxy_base,
                    self.kernel_id,
                    timeout=min(3.0, rem),
                    http_transport=http_transport,
                )
            )
            st = probe.get("state", "unknown")
            if st == "idle":
                break
            if st == "not_found":
                raise ConnectionError_(
                    f"Kernel {self.kernel_id!r} disappeared during restart.",
                    reason="kernel_target_changed",
                )
            if st == "unavailable" and probe.get("reason") in ("proxy_unauthorized", "proxy_not_found", "unexpected_redirect"):
                raise ConnectionError_(
                    str(probe.get("error") or "Kernel restart probe failed"),
                    reason=str(probe.get("reason")),
                )
            time.sleep(min(0.25, max(0.05, deadline - time.monotonic())))

        rem = max(2.0, deadline - time.monotonic())
        self.connect(timeout=rem)
        self.kernel_info(timeout=min(15.0, max(2.0, deadline - time.monotonic())))
        new_session = self.kernel_session

        if not prev_session or not new_session or prev_session == new_session:
            self.disconnect()
            if not prev_session and not new_session:
                detail = "Kernel session identity was unavailable before and after restart; cannot verify fresh Python process."
            elif not prev_session or not new_session:
                detail = "Kernel session identity was not observed across restart; cannot verify fresh Python process."
            else:
                detail = "Kernel session identity did not change after restart; cannot verify fresh Python process."
            raise ConnectionError_(
                detail,
                reason="restart_unverified",
                outcome=OutcomeDetails(
                    phase="restart",
                    dispatched="confirmed",
                    outcome_unknown=True,
                    reason="restart_unverified",
                    remediation="Inspect `rnt status` / `rnt sync-status` and verify Python state before continuing.",
                ),
            )

        logger.info("Kernel %s restarted (session_changed=True)", self.kernel_id)
        return {
            "restarted": True,
            "kernel_id": self.kernel_id,
            "http_status": http_status,
            "session_changed": True,
            "previous_session_prefix": prev_session[:8],
            "new_session_prefix": new_session[:8],
        }

    def __repr__(self) -> str:
        return (
            f"KaggleKernel(kernel_id={self.kernel_id!r}, "
            f"conn={self._conn_state.value}, exec={self._exec_state.value})"
        )

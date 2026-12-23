"""Execution outcome taxonomy, bounded collectors, and ordered result tracking.

Design contract (Stage 3 Plan 12 §2):
  * Dual-flag termination requires valid shell ``execute_reply`` (explicit
    status in ``ok | error | abort``) AND matching IOPub ``status=idle``.
  * User callbacks never execute inside the WebSocket reader thread; callers drain
    bounded ordered events via a ``Condition`` cursor cleanly outside locks.
  * User execution output enforces finite memory/event caps (``USER_MAX_BYTES`` /
    ``USER_MAX_EVENTS``), distinct from private sync/artifact transfer budgets
    (``PRIVATE_MAX_BYTES``).
  * Unconfirmed execution termination (timeout, Ctrl+C, dropped socket) carries
    structured ``OutcomeDetails`` with ``outcome_unknown=True`` and never authorizes
    blind replay.
"""

from __future__ import annotations

import enum
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Union

from rnt.kernel.messages import (
    EXPECTED_MSG_CHANNEL,
    get_channel,
    get_kernel_session,
    get_msg_type,
)
from rnt.logging import sanitize_text

# IOPub `status` execution_state values that mean the kernel process died/cycling.
DEAD_EXECUTION_STATES = frozenset({"restarting", "dead", "autorestarting"})

_VALID_REPLY_STATUSES = frozenset({"ok", "error", "abort", "aborted"})

# Conservative PyTorch / CUDA runtime OOM indicators (normal Python exceptions; kernel stays alive).
_CUDA_OOM_MARKERS = (
    "CUDA out of memory",
    "CUDA_ERROR_OUT_OF_MEMORY",
    "OutOfMemoryError",
    "CUDNN_STATUS_ALLOC_FAILED",
)

# Output retention caps (Stage 3 Plan 12 §2C)
USER_MAX_BYTES = 4 * 1024 * 1024       # 4 MiB per user execution
USER_MAX_EVENTS = 4096                 # max ordered records retained per request
CONN_MAX_RETAINED_BYTES = 16 * 1024 * 1024
PRIVATE_MAX_BYTES = 40 * 1024 * 1024   # private pull/sync ceiling
PRIVATE_MAX_EVENTS = 32768
MAX_PENDING_REQUESTS = 16


@dataclass(frozen=True)
class OutcomeDetails:
    """Structured failure/uncertainty evidence for SDK & CLI error handling."""

    request_id: str | None = None
    phase: str = "execute"
    dispatched: str = "not_sent"       # "not_sent" | "possibly_sent" | "confirmed"
    got_reply: bool = False
    got_idle: bool = False
    reply_status: str | None = None
    outcome_unknown: bool = False
    partial_output: bool = False
    reason: str = "kernel_error"
    remediation: str | None = None

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "phase": self.phase,
            "dispatched": self.dispatched,
            "got_reply": self.got_reply,
            "got_idle": self.got_idle,
            "reply_status": self.reply_status,
            "outcome_unknown": self.outcome_unknown,
            "partial_output": self.partial_output,
            "reason": self.reason,
            "remediation": self.remediation,
        }


class KernelError(Exception):
    """Base class for kernel-plane failures."""

    def __init__(
        self,
        message: str = "Kernel error",
        *,
        reason: str = "kernel_error",
        outcome: OutcomeDetails | None = None,
        remediation: str | None = None,
    ) -> None:
        super().__init__(sanitize_text(message, max_len=360))
        self.reason = reason
        self.outcome = outcome
        self.remediation = sanitize_text(remediation, max_len=240) if remediation else (
            outcome.remediation if outcome else None
        )


class KernelDiedError(KernelError):
    """The kernel process terminated or is restarting mid-session."""

    def __init__(
        self,
        state: str = "dead",
        *,
        outcome: OutcomeDetails | None = None,
    ) -> None:
        safe_state = sanitize_text(state, max_len=64)
        super().__init__(
            f"kernel process terminated or restarting (execution_state={safe_state!r}); a restart is required",
            reason="kernel_died",
            outcome=outcome or OutcomeDetails(
                phase="wait",
                dispatched="possibly_sent",
                outcome_unknown=True,
                reason="kernel_died",
                remediation="Run `rnt status` to verify container state and `rnt restart` (after syncing) to reinitialize.",
            ),
            remediation="Verify status and restart before continuing work.",
        )
        self.state = safe_state


class KernelConnectionLost(KernelError):
    """WebSocket connection failed or closed during an operation."""

    def __init__(
        self,
        message: str = "WebSocket closed during a request",
        *,
        outcome: OutcomeDetails | None = None,
        reason: str = "connection_lost",
    ) -> None:
        super().__init__(
            message,
            reason=reason,
            outcome=outcome or OutcomeDetails(
                phase="wait",
                dispatched="possibly_sent",
                outcome_unknown=True,
                reason=reason,
                remediation="Observe kernel health (`rnt status` / `rnt sync-status`) before retrying; do not assume work aborted.",
            ),
        )


class KernelTimeoutError(TimeoutError, KernelError):
    """Local deadline elapsed waiting on a kernel request (built-in TimeoutError compatible)."""

    def __init__(
        self,
        message: str = "Kernel request timed out",
        *,
        outcome: OutcomeDetails | None = None,
        reason: str = "timeout",
    ) -> None:
        TimeoutError.__init__(self, sanitize_text(message, max_len=360))
        KernelError.__init__(
            self,
            message,
            reason=reason,
            outcome=outcome or OutcomeDetails(
                phase="wait",
                dispatched="possibly_sent",
                outcome_unknown=True,
                reason=reason,
                remediation="Cell execution may still be running remotely. Inspect `rnt status` or `rnt sync-status` cleanly.",
            ),
        )


class DeliveryError(RuntimeError):
    """User output callback failed *after* remote code executed cleanly."""

    def __init__(self, message: str, *, result: "ExecutionResult") -> None:
        super().__init__(sanitize_text(message, max_len=300))
        self.result = result
        self.reason = "delivery_error"


class BootstrapError(KernelError):
    """Configured explicit project setup (`--setup` or `restart`) failed."""

    def __init__(
        self,
        message: str,
        *,
        stage: str = "setup",
        step_index: int | None = None,
        outcome: OutcomeDetails | None = None,
    ) -> None:
        super().__init__(
            message,
            reason="bootstrap_failed",
            outcome=outcome,
            remediation="Inspect `[bootstrap]` in rnt.toml and retry explicit setup.",
        )
        self.stage = stage
        self.step_index = step_index


def is_cuda_oom(result: "ExecutionResult") -> bool:
    """True if a completed execution failed with a recoverable CUDA/PyTorch OOM exception."""
    err = result.error
    if err is None:
        return False
    hay = f"{err.ename} {err.evalue}"
    return any(m in hay for m in _CUDA_OOM_MARKERS)


class ExecState(enum.Enum):
    """Client-local execution hint states (not authoritative over external UI cells)."""

    IDLE = "idle"
    SUBMITTED = "submitted"
    RUNNING = "running"
    COMPLETED = "completed"
    ERRORED = "errored"
    UNKNOWN = "unknown"


@dataclass
class StreamOutput:
    """Coalesced stdout or stderr chunk."""

    name: str      # "stdout" or "stderr"
    text: str


@dataclass
class DisplayOutput:
    """Ordered display_data, update_display_data, or execute_result."""

    data: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)
    is_result: bool = False
    is_update: bool = False
    display_id: str | None = None

    def plain_text(self) -> str:
        val = self.data.get("text/plain")
        return val if isinstance(val, str) else ""

    def mime_summary(self) -> str:
        mimes = [k for k in self.data.keys() if isinstance(k, str)]
        return ", ".join(mimes[:4]) if mimes else "empty"


@dataclass
class ErrorOutput:
    """An error traceback."""

    ename: str
    evalue: str
    traceback: list[str]


@dataclass
class ClearOutputEvent:
    """clear_output notice."""

    wait: bool = False


OutputRecord = Union[StreamOutput, DisplayOutput, ErrorOutput, ClearOutputEvent]


@dataclass
class ExecutionResult:
    """Collected ordered result of a single execute_request."""

    msg_id: str
    outputs: list[OutputRecord] = field(default_factory=list)
    execution_count: int | None = None
    status: str = "ok"          # "ok", "error", "abort"
    got_reply: bool = False
    got_idle: bool = False
    truncated: bool = False
    dropped_events: int = 0
    dropped_bytes: int = 0
    retained_bytes: int = 0
    kernel_session: str | None = None
    local_stop_reason: str | None = None
    dispatched: bool = False

    @property
    def complete(self) -> bool:
        """Both validated shell reply and IOPub idle must arrive."""
        return self.got_reply and self.got_idle and self.status in ("ok", "error", "abort")

    @property
    def success(self) -> bool:
        return self.complete and self.status == "ok"

    @property
    def stdout(self) -> str:
        return "".join(
            o.text for o in self.outputs
            if isinstance(o, StreamOutput) and o.name == "stdout"
        )

    @property
    def stderr(self) -> str:
        return "".join(
            o.text for o in self.outputs
            if isinstance(o, StreamOutput) and o.name == "stderr"
        )

    @property
    def error(self) -> ErrorOutput | None:
        for o in self.outputs:
            if isinstance(o, ErrorOutput):
                return o
        return None

    def plain_text(self) -> str:
        parts: list[str] = []
        for o in self.outputs:
            if isinstance(o, StreamOutput):
                parts.append(o.text)
            elif isinstance(o, DisplayOutput):
                plain = o.plain_text()
                if plain:
                    parts.append(plain if plain.endswith("\n") else f"{plain}\n")
                elif o.data:
                    parts.append(f"[display_data: {o.mime_summary()}]\n")
            elif isinstance(o, ErrorOutput):
                parts.append(f"{o.ename}: {o.evalue}")
        return "".join(parts)

    def to_public_dict(self) -> dict[str, Any]:
        ordered: list[dict[str, Any]] = []
        for idx, rec in enumerate(self.outputs):
            if isinstance(rec, StreamOutput):
                ordered.append({"pos": idx, "kind": "stream", "name": rec.name, "length": len(rec.text)})
            elif isinstance(rec, DisplayOutput):
                entry: dict[str, Any] = {
                    "pos": idx,
                    "kind": "execute_result" if rec.is_result else ("update_display_data" if rec.is_update else "display_data"),
                    "mimes": [k for k in rec.data.keys() if isinstance(k, str)],
                }
                plain = rec.plain_text()
                if plain:
                    entry["text"] = plain[:16384]
                ordered.append(entry)
            elif isinstance(rec, ErrorOutput):
                ordered.append({"pos": idx, "kind": "error", "ename": rec.ename, "evalue": rec.evalue})
            elif isinstance(rec, ClearOutputEvent):
                ordered.append({"pos": idx, "kind": "clear_output", "wait": rec.wait})
        err = self.error
        return {
            "success": self.success,
            "status": self.status,
            "complete": self.complete,
            "execution_count": self.execution_count,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "outputs": ordered,
            "error": (
                {"ename": err.ename, "evalue": err.evalue, "traceback": list(err.traceback)}
                if err is not None
                else None
            ),
            "truncated": self.truncated,
            "dropped_events": self.dropped_events,
            "dropped_bytes": self.dropped_bytes,
        }


def _utf8_size(text: str) -> int:
    return len(text.encode("utf-8", errors="replace"))


class ExecutionCollector:
    """Thread-safe bounded frame accumulator for a single execute_request.

    The sole WebSocket reader thread only validates and buffers records cleanly;
    caller threads consume events via ``drain_events()`` outside locks.
    """

    def __init__(
        self,
        msg_id: str,
        on_output: Callable[[str, str], None] | None = None,
        *,
        on_event: Callable[[OutputRecord], None] | None = None,
        max_bytes: int = USER_MAX_BYTES,
        max_events: int = USER_MAX_EVENTS,
        conn_budget_fn: Callable[[int], int] | None = None,
    ) -> None:
        self.result = ExecutionResult(msg_id=msg_id)
        self.on_output = on_output
        self.on_event = on_event
        self.max_bytes = max(1024, int(max_bytes))
        self.max_events = max(16, int(max_events))
        self._conn_budget_fn = conn_budget_fn

        self._lock = threading.Lock()
        self.cond = threading.Condition(self._lock)
        # Keep `done` event for drop-in compatibility with existing tests/wait mocks.
        self.done = threading.Event()
        self.error_exc: Exception | None = None
        self.callback_error: Exception | None = None
        self._frozen = False
        self._events: list[OutputRecord] = []
        self._event_count = 0
        self._retaining_stream_events = 0

    @property
    def msg_id(self) -> str:
        return self.result.msg_id

    @property
    def dispatched(self) -> bool:
        return self.result.dispatched

    @dispatched.setter
    def dispatched(self, value: bool) -> None:
        self.result.dispatched = bool(value)

    @property
    def frozen(self) -> bool:
        with self._lock:
            return self._frozen

    def _remaining_budget(self) -> int:
        req_rem = max(0, self.max_bytes - self.result.retained_bytes)
        if self._conn_budget_fn is not None:
            conn_rem = max(0, self._conn_budget_fn(self.result.retained_bytes))
            return min(req_rem, conn_rem)
        return req_rem

    def _charge_or_drop(self, nbytes: int) -> bool:
        if nbytes <= 0:
            return True
        if self._event_count >= self.max_events:
            self.result.truncated = True
            self.result.dropped_events += 1
            self.result.dropped_bytes += nbytes
            return False
        rem = self._remaining_budget()
        if nbytes > rem:
            self.result.truncated = True
            self.result.dropped_events += 1
            self.result.dropped_bytes += nbytes
            return False
        self.result.retained_bytes += nbytes
        return True

    def _append_stream_locked(self, name: str, text: str) -> None:
        raw_bytes = _utf8_size(text)
        rem = self._remaining_budget()
        if rem <= 0 or (self._event_count >= self.max_events and not (self.result.outputs and isinstance(self.result.outputs[-1], StreamOutput) and self.result.outputs[-1].name == name)):
            self.result.truncated = True
            self.result.dropped_events += 1
            self.result.dropped_bytes += raw_bytes
            return
        if raw_bytes > rem:
            # Slice safely at UTF-8 char boundary
            encoded = text.encode("utf-8", errors="replace")[:rem]
            clipped = encoded.decode("utf-8", errors="ignore")
            dropped = raw_bytes - _utf8_size(clipped)
            self.result.truncated = True
            self.result.dropped_bytes += max(0, dropped)
            text = clipped
            raw_bytes = _utf8_size(text)
            if not text:
                return
        self.result.retained_bytes += raw_bytes

        # Coalesce consecutive outputs on the same stream to keep event memory low.
        if (
            self.result.outputs
            and isinstance(self.result.outputs[-1], StreamOutput)
            and self.result.outputs[-1].name == name
        ):
            self.result.outputs[-1].text += text
        else:
            self.result.outputs.append(StreamOutput(name=name, text=text))
            self._event_count += 1

        if (
            self._events
            and isinstance(self._events[-1], StreamOutput)
            and self._events[-1].name == name
        ):
            self._events[-1].text += text
        else:
            self._events.append(StreamOutput(name=name, text=text))

    def _append_record_locked(self, rec: OutputRecord, cost_bytes: int) -> None:
        if not self._charge_or_drop(cost_bytes):
            return
        self._event_count += 1
        self.result.outputs.append(rec)
        self._events.append(rec)

    def feed(self, msg: dict[str, Any]) -> None:
        """Consume one routed frame on the reader thread (NO user callbacks executed here)."""
        with self._lock:
            if self._frozen:
                return
            self._handle_message_locked(msg)
            if self.result.complete:
                self._frozen = True
                self.done.set()
            self.cond.notify_all()

    def abort(self, exc: Exception, *, stop_reason: str | None = None) -> None:
        """Fail/freeze the request idempotently and wake waiting callers."""
        with self._lock:
            if self._frozen:
                return
            self.error_exc = exc
            if stop_reason:
                self.result.local_stop_reason = stop_reason
            self._frozen = True
            self.done.set()
            self.cond.notify_all()

    def finish_local(self, *, stop_reason: str) -> None:
        """Freeze output collection cleanly when wait stops due to timeout or cancellation."""
        with self._lock:
            if self._frozen:
                return
            self.result.local_stop_reason = stop_reason
            self._frozen = True
            self.done.set()
            self.cond.notify_all()

    def wait_for_done(self, timeout: float | None = None) -> bool:
        """Wait for completion/abort via Condition, honoring monkeypatches on Event.wait."""
        if self.done.is_set():
            return True
        if timeout is None:
            return self.done.wait()
        return self.done.wait(timeout)

    def drain_events(self, cursor: int) -> tuple[int, list[OutputRecord]]:
        """Snapshot newly appended output events cleanly under lock without clearing outputs."""
        with self._lock:
            if cursor >= len(self._events):
                return cursor, []
            batch: list[OutputRecord] = []
            for rec in self._events[cursor:]:
                if isinstance(rec, StreamOutput):
                    # Copy text snapshot so subsequent reader coalescing stays isolated.
                    batch.append(StreamOutput(name=rec.name, text=rec.text))
                else:
                    batch.append(rec)
            return len(self._events), batch

    def handle_message(self, msg: dict[str, Any]) -> None:
        """Public locked entry point for unit-testing single-frame parsing."""
        with self._lock:
            if self._frozen:
                return
            self._handle_message_locked(msg)
            if self.result.complete:
                self._frozen = True
                self.done.set()
            self.cond.notify_all()

    def _handle_message_locked(self, msg: dict[str, Any]) -> None:
        if not isinstance(msg, dict):
            return
        content = msg.get("content")
        if not isinstance(content, dict):
            return
        msg_type = get_msg_type(msg)
        if not msg_type:
            return

        ch = get_channel(msg)
        expected_ch = EXPECTED_MSG_CHANNEL.get(msg_type)
        if expected_ch is not None and ch != expected_ch:
            # Missing or wrong channel frame must never forge completion or pollute output.
            return

        ksess = get_kernel_session(msg)
        if ksess and not self.result.kernel_session:
            self.result.kernel_session = ksess

        if msg_type == "execute_reply":
            raw_status = content.get("status")
            if raw_status not in _VALID_REPLY_STATUSES:
                self.error_exc = KernelConnectionLost(
                    "Invalid execute_reply status received from kernel.",
                    reason="protocol_error",
                    outcome=OutcomeDetails(
                        request_id=self.msg_id,
                        phase="wait",
                        dispatched="confirmed" if self.result.dispatched else "possibly_sent",
                        got_reply=False,
                        got_idle=self.result.got_idle,
                        outcome_unknown=True,
                        reason="protocol_error",
                    ),
                )
                self._frozen = True
                self.done.set()
                return
            norm_status = "abort" if raw_status == "aborted" else raw_status
            if self.result.got_reply and self.result.status != norm_status:
                return
            self.result.status = norm_status
            ec = content.get("execution_count")
            self.result.execution_count = ec if isinstance(ec, int) and not isinstance(ec, bool) else self.result.execution_count
            self.result.got_reply = True
            # Preserve shell-side error details if IOPub traceback did not arrive.
            if norm_status == "error" and self.result.error is None and content.get("ename"):
                tb = content.get("traceback")
                err = ErrorOutput(
                    ename=str(content.get("ename", "Unknown")),
                    evalue=str(content.get("evalue", "")),
                    traceback=[str(x) for x in tb] if isinstance(tb, list) else [],
                )
                self._append_record_locked(err, _utf8_size(err.ename + err.evalue + "\n".join(err.traceback)))

        elif msg_type == "status":
            state = content.get("execution_state")
            if state == "idle":
                self.result.got_idle = True

        elif msg_type == "stream":
            name = content.get("name")
            text = content.get("text")
            if isinstance(text, str) and text:
                stream_name = name if name in ("stdout", "stderr") else "stdout"
                self._append_stream_locked(stream_name, text)

        elif msg_type in ("execute_result", "display_data", "update_display_data"):
            data = content.get("data")
            if not isinstance(data, dict):
                return
            meta = content.get("metadata")
            transient = content.get("transient")
            disp_id = transient.get("display_id") if isinstance(transient, dict) else None
            # Charge size across MIME text/data strings cleanly before retaining
            cost = sum(
                _utf8_size(v) if isinstance(v, str) else 64
                for v in data.values()
            )
            rec = DisplayOutput(
                data=data,
                metadata=meta if isinstance(meta, dict) else {},
                is_result=(msg_type == "execute_result"),
                is_update=(msg_type == "update_display_data"),
                display_id=disp_id if isinstance(disp_id, str) else None,
            )
            self._append_record_locked(rec, cost)

        elif msg_type == "clear_output":
            rec = ClearOutputEvent(wait=bool(content.get("wait", False)))
            self._append_record_locked(rec, 16)

        elif msg_type == "error":
            ename = str(content.get("ename", "Unknown"))
            evalue = str(content.get("evalue", ""))
            tb_raw = content.get("traceback")
            tb = [str(line) for line in tb_raw] if isinstance(tb_raw, list) else []
            # Deduplicate if shell error fallback already appended identical error
            if self.result.error is None:
                cost = _utf8_size(ename) + _utf8_size(evalue) + sum(_utf8_size(line) for line in tb)
                self._append_record_locked(ErrorOutput(ename=ename, evalue=evalue, traceback=tb), cost)

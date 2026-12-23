"""Shared offline test fakes for the rnt regression suite.

No network, no Playwright, no live Kaggle. Per the handover brief, these are
targeted regression tests for the 14 fixes + transfer safeguards — not a full
mocked HTTP/WebSocket session harness.
"""

from __future__ import annotations

import inspect
import json
import os
import queue
import sys
from pathlib import Path

import pytest
import websocket  # websocket-client (installed dep)
from click.testing import CliRunner

from rnt.kernel.execution import ExecState, ExecutionResult


class FakeRPC:
    """Records calls and returns scripted responses keyed by method."""

    def __init__(self, responses: dict | None = None) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.responses = responses or {}

    def call(self, method: str, payload: dict | None = None) -> dict:
        self.calls.append((method, payload or {}))
        r = self.responses.get(method, {})
        return r(payload or {}) if callable(r) else r

    def close(self) -> None:
        pass

    def payloads_for(self, method: str) -> list[dict]:
        return [p for (m, p) in self.calls if m == method]

    def last_payload(self, method: str) -> dict:
        return self.payloads_for(method)[-1]


class FakeKernel:
    """Minimal stand-in for KaggleKernel used by session-level tests."""

    def __init__(self) -> None:
        self.connected = True
        self.exec_state = ExecState.IDLE
        self.conn_state = type("C", (), {"value": "connected"})()
        self.kernel_id = "fake-kernel"
        self.on_output = None
        self.silent_calls: list[str] = []
        self.exec_calls: list[str] = []

    def connect(self):
        self.connected = True

    def execute(self, code, *, timeout=600, on_output=None):
        self.exec_calls.append(code)
        self.exec_state = ExecState.IDLE
        return ExecutionResult(msg_id="x", got_reply=True, got_idle=True)

    def execute_silent(self, code, *, timeout=60):
        self.silent_calls.append(code)
        return ExecutionResult(msg_id="x", got_reply=True, got_idle=True)

    def execute_internal(self, code, *, timeout=60, max_output_bytes=None):
        self.silent_calls.append(code)
        return ExecutionResult(msg_id="x", got_reply=True, got_idle=True)

    def disconnect(self):
        self.connected = False


_CLOSED = object()


class FakeWS:
    """Thread-safe scripted WebSocket for the single-reader kernel.

    recv() (called on the reader thread) blocks on a queue up to the socket
    timeout. A `responder(payload_dict) -> list[frames]` runs inside send() so
    a request's reply frames can be correlated to the generated msg_id.
    """

    def __init__(self, frames: list[dict] | None = None, responder=None) -> None:
        self._q: queue.Queue = queue.Queue()
        self.responder = responder
        self.sent: list[str] = []
        self._timeout = 0.2
        self._fail_when_empty = False
        self.aborted = False
        self.shutdown_called = False
        for f in (frames or []):
            self._q.put(json.dumps(f))

    def settimeout(self, t) -> None:
        self._timeout = t if t else 0.05

    def send(self, payload: str) -> None:
        self.sent.append(payload)
        if self.responder is not None:
            for f in self.responder(json.loads(payload)):
                self._q.put(json.dumps(f))

    def push(self, *frames: dict) -> None:
        for f in frames:
            self._q.put(json.dumps(f))

    def fail_closed(self) -> None:
        """Make recv() raise a closed-connection error once drained."""
        self._fail_when_empty = True
        self._q.put(_CLOSED)

    def abort(self) -> None:
        self.aborted = True
        self.fail_closed()

    def shutdown(self) -> None:
        self.shutdown_called = True

    def recv(self) -> str:
        try:
            item = self._q.get(timeout=self._timeout)
        except queue.Empty:
            if self._fail_when_empty:
                raise websocket.WebSocketConnectionClosedException("closed")
            raise websocket.WebSocketTimeoutException("no frames")
        if item is _CLOSED:
            raise websocket.WebSocketConnectionClosedException("closed")
        return item

    def close(self) -> None:
        self.fail_closed()


def status_frame(state: str, parent: str | None = None, *, channel: str = "iopub") -> dict:
    frame = {
        "header": {"msg_type": "status"},
        "parent_header": {"msg_id": parent} if parent else {},
        "content": {"execution_state": state},
    }
    if channel is not None:
        frame["channel"] = channel
    return frame


def stream_frame(text: str, parent: str, name: str = "stdout", *, channel: str = "iopub") -> dict:
    frame = {
        "header": {"msg_type": "stream"},
        "parent_header": {"msg_id": parent},
        "content": {"name": name, "text": text},
    }
    if channel is not None:
        frame["channel"] = channel
    return frame


def reply_frame(parent: str, status: str | None = "ok", *, channel: str = "shell") -> dict:
    content: dict = {"execution_count": 1}
    if status is not None:
        content["status"] = status
    frame = {
        "header": {"msg_type": "execute_reply"},
        "parent_header": {"msg_id": parent},
        "content": content,
    }
    if channel is not None:
        frame["channel"] = channel
    return frame


@pytest.fixture
def fake_kernel() -> FakeKernel:
    return FakeKernel()


def make_cli_runner(**kwargs) -> CliRunner:
    """Create a Click CliRunner with separated stderr across both Click 8.1 and 8.2+."""
    if "mix_stderr" in inspect.signature(CliRunner.__init__).parameters:
        kwargs.setdefault("mix_stderr", False)
    return CliRunner(**kwargs)


def mkdir_private(path: Path) -> Path:
    """Create a directory restricted cleanly to 0o700 on POSIX."""
    path.mkdir(parents=True, exist_ok=True)
    if sys.platform != "win32":
        os.chmod(path, 0o700)
    return path


def write_private_text(path: Path, text: str) -> Path:
    """Write text to a file restricted cleanly to 0o600 on POSIX."""
    mkdir_private(path.parent)
    path.write_text(text, encoding="utf-8")
    if sys.platform != "win32":
        os.chmod(path, 0o600)
    return path

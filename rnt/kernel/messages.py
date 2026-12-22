"""Jupyter wire protocol v5.3 message construction and structural validation.

Constructs shell/control messages for remote Kaggle kernels over WebSocket and
validates incoming JSON envelopes strictly so malformed or wrong-channel frames
cannot fabricate completion or crash the sole WebSocket reader thread.
"""

from __future__ import annotations

import datetime
import json
import uuid
from typing import Any

VALID_CHANNELS = frozenset({"shell", "iopub", "control", "stdin"})

EXPECTED_MSG_CHANNEL: dict[str, str] = {
    "execute_reply": "shell",
    "kernel_info_reply": "shell",
    "status": "iopub",
    "stream": "iopub",
    "execute_result": "iopub",
    "display_data": "iopub",
    "update_display_data": "iopub",
    "clear_output": "iopub",
    "error": "iopub",
    "interrupt_reply": "control",
    "shutdown_reply": "control",
}


class ProtocolFrameError(ValueError):
    """Raised when an incoming WebSocket payload violates Jupyter frame structure."""


def _now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _msg_id() -> str:
    return uuid.uuid4().hex


class MessageBuilder:
    """Constructs Jupyter wire protocol messages for a single client session."""

    def __init__(self) -> None:
        self.session_id = uuid.uuid4().hex

    def _header(self, msg_type: str) -> dict[str, Any]:
        return {
            "msg_id": _msg_id(),
            "session": self.session_id,
            "username": "rnt",
            "date": _now_iso(),
            "msg_type": msg_type,
            "version": "5.3",
        }

    def execute_request(
        self,
        code: str,
        *,
        silent: bool = False,
        store_history: bool = True,
    ) -> tuple[str, str]:
        """Build an execute_request message.

        Per Jupyter v5.3 spec, ``silent=True`` unconditionally forces
        ``store_history=False``.
        """
        header = self._header("execute_request")
        effective_history = False if silent else bool(store_history)
        msg = {
            "header": header,
            "parent_header": {},
            "metadata": {},
            "content": {
                "code": code,
                "silent": bool(silent),
                "store_history": effective_history,
                "user_expressions": {},
                "allow_stdin": False,
                "stop_on_error": True,
            },
            "buffers": [],
            "channel": "shell",
        }
        return header["msg_id"], json.dumps(msg)

    def kernel_info_request(self) -> tuple[str, str]:
        """Build a kernel_info_request (shell health & runtime identity check)."""
        header = self._header("kernel_info_request")
        msg = {
            "header": header,
            "parent_header": {},
            "metadata": {},
            "content": {},
            "buffers": [],
            "channel": "shell",
        }
        return header["msg_id"], json.dumps(msg)

    def interrupt_request(self) -> tuple[str, str]:
        """Build an interrupt_request on the control channel."""
        header = self._header("interrupt_request")
        msg = {
            "header": header,
            "parent_header": {},
            "metadata": {},
            "content": {},
            "buffers": [],
            "channel": "control",
        }
        return header["msg_id"], json.dumps(msg)

    def shutdown_request(self, *, restart: bool = False) -> tuple[str, str]:
        """Build a shutdown_request (with optional restart) on the control channel."""
        header = self._header("shutdown_request")
        msg = {
            "header": header,
            "parent_header": {},
            "metadata": {},
            "content": {"restart": bool(restart)},
            "buffers": [],
            "channel": "control",
        }
        return header["msg_id"], json.dumps(msg)


def parse_message(raw: str | bytes) -> dict[str, Any]:
    """Parse a JSON text wire protocol frame and reject binary or non-object payloads."""
    if not isinstance(raw, str):
        raise ProtocolFrameError(f"Unsupported non-text WebSocket frame ({type(raw).__name__}).")
    try:
        obj = json.loads(raw)
    except ValueError as exc:
        raise ProtocolFrameError("Malformed JSON WebSocket frame.") from exc
    if not isinstance(obj, dict):
        raise ProtocolFrameError(f"Expected JSON object frame, got {type(obj).__name__}.")
    return obj


def get_parent_msg_id(msg: dict[str, Any]) -> str | None:
    """Extract the parent message ID a response correlates to."""
    if not isinstance(msg, dict):
        return None
    parent = msg.get("parent_header")
    if not isinstance(parent, dict):
        return None
    val = parent.get("msg_id")
    return val if isinstance(val, str) and val else None


def get_msg_type(msg: dict[str, Any]) -> str:
    if not isinstance(msg, dict):
        return ""
    header = msg.get("header")
    if isinstance(header, dict):
        mt = header.get("msg_type")
        if isinstance(mt, str):
            return mt
    mt_top = msg.get("msg_type")
    return mt_top if isinstance(mt_top, str) else ""


def get_channel(msg: dict[str, Any]) -> str:
    if not isinstance(msg, dict):
        return ""
    ch = msg.get("channel")
    return ch if isinstance(ch, str) else ""


def get_kernel_session(msg: dict[str, Any]) -> str | None:
    """Extract the sender session UUID from header.session (kernel runtime identity signal)."""
    if not isinstance(msg, dict):
        return None
    header = msg.get("header")
    if not isinstance(header, dict):
        return None
    sess = header.get("session")
    return sess if isinstance(sess, str) and sess else None


def validate_message_structure(msg: Any, *, require_channel: bool = True) -> bool:
    """Validate Jupyter v5.3 envelope mapping types and expected channel parity."""
    if not isinstance(msg, dict):
        return False
    header = msg.get("header")
    content = msg.get("content")
    if not isinstance(header, dict) or not isinstance(content, dict):
        return False
    mt = get_msg_type(msg)
    if not mt:
        return False
    ch = get_channel(msg)
    if require_channel and ch not in VALID_CHANNELS:
        return False
    if ch:
        if ch not in VALID_CHANNELS:
            return False
        expected = EXPECTED_MSG_CHANNEL.get(mt)
        if expected is not None and ch != expected:
            return False
    return True

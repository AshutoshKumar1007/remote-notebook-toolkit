"""Secret-safe logging, redaction, and text sanitization for the rnt SDK & CLI.

Design contract (Audit 06 / Plan 07 §4E):
  * ``rnt/__init__.py`` attaches only ``logging.NullHandler()`` to ``logging.getLogger("rnt")``.
    The SDK never calls ``logging.basicConfig()``, never mutates the root logger, and never
    alters third-party/host logger levels.
  * The CLI owns a single idempotent stderr handler on ``logging.getLogger("rnt")``:
    default ``WARNING``, ``-v`` -> ``INFO``, ``-vv`` -> ``DEBUG``.
  * All logged fields, exceptions, progress messages, and user-facing errors pass through
    ``sanitize_text`` / ``RedactingFormatter`` so capability URLs, JWE/JWT tokens, cookies,
    headers, encoded query parameters, and control/ANSI sequences cannot leak across stderr,
    host logger handlers, or CLI JSON output.
"""

from __future__ import annotations

import logging
import re
import sys
from typing import Any
from urllib.parse import urlparse

_HANDLER_ATTR = "_rnt_cli_stderr_handler"

ALLOWLISTED_EVENT_FIELDS = frozenset({
    "op_id",
    "phase",
    "method",
    "status",
    "elapsed_ms",
    "retry",
    "reason",
    "target",
    "account",
    "run_id",
    "kernel_id",
    "binding_version",
    "generation",
    "count",
    "bytes",
    "source",
    "state",
})

# Strips ANSI CSI/OSC escape sequences cleanly.
_ANSI_RE = re.compile(
    r"\x1b(?:\][^\x07\x1b]*(?:\x07|\x1b\\)|\[[0-9;?]*[ -/]*[@-~]|[@-Z\\-_])"
)
# Control chars other than ordinary space; optional newline preservation collapses \r first.
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]+")
_CTRL_KEEP_NL_RE = re.compile(r"[\x00-\x09\x0b-\x1f\x7f-\x9f]+")

# Capability URLs (/k/{run}/{jwe}/proxy) raw or URL-encoded.
_PROXY_URL_RE = re.compile(
    r"(https?://[A-Za-z0-9.:-]+/k/[A-Za-z0-9_-]+/)([^/?#\s\"'<>]+)(/proxy[^\s\"'<>]*)",
    re.IGNORECASE,
)
_ENCODED_PROXY_URL_RE = re.compile(
    r"https?%3A%2F%2F[A-Za-z0-9._~%-]+%2Fk%2F[A-Za-z0-9._~%-]+%2F[^%&\s\"'<>]+%2Fproxy(?:[^\s\"'<>]*)",
    re.IGNORECASE,
)

# Header / cookie / key-value secret carriers (plain, JSON, HTTP header, or query param).
_KV_SECRET_RE = re.compile(
    r"(?i)"
    r"(\b(?:x-xsrf-token|xsrf[-_]?token|jwe[-_]?token|proxy[-_]?url|cf_clearance|"
    r"__host-[a-z0-9_-]+|__secure-[a-z0-9_-]+|kaggle_session|sessionid|csrfmiddlewaretoken|"
    r"authorization|cookie|set-cookie|api[-_]?key|secret)\b"
    r"\s*[:=]\s*)"
    r"(?:\"[^\"]*\"|'[^']*'|[^\s,;}\]&]+)"
)
_QUERY_SECRET_RE = re.compile(
    r"(?i)([?&](?:token|jwe|xsrf|auth|key|proxy|proxy_url|session|secret|cookie)=)([^&\s#\"'<>]+)"
)
_BEARER_RE = re.compile(r"(?i)(\bBearer\s+)[A-Za-z0-9._~+/=-]{6,}")
_JWT_JWE_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{6,}(?:\.[A-Za-z0-9_-]*){1,4}\b")


def sanitize_text(
    text: Any,
    *,
    max_len: int = 300,
    allow_newlines: bool = False,
) -> str:
    """Redact credentials/capabilities and strip control characters safely."""
    if text is None:
        return ""
    raw = str(text)
    cleaned = _ANSI_RE.sub("", raw)
    if allow_newlines:
        cleaned = cleaned.replace("\r\n", "\n").replace("\r", " ")
        cleaned = _CTRL_KEEP_NL_RE.sub(" ", cleaned)
    else:
        cleaned = _CTRL_RE.sub(" ", cleaned)

    cleaned = _PROXY_URL_RE.sub(r"\1[REDACTED]\3", cleaned)
    cleaned = _ENCODED_PROXY_URL_RE.sub("[REDACTED_PROXY_URL]", cleaned)
    cleaned = _BEARER_RE.sub(r"\1[REDACTED]", cleaned)
    cleaned = _KV_SECRET_RE.sub(r"\1[REDACTED]", cleaned)
    cleaned = _QUERY_SECRET_RE.sub(r"\1[REDACTED]", cleaned)
    cleaned = _JWT_JWE_RE.sub("[REDACTED_TOKEN]", cleaned)

    if not allow_newlines:
        cleaned = " ".join(cleaned.split())
    else:
        lines = [" ".join(line.split()) for line in cleaned.split("\n")]
        cleaned = "\n".join(lines).strip()

    if max_len > 0 and len(cleaned) > max_len:
        if max_len <= 3:
            return cleaned[:max_len]
        return cleaned[: max_len - 3] + "..."
    return cleaned


def redact_url(url: str | None) -> str:
    """Return scheme://host with redacted path/query so raw capability paths never escape."""
    if not url:
        return "<none>"
    try:
        parsed = urlparse(url.strip())
        if parsed.scheme and parsed.netloc:
            host = parsed.hostname or parsed.netloc.split("@")[-1]
            port = f":{parsed.port}" if parsed.port else ""
            if "/proxy" in parsed.path:
                return f"{parsed.scheme}://{host}{port}/k/[REDACTED]/proxy"
            return f"{parsed.scheme}://{host}{port}/..."
    except ValueError:
        pass
    return "[REDACTED_URL]"


class RedactingFilter(logging.Filter):
    """Sanitize formatted log records at filter level before leaving a logger."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
        except Exception:
            rendered = str(record.msg)
        record.msg = sanitize_text(rendered, max_len=1000)
        record.args = None
        if record.exc_info:
            # Strip attached traceback from un-owned formatting paths or sanitize exc_text later.
            record.exc_text = None
        return True


class _StderrHandler(logging.StreamHandler):
    """Idempotent stderr handler that always writes to current ``sys.stderr``."""

    def __init__(self) -> None:
        super().__init__(sys.stderr)

    @property
    def stream(self):  # type: ignore[override]
        return sys.stderr

    @stream.setter
    def stream(self, value) -> None:
        # Dynamic lookup via sys.stderr; avoid holding stale Click CliRunner StringIOs.
        pass


class RedactingFormatter(logging.Formatter):
    """Formatter that also redacts any traceback / exception text before emitting to stderr."""

    def formatException(self, ei) -> str:  # type: ignore[override]
        text = super().formatException(ei)
        return sanitize_text(text, max_len=2000, allow_newlines=True)

    def format(self, record: logging.LogRecord) -> str:
        text = super().format(record)
        return sanitize_text(text, max_len=2500, allow_newlines=bool(record.exc_info or record.exc_text))


def configure_cli_logging(verbosity: int = 0) -> None:
    """Configure the single idempotent RNT CLI stderr log handler.

    ``verbosity <= 0`` -> WARNING (default)
    ``verbosity == 1`` -> INFO    (-v)
    ``verbosity >= 2`` -> DEBUG   (-vv)
    Never calls logging.basicConfig() or alters the root logger level.
    """
    level = logging.WARNING
    if verbosity == 1:
        level = logging.INFO
    elif verbosity >= 2:
        level = logging.DEBUG

    pkg_logger = logging.getLogger("rnt")
    pkg_logger.setLevel(level)

    handler: logging.Handler | None = None
    for existing in pkg_logger.handlers:
        if getattr(existing, _HANDLER_ATTR, False):
            handler = existing
            break

    if handler is None:
        handler = _StderrHandler()
        setattr(handler, _HANDLER_ATTR, True)
        handler.setFormatter(
            RedactingFormatter(
                fmt="%(asctime)s [%(levelname).1s] %(name)s: %(message)s",
                datefmt="%H:%M:%S",
            )
        )
        handler.addFilter(RedactingFilter())
        pkg_logger.addHandler(handler)

    handler.setLevel(level)

    # Suppress verbose wire tracing inside CLI invocations without changing root logger.
    for wire_logger in ("httpx", "httpcore", "websocket", "urllib3", "playwright"):
        logging.getLogger(wire_logger).setLevel(logging.WARNING)


def log_event(
    log: logging.Logger,
    level: int,
    event: str,
    **fields: Any,
) -> None:
    """Emit a structured single-line event using strictly allowlisted sanitized fields."""
    if not log.isEnabledFor(level):
        return
    parts = [sanitize_text(event, max_len=80)]
    for key in sorted(fields):
        if key not in ALLOWLISTED_EVENT_FIELDS:
            continue
        val = fields[key]
        if val is None:
            continue
        parts.append(f"{key}={sanitize_text(val, max_len=120)}")
    log.log(level, " ".join(parts))

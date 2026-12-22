"""KaggleRPC — httpx client for Kaggle's internal JSON-RPC surface (`/api/i/`).

Verified from live capture: every internal endpoint is
    POST https://www.kaggle.com/api/i/<package>.<Service>/<Method>
`content-type: application/json`, authenticated by session cookies + `X-XSRF-TOKEN`.

Cloudflare note: plain httpx only passes when the harvested cookie jar includes the
`cf_clearance` cookie AND the User-Agent exactly matches the browser that earned it (both are
handled by SessionStore). When CF rotates/expires clearance, a challenge is raised as
`CloudflareChallenge` so a caller (ResilientRPC) can re-route through the browser.
"""

from __future__ import annotations

import logging
import math
import re
import time
from typing import Any
from urllib.parse import urlparse

import httpx

from rnt.auth._private_store import ScopedCookie, WebAuthSnapshot
from rnt.auth.session_store import SessionStore
from rnt.logging import log_event, sanitize_text

logger = logging.getLogger(__name__)

BASE_URL = "https://www.kaggle.com"
_FALLBACK_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
_CF_MARKERS = ("Just a moment", "challenge-platform", "__cf_chl", "cf-mitigated")
_LOGIN_REDIRECT_PREFIXES = ("/account/login", "/account/signin")
_SAFE_CODE_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_MAX_RPC_RESPONSE_BYTES = 8 * 1024 * 1024

_SAFE_READ_METHODS = frozenset({
    "users.UsersService/GetCurrentUser",
    "kernels.KernelsService/GetAcceleratorQuotaStatistics",
    "kernels.KernelsService/ListKernelSessions",
    "kernels.KernelsService/GetKernel",
    "kernels.KernelsService/ListDockerImages",
    "kernels.KernelsService/ListKernelVersions",
    "kernels.KernelsService/ComputeKernelDiff",
    "kernels.KernelsService/GetKernelSessionLog",
    "kernels.KernelsService/ListKernelSessionOutput",
    "kernels.KernelsService/ListKernelSessionOutputFilesHierarchical",
    "kernels.KernelsService/GetKernelSessionDataSources",
    "kernels.KernelsService/HasAcceptedKernelCompetitionRules",
    "datasets.DatasetService/GetDatasetByUrl",
    "datasets.DatasetService/SearchDatasets",
    "datasets.DatasetService/GetDatasetSuggestions",
    "users.RecentlyViewedService/GetRecentlyViewedItems",
})

_EMPTY_OK_METHODS = frozenset({
    "kernels.KernelsService/CancelKernelSession",
    "kernels.KernelsService/UpdateKernelSessionKeepalive",
    "kernels.KernelsService/UpdateKernelSession",
    "kernels.KernelsService/UpdateKernelPersistence",
    "kernels.KernelsService/AcceptKernelCompetitionRules",
})


class RpcError(Exception):
    """Typed control-plane RPC error. Never stores or exposes raw HTTP response bodies."""

    def __init__(
        self,
        method: str,
        status: int,
        reason: str | None = None,
        *,
        error_code: str = "remote_error",
    ) -> None:
        safe_method = sanitize_text(method, max_len=120)
        safe_reason = sanitize_text(reason or error_code, max_len=160)
        super().__init__(f"{safe_method} -> HTTP {status}: {safe_reason}")
        self.method = safe_method
        self.status = int(status)
        self.reason = safe_reason
        self.error_code = error_code if _SAFE_CODE_RE.match(error_code) else "remote_error"


class AuthExpired(RpcError):
    """Web session cookies/XSRF missing, rejected (401), or redirected to login."""

    def __init__(self, method: str, status: int = 401, reason: str | None = None) -> None:
        super().__init__(method, status, reason or "auth_required", error_code="auth_required")


class CloudflareChallenge(RpcError):
    """Cloudflare challenge / interstitial page; interactive refresh required."""

    def __init__(self, method: str, status: int = 403, reason: str | None = None) -> None:
        super().__init__(method, status, reason or "interaction_required", error_code="interaction_required")


class ForbiddenError(RpcError):
    """Authenticated JSON permission denial (403) — preserves credentials."""

    def __init__(self, method: str, status: int = 403, reason: str | None = None) -> None:
        super().__init__(method, status, reason or "forbidden", error_code="forbidden")


class ProtocolError(RpcError):
    """Malformed JSON, HTML 200 interstitial, wrong schema, or unexpected response."""

    def __init__(self, method: str, status: int = 200, reason: str | None = None) -> None:
        super().__init__(method, status, reason or "protocol_error", error_code="protocol_error")


class RateLimitError(RpcError):
    """HTTP 429 rate limiting with optional bounded Retry-After seconds."""

    def __init__(
        self,
        method: str,
        status: int = 429,
        reason: str | None = None,
        *,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(method, status, reason or "rate_limited", error_code="rate_limited")
        self.retry_after = retry_after


class OutcomeUnknownError(RpcError):
    """Mutation may have reached Kaggle before a timeout/disconnect/truncated response."""

    def __init__(self, method: str, status: int = 0, reason: str | None = None) -> None:
        super().__init__(method, status, reason or "outcome_unknown", error_code="outcome_unknown")


def _parse_retry_after(header_val: str | None) -> float | None:
    if not header_val:
        return None
    try:
        secs = float(header_val.strip())
    except ValueError:
        return None
    if not math.isfinite(secs) or secs < 0:
        return None
    return secs


def _is_login_redirect(location: str | None) -> bool:
    if not location:
        return False
    parsed = urlparse(location.strip())
    if parsed.netloc and parsed.netloc.lower() not in ("www.kaggle.com", "kaggle.com"):
        return False
    path = parsed.path or ""
    return any(path.startswith(pfx) for pfx in _LOGIN_REDIRECT_PREFIXES)


def _is_cloudflare_response(resp: httpx.Response) -> bool:
    if "cf-mitigated" in resp.headers:
        return True
    ct = (resp.headers.get("content-type") or "").lower()
    if "application/json" in ct:
        return False
    text = resp.text or ""
    return any(marker in text for marker in _CF_MARKERS)


class KaggleRPC:
    """Single HTTP dispatch boundary for `/api/i/<package>.<Service>/<Method>`.

    Creates a short-lived ``httpx.Client(follow_redirects=False)`` per call using one
    immutable ``WebAuthSnapshot``, so cookies, User-Agent, and X-XSRF-TOKEN never tear
    across concurrent credential generations.
    """

    def __init__(
        self,
        store: SessionStore | None = None,
        timeout: float = 30.0,
        *,
        max_retries: int = 1,
        snapshot: WebAuthSnapshot | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a finite positive float")
        if not isinstance(max_retries, int) or isinstance(max_retries, bool) or max_retries < 0:
            raise ValueError("max_retries must be a non-negative int")
        self.store = store or SessionStore()
        self._fixed_snapshot = snapshot
        self._timeout = float(timeout)
        self._max_retries = min(1, max_retries)
        self._transport = transport

    def _snapshot_or_raise(self, method: str) -> WebAuthSnapshot:
        if self._fixed_snapshot is not None:
            return self._fixed_snapshot

        if hasattr(self.store, "snapshot") and callable(self.store.snapshot):
            snap = self.store.snapshot()
            if snap is None:
                raise AuthExpired(method, 0, "no_cached_web_session")
            return snap

        # Compatibility adapter for duck-typed mock stores in existing tests.
        if not self.store.is_present() or not getattr(self.store, "xsrf_token", None):
            raise AuthExpired(method, 0, "no_cached_web_session")
        raw_jar = self.store.cookie_jar() or {}
        scoped = tuple(
            ScopedCookie(name=k, value=v, domain=".kaggle.com", path="/", secure=True)
            for k, v in raw_jar.items()
        )
        return WebAuthSnapshot(
            generation="compat",
            cookies=scoped,
            user_agent=getattr(self.store, "user_agent", None) or _FALLBACK_UA,
            harvested_at=0.0,
            explicit_xsrf=getattr(self.store, "xsrf_token", None),
        )

    def _execute_once(
        self,
        method: str,
        payload: dict[str, Any] | None,
        snap: WebAuthSnapshot,
        endpoint_url: str,
        *,
        timeout: float | None = None,
    ) -> httpx.Response:
        try:
            jar = snap.cookies_for_url(endpoint_url)
            xsrf = snap.xsrf_for_url(endpoint_url)
        except ValueError:
            raise AuthExpired(method, 0, "ambiguous_xsrf_cookie") from None

        if not jar or not xsrf:
            raise AuthExpired(method, 0, "missing_applicable_credentials")

        headers = {
            "user-agent": snap.user_agent or _FALLBACK_UA,
            "accept": "application/json",
            "content-type": "application/json",
            "origin": BASE_URL,
            "referer": f"{BASE_URL}/",
            "x-xsrf-token": xsrf,
        }
        kwargs: dict[str, Any] = {
            "base_url": BASE_URL,
            "timeout": timeout if timeout is not None else self._timeout,
            "follow_redirects": False,
            "cookies": jar,
            "headers": headers,
        }
        if self._transport is not None:
            kwargs["transport"] = self._transport

        with httpx.Client(**kwargs) as client:
            return client.post(f"/api/i/{method}", json=payload or {})

    def _classify_response(self, method: str, resp: httpx.Response) -> dict[str, Any]:
        status = resp.status_code
        ct = (resp.headers.get("content-type") or "").lower()

        if 300 <= status < 400:
            loc = resp.headers.get("location", "")
            if _is_login_redirect(loc):
                raise AuthExpired(method, status, "login_redirect")
            raise RpcError(method, status, "unexpected_redirect", error_code="unexpected_response")

        if status == 401:
            raise AuthExpired(method, 401, "auth_required")

        if _is_cloudflare_response(resp):
            raise CloudflareChallenge(method, status, "interaction_required")

        if status == 403:
            if "application/json" in ct:
                code_str = self._safe_error_code(resp)
                raise ForbiddenError(method, 403, code_str or "forbidden")
            raise ForbiddenError(method, 403, "forbidden")

        if status == 429:
            retry_after = _parse_retry_after(resp.headers.get("retry-after"))
            raise RateLimitError(method, 429, "rate_limited", retry_after=retry_after)

        if 500 <= status < 600:
            raise RpcError(method, status, f"server_error_{status}", error_code="remote_error")

        if status != 200:
            raise RpcError(method, status, f"http_{status}", error_code="remote_error")

        raw_bytes = resp.content or b""
        if len(raw_bytes) > _MAX_RPC_RESPONSE_BYTES:
            raise ProtocolError(method, status, "response_too_large")
        raw_text = resp.text or ""
        if "text/html" in ct or ("json" not in ct and raw_text.lstrip().startswith("<")):
            lower = raw_text.lower()
            if "account/login" in lower:
                raise AuthExpired(method, 200, "login_interstitial")
            raise ProtocolError(method, 200, "unexpected_html_response")

        if not raw_text.strip():
            if method in _EMPTY_OK_METHODS:
                return {}
            raise ProtocolError(method, 200, "empty_response")

        if "application/json" not in ct and "+json" not in ct:
            if ct and "text/plain" not in ct:
                raise ProtocolError(method, 200, "unexpected_content_type")

        try:
            data = resp.json()
        except ValueError:
            raise ProtocolError(method, 200, "malformed_json") from None

        if not isinstance(data, dict):
            raise ProtocolError(method, 200, "invalid_envelope_type")

        if isinstance(data.get("error"), dict):
            code_str = self._safe_error_code_from_obj(data)
            raise RpcError(method, 200, code_str or "service_error", error_code=code_str or "service_error")

        return data

    @staticmethod
    def _safe_error_code_from_obj(obj: dict[str, Any]) -> str | None:
        err = obj.get("error")
        if isinstance(err, dict):
            for key in ("status", "code"):
                val = err.get(key)
                if isinstance(val, (str, int)):
                    s = str(val)
                    if _SAFE_CODE_RE.match(s):
                        return s
        return None

    @classmethod
    def _safe_error_code(cls, resp: httpx.Response) -> str | None:
        try:
            parsed = resp.json()
        except ValueError:
            return None
        if isinstance(parsed, dict):
            code = cls._safe_error_code_from_obj(parsed)
            if code:
                return code
            for key in ("status", "code"):
                val = parsed.get(key)
                if isinstance(val, str) and _SAFE_CODE_RE.match(val):
                    return val
        return None

    def call(self, method: str, payload: dict[str, Any] | None = None) -> dict:
        snap = self._snapshot_or_raise(method)
        endpoint_url = f"{BASE_URL}/api/i/{method}"
        is_safe_read = method in _SAFE_READ_METHODS
        max_attempts = (1 + self._max_retries) if is_safe_read else 1
        deadline = time.monotonic() + max(self._timeout, 1.0)

        for attempt in range(1, max_attempts + 1):
            remaining = max(0.2, deadline - time.monotonic())
            t0 = time.monotonic()
            try:
                resp = self._execute_once(method, payload, snap, endpoint_url, timeout=remaining)
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                log_event(
                    logger,
                    logging.DEBUG,
                    "rpc_response",
                    method=method,
                    status=resp.status_code,
                    elapsed_ms=elapsed_ms,
                    generation=snap.generation[:8],
                    retry=attempt - 1,
                )
                return self._classify_response(method, resp)
            except RateLimitError as exc:
                if (
                    is_safe_read
                    and attempt < max_attempts
                    and exc.retry_after is not None
                    and exc.retry_after <= 2.0
                    and time.monotonic() + exc.retry_after < deadline
                ):
                    time.sleep(exc.retry_after)
                    continue
                raise
            except (AuthExpired, CloudflareChallenge, ForbiddenError, ProtocolError):
                raise
            except RpcError as exc:
                if is_safe_read and 500 <= exc.status < 600 and attempt < max_attempts and time.monotonic() < deadline:
                    time.sleep(0.2)
                    continue
                raise
            except (httpx.TimeoutException, httpx.TransportError, httpx.RequestError) as exc:
                if not is_safe_read:
                    raise OutcomeUnknownError(method, 0, f"outcome_unknown ({type(exc).__name__})") from None
                if attempt < max_attempts and time.monotonic() < deadline:
                    time.sleep(0.2)
                    continue
                raise RpcError(method, 0, f"remote_unavailable ({type(exc).__name__})", error_code="remote_unavailable") from None

        raise RpcError(method, 0, "remote_unavailable", error_code="remote_unavailable")

    def close(self) -> None:
        return None

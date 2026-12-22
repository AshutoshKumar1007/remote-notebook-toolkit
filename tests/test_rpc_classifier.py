"""Stage 2 regression tests for KaggleRPC HTTP dispatch, generation A/B isolation,
redirect/response classification, safe-read retries, and ResilientRPC facade (Plan 07 §5).
"""

from __future__ import annotations

import time
from pathlib import Path

import httpx
import pytest

from rnt.auth._private_store import ScopedCookie, VerifiedAccount, WebAuthSnapshot
from rnt.auth.session_store import SessionStore
from rnt.client import Rnt
from rnt.kaggle.control import ControlPlane
from rnt.kaggle.models import SessionList
from rnt.kaggle.rpc import (
    AuthExpired,
    CloudflareChallenge,
    ForbiddenError,
    KaggleRPC,
    OutcomeUnknownError,
    ProtocolError,
    RateLimitError,
    RpcError,
)
from rnt.kaggle.state import DataSourceStore
from rnt.kaggle.transport import ResilientRPC


def _seed_store(cfg: Path, gen: str, xsrf: str, sess_cookie: str, ua: str) -> SessionStore:
    store = SessionStore(config_dir=cfg)
    snap = WebAuthSnapshot(
        generation=gen,
        cookies=(
            ScopedCookie(name="XSRF-TOKEN", value=xsrf, domain=".kaggle.com", path="/", secure=True),
            ScopedCookie(name="kaggle_session", value=sess_cookie, domain="www.kaggle.com", path="/", secure=True),
        ),
        user_agent=ua,
        harvested_at=time.time(),
    )
    store.save_verified_candidate(
        snap,
        VerifiedAccount(user_id=101, username="alice", display_name="Alice", verified_at=time.time()),
        allow_account_switch=True,
    )
    return store


def test_ab_generation_probe_never_tears_cookie_and_xsrf(tmp_path: Path):
    """Reproduces Audit 06 probe: replacing store between calls never mixes cookie A + XSRF B."""
    cfg = tmp_path / "cfg"
    observed: list[dict[str, str]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        observed.append({
            "cookie": req.headers.get("cookie", ""),
            "xsrf": req.headers.get("x-xsrf-token", ""),
            "ua": req.headers.get("user-agent", ""),
        })
        return httpx.Response(200, json={"gpuQuota": {}, "tpuQuota": {}}, headers={"content-type": "application/json"})

    store = _seed_store(cfg, "gA", "XSRF_A", "COOKIE_A", "UA_A")
    rpc = KaggleRPC(store=store, transport=httpx.MockTransport(handler))
    rpc.call("kernels.KernelsService/GetAcceleratorQuotaStatistics")

    # Concurrent login replaces generation A with generation B
    _seed_store(cfg, "gB", "XSRF_B", "COOKIE_B", "UA_B")
    rpc.call("kernels.KernelsService/GetAcceleratorQuotaStatistics")

    assert len(observed) == 2
    assert "XSRF-TOKEN=XSRF_A" in observed[0]["cookie"]
    assert "kaggle_session=COOKIE_A" in observed[0]["cookie"]
    assert observed[0]["xsrf"] == "XSRF_A"
    assert observed[0]["ua"] == "UA_A"

    assert "XSRF-TOKEN=XSRF_B" in observed[1]["cookie"]
    assert "kaggle_session=COOKIE_B" in observed[1]["cookie"]
    assert observed[1]["xsrf"] == "XSRF_B"
    assert observed[1]["ua"] == "UA_B"


def test_classifier_matrix_all_outcomes(tmp_path: Path):
    cfg = tmp_path / "cfg"
    store = _seed_store(cfg, "g1", "XSRF_1", "COOKIE_1", "UA_1")

    def _call_with(response: httpx.Response, method: str = "users.UsersService/GetCurrentUser"):
        rpc = KaggleRPC(store=store, transport=httpx.MockTransport(lambda req: response))
        return rpc.call(method)

    # 401 -> AuthExpired
    with pytest.raises(AuthExpired):
        _call_with(httpx.Response(401, json={"message": "Unauthenticated"}))

    # 302 to /account/login -> AuthExpired (no redirect follow)
    with pytest.raises(AuthExpired):
        _call_with(httpx.Response(302, headers={"location": "https://www.kaggle.com/account/login"}))

    # 302 to unrelated destination -> RpcError (unexpected_response), never forwarded
    with pytest.raises(RpcError, match="unexpected_redirect"):
        _call_with(httpx.Response(302, headers={"location": "https://evil.example/steal"}))

    # HTML 200 -> ProtocolError (never coerced to {})
    with pytest.raises(ProtocolError, match="unexpected_html_response"):
        _call_with(httpx.Response(200, text="<html><body>Oops</body></html>", headers={"content-type": "text/html"}))

    # HTML 200 challenge -> CloudflareChallenge
    with pytest.raises(CloudflareChallenge):
        _call_with(
            httpx.Response(
                200,
                text="<html><title>Just a moment...</title></html>",
                headers={"content-type": "text/html"},
            )
        )

    # JSON 403 -> ForbiddenError (credentials preserved!)
    with pytest.raises(ForbiddenError):
        _call_with(
            httpx.Response(
                403,
                json={"error": {"code": "PERMISSION_DENIED"}},
                headers={"content-type": "application/json"},
            )
        )
    assert store.is_present() is True

    # Malformed JSON -> ProtocolError
    with pytest.raises(ProtocolError, match="malformed_json"):
        _call_with(httpx.Response(200, text="{broken", headers={"content-type": "application/json"}))

    # JSON list instead of dict -> ProtocolError
    with pytest.raises(ProtocolError, match="invalid_envelope_type"):
        _call_with(httpx.Response(200, json=[1, 2, 3], headers={"content-type": "application/json"}))

    # Service error inside HTTP 200 -> RpcError
    with pytest.raises(RpcError, match="FAILED_PRECONDITION"):
        _call_with(httpx.Response(200, json={"error": {"status": "FAILED_PRECONDITION"}}))

    # Empty response allowed on CancelKernelSession
    res = _call_with(httpx.Response(200, text=""), method="kernels.KernelsService/CancelKernelSession")
    assert res == {}


def test_retry_bounded_to_safe_reads_only_and_mutation_timeout_raises_outcome_unknown(tmp_path: Path):
    cfg = tmp_path / "cfg"
    store = _seed_store(cfg, "g1", "XSRF_1", "COOKIE_1", "UA_1")

    # 1. Safe read retried once on 503 then succeeds
    read_attempts = 0

    def read_handler(req: httpx.Request) -> httpx.Response:
        nonlocal read_attempts
        read_attempts += 1
        if read_attempts == 1:
            return httpx.Response(503, json={"message": "busy"})
        return httpx.Response(200, json={"sessions": [], "quotaLimits": {}, "totalCount": 0})

    rpc_read = KaggleRPC(store=store, transport=httpx.MockTransport(read_handler))
    out = rpc_read.call("kernels.KernelsService/ListKernelSessions")
    assert read_attempts == 2
    assert out["totalCount"] == 0

    # 2. Safe read retried once on 429 with bounded Retry-After
    rate_attempts = 0

    def rate_handler(req: httpx.Request) -> httpx.Response:
        nonlocal rate_attempts
        rate_attempts += 1
        if rate_attempts == 1:
            return httpx.Response(429, headers={"retry-after": "0.01"})
        return httpx.Response(200, json={"id": 101, "userName": "alice"})

    rpc_rate = KaggleRPC(store=store, transport=httpx.MockTransport(rate_handler))
    assert rpc_rate.call("users.UsersService/GetCurrentUser")["userName"] == "alice"
    assert rate_attempts == 2

    # 3. Mutation timeout raises OutcomeUnknownError and NEVER retries (including via Rnt facade / ResilientRPC)
    mut_attempts = 0

    def mut_handler(req: httpx.Request) -> httpx.Response:
        nonlocal mut_attempts
        mut_attempts += 1
        raise httpx.ReadTimeout("timed out after send")

    rpc_mut = ResilientRPC(store=store, transport=httpx.MockTransport(mut_handler))
    rnt_client = Rnt(control=ControlPlane(rpc=rpc_mut, state=DataSourceStore(tmp_path / "ds.json")), retries=3)
    with pytest.raises(OutcomeUnknownError, match="outcome_unknown"):
        rnt_client.sessions.cancel(370)
    assert mut_attempts == 1

    # 4. GetOrCreateKernelSession NEVER retried blindly (excluded from safe reads)
    goc_attempts = 0

    def goc_handler(req: httpx.Request) -> httpx.Response:
        nonlocal goc_attempts
        goc_attempts += 1
        return httpx.Response(503, text="unavailable")

    rpc_goc = KaggleRPC(store=store, transport=httpx.MockTransport(goc_handler))
    with pytest.raises(RpcError):
        rpc_goc.call("kernels.KernelsService/GetOrCreateKernelSession", {"kernelId": 10})
    assert goc_attempts == 1


def test_resilient_rpc_never_invokes_playwright_on_auth_or_cf(tmp_path: Path, monkeypatch):
    import builtins

    cfg = tmp_path / "cfg"
    store = _seed_store(cfg, "g1", "XSRF_1", "COOKIE_1", "UA_1")

    def boom_import(name, *args, **kwargs):
        if "playwright" in name:
            raise AssertionError("Playwright must never be imported from RPC fallback!")
        return real_import(name, *args, **kwargs)

    real_import = builtins.__import__
    monkeypatch.setattr(builtins, "__import__", boom_import)

    rpc = ResilientRPC(
        store=store,
        transport=httpx.MockTransport(lambda req: httpx.Response(403, headers={"cf-mitigated": "1"}, text="Just a moment")),
    )
    with pytest.raises(CloudflareChallenge):
        rpc.call("users.UsersService/GetCurrentUser")


def test_session_list_completeness_detection():
    partial = SessionList.from_api({"sessions": [{"kernelId": 1, "kernelRunId": 10}], "totalCount": 3})
    assert partial.is_complete is False

    complete = SessionList.from_api({"sessions": [{"kernelId": 1, "kernelRunId": 10}], "totalCount": 1})
    assert complete.is_complete is True

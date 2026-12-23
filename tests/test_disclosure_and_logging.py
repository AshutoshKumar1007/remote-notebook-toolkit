"""Stage 2 OWASP disclosure, secret-redaction, and logging isolation tests (Plan 07 §5)."""

from __future__ import annotations

import dataclasses
import json
import logging
import time
from pathlib import Path
from urllib.error import URLError

import httpx
import pytest
from tests.conftest import make_cli_runner as CliRunner

import rnt.auth.credentials as creds_mod
import rnt.cli.main as cli_main
from rnt.auth._private_store import CachedRoute, PrivateStateStore, ScopedCookie, VerifiedAccount, WebAuthSnapshot
from rnt.auth.credentials import KaggleSession
from rnt.auth.launcher import parse_notebook_url
from rnt.kaggle.rpc import ForbiddenError, KaggleRPC, ProtocolError, RpcError
from rnt.kernel.connection import KaggleKernel
from rnt.logging import sanitize_text


MARK_JWE = "SECRET_JWE_CAPABILITY_MARKER_9911"
MARK_QUERY = "SECRET_QUERY_MARKER_8822"
MARK_COOKIE = "SECRET_COOKIE_CF_MARKER_7733"
MARK_XSRF = "SECRET_XSRF_MARKER_6644"
MARK_BODY = "SECRET_RAW_HTTP_BODY_MARKER_5555"


def test_dataclasses_repr_asdict_and_errors_never_leak_secrets():
    url = f"https://kkb-production.jupyter-proxy.kaggle.net/k/370/{MARK_JWE}/proxy"
    sess = KaggleSession.from_url(url)

    assert MARK_JWE not in repr(sess)
    assert MARK_JWE not in str(sess)
    assert MARK_JWE not in json.dumps(dataclasses.asdict(sess))
    assert MARK_JWE not in json.dumps(sess.to_public_dict())
    assert sess.to_reveal_dict()["proxy_url"] == url

    ck = ScopedCookie(name="cf_clearance", value=MARK_COOKIE, domain=".kaggle.com")
    assert MARK_COOKIE not in repr(ck)
    assert MARK_COOKIE not in json.dumps(dataclasses.asdict(ck))
    assert ck.value == MARK_COOKIE

    snap = WebAuthSnapshot(
        generation="g1",
        cookies=(ck,),
        user_agent="UA",
        harvested_at=time.time(),
        explicit_xsrf=MARK_XSRF,
    )
    assert MARK_COOKIE not in repr(snap)
    assert MARK_XSRF not in repr(snap)
    assert MARK_COOKIE not in json.dumps(dataclasses.asdict(snap))
    assert MARK_XSRF not in json.dumps(dataclasses.asdict(snap))
    assert MARK_COOKIE not in json.dumps(snap.to_public_dict())
    assert MARK_XSRF not in json.dumps(snap.to_public_dict())
    assert snap.explicit_xsrf == MARK_XSRF

    rt = CachedRoute(
        project_root="/tmp/p",
        account_key="1",
        notebook_id=2,
        run_id="370",
        host="kkb-production.jupyter-proxy.kaggle.net",
        proxy_url=url,
    )
    assert MARK_JWE not in repr(rt)
    assert MARK_JWE not in json.dumps(rt.to_public_dict())

    # RpcError never stores .body or echoes arbitrary raw bodies
    err = RpcError("users.UsersService/GetCurrentUser", 500, "remote_error")
    assert not hasattr(err, "body")
    assert "remote_error" in str(err)


def test_url_validators_and_probe_errors_never_echo_secrets(monkeypatch):
    bad_proxy = f"https://evil.example/k/370/{MARK_JWE}/proxy?q={MARK_QUERY}"
    with pytest.raises(ValueError) as exc_p:
        KaggleSession.from_url(bad_proxy)
    assert MARK_JWE not in str(exc_p.value) and MARK_QUERY not in str(exc_p.value)

    bad_nb = f"https://evil.example/code/new/edit?token={MARK_QUERY}"
    with pytest.raises(ValueError) as exc_nb:
        parse_notebook_url(bad_nb)
    assert MARK_QUERY not in str(exc_nb.value)

    # Probe exception containing proxy JWE URL must be redacted
    def boom_probe(proxy_base: str, *, timeout: float = 3.0):
        raise URLError(f"GET https://kkb-production.jupyter-proxy.kaggle.net/k/370/{MARK_JWE}/proxy/api/kernels failed")

    monkeypatch.setattr(KaggleKernel, "probe_kernels", staticmethod(boom_probe))
    res = KaggleKernel.probe_kernel_state(f"https://kkb-production.jupyter-proxy.kaggle.net/k/370/{MARK_JWE}/proxy", "k-1")
    assert MARK_JWE not in json.dumps(res)


def test_rpc_raw_http_body_absent_across_errors_and_host_logs(tmp_path: Path, caplog):
    cfg = tmp_path / "cfg"
    snap = WebAuthSnapshot(
        generation="g1",
        cookies=(
            ScopedCookie(name="XSRF-TOKEN", value=MARK_XSRF, domain=".kaggle.com", path="/", secure=True),
            ScopedCookie(name="cf_clearance", value=MARK_COOKIE, domain=".kaggle.com", path="/", secure=True),
        ),
        user_agent="Mozilla/5.0 UnitTestChrome",
        harvested_at=time.time(),
    )
    PrivateStateStore(cfg).commit_verified_login(
        snapshot=snap,
        account=VerifiedAccount(user_id=1, username="alice", display_name="Alice", verified_at=time.time()),
        allow_account_switch=True,
    )

    transport = httpx.MockTransport(
        lambda req: httpx.Response(
            403,
            json={"error": {"code": "PERMISSION_DENIED", "detail": MARK_BODY}},
            headers={"content-type": "application/json"},
        )
    )
    rpc = KaggleRPC(store=None, snapshot=snap, transport=transport)
    with caplog.at_level(logging.DEBUG, logger="rnt"):
        with pytest.raises(ForbiddenError) as exc_info:
            rpc.call("kernels.KernelsService/GetKernel")

    assert MARK_BODY not in str(exc_info.value)
    assert MARK_XSRF not in caplog.text
    assert MARK_COOKIE not in caplog.text
    assert MARK_BODY not in caplog.text


def test_sanitize_text_strips_multiline_ansi_cookies_headers_and_encoded_urls():
    encoded_proxy = (
        f"next=https%3A%2F%2Fkkb-production.jupyter-proxy.kaggle.net%2Fk%2F370%2F{MARK_JWE}%2Fproxy"
    )
    dirty = (
        f"\x1b[31mError line1\r\nX-XSRF-TOKEN: {MARK_XSRF}\n"
        f"Cookie: cf_clearance={MARK_COOKIE}\n"
        f"Authorization: Bearer abcdef123456\n{encoded_proxy}"
    )
    clean = sanitize_text(dirty)
    for forbidden in (MARK_JWE, MARK_XSRF, MARK_COOKIE, "abcdef123456", "\x1b", "\n", "\r"):
        assert forbidden not in clean


def test_library_logging_isolation_and_cli_url_reveal_gate(tmp_path: Path, monkeypatch):
    import rnt

    # SDK import leaves root logger unaltered and attaches NullHandler cleanly
    pkg_handlers = logging.getLogger("rnt").handlers
    assert any(isinstance(h, logging.NullHandler) for h in pkg_handlers)

    cfg = tmp_path / "cfg"
    monkeypatch.setattr(creds_mod, "_CONFIG_DIR", cfg)
    snap = WebAuthSnapshot(
        generation="g1",
        cookies=(ScopedCookie(name="XSRF-TOKEN", value=MARK_XSRF, domain=".kaggle.com", path="/", secure=True),),
        user_agent="UA",
        harvested_at=time.time(),
    )
    PrivateStateStore(cfg).commit_verified_login(
        snapshot=snap,
        account=VerifiedAccount(user_id=101, username="alice", display_name="Alice", verified_at=time.time()),
        allow_account_switch=True,
    )
    url = f"https://kkb-production.jupyter-proxy.kaggle.net/k/370/{MARK_JWE}/proxy"
    PrivateStateStore(cfg).save_route(
        project_root=tmp_path,
        account_key="101",
        notebook_id=501,
        run_id="370",
        host="kkb-production.jupyter-proxy.kaggle.net",
        proxy_url=url,
        bound_mode="bound",
    )

    monkeypatch.chdir(tmp_path)
    runner = CliRunner()

    # `-vv` status (local-only) & url metadata emit zero markers across stdout AND stderr!
    r1 = runner.invoke(cli_main.cli, ["-vv", "--json", "status", "--local-only"])
    assert MARK_JWE not in (r1.output + r1.stderr) and MARK_XSRF not in (r1.output + r1.stderr)
    r2 = runner.invoke(cli_main.cli, ["-vv", "--json", "url"])
    assert r2.exit_code == 0 and MARK_JWE not in (r2.output + r2.stderr) and MARK_XSRF not in (r2.output + r2.stderr)

    # Only deliberate --reveal emits MARK_JWE
    r3 = runner.invoke(cli_main.cli, ["url", "--reveal"])
    assert r3.exit_code == 0 and MARK_JWE in r3.stdout

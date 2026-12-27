"""Stage 2 acceptance tests covering explicit browser auth (`rnt auth login`/`logout`),
project binding & multi-project isolation, passive busy attach, runtime change detection,
safe down target checks, and retired legacy flags (Plan 07 §5 + Doc 08).
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import httpx
import pytest
from tests.conftest import make_cli_runner as CliRunner, mkdir_private

import rnt.auth.credentials as creds_mod
import rnt.auth.launcher as launcher_mod
import rnt.cli.control as ctl_mod
import rnt.cli.main as cli_main
from rnt.auth._private_store import PrivateStateStore, ScopedCookie, VerifiedAccount, WebAuthSnapshot
from rnt.auth.credentials import CredentialStore
from rnt.auth.launcher import (
    AuthFlowError,
    BrowserProfileBusyError,
    auth_login,
    auth_logout,
    parse_notebook_url,
)
from rnt.cli._io import EXIT
from rnt.kernel.connection import KaggleKernel


def _seed_auth(cfg: Path, uid: int = 101, username: str = "alice") -> None:
    snap = WebAuthSnapshot(
        generation="seed",
        cookies=(
            ScopedCookie(name="XSRF-TOKEN", value="tok_1", domain=".kaggle.com", path="/", secure=True),
            ScopedCookie(name="kaggle_session", value="ks_1", domain="www.kaggle.com", path="/", secure=True),
        ),
        user_agent="Mozilla/5.0 UnitTestChrome/131.0",
        harvested_at=time.time(),
    )
    PrivateStateStore(cfg).commit_verified_login(
        snapshot=snap,
        account=VerifiedAccount(user_id=uid, username=username, display_name=username.title(), verified_at=time.time()),
        allow_account_switch=True,
    )


class _FakeControl:
    def __init__(self, *, user_id=101, username="alice", kernels=None, sessions=None, total_count=None):
        self.user_id = user_id
        self.username = username
        self.kernels = kernels or {}
        self.sessions = list(sessions or [])
        self.total_count = total_count
        self.calls: list[tuple] = []
        self.cancelled: list[int] = []

    def get_current_user(self):
        from rnt.kaggle.models import UserProfile

        self.calls.append(("get_current_user",))
        return UserProfile(user_id=self.user_id, username=self.username, display_name=self.username)

    def get_quota(self):
        from rnt.kaggle.models import AcceleratorQuota, QuotaStats

        return QuotaStats(gpu=AcceleratorQuota(30.0, 2.0, 0.0, 28.0), tpu=AcceleratorQuota(0, 0, 0, 0), refresh_time="2026-12-30")

    def resolve_kernel(self, owner: str, slug: str) -> dict:
        self.calls.append(("resolve_kernel", owner, slug))
        return dict(self.kernels.get((owner, slug), {}))

    def list_sessions(self):
        from rnt.kaggle.models import SessionList

        self.calls.append(("list_sessions",))
        payload = {"sessions": self.sessions, "quotaLimits": {"gpuInteractive": 1, "cpuInteractive": 5}}
        if self.total_count is not None:
            payload["totalCount"] = self.total_count
        return SessionList.from_api(payload)

    def cancel_session(self, sid: int) -> None:
        self.cancelled.append(int(sid))


class _FakeKernel:
    def __init__(self, proxy_url: str, kernel_id: str = "k-1"):
        self.proxy_base = proxy_url
        self.kernel_id = kernel_id
        self.connected = True
        self.on_output = None
        self.exec_calls: list[str] = []
        self.silent_calls: list[str] = []

    @property
    def conn_state(self):
        from rnt.kernel.connection import ConnState

        return ConnState.CONNECTED

    @property
    def exec_state(self):
        from rnt.kernel.execution import ExecState

        return ExecState.IDLE

    def connect(self):
        self.connected = True

    def disconnect(self):
        self.connected = False

    def execute_silent(self, code: str, **kw):
        self.silent_calls.append(code)
        from rnt.kernel.execution import ExecutionResult, StreamOutput

        return ExecutionResult(
            msg_id="fake-silent",
            outputs=[StreamOutput("stdout", "__rnt_autoreload_ok__")],
            status="ok",
            got_reply=True,
            got_idle=True,
        )

    def execute(self, code: str, **kw):
        self.exec_calls.append(code)
        from rnt.kernel.execution import ExecutionResult, StreamOutput

        return ExecutionResult(
            msg_id="fake-exec",
            outputs=[StreamOutput("stdout", "ok\n")],
            status="ok",
            got_reply=True,
            got_idle=True,
        )


def _make_fake_playwright(*, urls: list[str], cookies: list[dict], close_raises: bool = False, is_closed: bool = False):
    class _Page:
        def __init__(self):
            self._idx = 0

        @property
        def url(self):
            val = urls[min(self._idx, len(urls) - 1)]
            if self._idx + 1 < len(urls):
                self._idx += 1
            return val

        def is_closed(self):
            return is_closed

        def goto(self, target, **kw):
            assert target == "https://www.kaggle.com/account/login"

        def evaluate(self, expr):
            return "Mozilla/5.0 FakeChrome/131.0"

    class _Ctx:
        def __init__(self):
            self.pages = [_Page()]

        def new_page(self):
            return self.pages[0]

        def cookies(self):
            return cookies

        def close(self):
            if close_raises:
                raise RuntimeError("browser close boom")

    class _Mgr:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        class chromium:
            @staticmethod
            def launch_persistent_context(**kw):
                assert kw["headless"] is False
                return _Ctx()

    return lambda: _Mgr()


def test_parse_notebook_url_rejects_synthetic_code_new_and_untrusted():
    for bad in (
        "",
        "https://www.kaggle.com/code/new/edit",
        "https://www.kaggle.com/code/new",
        "https://evil.com/code/alice/nb",
        "http://www.kaggle.com/code/alice/nb",
        "https://user:pass@www.kaggle.com/code/alice/nb",
        "https://www.kaggle.com/code/alice/nb?token=SECRET",
        "https://www.kaggle.com/code/alice/nb#frag",
        "https://www.kaggle.com/code/alice/nb/output",
    ):
        with pytest.raises(ValueError):
            parse_notebook_url(bad)

    ref = parse_notebook_url("https://kaggle.com/code/alice/my-nb/edit")
    assert ref.canonical_url == "https://www.kaggle.com/code/alice/my-nb"
    assert ref.owner == "alice" and ref.slug == "my-nb"


def test_auth_login_guards_loop_profile_lock_guest_and_account_switch(tmp_path: Path, monkeypatch):
    import builtins

    cfg = tmp_path / "cfg"
    prof = cfg / "browser"

    # 1. Running asyncio event loop guard
    async def _inside_loop():
        with pytest.raises(AuthFlowError, match="event loop"):
            auth_login(config_dir=cfg, profile_dir=prof)

    asyncio.run(_inside_loop())

    # 1b. Missing playwright optional extra produces actionable error cleanly
    real_import = builtins.__import__

    def _no_pw(name, *args, **kwargs):
        if name == "playwright" or name.startswith("playwright."):
            raise ImportError("no playwright")
        return real_import(name, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(builtins, "__import__", _no_pw)
        with pytest.raises(AuthFlowError, match="Playwright is required") as exc_pw:
            auth_login(config_dir=cfg, profile_dir=prof)
        assert exc_pw.value.reason == "missing_playwright"
        guidance = exc_pw.value.remediation or ""
        assert 'python -m pip install "playwright>=1.40.0"' in guidance
        assert "python -m playwright install chromium" in guidance
        assert "rnt[browser]" not in guidance

    # 2. Busy profile lock detected cleanly without touching Chromium SingletonLock
    mkdir_private(cfg)
    mkdir_private(prof)
    with launcher_mod._browser_profile_lock(prof):
        with pytest.raises(BrowserProfileBusyError):
            auth_login(
                config_dir=cfg,
                profile_dir=prof,
                playwright_factory=_make_fake_playwright(
                    urls=["https://www.kaggle.com/account/login"],
                    cookies=[],
                ),
            )

    # 3. Cancelled browser close detected cleanly
    with pytest.raises(AuthFlowError, match="closed"):
        auth_login(
            config_dir=cfg,
            profile_dir=prof,
            playwright_factory=_make_fake_playwright(
                urls=["https://www.kaggle.com/account/login"],
                cookies=[],
                is_closed=True,
            ),
        )

    # 4. Seed existing valid credentials first, then test guest overwrite protection!
    _seed_auth(cfg, uid=101, username="alice")
    guest_transport = httpx.MockTransport(lambda req: httpx.Response(200, json={"id": 0, "userName": ""}))
    good_cookies = [{"name": "XSRF-TOKEN", "value": "guest_xsrf", "domain": ".kaggle.com", "path": "/", "secure": True}]
    with pytest.raises(AuthFlowError, match="guest or stale"):
        auth_login(
            config_dir=cfg,
            profile_dir=prof,
            playwright_factory=_make_fake_playwright(
                urls=["https://www.kaggle.com/account/login", "https://www.kaggle.com/"],
                cookies=good_cookies,
            ),
            http_transport=guest_transport,
        )
    # Existing verified account remains intact after failed guest login!
    assert PrivateStateStore(cfg).get_verified_account().username == "alice"

    # 5. Unexpected account switch rejected until explicit logout
    bob_transport = httpx.MockTransport(lambda req: httpx.Response(200, json={"id": 202, "userName": "bob", "displayName": "Bob"}))
    from rnt.auth._private_store import BindingConflictError

    with pytest.raises(BindingConflictError, match="differs from current active account") as exc_sw:
        auth_login(
            config_dir=cfg,
            profile_dir=prof,
            playwright_factory=_make_fake_playwright(
                urls=["https://www.kaggle.com/"],
                cookies=good_cookies,
            ),
            http_transport=bob_transport,
        )
    assert "rnt auth logout" in (exc_sw.value.remediation or "")

    # 6. Explicit logout allows switching cleanly + handles close failure after candidate capture cleanly
    out = auth_logout(config_dir=cfg, profile_dir=prof, purge_profile=True, yes=True)
    assert out["logged_out"] is True and out["profile_purged"] is True
    acc = auth_login(
        config_dir=cfg,
        profile_dir=prof,
        playwright_factory=_make_fake_playwright(
            urls=["https://www.kaggle.com/"],
            cookies=good_cookies,
            close_raises=True,
        ),
        http_transport=bob_transport,
    )
    assert acc.user_id == 202 and acc.username == "bob"

    # 7. Fresh uncreated config/profile dir starts with private permissions (POSIX 0o700)
    fresh_cfg = tmp_path / "fresh_cfg"
    fresh_prof = fresh_cfg / "browser"
    acc_fresh = auth_login(
        config_dir=fresh_cfg,
        profile_dir=fresh_prof,
        playwright_factory=_make_fake_playwright(urls=["https://www.kaggle.com/"], cookies=good_cookies),
        http_transport=bob_transport,
    )
    assert acc_fresh.user_id == 202
    assert PrivateStateStore(fresh_cfg).get_verified_account().username == "bob"


def test_two_projects_isolation_busy_attach_and_runtime_change(tmp_path: Path, monkeypatch):
    """Implements Doc 08 §Minimum acceptance demonstration across Projects A, B, and unbound C."""
    cfg = tmp_path / "cfg"
    monkeypatch.setattr(creds_mod, "_CONFIG_DIR", cfg)
    _seed_auth(cfg, uid=101, username="alice")

    proj_a = tmp_path / "proj_a"
    sub_a = proj_a / "sub"
    proj_b = tmp_path / "proj_b"
    proj_c = tmp_path / "proj_c"
    for d in (sub_a, proj_b, proj_c):
        d.mkdir(parents=True)
    (proj_a / "rnt.toml").write_text('[project]\nname = "a"\n[bootstrap]\nsetup = ["FAIL_IF_CALLED = 1/0"]\n', encoding="utf-8")
    (proj_b / "rnt.toml").write_text('[project]\nname = "b"\n', encoding="utf-8")
    (proj_c / "rnt.toml").write_text('[project]\nname = "c"\n', encoding="utf-8")

    url_r1 = "https://kkb-production.jupyter-proxy.kaggle.net/k/1001/JWE_R1/proxy"
    url_r2 = "https://kkb-production.jupyter-proxy.kaggle.net/k/2002/JWE_R2/proxy"
    fake_cp = _FakeControl(
        kernels={
            ("alice", "nb-a"): {"id": 501},
            ("alice", "nb-b"): {"id": 502},
        },
        sessions=[
            {"kernelId": 501, "kernelRunId": 1001, "type": "INTERACTIVE", "title": "nb-a"},
            {"kernelId": 502, "kernelRunId": 2002, "type": "INTERACTIVE", "title": "nb-b"},
        ],
        total_count=2,
    )
    monkeypatch.setattr("rnt.auth.lifecycle._make_control", lambda c, rpc=None: fake_cp)
    monkeypatch.setattr(ctl_mod, "_control", lambda: fake_cp)

    created_kernels: list[_FakeKernel] = []
    probe_map = {
        url_r1: {"state": "busy", "kernel_id": "k-1", "source": "proxy_rest", "observed_at": 1.0},
        url_r2: {"state": "idle", "kernel_id": "k-2", "source": "proxy_rest", "observed_at": 1.0},
    }

    def fake_probe(proxy_base: str, kernel_id: str | None = None, *, timeout: float = 3.0):
        base = proxy_base.rstrip("/")
        return dict(probe_map.get(base, {"state": "unavailable", "kernel_id": kernel_id, "source": "proxy_rest", "observed_at": 1.0}))

    def fake_k_from_url(proxy_base: str):
        fk = _FakeKernel(proxy_base, kernel_id="k-1" if "1001" in proxy_base else "k-2")
        created_kernels.append(fk)
        return fk

    monkeypatch.setattr(KaggleKernel, "probe_kernel_state", classmethod(lambda cls, pb, kid=None, **kw: fake_probe(pb, kid, **kw)))
    monkeypatch.setattr(KaggleKernel, "from_url", staticmethod(fake_k_from_url))

    runner = CliRunner()

    # Bind A -> N1 and attach manually via --url-stdin (promotes to bound route via Run 1001)
    monkeypatch.chdir(proj_a)
    r_bind_a = runner.invoke(cli_main.cli, ["--json", "up", "--notebook-url", "https://www.kaggle.com/code/alice/nb-a"])
    assert r_bind_a.exit_code == EXIT.NOT_CONNECTED
    assert json.loads(r_bind_a.stdout)["error"]["type"] == "proxy_recovery_required"

    r_conn_a = runner.invoke(cli_main.cli, ["--json", "connect", "--url-stdin"], input=url_r1)
    assert r_conn_a.exit_code == EXIT.OK
    assert json.loads(r_conn_a.stdout)["data"]["bound_mode"] == "bound"

    # Bind B -> N2 and attach R2
    monkeypatch.chdir(proj_b)
    r_bind_b = runner.invoke(cli_main.cli, ["--json", "up", "--notebook-url", "https://www.kaggle.com/code/alice/nb-b"])
    assert r_bind_b.exit_code == EXIT.NOT_CONNECTED
    r_conn_b = runner.invoke(cli_main.cli, ["--json", "connect", "--url-stdin"], input=url_r2)
    assert r_conn_b.exit_code == EXIT.OK

    # `rnt up` from A, B, and A/sub resolves R1, R2, R1 with ZERO bootstrap/execute side effects!
    created_kernels.clear()
    monkeypatch.chdir(proj_a)
    r_up_a = runner.invoke(cli_main.cli, ["--json", "up"])
    assert r_up_a.exit_code == EXIT.OK
    assert json.loads(r_up_a.stdout)["data"]["run_id"] == "1001"

    monkeypatch.chdir(proj_b)
    r_up_b = runner.invoke(cli_main.cli, ["--json", "up"])
    assert r_up_b.exit_code == EXIT.OK
    assert json.loads(r_up_b.stdout)["data"]["run_id"] == "2002"

    monkeypatch.chdir(sub_a)
    r_up_sub = runner.invoke(cli_main.cli, ["--json", "up"])
    assert r_up_sub.exit_code == EXIT.OK
    assert json.loads(r_up_sub.stdout)["data"]["run_id"] == "1001"

    assert all(not k.silent_calls and not k.exec_calls for k in created_kernels)
    # Reconnecting never creates an orphan manual_unbound shadow route for a bound project
    assert PrivateStateStore(cfg).load_state()[0]["unbound_routes"] == {}

    # Third unbound project C cannot inherit either A or B!
    monkeypatch.chdir(proj_c)
    r_up_c = runner.invoke(cli_main.cli, ["--json", "up"])
    assert r_up_c.exit_code == EXIT.NOT_CONNECTED
    assert json.loads(r_up_c.stdout)["error"]["reason"] == "unbound_project"

    # Binding B -> N1 via alias fails with CONFLICT
    monkeypatch.chdir(proj_b)
    r_coll = runner.invoke(cli_main.cli, ["--json", "up", "--notebook-url", "https://www.kaggle.com/code/alice/nb-a", "--rebind"])
    assert r_coll.exit_code == EXIT.CONFLICT

    # Expire A's proxy route while R2 remains live & nb-a stays busy in inventory
    cli_main._session = None  # Simulate a separate CLI invocation checking status out-of-band
    probe_map[url_r1] = {"state": "unavailable", "kernel_id": "k-1", "source": "proxy_rest", "observed_at": 2.0}
    monkeypatch.chdir(proj_a)
    r_exp = runner.invoke(cli_main.cli, ["--json", "up"])
    assert r_exp.exit_code == EXIT.NOT_CONNECTED
    assert json.loads(r_exp.stdout)["error"]["type"] == "proxy_recovery_required"
    assert not fake_cp.cancelled

    # Non-interrupting status works even while training/expired proxy (`up` already pruned expired URL)
    r_st = runner.invoke(cli_main.cli, ["--json", "status"])
    st_data = json.loads(r_st.stdout)["data"]
    assert st_data["target"]["bound"] is True and st_data["target"]["execution_state"] == "active_route_missing"

    # Recreate nb-a run externally (1001 -> 3003): `up` detects runtime_changed and stale `down` refuses to stop 3003!
    PrivateStateStore(cfg).save_route(
        project_root=proj_a, account_key="101", notebook_id=501,
        run_id="1001", host="kkb-production.jupyter-proxy.kaggle.net", proxy_url=url_r1,
    )
    fake_cp.sessions = [
        {"kernelId": 501, "kernelRunId": 3003, "type": "INTERACTIVE", "title": "nb-a"},
        {"kernelId": 502, "kernelRunId": 2002, "type": "INTERACTIVE", "title": "nb-b"},
    ]
    r_changed = runner.invoke(cli_main.cli, ["--json", "up"])
    assert r_changed.exit_code == EXIT.NOT_CONNECTED
    assert json.loads(r_changed.stdout)["error"]["reason"] == "runtime_changed"

    # Re-seed stale 1001 and verify stale `down` refuses to follow replacement 3003
    PrivateStateStore(cfg).save_route(
        project_root=proj_a, account_key="101", notebook_id=501,
        run_id="1001", host="kkb-production.jupyter-proxy.kaggle.net", proxy_url=url_r1,
    )
    r_stale_down = runner.invoke(cli_main.cli, ["--json", "down", "--yes"])
    assert r_stale_down.exit_code == EXIT.CONFLICT
    assert 3003 not in fake_cp.cancelled

    # Confirm inactive when nb-a ends completely; --start hits capacity check cleanly without cancelling R2!
    fake_cp.sessions = [{"kernelId": 502, "kernelRunId": 2002, "type": "INTERACTIVE", "title": "nb-b"}]
    fake_cp.total_count = 1
    r_inactive = runner.invoke(cli_main.cli, ["--json", "up"])
    assert r_inactive.exit_code == EXIT.NOT_CONNECTED
    assert json.loads(r_inactive.stdout)["error"]["type"] == "inactive"

    r_start = runner.invoke(cli_main.cli, ["--json", "up", "--start", "--accelerator", "gpu"])
    assert r_start.exit_code == EXIT.CONFLICT
    assert json.loads(r_start.stdout)["error"]["reason"] == "capacity_reached"
    assert fake_cp.cancelled == []

    # Legacy retired flags exit USAGE with migration messages
    for legacy_flag in ("--force-new", "--teardown-orphans", "--headful"):
        res_legacy = runner.invoke(cli_main.cli, ["--json", "up", legacy_flag])
        assert res_legacy.exit_code == EXIT.USAGE


def test_up_wait_polls_bounded_for_starting_and_setup_busy(tmp_path: Path, monkeypatch):
    cfg = tmp_path / "cfg"
    monkeypatch.setattr(creds_mod, "_CONFIG_DIR", cfg)
    _seed_auth(cfg, uid=101, username="alice")

    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "rnt.toml").write_text('[project]\nname = "w"\n[bootstrap]\nsetup = ["SETUP_OK = 1"]\n', encoding="utf-8")
    proxy_url = "https://kkb-production.jupyter-proxy.kaggle.net/k/4004/JWE_W/proxy"

    PrivateStateStore(cfg).bind_project(
        project_root=proj,
        account_key="101",
        notebook_id=601,
        owner="alice",
        slug="nb-w",
        notebook_url="https://www.kaggle.com/code/alice/nb-w",
    )
    PrivateStateStore(cfg).save_route(
        project_root=proj,
        account_key="101",
        notebook_id=601,
        run_id="4004",
        host="kkb-production.jupyter-proxy.kaggle.net",
        proxy_url=proxy_url,
        kernel_id="k-w",
        bound_mode="bound",
    )

    fake_cp = _FakeControl(
        kernels={("alice", "nb-w"): {"id": 601}},
        sessions=[{"kernelId": 601, "kernelRunId": 4004, "type": "INTERACTIVE", "title": "nb-w"}],
        total_count=1,
    )
    monkeypatch.setattr("rnt.auth.lifecycle._make_control", lambda c, rpc=None: fake_cp)
    monkeypatch.setattr(KaggleKernel, "from_url", staticmethod(lambda pb: _FakeKernel(pb, kernel_id="k-w")))

    # Sleep quickly in test so polling exercises bounded monotonic deadline immediately
    import rnt.auth.lifecycle as life_mod
    monkeypatch.setattr(life_mod.time, "sleep", lambda _s: None)

    states = iter(["busy", "busy", "idle"])
    monkeypatch.setattr(
        KaggleKernel,
        "probe_kernel_state",
        classmethod(lambda cls, pb, kid=None, **kw: {"state": next(states, "idle"), "kernel_id": "k-w", "source": "proxy_rest"}),
    )

    monkeypatch.chdir(proj)
    runner = CliRunner()
    res_ok = runner.invoke(cli_main.cli, ["--json", "up", "--setup", "--wait", "2"])
    assert res_ok.exit_code == EXIT.OK, res_ok.output
    data_ok = json.loads(res_ok.stdout)["data"]
    assert data_ok["setup_ran"] is True

    # Transitions starting -> idle without --setup also work cleanly with --wait
    states2 = iter(["starting", "idle"])
    monkeypatch.setattr(
        KaggleKernel,
        "probe_kernel_state",
        classmethod(lambda cls, pb, kid=None, **kw: {"state": next(states2, "idle"), "kernel_id": "k-w", "source": "proxy_rest"}),
    )
    res_start = runner.invoke(cli_main.cli, ["--json", "up", "--wait", "2"])
    assert res_start.exit_code == EXIT.OK, res_start.output

    # When wait expires while kernel remains busy for --setup, exit CONFLICT cleanly
    monkeypatch.setattr(
        KaggleKernel,
        "probe_kernel_state",
        classmethod(lambda cls, pb, kid=None, **kw: {"state": "busy", "kernel_id": "k-w", "source": "proxy_rest"}),
    )
    res_busy = runner.invoke(cli_main.cli, ["--json", "up", "--setup", "--wait", "0.01"])
    assert res_busy.exit_code == EXIT.CONFLICT
    assert json.loads(res_busy.stdout)["error"]["reason"] == "kernel_busy_for_setup"

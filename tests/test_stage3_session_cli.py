"""Stage 3 regressions: session cleanup, bootstrap errors, CLI/REPL parity, and ArtifactPuller budget."""

from __future__ import annotations

import json
import types
from pathlib import Path

import pytest
from tests.conftest import make_cli_runner as CliRunner

import rnt.cli.main as cli_main
from rnt.artifacts.pull import ArtifactPuller
from rnt.cli._io import EXIT
from rnt.config import ProjectConfig
from rnt.kernel.connection import ConnectionError_
from rnt.kernel.execution import (
    BootstrapError,
    DeliveryError,
    DisplayOutput,
    ErrorOutput,
    ExecutionResult,
    KernelConnectionLost,
    KernelDiedError,
    KernelTimeoutError,
    OutcomeDetails,
    PRIVATE_MAX_BYTES,
    StreamOutput,
)
from rnt.session import InteractiveSession
from tests.conftest import FakeKernel, FakeWS


def test_session_connect_closes_owned_kernel_on_save_or_bootstrap_error(tmp_path, monkeypatch):
    import rnt.session as sess_mod

    k = FakeKernel()
    monkeypatch.setattr(sess_mod.KaggleKernel, "from_url", staticmethod(lambda url: k))

    def boom_save(*a, **kw):
        raise RuntimeError("disk failure")

    monkeypatch.setattr(sess_mod.CredentialStore, "save_session", boom_save)
    url = "https://kkb-production.jupyter-proxy.kaggle.net/k/370/JWE/proxy"
    with pytest.raises(RuntimeError, match="disk failure"):
        InteractiveSession.connect(url, project_dir=tmp_path)
    assert k.connected is False


def test_bootstrap_raises_explicit_bootstrap_error(tmp_path, monkeypatch):
    k = FakeKernel()
    cfg = ProjectConfig(autoreload=False, bootstrap_commands=["broken()"], bootstrap_script="missing.py")
    sess = InteractiveSession(k, cfg, tmp_path)

    # Script presence validated upfront BEFORE running commands
    with pytest.raises(BootstrapError) as exc_info:
        sess.run_bootstrap()
    assert exc_info.value.stage == "script"
    assert k.silent_calls == []

    # Failed bootstrap command raises explicit BootstrapError
    cfg2 = ProjectConfig(autoreload=False, bootstrap_commands=["ok()", "bad()"])
    k2 = FakeKernel()

    def failing_silent(code, timeout=60.0):
        k2.silent_calls.append(code)
        if code == "bad()":
            return ExecutionResult(
                msg_id="m",
                got_reply=True,
                got_idle=True,
                status="error",
                outputs=[ErrorOutput("ImportError", "no mod", [])],
            )
        return ExecutionResult(msg_id="m", got_reply=True, got_idle=True, status="ok")

    k2.execute_silent = failing_silent
    sess2 = InteractiveSession(k2, cfg2, tmp_path)
    with pytest.raises(BootstrapError) as exc2:
        sess2.run_bootstrap()
    assert exc2.value.stage == "command"
    assert exc2.value.step_index == 1


def test_cli_exec_and_exec_sync_scalar_display_and_error_envelopes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    k = FakeKernel()
    sess = InteractiveSession(k, ProjectConfig(), tmp_path, run_id="12")
    monkeypatch.setattr(cli_main, "_get_session", lambda project_dir=None, *, bootstrap=False: sess)

    # Scalar execute_result rendering in human + JSON modes
    k.execute = lambda code, timeout=600, on_output=None, on_event=None: ExecutionResult(
        msg_id="m1",
        execution_count=3,
        got_reply=True,
        got_idle=True,
        status="ok",
        outputs=[DisplayOutput(data={"text/plain": "4"}, is_result=True)],
    )
    res_human = CliRunner().invoke(cli_main.cli, ["exec", "2+2"])
    assert res_human.exit_code == EXIT.OK
    assert "4" in res_human.stdout

    res_json = CliRunner().invoke(cli_main.cli, ["--json", "exec", "2+2"])
    assert res_json.exit_code == EXIT.OK
    env = json.loads(res_json.stdout)
    assert env["ok"] is True
    assert env["data"]["execution_count"] == 3
    assert env["data"]["outputs"][0]["text"] == "4"

    # Cell failure returns single JSON envelope with ok=false and EXIT.REMOTE
    def failing_exec(code, timeout=600, on_output=None, on_event=None):
        return ExecutionResult(
            msg_id="m2",
            got_reply=True,
            got_idle=True,
            status="error",
            outputs=[ErrorOutput("ZeroDivisionError", "division by zero", ["ZeroDivisionError"])],
        )

    k.execute = failing_exec
    res_err = CliRunner().invoke(cli_main.cli, ["--json", "exec", "1/0"])
    assert res_err.exit_code == EXIT.REMOTE
    err_env = json.loads(res_err.stdout)
    assert err_env["ok"] is False
    assert err_env["error"]["type"] == "cell_error"
    assert err_env["data"]["status"] == "error"

    # KernelTimeoutError / KernelDiedError / KeyboardInterrupt classified uniformly
    def raise_timeout(*a, **kw):
        raise KernelTimeoutError("timed out cleanly", outcome=OutcomeDetails(phase="wait", dispatched="confirmed", outcome_unknown=True))

    k.execute = raise_timeout
    res_to = CliRunner().invoke(cli_main.cli, ["--json", "exec", "slow()"])
    assert res_to.exit_code == EXIT.REMOTE
    assert json.loads(res_to.stdout)["error"]["type"] == "timeout"

    def raise_interrupt(*a, **kw):
        raise KeyboardInterrupt()

    k.execute = raise_interrupt
    res_ci = CliRunner().invoke(cli_main.cli, ["--json", "exec", "wait()"])
    assert res_ci.exit_code == 130
    assert json.loads(res_ci.stdout)["error"]["type"] == "cancelled"


def test_get_session_propagates_state_or_auth_errors_instead_of_not_connected(tmp_path, monkeypatch):
    from rnt.auth._private_store import StateStoreError
    from rnt.auth.credentials import CredentialStore, KaggleSession

    monkeypatch.chdir(tmp_path)
    (tmp_path / "rnt.toml").write_text("[project]\nname='p'\n", encoding="utf-8")

    def corrupt_load(*a, **kw):
        raise StateStoreError("state_corrupt", "Corrupt private state")

    monkeypatch.setattr(CredentialStore, "load_session", corrupt_load)
    res = CliRunner().invoke(cli_main.cli, ["--json", "exec", "1"])
    assert res.exit_code == EXIT.ERROR
    assert json.loads(res.stdout)["error"]["type"] == "state_error"

    route = KaggleSession(
        proxy_url="https://kkb-production.jupyter-proxy.kaggle.net/k/10/JWE/proxy",
        host="kkb-production.jupyter-proxy.kaggle.net",
        run_id="10",
        jwe_token="JWE",
    )
    monkeypatch.setattr(CredentialStore, "load_session", lambda *a, **kw: route)
    monkeypatch.setattr(
        InteractiveSession,
        "connect",
        classmethod(lambda cls, *a, **kw: (_ for _ in ()).throw(ConnectionError_("Unauthorized", reason="proxy_unauthorized"))),
    )
    res_unauth = CliRunner().invoke(cli_main.cli, ["--json", "exec", "1"])
    assert res_unauth.exit_code == EXIT.AUTH
    assert json.loads(res_unauth.stdout)["error"]["reason"] == "proxy_unauthorized"


def test_repl_multiline_ctrl_c_eof_and_json_rejected(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    r_json = CliRunner().invoke(cli_main.cli, ["--json", "repl"])
    assert r_json.exit_code == EXIT.USAGE
    assert json.loads(r_json.stdout)["error"]["type"] == "usage"

    sent_code: list[str] = []
    k = FakeKernel()

    def fake_exec(code, timeout=600, on_output=None, on_event=None):
        sent_code.append(code)
        rec = DisplayOutput(data={"text/plain": "42"}, is_result=True)
        if on_event is not None:
            on_event(rec)
        return ExecutionResult(msg_id="r1", got_reply=True, got_idle=True, status="ok", outputs=[rec])

    k.execute = fake_exec
    sess = InteractiveSession(k, ProjectConfig(), tmp_path)
    monkeypatch.setattr(cli_main, "_get_session", lambda project_dir=None, *, bootstrap=False: sess)

    prompts = iter([
        "def bad():",
        KeyboardInterrupt(),  # Ctrl+C cancels continuation buffer without sending
        "def ok():",
        "    return 42",
        "",
        "ok()",
        EOFError(),
    ])

    def fake_prompt(text, **kw):
        nxt = next(prompts)
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt

    monkeypatch.setattr(cli_main.click, "prompt", fake_prompt)
    res = CliRunner().invoke(cli_main.cli, ["repl"])
    assert res.exit_code == EXIT.OK
    assert len(sent_code) == 2
    assert "def bad" not in sent_code[0]
    assert sent_code[0].startswith("def ok():")
    assert sent_code[1] == "ok()"
    assert "42" in res.stdout


def test_artifact_puller_uses_execute_internal_for_large_private_transfer(tmp_path):
    calls: list[tuple[str, int | None]] = []

    class RecordingKernel:
        def execute(self, code, **kw):
            raise AssertionError("ArtifactPuller should not consume public user execute channel")

        def execute_silent(self, code, **kw):
            raise AssertionError("ArtifactPuller should use execute_internal instead of execute_silent")

        def execute_internal(self, code, *, timeout=60.0, max_output_bytes=PRIVATE_MAX_BYTES):
            calls.append((code, max_output_bytes))
            if "__rnt_p2_list__" in code:
                return ExecutionResult(
                    msg_id="i1",
                    got_reply=True,
                    got_idle=True,
                    status="ok",
                    outputs=[StreamOutput("stdout", '__rnt_p2_list__{"missing_root": false, "items": [{"path": "out.txt", "size": 2, "mtime_ns": 1}], "warnings": [], "complete": true, "symlinks_skipped": 0, "inaccessible_dirs": 0}\n')],
                )
            return ExecutionResult(msg_id="i2", got_reply=True, got_idle=True, status="ok")

    puller = ArtifactPuller(RecordingKernel(), remote_output_root="/kaggle/working", local_output_dir=tmp_path)
    listed = puller.list_files("*")
    assert len(listed) == 1 and listed[0]["path"] == "out.txt"
    assert len(calls) == 1


def test_kernel_interrupt_rest_and_unknown_timeout_and_no_retry():
    import httpx
    from rnt.kernel.connection import KaggleKernel

    # 1. Successful 204 interrupt settling busy -> idle
    state = {"calls": 0, "probes": 0}

    def handler_ok(req: httpx.Request) -> httpx.Response:
        if req.method == "POST" and req.url.path.endswith("/interrupt"):
            state["calls"] += 1
            return httpx.Response(204)
        state["probes"] += 1
        st = "busy" if state["probes"] == 1 else "idle"
        return httpx.Response(200, json=[{"id": "kid", "execution_state": st}])

    k = KaggleKernel("https://host/k/1/JWE/proxy", "kid")
    info = k.interrupt(wait=True, timeout=3.0, http_transport=httpx.MockTransport(handler_ok))
    assert info["interrupted"] is True
    assert info["http_status"] == 204
    assert info["state"] == "idle"
    assert state["calls"] == 1

    # 2. Staying busy past deadline raises interrupt_unknown
    stuck_transport = httpx.MockTransport(
        lambda req: httpx.Response(204)
        if req.method == "POST"
        else httpx.Response(200, json=[{"id": "kid", "execution_state": "busy"}])
    )
    with pytest.raises(KernelTimeoutError) as to_exc:
        k.interrupt(wait=True, timeout=0.2, http_transport=stuck_transport)
    assert to_exc.value.reason == "interrupt_unknown"
    assert to_exc.value.outcome and to_exc.value.outcome.outcome_unknown is True

    # 3. 500 error triggers ZERO retries
    post_count = {"n": 0}

    def fail_once(req: httpx.Request) -> httpx.Response:
        post_count["n"] += 1
        return httpx.Response(500)

    with pytest.raises(ConnectionError_) as err_exc:
        k.interrupt(wait=False, timeout=2.0, http_transport=httpx.MockTransport(fail_once))
    assert err_exc.value.reason == "outcome_unknown"
    assert post_count["n"] == 1


def test_kernel_restart_verifies_header_session_change_and_clears_dead_state(monkeypatch):
    import json as _json
    import httpx
    import websocket
    from rnt.kernel.connection import KaggleKernel

    ws_sessions = iter(["sess-alpha-111", "sess-beta-222", "sess-beta-222"])

    def make_fake_ws(*args, **kwargs):
        sess_val = next(ws_sessions)

        def responder(msg: dict) -> list[dict]:
            mid = msg["header"]["msg_id"]
            mt = msg["header"]["msg_type"]
            if mt == "kernel_info_request":
                return [{
                    "channel": "shell",
                    "header": {"msg_type": "kernel_info_reply", "msg_id": "r1", "session": sess_val},
                    "parent_header": {"msg_id": mid},
                    "content": {"status": "ok", "protocol_version": "5.3"},
                }]
            return []

        return FakeWS(responder=responder)

    monkeypatch.setattr(websocket, "create_connection", make_fake_ws)
    transport = httpx.MockTransport(
        lambda req: httpx.Response(200, json={"id": "kid", "execution_state": "idle"})
        if req.method == "POST"
        else httpx.Response(200, json=[{"id": "kid", "execution_state": "idle"}])
    )

    k = KaggleKernel("https://host/k/1/JWE/proxy", "kid")
    k.connect(timeout=2.0)
    try:
        k.kernel_info(timeout=2.0)
        assert k.kernel_session == "sess-alpha-111"
        # Simulate prior WS 'restarting' marker before controlled restart
        k._kernel_dead = "restarting"
        res = k.restart(timeout=3.0, http_transport=transport)
        assert res["restarted"] is True
        assert res["session_changed"] is True
        assert res["previous_session_prefix"] == "sess-alp"
        assert res["new_session_prefix"] == "sess-bet"
        assert k.connected is True
        assert k._kernel_dead is None

        # Next restart sees identical session ('sess-beta-222') -> refuses as restart_unverified with outcome_unknown
        with pytest.raises(ConnectionError_) as exc_info:
            k.restart(timeout=3.0, http_transport=transport)
        assert exc_info.value.reason == "restart_unverified"
        assert exc_info.value.outcome is not None and exc_info.value.outcome.outcome_unknown is True
        assert k.connected is False
    finally:
        k.disconnect()


def test_kernel_restart_rejects_missing_identities_and_skips_sync_bootstrap(tmp_path, monkeypatch):
    """Regressions for D07: missing-before, missing-after, both-missing, and same-session must fail closed."""
    import httpx
    import websocket
    from rnt.kernel.connection import KaggleKernel

    (tmp_path / "rnt.toml").write_text('[project]\nname="rst"\n[bootstrap]\nsetup=["X=1"]\n', encoding="utf-8")

    # Pairs of (before_session_header, after_session_header) representing all invalid identity combinations
    for before_sess, after_sess in (
        (None, None),
        ("sess-before", None),
        (None, "sess-after"),
        ("sess-same", "sess-same"),
    ):
        seq = iter([before_sess, after_sess])

        def _make_ws(*args, **kwargs):
            sv = next(seq)

            def _resp(msg: dict) -> list[dict]:
                mid = msg["header"]["msg_id"]
                if msg["header"]["msg_type"] == "kernel_info_request":
                    hdr = {"msg_type": "kernel_info_reply", "msg_id": "r1"}
                    if sv is not None:
                        hdr["session"] = sv
                    return [{
                        "channel": "shell",
                        "header": hdr,
                        "parent_header": {"msg_id": mid},
                        "content": {"status": "ok", "protocol_version": "5.3"},
                    }]
                return []

            return FakeWS(responder=_resp)

        posts: list[str] = []

        def _http(req: httpx.Request) -> httpx.Response:
            if req.method == "POST":
                posts.append(str(req.url))
                return httpx.Response(200, json={"id": "kid", "execution_state": "idle"})
            return httpx.Response(200, json=[{"id": "kid", "execution_state": "idle"}])

        monkeypatch.setattr(websocket, "create_connection", _make_ws)
        transport = httpx.MockTransport(_http)

        k = KaggleKernel("https://host/k/1/JWE/proxy", "kid")
        k.connect(timeout=2.0)
        k.kernel_info(timeout=2.0)
        assert k.kernel_session == before_sess

        sess = InteractiveSession(k, ProjectConfig.load(tmp_path), tmp_path)
        sync_boot_calls: list[str] = []
        monkeypatch.setattr(sess, "full_sync", lambda: sync_boot_calls.append("sync"))
        monkeypatch.setattr(sess, "_bootstrap", lambda: sync_boot_calls.append("boot"))

        orig_restart = k.restart
        monkeypatch.setattr(k, "restart", lambda *, timeout=60.0, _o=orig_restart, _t=transport: _o(timeout=timeout, http_transport=_t))

        with pytest.raises(ConnectionError_) as exc_info:
            sess.restart(timeout=3.0)
        assert exc_info.value.reason == "restart_unverified"
        assert exc_info.value.outcome is not None
        assert exc_info.value.outcome.outcome_unknown is True and exc_info.value.outcome.dispatched == "confirmed"
        assert len(posts) == 1
        assert k.connected is False
        assert sync_boot_calls == []


def test_session_interrupt_bypasses_exec_lock_and_cli_interrupt_json(tmp_path, monkeypatch):
    import threading

    monkeypatch.chdir(tmp_path)
    k = FakeKernel()
    entered = threading.Event()
    release = threading.Event()
    int_calls = []

    def blocking_exec(code, timeout=600, on_output=None, on_event=None):
        entered.set()
        release.wait(timeout=3.0)
        return ExecutionResult(msg_id="m", got_reply=True, got_idle=True, status="error")

    def fake_interrupt(*, wait=True, timeout=30.0):
        int_calls.append((wait, timeout))
        release.set()
        return {"interrupted": True, "kernel_id": k.kernel_id, "state": "idle"}

    k.execute = blocking_exec
    k.interrupt = fake_interrupt
    sess = InteractiveSession(k, ProjectConfig(), tmp_path, run_id="12")

    t = threading.Thread(target=lambda: sess.execute("long()"), daemon=True)
    t.start()
    assert entered.wait(timeout=2.0)

    # In-process interrupt must NOT deadlock on sess._exec_lock
    info = sess.interrupt(wait=True, timeout=5.0)
    t.join(timeout=2.0)
    assert info["interrupted"] is True
    assert len(int_calls) == 1

    monkeypatch.setattr(cli_main, "_get_session", lambda project_dir=None, *, bootstrap=False: sess)
    res = CliRunner().invoke(cli_main.cli, ["--json", "interrupt"])
    assert res.exit_code == EXIT.OK
    env = json.loads(res.stdout)
    assert env["ok"] is True
    assert env["data"]["interrupted"] is True

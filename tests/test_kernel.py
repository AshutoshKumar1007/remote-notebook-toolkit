"""Kernel hardening: §5.2 single-reader demux + §5.1 failure classification,
plus the retained Issue 7 / Issue 14 behaviour."""

from __future__ import annotations

import threading

import pytest

from rnt.kernel.connection import ConnState, KaggleKernel, is_kernel_dead_status
from rnt.kernel.execution import (
    ErrorOutput,
    ExecState,
    ExecutionCollector,
    ExecutionResult,
    KernelConnectionLost,
    KernelDiedError,
    is_cuda_oom,
)
from tests.conftest import FakeWS, reply_frame, status_frame, stream_frame


def _live_kernel(responder=None, frames=None) -> KaggleKernel:
    k = KaggleKernel("https://host/k/1/JWE/proxy", "kid")
    k._ws = FakeWS(frames=frames, responder=responder)
    k._conn_state = ConnState.CONNECTED
    k._stop.clear()
    k._start_reader()
    return k


def _ok_responder(payload):
    mid = payload["header"]["msg_id"]
    return [stream_frame("hi\n", mid), reply_frame(mid), status_frame("idle", mid)]


# ── §5.1 classification helpers (pure) ────────────────────────
@pytest.mark.parametrize("state", ["dead", "restarting", "autorestarting"])
def test_is_kernel_dead_status_true(state):
    assert is_kernel_dead_status(status_frame(state)) == state


@pytest.mark.parametrize("state", ["idle", "busy", "starting"])
def test_is_kernel_dead_status_false(state):
    assert is_kernel_dead_status(status_frame(state)) is None


def test_is_cuda_oom_distinguishes_recoverable_from_death():
    oom = ExecutionResult(msg_id="x")
    oom.outputs.append(ErrorOutput("OutOfMemoryError",
                                   "CUDA out of memory. Tried to allocate 2GB", []))
    oom.status = "error"
    assert is_cuda_oom(oom) is True          # normal exception, kernel alive
    normal = ExecutionResult(msg_id="y")
    normal.outputs.append(ErrorOutput("ValueError", "bad input", []))
    normal.status = "error"
    assert is_cuda_oom(normal) is False


# ── normal execution over the reader thread ───────────────────
def test_execute_completes_via_reader():
    k = _live_kernel(responder=_ok_responder)
    try:
        res = k.execute("print('hi')", timeout=3)
        assert res.success and res.stdout == "hi\n"
        assert k.exec_state == ExecState.IDLE
    finally:
        k.disconnect()


def test_cell_exception_returns_result_not_raise():
    # A Python exception in the cell is data, not a transport failure.
    def responder(payload):
        mid = payload["header"]["msg_id"]
        return [
            {"channel": "iopub", "header": {"msg_type": "error"}, "parent_header": {"msg_id": mid},
             "content": {"ename": "ValueError", "evalue": "boom", "traceback": ["..."]}},
            reply_frame(mid, status="error"),
            status_frame("idle", mid),
        ]
    k = _live_kernel(responder=responder)
    try:
        res = k.execute("raise ValueError('boom')", timeout=3)
        assert res.success is False and res.error.ename == "ValueError"
    finally:
        k.disconnect()


# ── §5.1 Issue 14: kernel death aborts the in-flight request ──
def test_execute_raises_kerneldied_on_inflight_dead_broadcast():
    # 'dead' status carries no linked parent_id, yet must abort the waiter fast.
    def responder(payload):
        return [status_frame("dead", parent=None)]
    k = _live_kernel(responder=responder)
    try:
        with pytest.raises(KernelDiedError):
            k.execute("train()", timeout=3)
        assert k.exec_state == ExecState.ERRORED
    finally:
        k.disconnect()


def test_known_dead_kernel_fails_fast_without_sending():
    k = _live_kernel()
    try:
        k._kernel_dead = "dead"
        with pytest.raises(KernelDiedError):
            k.execute("x", timeout=3)
    finally:
        k.disconnect()


# ── §5.1: connection loss classified distinctly ──────────────
def test_execute_raises_connectionlost_when_socket_drops():
    ws = FakeWS()
    ws.responder = lambda payload: (ws.fail_closed() or [])
    k = KaggleKernel("https://host/k/1/JWE/proxy", "kid")
    k._ws = ws
    k._conn_state = ConnState.CONNECTED
    k._start_reader()
    try:
        with pytest.raises(KernelConnectionLost):
            k.execute("x", timeout=3)
    finally:
        k.disconnect()


# ── §5.2: concurrent requests don't race frames ──────────────
def test_concurrent_executes_do_not_cross_talk():
    def responder(payload):
        mid = payload["header"]["msg_id"]
        code = payload["content"]["code"]
        return [stream_frame(f"{code}\n", mid), reply_frame(mid), status_frame("idle", mid)]

    k = _live_kernel(responder=responder)
    results: dict[str, str] = {}

    def run(tag):
        res = k.execute(tag, timeout=5)
        results[tag] = res.stdout

    try:
        threads = [threading.Thread(target=run, args=(f"job{i}",)) for i in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=6)
        assert results == {f"job{i}": f"job{i}\n" for i in range(5)}
    finally:
        k.disconnect()


# ── Issue 7: frames for other requests are routed, not dropped ─
def test_dispatch_routes_to_registered_collector():
    k = KaggleKernel("https://host/k/1/JWE/proxy", "kid")
    other = ExecutionCollector("other-id")
    k._collectors["other-id"] = other
    k._dispatch_to_collectors(stream_frame("chunk", "other-id"))
    assert other.result.stdout == "chunk"


# ── Stage 3 Phase 1: Baseline Fault Reproductions ─────────────
def test_timeout_unregisters_collector_and_resets_idle_or_unknown():
    k = _live_kernel(responder=lambda p: [])
    try:
        with pytest.raises(TimeoutError):
            k.execute("long()", timeout=0.05)
        assert not k._collectors
        assert k.exec_state != ExecState.RUNNING
    finally:
        k.disconnect()


def test_keyboard_interrupt_in_wait_always_unregisters_collector():
    k = _live_kernel(responder=lambda p: [])
    orig_wait = threading.Event.wait
    orig_cond_wait = threading.Condition.wait

    def interrupt_wait(self, timeout=None):
        raise KeyboardInterrupt("user cancelled")

    threading.Condition.wait = interrupt_wait  # type: ignore[method-assign]
    threading.Event.wait = interrupt_wait  # type: ignore[method-assign]
    try:
        with pytest.raises(KeyboardInterrupt):
            k.execute("sleep(99)", timeout=5)
        assert not k._collectors
        assert k.exec_state != ExecState.RUNNING
    finally:
        threading.Condition.wait = orig_cond_wait  # type: ignore[method-assign]
        threading.Event.wait = orig_wait  # type: ignore[method-assign]
        k.disconnect()


def test_disconnect_while_waiting_wakes_caller_immediately():
    import time

    ws = FakeWS()
    k = KaggleKernel("https://host/k/1/JWE/proxy", "kid")
    k._ws = ws
    k._conn_state = ConnState.CONNECTED
    k._stop.clear()
    k._start_reader()

    def close_soon():
        time.sleep(0.05)
        k.disconnect()

    t = threading.Thread(target=close_soon, daemon=True)
    t.start()
    t0 = time.monotonic()
    with pytest.raises(KernelConnectionLost):
        k.execute("slow()", timeout=5.0)
    elapsed = time.monotonic() - t0
    t.join(timeout=1.0)
    assert elapsed < 1.0


def test_collector_rejects_wrong_channel_and_missing_reply_status():
    col = ExecutionCollector("m1")
    col.handle_message(reply_frame("m1", status=None, channel="shell"))
    col.handle_message(status_frame("idle", "m1", channel="stdin"))
    assert col.result.complete is False

    # Missing/empty channel must ALSO be rejected symmetrically on collector & reader!
    no_ch_reply = reply_frame("m1b", status="ok", channel="shell")
    del no_ch_reply["channel"]
    no_ch_idle = status_frame("idle", "m1b", channel="iopub")
    del no_ch_idle["channel"]
    col_miss = ExecutionCollector("m1b")
    col_miss.handle_message(no_ch_reply)
    col_miss.handle_message(no_ch_idle)
    assert col_miss.result.complete is False and col_miss.result.got_reply is False and col_miss.result.got_idle is False

    col2 = ExecutionCollector("m2")
    col2.handle_message(reply_frame("m2", status="bogus", channel="shell"))
    col2.handle_message(status_frame("idle", "m2", channel="iopub"))
    assert col2.result.complete is False


def test_reader_rejects_missing_channel_completion_and_observes_valid_error():
    """Regression for D06: unchanneled ok/idle frames must never forge success over channeled error."""
    def _responder(req: dict) -> list[dict]:
        mid = req["header"]["msg_id"]
        bad_reply = {
            "header": {"msg_type": "execute_reply", "session": "s-forged"},
            "parent_header": {"msg_id": mid},
            "content": {"status": "ok", "execution_count": 1},
        }
        bad_idle = {
            "header": {"msg_type": "status", "session": "s-forged"},
            "parent_header": {"msg_id": mid},
            "content": {"execution_state": "idle"},
        }
        good_reply = {
            "channel": "shell",
            "header": {"msg_type": "execute_reply", "session": "s-real"},
            "parent_header": {"msg_id": mid},
            "content": {"status": "error", "execution_count": 1, "ename": "RuntimeError", "evalue": "boom"},
        }
        good_idle = {
            "channel": "iopub",
            "header": {"msg_type": "status", "session": "s-real"},
            "parent_header": {"msg_id": mid},
            "content": {"execution_state": "idle"},
        }
        return [bad_reply, bad_idle, good_reply, good_idle]

    ws = FakeWS(responder=_responder)
    k = KaggleKernel("https://host/k/1/JWE/proxy", "kid")
    k._ws = ws
    k._conn_state = ConnState.CONNECTED
    k._stop.clear()
    k._start_reader()
    try:
        res = k.execute("probe()", timeout=2.0)
        assert res.complete is True
        assert res.status == "error" and res.success is False
        assert res.error is not None and res.error.ename == "RuntimeError"
        assert k.kernel_session == "s-real"

        # Missing channel on status=dead or kernel_info_reply must ALSO be rejected
        from rnt.kernel.connection import is_kernel_dead_status, _InfoCollector

        assert is_kernel_dead_status({"header": {"msg_type": "status"}, "content": {"execution_state": "dead"}}) is None
        assert is_kernel_dead_status({"channel": "iopub", "header": {"msg_type": "status"}, "content": {"execution_state": "dead"}}) == "dead"

        ic = _InfoCollector("info1")
        ic.feed({"header": {"msg_type": "kernel_info_reply", "session": "bad"}, "parent_header": {"msg_id": "info1"}, "content": {"status": "ok"}})
        assert ic.content is None and ic.kernel_session is None
        ic.feed({"channel": "shell", "header": {"msg_type": "kernel_info_reply", "session": "good"}, "parent_header": {"msg_id": "info1"}, "content": {"status": "ok"}})
        assert ic.content == {"status": "ok"} and ic.kernel_session == "good"
    finally:
        k.disconnect()


def test_reader_survives_non_dict_json_frame():
    ws = FakeWS(responder=lambda p: [])
    k = KaggleKernel("https://host/k/1/JWE/proxy", "kid")
    k._ws = ws
    k._conn_state = ConnState.CONNECTED
    k._stop.clear()
    k._start_reader()
    try:
        # Push a non-dict JSON frame followed by valid completion frames on next execute
        ws._q.put("[1, 2, 3]")
        ws.responder = _ok_responder
        res = k.execute("print('hi')", timeout=2.0)
        assert res.success and res.stdout == "hi\n"
    finally:
        k.disconnect()


def test_silent_execute_request_forces_store_history_false():
    import json as _json
    from rnt.kernel.messages import MessageBuilder

    _, raw = MessageBuilder().execute_request("secret()", silent=True, store_history=True)
    msg = _json.loads(raw)
    assert msg["content"]["silent"] is True
    assert msg["content"]["store_history"] is False


def test_reply_and_idle_in_either_order():
    from rnt.kernel.execution import ExecutionCollector

    for order in ("reply_first", "idle_first"):
        col = ExecutionCollector("m-ord")
        if order == "reply_first":
            col.handle_message(reply_frame("m-ord", status="ok", channel="shell"))
            assert col.result.complete is False
            col.handle_message(status_frame("idle", "m-ord", channel="iopub"))
        else:
            col.handle_message(status_frame("idle", "m-ord", channel="iopub"))
            assert col.result.complete is False
            col.handle_message(reply_frame("m-ord", status="ok", channel="shell"))
        assert col.result.complete is True
        assert col.result.success is True


def test_output_budget_cap_truncates_and_coalesces():
    from rnt.kernel.execution import ExecutionCollector, StreamOutput

    col = ExecutionCollector("m-cap", max_bytes=1024, max_events=16)
    col.handle_message(stream_frame("a" * 500, "m-cap", channel="iopub"))
    col.handle_message(stream_frame("b" * 500, "m-cap", channel="iopub"))
    col.handle_message(stream_frame("c" * 200, "m-cap", channel="iopub"))
    col.handle_message(stream_frame("overflow", "m-cap", channel="iopub"))
    col.handle_message(reply_frame("m-cap", channel="shell"))
    col.handle_message(status_frame("idle", "m-cap", channel="iopub"))

    res = col.result
    assert res.success is True
    assert res.truncated is True
    assert res.dropped_bytes > 0
    assert res.retained_bytes <= 1024
    # Consecutive stdout frames coalesce into a single StreamOutput record
    assert len(res.outputs) == 1 and isinstance(res.outputs[0], StreamOutput)
    assert res.stdout.startswith("a" * 500 + "b" * 500 + "c" * 24)


def test_delivery_error_preserves_completed_result_and_reader_stays_alive():
    from rnt.kernel.execution import DeliveryError

    ws = FakeWS(responder=_ok_responder)
    k = KaggleKernel("https://host/k/1/JWE/proxy", "kid")
    k._ws = ws
    k._conn_state = ConnState.CONNECTED
    k._stop.clear()
    k._start_reader()
    try:
        def failing_cb(name, text):
            raise RuntimeError("boom in callback")

        with pytest.raises(DeliveryError) as exc_info:
            k.execute("print('hi')", timeout=2.0, on_output=failing_cb)
        assert exc_info.value.result.success is True
        assert exc_info.value.result.stdout == "hi\n"

        # Subsequent execute on the same connection still works cleanly
        res2 = k.execute("print('hi')", timeout=2.0)
        assert res2.success and res2.stdout == "hi\n"
    finally:
        k.disconnect()


def test_disconnect_before_send_barrier_and_clean_log(caplog):
    import json as _json
    import logging
    import threading

    send_entered = threading.Event()
    allow_send = threading.Event()

    class BarrierWS(FakeWS):
        def send(self, payload):
            send_entered.set()
            allow_send.wait(timeout=2.0)
            super().send(payload)

    ws = BarrierWS(responder=lambda p: [])
    k = KaggleKernel("https://host/k/1/JWE/proxy", "kid")
    k._ws = ws
    k._conn_state = ConnState.CONNECTED
    k._stop.clear()
    k._start_reader()

    exc_holder = []

    def runner():
        try:
            k.execute("work()", timeout=3.0)
        except Exception as e:
            exc_holder.append(e)

    with caplog.at_level(logging.WARNING, logger="rnt.kernel.connection"):
        t = threading.Thread(target=runner, daemon=True)
        t.start()
        assert send_entered.wait(timeout=2.0)
        k.disconnect()
        allow_send.set()
        t.join(timeout=2.0)

    assert not t.is_alive()
    assert len(exc_holder) == 1 and isinstance(exc_holder[0], KernelConnectionLost)
    # Intentional disconnect must NEVER emit false 'connection lost' warnings
    assert not any("lost" in r.message.lower() for r in caplog.records)


def test_ws_bad_status_fast_fail_and_http_redirect_rejected(monkeypatch):
    import httpx
    import websocket
    from rnt.kernel.connection import ConnectionError_

    calls = {"ws": 0}

    def bad_ws(*args, **kwargs):
        calls["ws"] += 1
        raise websocket.WebSocketBadStatusException("Denied", 401)

    monkeypatch.setattr(websocket, "create_connection", bad_ws)
    k = KaggleKernel("https://host/k/1/JWE/proxy", "kid")
    with pytest.raises(ConnectionError_) as exc_info:
        k.connect(timeout=5.0)
    assert exc_info.value.reason == "proxy_unauthorized"
    assert calls["ws"] == 1  # Zero blind retries on 401

    redirect_transport = httpx.MockTransport(
        lambda req: httpx.Response(302, headers={"Location": "https://evil.example/"})
    )
    with pytest.raises(ConnectionError_) as redir_exc:
        KaggleKernel.probe_kernels("https://host/k/1/JWE/proxy", http_transport=redirect_transport)
    assert redir_exc.value.reason == "unexpected_redirect"


def test_health_uses_proxy_rest_without_shell_exec():
    import httpx

    ws = FakeWS(responder=lambda p: [])
    k = KaggleKernel("https://host/k/1/JWE/proxy", "kid")
    k._ws = ws
    k._conn_state = ConnState.CONNECTED
    k._stop.clear()
    k._start_reader()
    try:
        transport = httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                json=[{"id": "kid", "execution_state": "busy", "last_activity": "2026-01-01T00:00:00Z"}],
            )
        )
        info = k.health(http_transport=transport)
        assert info["connected"] is True
        assert info["remote_state"] == "busy"
        assert ws.sent == []  # Zero shell execution!
    finally:
        k.disconnect()

"""Exercise RNT HTTP and WebSocket code against a disposable local kernel.

Requires websockets 15, ipykernel and jupyter_client. Only accepts this process's
one connection on a random loopback port with a private path. No Kaggle access.
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from secrets import token_hex
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter

from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve

from rnt.config import ProjectConfig
from rnt.kernel.connection import KaggleKernel
from rnt.session import InteractiveSession
from rnt.sync import KernelBusyError, StaleModuleError
from tools.smoke_local_kernel import run_kernel


def exercise(client, base):
    prefix = "/" + token_hex(32) + "/proxy"
    busy = Event()
    started = Event()
    release = base / "release"
    requests = []

    def route(connection, request):
        if request.path == prefix + "/api/kernels":
            return connection.respond(200, json.dumps([{
                "id": "local", "execution_state": "busy" if busy.is_set() else "idle"
            }]))
        if request.path != prefix + "/api/kernels/local/channels":
            return connection.respond(404, "unknown")

    def bridge(ws):
        try:
            for raw in ws:
                req = json.loads(raw)
                assert req["channel"] == "shell" and req["header"]["msg_type"] == "execute_request"
                args = req["content"]
                requests.append((args["store_history"], len(raw)))

                def send(kind, content):
                    ws.send(json.dumps(dict(header={"msg_type": kind}, parent_header=req["header"],
                                            content=content, channel="shell" if kind=="execute_reply" else "iopub")))

                def forward(msg):
                    if msg["msg_type"] in {"stream", "error", "display_data", "execute_result"}:
                        send(msg["msg_type"], msg["content"])

                busy.set()
                if "wait_for_release" in args["code"]:
                    started.set()
                send("status", {"execution_state": "busy"})
                try:
                    reply = client.execute_interactive(args["code"], output_hook=forward, timeout=40,
                        silent=args["silent"], store_history=args["store_history"], allow_stdin=False)
                    send("execute_reply", reply["content"])
                finally:
                    busy.clear()
                send("status", {"execution_state": "idle"})
        except ConnectionClosed:
            pass

    with serve(bridge, "127.0.0.1", 0, process_request=route, max_size=4*1024*1024) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.socket.getsockname()[1]}{prefix}"
        kernel = KaggleKernel.from_url(url)
        kernel.connect()
        try:
            src, dst = base / "src", base / "remote"
            src.mkdir()
            dst.mkdir()
            (dst / "checkpoint.txt").write_text("keep")
            path = src / "trainer.py"
            path.write_text("def fit(data): return sum(data)+1")
            session = InteractiveSession(kernel, ProjectConfig(remote_root=str(dst)), src)
            output = []
            kernel.on_output = lambda name, text: output.append(text)
            times = {}

            def timed(name, fn):
                start = perf_counter()
                count = len(requests)
                result = fn()
                times[name] = [round((perf_counter()-start)*1000, 1), len(requests)-count]
                return result

            timed("first", session.publish)
            timed("unchanged", session.publish)
            assert not output and not any(h for h, _ in requests)
            result = session.execute("import trainer; prepared=[1,2,3]; before=id(prepared); print(trainer.fit(prepared))")
            assert result.stdout.strip() == "7"
            path.write_text("def fit(data): return sum(data)+2")
            timed("one_edit", session.publish)
            try:
                session.execute_synced("raise AssertionError('stale run')")
            except StaleModuleError:
                pass
            else:
                raise AssertionError("expected stale block")
            _, result = timed("reload_run", lambda: session.execute_synced(
                "assert before==id(prepared); print(fit(prepared))",
                call_target="trainer:fit", reload_modules=["trainer"]))
            assert result.stdout.strip() == "8", result
            payload = os.urandom(1250000)
            (src / "data.bin").write_bytes(payload)
            res = timed("chunked", session.publish)
            assert res.publication.chunked and (dst / "data.bin").read_bytes() == payload
            done = []
            cell = f"""# wait_for_release
import pathlib, time
deadline=time.monotonic()+20
while not pathlib.Path({str(release)!r}).exists() and time.monotonic()<deadline:
    time.sleep(.03)
print('finished')"""
            worker = Thread(target=lambda: done.append(session.execute(cell, timeout=30)))
            worker.start()
            try:
                assert started.wait(5)
                count = len(requests)
                status = timed("busy_status", session.sync_status)
                assert status.execution_state == "busy"
                try:
                    session.publish()
                except KernelBusyError:
                    pass
                else:
                    raise AssertionError("publication accepted while busy")
                assert len(requests) == count and worker.is_alive()
            finally:
                release.touch()
                worker.join(30)
            assert done[0].stdout.strip() == "finished"
            assert (dst / "checkpoint.txt").read_text() == "keep"
            assert not kernel._collectors
            assert "__rnt_" not in "".join(output)
            return times
        finally:
            kernel.disconnect()
            server.shutdown()
            thread.join(5)


def stress_wire_bridge() -> dict[str, int | float]:
    """Phase 4 stress qualification: 100 lifecycles, 1,000 interleaved requests, redirects & ambiguity."""
    import base64
    import hashlib
    import socket as _sock
    import struct as _struct
    import threading
    import time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import httpx
    from rnt.kernel.connection import ConnectionError_, KaggleKernel

    _WS_MAGIC = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

    def _recv_exact(conn: _sock.socket, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = conn.recv(n - len(buf))
            if not chunk:
                raise EOFError("socket closed")
            buf.extend(chunk)
        return bytes(buf)

    def _recv_ws_frame(conn: _sock.socket) -> tuple[int, bytes]:
        b1, b2 = _recv_exact(conn, 2)
        opcode = b1 & 0x0F
        masked = bool(b2 & 0x80)
        length = b2 & 0x7F
        if length == 126:
            length = _struct.unpack("!H", _recv_exact(conn, 2))[0]
        elif length == 127:
            length = _struct.unpack("!Q", _recv_exact(conn, 8))[0]
        mask = _recv_exact(conn, 4) if masked else b""
        data = _recv_exact(conn, length) if length else b""
        if masked:
            data = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
        return opcode, data

    def _send_ws_text(conn: _sock.socket, text: str) -> None:
        raw = text.encode("utf-8")
        header = bytearray([0x81])
        if len(raw) < 126:
            header.append(len(raw))
        elif len(raw) < 65536:
            header.append(126)
            header.extend(_struct.pack("!H", len(raw)))
        else:
            header.append(127)
            header.extend(_struct.pack("!Q", len(raw)))
        conn.sendall(bytes(header) + raw)

    # Start lightweight RFC6455 echo/kernel mock + HTTP probe server
    srv = _sock.socket(_sock.AF_INET, _sock.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(64)
    srv.settimeout(0.2)
    ws_port = srv.getsockname()[1]
    stop_srv = threading.Event()
    conns: list[_sock.socket] = []

    def _handle_client(conn: _sock.socket) -> None:
        send_lock = threading.Lock()
        try:
            conn.settimeout(5.0)
            req = bytearray()
            while b"\r\n\r\n" not in req:
                chunk = conn.recv(4096)
                if not chunk:
                    return
                req.extend(chunk)
            headers = req.decode("latin1")
            key = ""
            for line in headers.splitlines():
                if line.lower().startswith("sec-websocket-key:"):
                    key = line.split(":", 1)[1].strip()
            accept = base64.b64encode(hashlib.sha1((key + _WS_MAGIC).encode("ascii")).digest()).decode("ascii")
            conn.sendall(
                f"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n".encode("ascii")
            )
            with send_lock:
                _send_ws_text(conn, "[1, 2, 3]")
            while not stop_srv.is_set():
                try:
                    op, data = _recv_ws_frame(conn)
                except (_sock.timeout, TimeoutError):
                    continue
                if op == 8:
                    break
                if op == 1:
                    msg = json.loads(data.decode("utf-8"))
                    if msg.get("header", {}).get("msg_type") == "execute_request":
                        pid = msg["header"]["msg_id"]
                        code = msg["content"]["code"]
                        with send_lock:
                            _send_ws_text(conn, json.dumps({
                                "channel": "iopub",
                                "header": {"msg_type": "stream", "msg_id": pid + "s", "session": "s-stress"},
                                "parent_header": {"msg_id": pid},
                                "content": {"name": "stdout", "text": code + "\n"},
                            }))
                            _send_ws_text(conn, json.dumps({
                                "channel": "shell",
                                "header": {"msg_type": "execute_reply", "msg_id": pid + "r", "session": "s-stress"},
                                "parent_header": {"msg_id": pid},
                                "content": {"status": "ok", "execution_count": 1},
                            }))
                            _send_ws_text(conn, json.dumps({
                                "channel": "iopub",
                                "header": {"msg_type": "status", "msg_id": pid + "i", "session": "s-stress"},
                                "parent_header": {"msg_id": pid},
                                "content": {"execution_state": "idle"},
                            }))
        except Exception:
            pass
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def _accept_loop() -> None:
        while not stop_srv.is_set():
            try:
                c, _ = srv.accept()
            except (_sock.timeout, OSError):
                continue
            t = threading.Thread(target=_handle_client, args=(c,), daemon=True)
            t.start()
            conns.append(c)

    acc = threading.Thread(target=_accept_loop, daemon=True)
    acc.start()

    proxy_url = f"http://127.0.0.1:{ws_port}/proxy"
    t0 = time.monotonic()
    try:
        # 1. 100 connect/disconnect cycles -> zero leaked reader threads
        before_readers = sum(1 for th in threading.enumerate() if th.name.startswith("rnt-ws-reader-"))
        for _ in range(100):
            k = KaggleKernel(proxy_url, "kid-stress")
            k.connect(timeout=5.0)
            k.disconnect()
        after_readers = sum(1 for th in threading.enumerate() if th.name.startswith("rnt-ws-reader-"))
        assert after_readers == before_readers, f"Leaked readers: {after_readers - before_readers}"

        # 2. 1,000 interleaved requests over a single live loopback WebSocket
        k = KaggleKernel(proxy_url, "kid-stress")
        k.connect(timeout=5.0)
        try:
            results: dict[int, str] = {}
            res_lock = threading.Lock()
            errors: list[Exception] = []

            def _worker(start_idx: int, step: int) -> None:
                for i in range(start_idx, 1000, step):
                    try:
                        r = k.execute(f"tag_{i}", timeout=10.0)
                        with res_lock:
                            results[i] = r.stdout.strip()
                    except Exception as exc:
                        with res_lock:
                            errors.append(exc)

            threads = [Thread(target=_worker, args=(w, 8)) for w in range(8)]
            for th in threads:
                th.start()
            for th in threads:
                th.join(30.0)
            assert not errors, f"Interleaved execution errors: {errors[:3]}"
            assert len(results) == 1000
            for i in range(1000):
                assert results[i] == f"tag_{i}"
        finally:
            k.disconnect()
    finally:
        stop_srv.set()
        srv.close()
        for c in conns:
            try:
                c.close()
            except Exception:
                pass
        acc.join(2.0)

    # 3. Real HTTP 3xx redirect rejection + ambiguous multi-kernel rejection
    class _RestMockHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/redir"):
                self.send_response(302)
                self.send_header("Location", "https://evil.example/")
                self.end_headers()
            else:
                payload = json.dumps([
                    {"id": "k-1", "execution_state": "idle"},
                    {"id": "k-2", "execution_state": "busy"},
                ]).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        def log_message(self, *args):
            pass

    rest_srv = ThreadingHTTPServer(("127.0.0.1", 0), _RestMockHandler)
    rest_port = rest_srv.server_address[1]
    rest_th = Thread(target=rest_srv.serve_forever, daemon=True)
    rest_th.start()
    try:
        try:
            KaggleKernel.from_url(f"http://127.0.0.1:{rest_port}/redir/proxy")
            raise AssertionError("Expected redirect rejection")
        except ConnectionError_ as exc:
            assert exc.reason == "unexpected_redirect"

        try:
            KaggleKernel.from_url(f"http://127.0.0.1:{rest_port}/multi/proxy")
            raise AssertionError("Expected ambiguous_kernels rejection")
        except ConnectionError_ as exc:
            assert exc.reason == "ambiguous_kernels"
    finally:
        rest_srv.shutdown()
        rest_th.join(2.0)

    return {"cycles": 100, "interleaved": 1000, "stress_s": round(time.monotonic() - t0, 3)}


if __name__ == "__main__":
    if os.name == "nt":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    with TemporaryDirectory() as tmp, run_kernel(kernel_name="python3", cwd=tmp,
            env=dict(os.environ, IPYTHONDIR=str(Path(tmp) / "ipython"))) as client:
        measurements = exercise(client, Path(tmp).resolve())
    del client
    import gc
    gc.collect()
    measurements.update(stress_wire_bridge())
    print(json.dumps(measurements))

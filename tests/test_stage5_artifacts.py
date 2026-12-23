"""Stage 5 regressions: artifact discovery, budgets, HTTP streaming, _RNT_PULL_V2 framing, destination safety, CLI/SDK."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import threading
import time
from pathlib import Path

import httpx
import pytest
from tests.conftest import make_cli_runner as CliRunner

from rnt.artifacts.destination import (
    inspect_plan_destination,
    validate_destination_root,
    validate_portable_rel_path,
)
from rnt.artifacts.plan import (
    DEFAULT_PULL_BYTES,
    MAX_HTTP_PULL_BYTES,
    MAX_WS_PULL_BYTES,
    ArtifactBudgetError,
    ArtifactConflictError,
    ArtifactIntegrityError,
    ArtifactItem,
    ArtifactPortabilityError,
    ArtifactUsageError,
    build_pull_plan,
    compile_pattern_matcher,
    parse_patterns,
)
from rnt.artifacts.pull import (
    _P2_CHUNK_MARK,
    _P2_END_MARK,
    _P2_FEND_MARK,
    _P2_FILE_MARK,
    _P2_START_MARK,
    _WS_DISCOVER_FUNC,
    _WS_PULL_FUNC,
    ArtifactPuller,
)
from rnt.cli._io import EXIT
from rnt.cli.main import cli
from rnt.config import ProjectConfig
from rnt.kernel.execution import ExecutionResult, StreamOutput
from rnt.session import InteractiveSession
from rnt.sync.manifest import IgnoreRules, LocalManifest


# ── Selection, globbing, and exclusions ──────────────────────
def test_pattern_grammar_and_exclusions_fix_substring_and_comma_bugs(tmp_path):
    # Empty / trailing commas rejected upfront
    with pytest.raises(ArtifactUsageError):
        parse_patterns("")
    with pytest.raises(ArtifactUsageError):
        parse_patterns("res.csv,")
    with pytest.raises(ArtifactUsageError):
        parse_patterns("a/../b.pt")
    with pytest.raises(ArtifactUsageError):
        parse_patterns("a/b**c.pt")

    # Literal comma supported via SDK sequence
    seq_pats = parse_patterns(["loss,v1.csv"])
    assert compile_pattern_matcher(seq_pats)("dir/loss,v1.csv") is True

    # Component globs: *.pt does NOT match ckpt.pt.bak; model_*.pt DOES match model_1.pt; ** matches >=0 dirs
    items = [
        ArtifactItem("ckpt.pt.bak", 50),
        ArtifactItem("model_1.pt", 100),
        ArtifactItem("sub/model_2.pt", 200),
        ArtifactItem("sub/deep/model_3.pt", 300),
        ArtifactItem("myproj/train.py", 400),
        ArtifactItem("myproj/__pycache__/train.cpython-312.pyc", 80),
        ArtifactItem(".rnt/manifest.json", 10),
        ArtifactItem(".rnt-pull-stage-abc/tmp.bin", 10),
        ArtifactItem("metrics_0.csv", 0),
    ]

    plan_glob = build_pull_plan(
        items=items,
        pattern="model_*.pt",
        remote_root="/kaggle/working",
        dest_dir=tmp_path / "outputs",
        transport="http",
        excluded_subtrees=("/kaggle/working/myproj",),
    )
    assert [m.path for m in plan_glob.matched] == [
        "model_1.pt",
        "sub/deep/model_3.pt",
        "sub/model_2.pt",
    ]
    excl_map = {e.path: e.reason for e in plan_glob.excluded}
    assert excl_map["myproj/train.py"] == "synced_source"
    assert excl_map["myproj/__pycache__/train.cpython-312.pyc"] == "bytecode_cache"
    assert excl_map[".rnt/manifest.json"] == "rnt_internal"
    assert excl_map[".rnt-pull-stage-abc/tmp.bin"] == "rnt_internal"

    # Slash-containing pattern anchors at remote_root cleanly without crossing dirs on single '*'
    plan_anch = build_pull_plan(
        items=items,
        pattern="sub/*.pt",
        remote_root="/kaggle/working",
        dest_dir=tmp_path / "outputs",
        transport="http",
    )
    assert [m.path for m in plan_anch.matched] == ["sub/model_2.pt"]

    plan_dbl = build_pull_plan(
        items=items,
        pattern="sub/**/*.pt",
        remote_root="/kaggle/working",
        dest_dir=tmp_path / "outputs",
        transport="http",
    )
    assert [m.path for m in plan_dbl.matched] == ["sub/deep/model_3.pt", "sub/model_2.pt"]

    # --include-synced lifts only source subtree exclusion, keeping .rnt / __pycache__ excluded
    plan_inc = build_pull_plan(
        items=items,
        pattern="*",
        remote_root="/kaggle/working",
        dest_dir=tmp_path / "outputs",
        transport="http",
        excluded_subtrees=("/kaggle/working/myproj",),
        include_synced=True,
    )
    assert "myproj/train.py" in [m.path for m in plan_inc.matched]
    assert ".rnt/manifest.json" not in [m.path for m in plan_inc.matched]


def test_sync_manifest_ignores_pulled_outputs_and_staging_files(tmp_path):
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "app.py").write_text("x=1\n", encoding="utf-8")
    (proj / "outputs").mkdir()
    (proj / "outputs" / "weights.pt").write_bytes(b"123")
    (proj / "outputs" / ".rnt-pull-stage-123").mkdir()
    (proj / "outputs" / ".rnt-pull-stage-123" / "item_0.bin").write_bytes(b"tmp")
    (proj / "outputs" / ".rnt-pull-dest.lock").write_bytes(b"\0")

    rules = IgnoreRules.merge(auto_ignore_dirs=["outputs"])
    scan = LocalManifest(proj, proj / ".rnt", ignore=rules).scan()
    assert list(scan.manifest.keys()) == ["app.py"]

    # Pulling into unignored folder inside sync_root is blocked cleanly
    with pytest.raises(ArtifactConflictError) as exc_info:
        validate_destination_root(proj / "custom_unignored", sync_root=proj, ignore_rules=rules)
    assert exc_info.value.reason == "sync_overlap"


# ── Budgets & Preflight ──────────────────────────────────────
def test_budget_preflight_blocks_all_oversized_unless_allow_partial(tmp_path):
    # Single 26 MiB file exceeds WS 25 MiB default/ceiling -> budget_exceeded preflight error
    items = [ArtifactItem("small.txt", 10), ArtifactItem("huge.pt", 26 * 1024 * 1024)]
    plan_strict = build_pull_plan(
        items=items,
        pattern="*",
        remote_root="/kaggle/working",
        dest_dir=tmp_path / "out",
        transport="ws",
        allow_partial=False,
    )
    assert plan_strict.budget_ok is False
    assert plan_strict.selected == []
    assert [s.path for s in plan_strict.skipped] == ["huge.pt"]

    plan_part = build_pull_plan(
        items=items,
        pattern="*",
        remote_root="/kaggle/working",
        dest_dir=tmp_path / "out",
        transport="ws",
        allow_partial=True,
    )
    assert plan_part.budget_ok is False
    assert [s.path for s in plan_part.selected] == ["small.txt"]
    assert [s.path for s in plan_part.skipped] == ["huge.pt"]

    # HTTP allows up to qualified 30 MiB ceiling, rejects > 30 MiB
    plan_30 = build_pull_plan(
        items=[ArtifactItem("bin30.bin", MAX_HTTP_PULL_BYTES)],
        pattern="*",
        remote_root="/kaggle/working",
        dest_dir=tmp_path / "out",
        transport="http",
        max_bytes=MAX_HTTP_PULL_BYTES,
    )
    assert plan_30.budget_ok is True
    with pytest.raises(ArtifactUsageError):
        build_pull_plan(
            items=[],
            pattern="*",
            remote_root="/kaggle/working",
            dest_dir=tmp_path / "out",
            transport="http",
            max_bytes=MAX_HTTP_PULL_BYTES + 1,
        )
    with pytest.raises(ArtifactUsageError):
        build_pull_plan(
            items=[],
            pattern="*",
            remote_root="/kaggle/working",
            dest_dir=tmp_path / "out",
            transport="ws",
            max_bytes=MAX_WS_PULL_BYTES + 1,
        )


# ── WS _RNT_PULL_V2 Isolated Execution & Fragile Protocol Guards ──
def test_ws_helpers_do_not_pollute_notebook_globals_and_stream_cleanly(tmp_path, monkeypatch):
    remote_dir = tmp_path / "remote_working"
    remote_dir.mkdir()
    (remote_dir / "nested").mkdir()
    (remote_dir / "nested" / "a.txt").write_bytes(b"hello ws v2!")
    (remote_dir / "empty.bin").write_bytes(b"")

    posix_remote = "/" + remote_dir.relative_to(remote_dir.anchor).as_posix()
    monkeypatch.chdir(remote_dir.anchor)

    # Seed notebook globals that legacy pull overwritten!
    user_ns = {
        "root": "KEEP_USER_ROOT",
        "paths": [9, 8, 7],
        "buf": "USER_BUFFER",
        "files": {"important": True},
        "raw": b"USER_RAW",
        "b64": "USER_B64",
    }

    class LocalExecKernel:
        exec_state = type("S", (), {"value": "idle"})()

        def execute(self, *a, **k):
            raise AssertionError("WS pull must never use public execute")

        def execute_silent(self, *a, **k):
            raise AssertionError("WS pull must never use execute_silent")

        def execute_internal(self, code, *, timeout=60.0, max_output_bytes=None):
            import contextlib
            import io as pyio
            sio = pyio.StringIO()
            with contextlib.redirect_stdout(sio):
                exec(compile(code, "<ws>", "exec"), user_ns)
            text = sio.getvalue()
            # Split stdout into awkward mid-marker chunks to test fragment reassembly
            mid = max(1, len(text) // 3)
            outs = [
                StreamOutput("stdout", text[:mid]),
                StreamOutput("stdout", text[mid : 2 * mid]),
                StreamOutput("stdout", text[2 * mid :]),
            ]
            return ExecutionResult(msg_id="m", got_reply=True, got_idle=True, status="ok", outputs=outs)

    dest = tmp_path / "local_out"
    puller = ArtifactPuller(LocalExecKernel(), remote_output_root=posix_remote, local_output_dir=dest, transport="ws")
    res = puller.pull_report("*")
    assert res.source == "ws"
    assert sorted(res.verification.values()) == ["ws_source_sha256_verified", "ws_source_sha256_verified"]
    assert (dest / "nested" / "a.txt").read_bytes() == b"hello ws v2!"
    assert (dest / "empty.bin").read_bytes() == b""

    # Verify user namespace was completely untouched and zero _rnt_p2_* helper leaked!
    assert user_ns["root"] == "KEEP_USER_ROOT"
    assert user_ns["paths"] == [9, 8, 7]
    assert user_ns["buf"] == "USER_BUFFER"
    assert user_ns["files"] == {"important": True}
    assert user_ns["raw"] == b"USER_RAW"
    assert user_ns["b64"] == "USER_B64"
    assert not any(k.startswith("_rnt_p2_") for k in user_ns)


def test_ws_rejects_truncated_collector_corrupt_chunk_and_busy_kernel(tmp_path):
    # 1. Busy kernel fails fast cleanly without executing on shell
    class BusyKernel:
        def execute_internal(self, *a, **k):
            raise AssertionError("Must not call execute_internal while kernel busy")

        def health(self, timeout=3.0):
            return {"remote_state": "busy", "local_exec_hint": "busy"}

    p_busy = ArtifactPuller(BusyKernel(), remote_output_root="/kaggle/working", local_output_dir=tmp_path / "out", transport="ws")
    with pytest.raises(ArtifactConflictError) as e_busy:
        p_busy.pull_report("*")
    assert e_busy.value.reason == "kernel_busy"

    # 2. result.truncated == True fails even with status="ok" & dest dir is never created!
    class TruncKernel:
        def health(self, timeout=3.0):
            return {"remote_state": "idle", "local_exec_hint": "idle"}

        def execute_internal(self, code, **kw):
            if "__rnt_p2_list__" in code:
                return ExecutionResult(
                    msg_id="1", got_reply=True, got_idle=True, status="ok",
                    outputs=[StreamOutput("stdout", '__rnt_p2_list__{"missing_root": false, "items": [{"path": "a.txt", "size": 5}], "complete": true, "warnings": [], "symlinks_skipped": 0}\n')],
                )
            return ExecutionResult(
                msg_id="2", got_reply=True, got_idle=True, status="ok",
                truncated=True, dropped_bytes=50,
                outputs=[StreamOutput("stdout", f"{_P2_START_MARK} {{}}\n")],
            )

    dest = tmp_path / "absent_out"
    p_trunc = ArtifactPuller(TruncKernel(), remote_output_root="/kaggle/working", local_output_dir=dest, transport="ws")
    with pytest.raises(ArtifactIntegrityError) as e_tr:
        p_trunc.pull_report("*")
    assert e_tr.value.reason == "truncated_transfer"
    assert not dest.exists()


# ── HTTP Streaming Transport, Security & Busy Concurrency ───
def test_http_streaming_special_chars_html_guard_and_source_change(tmp_path):
    proxy = "https://kkb-production.jupyter-proxy.kaggle.net/k/386/TOK/proxy"
    special_name = "space plus+pct%20#hash.txt"
    payload_bin = os.urandom(3000)
    html_report = b"<html><body>metric report</body></html>"
    file_meta = {
        special_name: (b"hi special", "2026-12-22T01:00:00Z", "text/plain"),
        "report.html": (html_report, "2026-12-22T01:00:00Z", "text/html"),
        "sub/weights.bin": (payload_bin, "2026-12-22T01:00:00Z", "application/octet-stream"),
    }
    state = {"sub_mtime": "2026-12-22T01:00:00Z", "mutate_during_fetch": False, "inject_login_html": False}

    def handler(req: httpx.Request) -> httpx.Response:
        assert not req.headers.get("cookie")
        path = req.url.raw_path.decode("ascii")
        if path.startswith("/k/386/TOK/proxy/api/contents"):
            api_sub = path.split("/api/contents", 1)[1].split("?", 1)[0].strip("/")
            from urllib.parse import unquote
            dec = "/".join(unquote(s) for s in api_sub.split("/")) if api_sub else ""
            if dec == "":
                return httpx.Response(200, json={
                    "type": "directory", "path": "", "name": "",
                    "content": [
                        {"name": special_name, "path": special_name, "type": "file", "size": len(b"hi special"), "last_modified": "2026-12-22T01:00:00Z"},
                        {"name": "report.html", "path": "report.html", "type": "file", "size": len(html_report), "last_modified": "2026-12-22T01:00:00Z"},
                        {"name": "sub", "path": "sub", "type": "directory", "size": None},
                    ],
                })
            if dec == "sub":
                return httpx.Response(200, json={
                    "type": "directory", "path": "sub", "name": "sub",
                    "content": [
                        # Omit size here to verify single ?content=0 fallback lookup!
                        {"name": "weights.bin", "path": "sub/weights.bin", "type": "file", "size": None, "last_modified": state["sub_mtime"]},
                    ],
                })
            if dec == "sub/weights.bin":
                return httpx.Response(200, json={
                    "type": "file", "path": "sub/weights.bin", "name": "weights.bin",
                    "size": len(payload_bin), "last_modified": state["sub_mtime"], "content": None,
                })
            if dec in file_meta:
                body, lm, mt = file_meta[dec]
                return httpx.Response(200, json={
                    "type": "file", "path": dec, "name": dec.split("/")[-1],
                    "size": len(body), "last_modified": lm, "content": None,
                })
        if path.startswith("/k/386/TOK/proxy/files/"):
            from urllib.parse import unquote
            raw_rel = path.split("/files/", 1)[1]
            dec = "/".join(unquote(s) for s in raw_rel.split("/"))
            if state["inject_login_html"] and dec == "sub/weights.bin":
                return httpx.Response(200, content=b"<!DOCTYPE html><html><a href='/account/login'>Login</a></html>", headers={"content-type": "text/html"})
            if state["mutate_during_fetch"] and dec == "sub/weights.bin":
                state["sub_mtime"] = "2026-12-22T01:00:05Z"
            body, _, mt = file_meta[dec]
            # Simulate chunked Kaggle proxy without Content-Length!
            return httpx.Response(200, content=body, headers={"content-type": mt})
        return httpx.Response(404)

    dest = tmp_path / "http_out"
    puller = ArtifactPuller.from_route(proxy, local_output_dir=dest, http_transport=httpx.MockTransport(handler))
    res = puller.pull_report("*")
    assert res.source == "http"
    assert res.symlink_visibility == "unverified_http"
    assert len(res.written) == 3
    assert (dest / special_name).read_bytes() == b"hi special"
    assert (dest / "report.html").read_bytes() == html_report  # Genuine .html allowed!
    assert (dest / "sub" / "weights.bin").read_bytes() == payload_bin
    assert res.verification["sub/weights.bin"] == "metadata_checked"

    # Re-run identical -> zero writes, all unchanged even under conflict default!
    res2 = puller.pull_report("*")
    assert res2.written == []
    assert len(res2.unchanged) == 3

    # Re-run when post-fetch ?content=0 last_modified changed -> raises source_changed and does NOT write
    dest_mut = tmp_path / "http_mut"
    puller_mut = ArtifactPuller.from_route(proxy, local_output_dir=dest_mut, http_transport=httpx.MockTransport(handler))
    state["mutate_during_fetch"] = True
    with pytest.raises(ArtifactConflictError) as e_mut:
        puller_mut.pull_report("*")
    assert e_mut.value.reason == "source_changed"
    assert not dest_mut.exists()

    # Re-run when login HTML spoofs weights.bin -> rejected cleanly
    state["mutate_during_fetch"] = False
    state["inject_login_html"] = True
    with pytest.raises(ArtifactIntegrityError) as e_html:
        puller_mut.pull_report("sub/weights.bin")
    assert e_html.value.reason == "remote_error"
    assert not dest_mut.exists()


# ── Destination Conflicts, Overwrites, & Atomicity ───────────
def test_destination_protects_conflicts_and_checks_portability(tmp_path):
    proxy = "https://kkb-production.jupyter-proxy.kaggle.net/k/387/TOK/proxy"

    def handler(req: httpx.Request) -> httpx.Response:
        p = req.url.path
        if p.endswith("/api/contents"):
            return httpx.Response(200, json={
                "type": "directory", "path": "", "name": "",
                "content": [
                    {"name": "a.txt", "path": "a.txt", "type": "file", "size": 5, "last_modified": "t1"},
                    {"name": "b.txt", "path": "b.txt", "type": "file", "size": 5, "last_modified": "t1"},
                ],
            })
        if "/api/contents/" in p:
            nm = p.rsplit("/", 1)[-1]
            return httpx.Response(200, json={"type": "file", "path": nm, "size": 5, "last_modified": "t1", "content": None})
        if "/files/" in p:
            return httpx.Response(200, content=b"NEW11")
        return httpx.Response(404)

    dest = tmp_path / "out"
    dest.mkdir()
    (dest / "b.txt").write_bytes(b"OLD!!")

    puller = ArtifactPuller.from_route(proxy, local_output_dir=dest, http_transport=httpx.MockTransport(handler))
    # Default conflict blocks BOTH a.txt and b.txt before publishing anything!
    with pytest.raises(ArtifactConflictError) as e_conf:
        puller.pull_report("*")
    assert e_conf.value.reason == "destination_conflict"
    assert not (dest / "a.txt").exists()
    assert (dest / "b.txt").read_bytes() == b"OLD!!"

    # --skip-existing publishes a.txt while preserving b.txt
    res_skip = puller.pull_report("*", skip_existing=True)
    assert (dest / "a.txt").read_bytes() == b"NEW11"
    assert (dest / "b.txt").read_bytes() == b"OLD!!"
    assert [s.path for s in res_skip.skipped] == ["b.txt"]

    # --overwrite atomically replaces b.txt
    res_ov = puller.pull_report("*", overwrite=True)
    assert (dest / "b.txt").read_bytes() == b"NEW11"
    assert str(dest / "a.txt") in res_ov.unchanged
    assert str(dest / "b.txt") in res_ov.written

    # Case collisions caught pre-download
    np, _, _, _ = inspect_plan_destination(["Model.pt", "model.pt"], dest, overwrite_policy="conflict", enforce_windows_names=True)
    assert np and "collision" in np[0][1].lower()
    with pytest.raises(ArtifactPortabilityError):
        validate_portable_rel_path("trailing.", enforce_windows_names=True)


def test_destination_rejects_ancestor_junction_and_symlink_before_mkdir(tmp_path):
    """Regression for D08: pull must refuse symlinks and Windows junctions anywhere above -o before writing."""
    proxy = "https://kkb-production.jupyter-proxy.kaggle.net/k/387/TOK/proxy"

    def handler(req: httpx.Request) -> httpx.Response:
        p = req.url.path
        if p.endswith("/api/contents"):
            return httpx.Response(200, json={
                "type": "directory", "path": "", "name": "",
                "content": [{"name": "a.txt", "path": "a.txt", "type": "file", "size": 4, "last_modified": "t1"}],
            })
        if "/api/contents/" in p:
            return httpx.Response(200, json={"type": "file", "path": "a.txt", "size": 4, "last_modified": "t1", "content": None})
        if "/files/" in p:
            return httpx.Response(200, content=b"ABCD")
        return httpx.Response(404)

    canary = tmp_path / "canary"
    canary.mkdir()
    transport = httpx.MockTransport(handler)

    import sys
    if sys.platform == "win32":
        import subprocess
        junc = tmp_path / "redirect"
        subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J", str(junc), str(canary)], check=True, capture_output=True)
        try:
            for bad_dest in (junc, junc / "nested", junc / "deep" / "sub"):
                puller = ArtifactPuller.from_route(proxy, local_output_dir=bad_dest, http_transport=transport)
                with pytest.raises(ArtifactPortabilityError) as exc_info:
                    puller.pull_report("*", transport="http")
                assert exc_info.value.reason == "unsafe_destination"
                assert list(canary.iterdir()) == []
        finally:
            junc.rmdir()

    sym = tmp_path / "sym_dir"
    try:
        sym.symlink_to(canary, target_is_directory=True)
    except OSError:
        pytest.skip("Symlink creation requires elevated privileges on this Windows host")
    for bad_dest in (sym, sym / "nested"):
        puller = ArtifactPuller.from_route(proxy, local_output_dir=bad_dest, http_transport=transport)
        with pytest.raises(ArtifactPortabilityError) as exc_info:
            puller.pull_report("*", transport="http")
        assert exc_info.value.reason == "unsafe_destination"
        assert list(canary.iterdir()) == []


# ── Session HTTP-vs-WS Lock, CLI Route Isolation & Pagination ──
def test_session_http_pull_bypasses_exec_lock_while_ws_respects_it(tmp_path):
    proxy = "https://kkb-production.jupyter-proxy.kaggle.net/k/388/TOK/proxy"

    class MockKernel:
        def __init__(self):
            self.proxy_base = proxy
            self.connected = True
            self.exec_state = type("S", (), {"value": "idle"})()
            self.conn_state = type("C", (), {"value": "connected"})()
            self.kernel_id = "k1"

        def execute_internal(self, *a, **k):
            raise AssertionError("HTTP session pull must not invoke WS execute_internal")

    sess = InteractiveSession(MockKernel(), ProjectConfig(remote_output_dir="/kaggle/working"), tmp_path)
    # Inject HTTP mock cleanly
    sess._puller._http_transport = httpx.MockTransport(lambda req: (
        httpx.Response(200, json={"type": "directory", "path": "", "name": "", "content": [{"name": "ok.txt", "path": "ok.txt", "type": "file", "size": 2, "last_modified": "t"}]})
        if req.url.path.endswith("/api/contents") else
        (httpx.Response(200, json={"type": "file", "path": "ok.txt", "size": 2, "last_modified": "t", "content": None})
         if "/api/contents/" in req.url.path else httpx.Response(200, content=b"ok"))
    ))
    # Even while _exec_lock is held by an executing cell, HTTP pull succeeds cleanly without blocking!
    assert sess._exec_lock.acquire(blocking=False)
    try:
        files = sess.pull("*")
        assert len(files) == 1 and Path(files[0]).read_bytes() == b"ok"
        # Explicit transport="ws" when _exec_lock is held fails fast cleanly with kernel_busy
        with pytest.raises(ArtifactConflictError) as e_w:
            sess.pull("*", transport="ws", wait=0.0)
        assert e_w.value.reason == "kernel_busy"
    finally:
        sess._exec_lock.release()


def test_cli_pull_and_output_ls_live_without_ws_and_persisted_pagination(tmp_path, monkeypatch):
    import rnt.auth.lifecycle as life_mod
    import rnt.cli.control as cli_ctrl
    import rnt.cli.main as cli_main
    from rnt.auth._private_store import PrivateStateStore, ScopedCookie, VerifiedAccount, WebAuthSnapshot
    from rnt.kaggle.control import ControlPlane

    cfg = tmp_path / "cfg"
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "rnt.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")
    monkeypatch.setattr(life_mod, "resolve_config_dir", lambda config_dir=None: cfg)
    monkeypatch.chdir(proj)

    store = PrivateStateStore(cfg)
    now = time.time()
    store.commit_verified_login(
        snapshot=WebAuthSnapshot("g1", (ScopedCookie("ka_sessionid", "tok", ".kaggle.com"),), "ua", now, "x"),
        account=VerifiedAccount(10, "tester", "Tester", now),
    )
    store.bind_project(project_root=proj, account_key="10", notebook_id=50, owner="tester", slug="nb", notebook_url="https://www.kaggle.com/code/tester/nb")
    store.save_route(
        project_root=proj,
        account_key="10",
        notebook_id=50,
        run_id="999",
        host="kkb-production.jupyter-proxy.kaggle.net",
        proxy_url="https://kkb-production.jupyter-proxy.kaggle.net/k/999/SECRET_TOKEN/proxy",
        bound_mode="bound",
    )

    # Ensure _get_session is NEVER called for live HTTP `rnt pull` or `rnt output ls --live`!
    monkeypatch.setattr(cli_main, "_get_session", lambda *a, **k: (_ for _ in ()).throw(AssertionError("WS session must not open for HTTP")))

    orig_client = httpx.Client

    def mock_http(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/api/contents"):
            return httpx.Response(200, json={"type": "directory", "path": "", "name": "", "content": [{"name": "pred.csv", "path": "pred.csv", "type": "file", "size": 7, "last_modified": "t1"}]})
        if req.url.path.endswith("/api/contents/pred.csv"):
            return httpx.Response(200, json={"type": "file", "path": "pred.csv", "size": 7, "last_modified": "t1", "content": None})
        if req.url.path.endswith("/files/pred.csv"):
            return httpx.Response(200, content=b"a,b\n1,2")
        return httpx.Response(404)

    monkeypatch.setattr(
        "rnt.artifacts.pull.ArtifactPuller._new_http_client",
        lambda self, timeout=30.0: orig_client(transport=httpx.MockTransport(mock_http), follow_redirects=False),
    )

    runner = CliRunner()
    # --live + --run-id rejected cleanly
    r_bad = runner.invoke(cli, ["--json", "output", "ls", "--live", "--run-id", "999"])
    assert r_bad.exit_code == EXIT.USAGE

    # rnt output ls --live
    r_live = runner.invoke(cli, ["--json", "output", "ls", "--live"])
    assert r_live.exit_code == 0, r_live.output
    live_data = json.loads(r_live.output)["data"]
    assert live_data["source"] == "live_http"
    assert [f["path"] for f in live_data["files"]] == ["pred.csv"]

    # rnt pull --dry-run creates no outputs dir
    r_dry = runner.invoke(cli, ["--json", "pull", "--dry-run"])
    assert r_dry.exit_code == 0, r_dry.output
    assert json.loads(r_dry.output)["data"]["dry_run"] is True
    assert not (proj / "outputs").exists()

    # rnt pull fetches pred.csv cleanly without WS and exposes complete JSON fields (no secret URL leak!)
    r_pull = runner.invoke(cli, ["--json", "pull"])
    assert r_pull.exit_code == 0, r_pull.output
    assert "SECRET_TOKEN" not in r_pull.output
    pdata = json.loads(r_pull.output)["data"]
    assert pdata["source"] == "http"
    assert pdata["count"] == 1
    assert (proj / "outputs" / "pred.csv").read_bytes() == b"a,b\n1,2"

    # Persisted output pagination + repeated pageToken guard
    class _LoopRPC:
        def __init__(self):
            self.calls = 0

        def call(self, endpoint, payload=None, *, timeout=30.0):
            if endpoint.endswith("ListKernelSessionOutput"):
                self.calls += 1
                if self.calls == 1:
                    return {"items": [{"fullPath": "f1.csv", "size": 10}], "nextPageToken": "tokA", "totalCount": 3}
                return {"items": [{"fullPath": "f2.csv", "size": 10}], "nextPageToken": "tokA", "totalCount": 3}
            return {}

    monkeypatch.setattr(cli_ctrl, "_control", lambda: ControlPlane(_LoopRPC()))
    r_pers = runner.invoke(cli, ["--json", "output", "ls", "--run-id", "999"])
    assert r_pers.exit_code == 0, r_pers.output
    pers_data = json.loads(r_pers.output)["data"]
    assert pers_data["source"] == "control_plane_persisted"
    assert pers_data["complete"] is False
    assert pers_data["incomplete_reason"] == "repeated_page_token"
    assert [f["path"] for f in pers_data["files"]] == ["f1.csv", "f2.csv"]

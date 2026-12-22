"""§5.4 & Sync V2 safety: mandatory __rnt_ack__ confirmation and fail-closed state."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from rnt.kernel.execution import ExecutionResult, StreamOutput
from rnt.sync.engine import SyncAckError, SyncEngine
from rnt.sync.manifest import LocalManifest


class ScriptKernel:
    """Routes V2 _rnt_sync calls to scripted ack/failure outcomes."""

    connected = True
    exec_state = "idle"

    def __init__(
        self,
        *,
        apply_ok=True,
        remove_ok=True,
        remote_manifest=None,
        omit_ack=False,
        tamper_sha=False,
        epoch="boot:1:aaaa",
    ):
        self.apply_ok = apply_ok
        self.remove_ok = remove_ok
        self.remote_manifest = remote_manifest
        self.omit_ack = omit_ack
        self.tamper_sha = tamper_sha
        self.epoch = epoch

    def _result(self, stdout="", ok=True):
        return ExecutionResult(
            msg_id="x",
            got_reply=True,
            got_idle=True,
            status="ok" if ok else "error",
            outputs=[StreamOutput("stdout", stdout)],
        )

    def execute_silent(self, code, *, timeout=60):
        if "__rnt_helper_present__" in code:
            return self._result("__rnt_helper_present__")

        if "__rnt_epoch__" in code:
            mani = self.remote_manifest if self.remote_manifest is not None else {}
            out = (
                "__rnt_manifest__" + json.dumps(mani) + "\n"
                "__rnt_epoch__" + json.dumps({"remote_epoch": self.epoch})
            )
            return self._result(out)

        if "_rnt_apply_sync(" in code:
            if not self.apply_ok:
                return self._result("boom", ok=False)
            if self.omit_ack:
                return self._result("ok without marker", ok=True)
            import ast
            inner = ast.literal_eval(ast.parse(code).body[0].value.args[0])
            payload = next(n for n in ast.walk(ast.parse(inner)) if isinstance(n, ast.Call)
                           and isinstance(n.func, ast.Attribute) and n.func.attr == "loads")
            req = json.loads(ast.literal_eval(payload.args[0]))
            verified = dict(req["selected"])
            if self.tamper_sha and verified:
                k = next(iter(verified))
                verified[k] = "0" * 64
            deleted = list(req.get("delete_paths") or [])
            failed_deletes = deleted if not self.remove_ok else []
            if not self.remove_ok:
                deleted = []
            ack = {
                "ok": self.remove_ok,
                "sync_id": req["sync_id"],
                "remote_epoch": self.epoch,
                "remote_root": req["remote_root"],
                "verified_files": verified,
                "deleted_files": deleted,
                "failed_deletes": failed_deletes,
                "runtime": {"policy": req.get("reload_policy", "files"), "ok": True},
            }
            return self._result("__rnt_ack__" + json.dumps(ack))

        return self._result("")


def _engine(tmp_path, kernel):
    return SyncEngine(kernel, sync_root=tmp_path, rnt_dir=tmp_path / ".rnt")


def _saved_manifest(tmp_path) -> dict | None:
    p = tmp_path / ".rnt" / "manifest.json"
    return json.loads(p.read_text()) if p.exists() else None


def test_failed_apply_leaves_last_known_good_intact(tmp_path):
    (tmp_path / "a.py").write_text("x=1\n")
    eng = _engine(tmp_path, ScriptKernel(apply_ok=False))
    with pytest.raises(SyncAckError):
        eng.sync()
    assert _saved_manifest(tmp_path) is None


def test_missing_ack_marker_fails_loudly_without_saving(tmp_path):
    (tmp_path / "a.py").write_text("x=1\n")
    eng = _engine(tmp_path, ScriptKernel(apply_ok=True, omit_ack=True))
    with pytest.raises(SyncAckError, match="without mandatory __rnt_ack__"):
        eng.sync()
    assert _saved_manifest(tmp_path) is None


def test_ack_sha_mismatch_raises_and_blocks_persist(tmp_path):
    (tmp_path / "a.py").write_text("x=1\n")
    eng = _engine(tmp_path, ScriptKernel(apply_ok=True, tamper_sha=True))
    with pytest.raises(SyncAckError, match="verification failed"):
        eng.sync()
    assert _saved_manifest(tmp_path) is None


def test_confirmed_apply_persists_manifest(tmp_path):
    (tmp_path / "a.py").write_text("x=1\n")
    cur = LocalManifest(tmp_path, tmp_path / ".rnt").compute_current()
    eng = _engine(tmp_path, ScriptKernel(apply_ok=True, remote_manifest=cur))
    eng.sync()
    saved = _saved_manifest(tmp_path)
    assert "a.py" in saved


def test_failed_deletion_keeps_file_in_last_known_good(tmp_path):
    from rnt.sync.state import SyncStateStore, TargetState

    keep = tmp_path / "keep.py"
    keep.write_text("x=1\n")
    man = LocalManifest(tmp_path, tmp_path / ".rnt")
    cur = man.compute_current()
    seeded = dict(cur)
    seeded["gone.py"] = "0" * 64
    SyncStateStore(tmp_path / ".rnt").save(TargetState(remote_root="/kaggle/working/src", files=seeded))

    eng = _engine(
        tmp_path,
        ScriptKernel(remove_ok=False, remote_manifest=seeded),
    )
    with pytest.raises(SyncAckError, match="Remote sync rejected"):
        eng.sync()
    saved = _saved_manifest(tmp_path)
    assert "gone.py" in saved
    assert "keep.py" in saved

"""Repeated operations and failure boundaries for the one-way development workflow."""
import importlib
import os
import sys

import pytest
from tests.conftest import make_cli_runner as CliRunner

import rnt.cli.main as cli
from rnt.config import ProjectConfig
from rnt.session import InteractiveSession
from rnt.sync.engine import SyncAckError, SyncEngine, SyncError, StaleModuleError
from rnt.sync.transfer import TransferTooLarge
from tests.test_sync_v2 import InProcRemoteKernel


@pytest.fixture
def project(tmp_path):
    old = sys.path[:]
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    f = src / "rnt_core_test.py"
    f.write_text("v=1")
    k = InProcRemoteKernel(dst)
    e = SyncEngine(k, src, str(dst), tmp_path / "state", target_run_id="1")
    try:
        yield e, k, f, dst / f.name
    finally:
        sys.path[:] = old
        sys.modules.pop(f.stem, None)
        sys.modules.pop("_rnt_sync", None)


def test_repeated_overlay_preserves_unowned_files_and_names(project):
    e, k, f, remote = project
    marker = remote.with_name("checkpoint.bin")
    marker.write_bytes(b"keep")
    k.exec_ns["_ack"] = 17
    e.publish()
    assert not e.publish().diff.has_changes
    sys.modules["_rnt_sync"]._RNT_EPOCH = "changed"
    f.write_text("v=2")
    e.publish()
    e.publish(full=True)
    assert marker.read_bytes() == b"keep"
    assert k.exec_ns["_ack"] == 17
    assert e.verify()["ok"]
    assert set(e.state_store.load().files) == {f.name}


def test_missing_source_never_means_delete(project):
    e, _, f, remote = project
    e.publish()
    f.parent.rename(f.parent.with_name("offline"))
    with pytest.raises(SyncError):
        e.publish()
    assert remote.read_text() == "v=1"


@pytest.mark.parametrize("first", ["files", "check"])
def test_staleness_survives_any_number_of_retries(project, first):
    e, _, f, remote = project
    e.publish()
    module = importlib.import_module(f.stem)
    f.write_text("v=222")
    if first == "files":
        e.publish()
    for _ in range(2):
        with pytest.raises(StaleModuleError):
            e.publish(policy="check")
    assert module.v == 1 and remote.read_text() == "v=222"
    e.publish(policy="reload", reload_modules=[f.stem])
    assert module.v == 222
    assert e.publish(policy="check").ok


def test_actual_bytes_override_cache_and_repair_remote_drift(project):
    e, _, f, remote = project
    os.utime(f, (1000000000, 1000000000))
    e.publish()
    f.write_text("v=2")
    os.utime(f, (1000000000, 1000000000))
    assert not e.verify()["ok"]
    e.publish()
    assert remote.read_text() == "v=2"
    remote.unlink()
    assert not e.publish(verify_only=True).ok
    assert e.publish().publication.files_synced == 1
    assert remote.read_text() == "v=2"


def test_new_destination_in_same_interpreter(project):
    e, k, f, remote = project
    e.publish()
    other = remote.parent.with_name("other")
    SyncEngine(k, f.parent, str(other), e.rnt_dir, target_run_id="1").publish()
    assert (other / f.name).read_bytes() == f.read_bytes()


@pytest.mark.parametrize("field", ["runtime", "remote_epoch", "remote_root", "verified_files"])
def test_incomplete_receipt_blocks_run(project, monkeypatch, field):
    e, k, f, remote = project
    original = e._dispatch_apply
    def drop(**kwargs):
        receipt = original(**kwargs)
        receipt.pop(field)
        return receipt
    monkeypatch.setattr(e, "_dispatch_apply", drop)
    session = InteractiveSession(k, ProjectConfig(remote_root=str(remote.parent)), f.parent)
    session._sync = e
    with pytest.raises(SyncAckError):
        session.execute_synced("print('must not run')")
    assert not k.exec_calls
    assert e.state_store.load().last_rev is None


def test_intervening_writer_invalidates_execution(project, monkeypatch):
    e, k, f, remote = project
    session = InteractiveSession(k, ProjectConfig(remote_root=str(remote.parent)), f.parent)
    original = k.execute
    def interleave(*args, **kwargs):
        f.write_text("v=999")
        e.publish()
        return original(*args, **kwargs)
    monkeypatch.setattr(k, "execute", interleave)
    _, result = session.execute_synced("ran = True")
    assert not result.success
    assert "ran" not in k.exec_ns


def test_wait_refuses_oversized_capture_before_dispatch(project, monkeypatch):
    e, k, f, remote = project
    for i in range(5):
        f.with_name(str(i)).write_bytes(b"x" * (4 * 1024 * 1024))
    with pytest.raises(TransferTooLarge):
        e.publish(wait=1)
    assert not k.exec_ns and not remote.exists()


def test_cli_verify_drift_has_nonzero_exit(project, monkeypatch):
    e, k, f, remote = project
    session = InteractiveSession(k, ProjectConfig(remote_root=str(remote.parent)), f.parent)
    monkeypatch.setattr(cli, "_get_session", lambda **kw: session)
    result = CliRunner().invoke(cli.cli, ["--json", "sync", "--verify-only"])
    assert result.exit_code == 6
    assert '"drift"' in result.stdout
    assert not remote.exists()


def test_interrupted_chunk_is_discarded_and_next_publish_recovers(project, monkeypatch):
    e, k, f, remote = project
    payload = os.urandom(1250000)
    (f.parent / "random.bin").write_bytes(payload)
    original = e._internal
    def lose_chunk(code, **kwargs):
        reply = original(code, **kwargs)
        if "._rnt_stage_chunk(" in code:
            raise TimeoutError("lost chunk reply")
        return reply
    monkeypatch.setattr(e, "_internal", lose_chunk)
    with pytest.raises(TimeoutError, match="lost chunk"):
        e.publish()
    assert not sys.modules["_rnt_sync"]._RNT_STAGES
    assert not remote.exists() and e.state_store.load().journal
    monkeypatch.setattr(e, "_internal", original)
    e.publish()
    assert (remote.parent / "random.bin").read_bytes() == payload
    assert not e.state_store.load().journal


def test_another_process_cannot_take_project_lock(project):
    import subprocess
    from pathlib import Path
    e, *_ = project
    program = """
import sys
from pathlib import Path
from rnt.sync.state import SyncLock, SyncLockError
try:
    with SyncLock(Path(sys.argv[1]), timeout=0.1):
        print('acquired')
except SyncLockError:
    print('blocked')
"""
    def probe():
        return subprocess.check_output([sys.executable, "-B", "-c", program, str(e.rnt_dir)],
            cwd=Path(__file__).resolve().parents[1], timeout=20, text=True).strip()
    with e.reservation():
        assert probe() == "blocked"
    assert probe() == "acquired"

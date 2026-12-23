"""Comprehensive offline test suite for Sync V2 (rnt v0.4.0).

Covers all release gates from audit/03 & audit/04 using an in-process kernel
simulator that actually executes `remote_helper.REMOTE_HELPER_SOURCE` inside an
isolated `_rnt_sync` module against a real temporary remote directory:
  Gate 1: Ignore rules (globs, subpaths, negations, merge, outputs/ auto-ignore), symlinks, stat cache + racy-mtime
  Gate 2: Remote reconciliation on epoch/run switch, sync_id idempotency, chunked >1MiB upload, foo..bar.py delete
  Gate 3: .pyc purge on rapid same-size edits, `files` / `check` / opt-in `reload` + user_ns hazards, restart order
  Gate 4: OS SyncLock & pinned `--wait` snapshot immutability & --interrupt safety rules
  Gate 5: Non-blocking `rnt sync-status` & exact kernel_id REST matching
  Gate 6: Native CAS SnapshotStore (list, show, diff, safe restore backup) & CLI contracts
"""

from __future__ import annotations

import contextlib
import importlib
import io
import json
import os
import sys
import types
from pathlib import Path

import pytest
from tests.conftest import make_cli_runner as CliRunner

import rnt.cli.main as cli_main
from rnt.cli._io import EXIT
from rnt.config import ProjectConfig
from rnt.kernel.connection import KaggleKernel
from rnt.kernel.execution import ExecState, ExecutionResult, StreamOutput
from rnt.session import InteractiveSession
from rnt.sync.engine import (
    InterruptError_,
    KernelBusyError,
    ReloadError,
    StaleModuleError,
    SyncEngine,
    SyncOptions,
)
from rnt.sync.manifest import IgnoreRules, LocalManifest
from rnt.sync.state import SnapshotStore, SyncLock, SyncLockError


class InProcRemoteKernel:
    """Executes real remote_helper Python code inside an isolated remote root."""

    connected = True

    def __init__(self, remote_root: Path, *, exec_state: ExecState = ExecState.IDLE) -> None:
        self.remote_root = remote_root
        self.exec_state = exec_state
        self.conn_state = type("C", (), {"value": "connected"})()
        self.kernel_id = "kid-v2"
        self.on_output = None
        self.exec_ns: dict = {}
        self.sys_modules_backup: list[str] = []
        self.probe_sequence: list[dict] = []
        self.interrupt_called = False
        self.restart_called = False
        self.exec_calls: list[str] = []

    def next_probe(self) -> dict:
        if self.probe_sequence:
            return self.probe_sequence.pop(0)
        return {
            "state": "busy" if self.exec_state == ExecState.RUNNING else "idle",
            "kernel_id": self.kernel_id,
            "source": "kernel_fake",
            "observed_at": 1000.0,
        }

    def execute_silent(self, code: str, *, timeout: float = 60) -> ExecutionResult:
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                exec(code, self.exec_ns)
            return ExecutionResult(
                msg_id="m",
                got_reply=True,
                got_idle=True,
                status="ok",
                outputs=[StreamOutput("stdout", buf.getvalue())],
            )
        except Exception as exc:
            return ExecutionResult(
                msg_id="m",
                got_reply=True,
                got_idle=True,
                status="error",
                outputs=[StreamOutput("stdout", buf.getvalue()), StreamOutput("stderr", f"{type(exc).__name__}: {exc}")],
            )

    def execute(self, code: str, *, timeout: float = 600, on_output=None) -> ExecutionResult:
        self.exec_calls.append(code)
        res = self.execute_silent(code, timeout=timeout)
        if on_output and res.stdout:
            on_output("stdout", res.stdout)
        return res

    def interrupt(self) -> None:
        self.interrupt_called = True

    def restart(self) -> None:
        self.restart_called = True
        sys.modules.pop("_rnt_sync", None)


@pytest.fixture(autouse=True)
def _clean_rnt_sync_module():
    yield
    sys.modules.pop("_rnt_sync", None)


# ── Gate 1: Ignore rules, symlinks, stat cache & racy-mtime guard ─────────────

def test_ignore_rules_globs_subpaths_negations_and_merge(tmp_path):
    rntignore = tmp_path / ".rntignore"
    rntignore.write_text("test_*.py\ndata/\n!data/keep.csv\n", encoding="utf-8")
    ig = IgnoreRules.merge(
        rntignore_path=rntignore,
        extra_patterns=["logs/run_*/*.log"],
        auto_ignore_dirs=["./outputs"],
    )
    assert ig.should_ignore("test_model.py") is True
    assert ig.should_ignore("pkg/test_utils.py") is True
    assert ig.should_ignore("data/raw.csv") is True
    assert ig.should_ignore("data/keep.csv") is False
    assert ig.should_ignore("logs/run_1/train.log") is True
    assert ig.should_ignore("outputs/model.pt") is True
    assert ig.should_ignore("src/trainer.py") is False


def test_symlinks_skipped_consistently_without_crashing_sync(tmp_path):
    remote = tmp_path / "remote"
    local = tmp_path / "local"
    local.mkdir()
    outside = tmp_path / "secret.py"
    outside.write_text("SECRET=1\n", encoding="utf-8")
    (local / "app.py").write_text("APP=1\n", encoding="utf-8")
    link = local / "link.py"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("Symlink creation requires elevated privileges on this Windows host")

    k = InProcRemoteKernel(remote)
    eng = SyncEngine(k, local, remote_root=str(remote), probe_fn=k.next_probe)
    res = eng.publish(SyncOptions(policy="files"))
    assert res.publication.files_synced == 1
    assert "link.py" in res.publication.skipped_symlinks
    assert (remote / "app.py").is_file()
    assert not (remote / "link.py").exists()


def test_stat_cache_and_racy_mtime_window(tmp_path, monkeypatch):
    f = tmp_path / "mod.py"
    f.write_bytes(b"X=1\n")
    man = LocalManifest(tmp_path, tmp_path / ".rnt")
    s1 = man.scan()
    st = f.stat()
    # Set cache_saved_ns far in the future -> file mtime is strictly older than racy window -> cache hit!
    cache = {
        "mod.py": {
            "sha256": "deadbeef" * 8,
            "size": st.st_size,
            "mtime_ns": st.st_mtime_ns,
        }
    }
    s_cached = man.scan(stat_cache=cache, cache_saved_ns=st.st_mtime_ns + 5_000_000_000)
    assert s_cached.manifest["mod.py"] == "deadbeef" * 8

    # Racy window: cache_saved_ns == file mtime -> MUST re-hash and detect true digest!
    f.write_bytes(b"X=2\n")
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))
    s_racy = man.scan(stat_cache=cache, cache_saved_ns=st.st_mtime_ns)
    assert s_racy.manifest["mod.py"] == s1.manifest["mod.py"] or s_racy.manifest["mod.py"] != "deadbeef" * 8
    assert s_racy.manifest["mod.py"] != "deadbeef" * 8


# ── Gate 2: Epoch reconciliation, idempotency, chunking, safe paths ───────────

def test_container_reset_triggers_automatic_reconcile(tmp_path):
    remote = tmp_path / "remote"
    local = tmp_path / "local"
    local.mkdir()
    (local / "train.py").write_text("EPOCHS=5\n", encoding="utf-8")

    k1 = InProcRemoteKernel(remote)
    eng = SyncEngine(k1, local, remote_root=str(remote), target_run_id="101", probe_fn=k1.next_probe)
    r1 = eng.publish()
    assert r1.publication.files_synced == 1
    assert (remote / "train.py").read_text() == "EPOCHS=5\n"

    # Simulate container wipe + new kernel epoch (local working tree unchanged!)
    for p in list(remote.rglob("*")):
        if p.is_file():
            p.unlink()
    sys.modules.pop("_rnt_sync", None)
    k2 = InProcRemoteKernel(remote)
    eng2 = SyncEngine(k2, local, remote_root=str(remote), target_run_id="202", probe_fn=k2.next_probe)
    r2 = eng2.publish()
    assert r2.publication.reconciled is True
    assert r2.publication.files_synced == 1
    assert (remote / "train.py").read_text() == "EPOCHS=5\n"


def test_lost_receipt_rechecks_disk_without_reapplying_bytes(tmp_path, monkeypatch):
    local = tmp_path / "local"
    local.mkdir()
    (local / "a.py").write_text("x=1")
    remote = tmp_path / "remote"
    k = InProcRemoteKernel(remote)
    engine = SyncEngine(k, local, str(remote), probe_fn=k.next_probe)
    send = engine._dispatch_apply
    def drop(**kwargs):
        send(**kwargs)
        raise TimeoutError("lost receipt")
    monkeypatch.setattr(engine, "_dispatch_apply", drop)
    with pytest.raises(TimeoutError):
        engine.publish()
    assert engine.state_store.load().journal
    monkeypatch.setattr(engine, "_dispatch_apply", send)
    assert engine.publish().publication.files_synced == 0
    assert not engine.state_store.load().journal


def test_chunked_staging_over_1mb_and_tracked_double_dot_delete(tmp_path):
    remote = tmp_path / "remote"
    local = tmp_path / "local"
    local.mkdir()
    # Uncompressible random-like data > 1 MiB triggers chunked staging (> 1 MiB)
    big_data = os.urandom(1_250_000)
    (local / "weights.bin").write_bytes(big_data)
    double_dot = local / "exp..v2.py"
    double_dot.write_text("V=2\n", encoding="utf-8")

    k = InProcRemoteKernel(remote)
    eng = SyncEngine(k, local, remote_root=str(remote), probe_fn=k.next_probe)
    r1 = eng.publish()
    assert r1.publication.chunked is True
    assert (remote / "weights.bin").read_bytes() == big_data
    assert (remote / "exp..v2.py").is_file()

    # Removing an unloaded tracked file cleans it from remote_root as an unusual update
    # and keeps check policy healthy.
    double_dot.unlink()
    r2 = eng.publish()
    assert r2.publication.files_deleted == 1
    assert not (remote / "exp..v2.py").exists()
    assert any("Unusual package update" in w for w in r2.publication.warnings)
    assert eng.publish(policy="check").ok


def test_deleted_loaded_module_blocks_check_and_new_ignore_is_preserved(tmp_path):
    remote = tmp_path / "remote"
    local = tmp_path / "local"
    local.mkdir()
    mod_name = "rnt_tracked_del_mod"
    (local / f"{mod_name}.py").write_text("VAL = 1\n", encoding="utf-8")
    (local / "art.dat").write_text("keep_on_ignore", encoding="utf-8")

    k = InProcRemoteKernel(remote)
    eng = SyncEngine(k, local, remote_root=str(remote), probe_fn=k.next_probe)
    eng.publish()
    sys.path.insert(0, str(remote.resolve()))
    try:
        m = importlib.import_module(mod_name)
        assert m.VAL == 1

        # Newly ignore art.dat and remove locally -> remote art.dat MUST remain untouched.
        (local / ".rntignore").write_text("art.dat\n", encoding="utf-8")
        (local / "art.dat").unlink()
        (local / f"{mod_name}.py").unlink()
        (local / "renamed_mod.py").write_text("VAL = 2\n", encoding="utf-8")

        eng2 = SyncEngine(
            k,
            local,
            remote_root=str(remote),
            ignore=IgnoreRules.merge(rntignore_path=local / ".rntignore"),
            probe_fn=k.next_probe,
        )
        res = eng2.publish()
        assert res.publication.files_deleted == 1
        assert not (remote / f"{mod_name}.py").exists()
        assert (remote / "renamed_mod.py").is_file()
        assert (remote / "art.dat").read_text() == "keep_on_ignore"
        assert any("Preserving newly ignored" in w for w in res.publication.warnings)

        # Because rnt_tracked_del_mod was ALREADY imported before deletion, check refuses!
        with pytest.raises(StaleModuleError, match=mod_name):
            eng2.publish(policy="check")
    finally:
        sys.modules.pop(mod_name, None)
        if str(remote.resolve()) in sys.path:
            sys.path.remove(str(remote.resolve()))


def test_total_tracked_size_cap_aborts_before_hashing_and_soft_warns(tmp_path, monkeypatch):
    from rnt.sync import manifest as man_mod
    from rnt.sync.transfer import TransferTooLarge

    remote = tmp_path / "remote"
    local = tmp_path / "local"
    local.mkdir()
    # Six 3.5 MiB files (each < 5 MiB individual cap, total 21 MiB > 20 MiB cap)
    for i in range(6):
        (local / f"blob_{i}.bin").write_bytes(b"a" * (3_500_000))

    calls = {"hash": 0}
    orig_hash = man_mod._sha256_file

    def spy_hash(path):
        calls["hash"] += 1
        return orig_hash(path)

    monkeypatch.setattr(man_mod, "_sha256_file", spy_hash)
    k = InProcRemoteKernel(remote)
    eng = SyncEngine(k, local, remote_root=str(remote), probe_fn=k.next_probe)

    plan = eng.plan()
    assert any("exceeds 20MB cap" in w for w in plan.warnings)

    calls["hash"] = 0
    with pytest.raises(TransferTooLarge, match=r"\.rntignore"):
        eng.publish()
    assert calls["hash"] == 0  # Refused strictly BEFORE hashing any byte!

    # Removing 3 files leaves 10.5 MiB (>= 10 MiB soft warn threshold) -> succeeds with warning!
    for i in range(3, 6):
        (local / f"blob_{i}.bin").unlink()
    res = eng.publish()
    assert res.publication.files_synced == 3
    assert any("Re-check .rntignore" in w for w in res.publication.warnings)


def test_remote_helper_isolated_outside_user_globals(tmp_path):
    remote = tmp_path / "remote"
    local = tmp_path / "local"
    local.mkdir()
    (local / "x.py").write_text("X=1\n", encoding="utf-8")
    k = InProcRemoteKernel(remote)
    eng = SyncEngine(k, local, remote_root=str(remote), probe_fn=k.next_probe)
    eng.publish()
    assert "_rnt_apply_sync" not in k.exec_ns
    assert "_rnt_sync" in sys.modules


# ── Gate 3: Stale .pyc purge, check/reload policies, hazards, restart order ───

def test_pyc_purge_fixes_same_size_same_mtime_reload(tmp_path):
    remote = tmp_path / "remote"
    local = tmp_path / "local"
    local.mkdir()
    mod_name = "rnt_test_same_size_mod"
    (local / f"{mod_name}.py").write_text("VAL = 1\n", encoding="utf-8")

    k = InProcRemoteKernel(remote)
    eng = SyncEngine(k, local, remote_root=str(remote), probe_fn=k.next_probe)
    eng.publish()

    # Import module -> writes __pycache__/rnt_test_same_size_mod.*.pyc
    try:
        m = importlib.import_module(mod_name)
        assert m.VAL == 1

        # Rewrite exact same length & force identical mtime on local file
        py_local = local / f"{mod_name}.py"
        st = py_local.stat()
        py_local.write_text("VAL = 2\n", encoding="utf-8")
        os.utime(py_local, ns=(st.st_atime_ns, st.st_mtime_ns))

        # Check policy MUST refuse silently proceeding with stale loaded module
        with pytest.raises(StaleModuleError, match=mod_name):
            eng.publish(SyncOptions(policy="check", target_run_id=None))

        # Opt-in reload purges .pyc and reloads fresh VAL == 2!
        res = eng.publish(SyncOptions(policy="reload", reload_modules=[mod_name]))
        assert res.activation.ok is True
        assert mod_name in res.activation.reloaded
        assert sys.modules[mod_name].VAL == 2
    finally:
        sys.modules.pop(mod_name, None)
        if str(remote.resolve()) in sys.path:
            sys.path.remove(str(remote.resolve()))


def test_check_policy_succeeds_for_unimported_package_after_preprocessing(tmp_path):
    remote = tmp_path / "remote"
    local = tmp_path / "local"
    local.mkdir()
    (local / "late_pkg.py").write_text("def score(): return 42\n", encoding="utf-8")

    k = InProcRemoteKernel(remote)
    eng = SyncEngine(k, local, remote_root=str(remote), probe_fn=k.next_probe)
    # Package not yet imported -> check policy succeeds cleanly!
    res = eng.publish(SyncOptions(policy="check"))
    assert res.activation.ok is True
    assert "late_pkg.py" in res.activation.not_loaded
    if str(remote.resolve()) in sys.path:
        sys.path.remove(str(remote.resolve()))


def test_restart_syncs_before_bootstrap(tmp_path, monkeypatch):
    remote = tmp_path / "remote"
    local = tmp_path / "local"
    local.mkdir()
    (local / "rnt.toml").write_text(
        '[project]\nname="demo"\n[sync]\nremote_root="' + str(remote).replace("\\", "\\\\") + '"\n'
        '[bootstrap]\nautoreload=false\nsetup=["import my_boot_mod; assert my_boot_mod.READY"]\n',
        encoding="utf-8",
    )
    (local / "my_boot_mod.py").write_text("READY = True\n", encoding="utf-8")

    k = InProcRemoteKernel(remote)
    cfg = ProjectConfig.load(local)
    sess = InteractiveSession(k, cfg, local, run_id="99")
    events = []

    orig_full = sess.full_sync
    orig_boot = sess._bootstrap
    monkeypatch.setattr(sess, "full_sync", lambda: (events.append("sync"), orig_full())[1])
    monkeypatch.setattr(sess, "_bootstrap", lambda: (events.append("bootstrap"), orig_boot())[1])

    try:
        sess.restart()
        assert k.restart_called is True
        assert events == ["sync", "bootstrap"]
    finally:
        sys.modules.pop("my_boot_mod", None)
        if str(remote.resolve()) in sys.path:
            sys.path.remove(str(remote.resolve()))


# ── Gate 4 & 5: Busy gate, pinned wait, interrupt, lock, non-blocking status ──

def test_busy_kernel_fails_fast_and_interrupt_guards(tmp_path):
    remote = tmp_path / "remote"
    local = tmp_path / "local"
    local.mkdir()
    (local / "a.py").write_text("A=1\n", encoding="utf-8")
    k = InProcRemoteKernel(remote, exec_state=ExecState.RUNNING)
    eng = SyncEngine(k, local, remote_root=str(remote), probe_fn=k.next_probe)

    with pytest.raises(KernelBusyError):
        eng.publish()
    assert not (remote / "a.py").exists()  # zero writes while busy

    for override in (False, True):
        with pytest.raises(InterruptError_):
            eng.publish(interrupt=True, allow_external_interrupt=override)
        assert not k.interrupt_called


def test_wait_pins_snapshot_against_mid_wait_edits(tmp_path):
    remote = tmp_path / "remote"
    local = tmp_path / "local"
    local.mkdir()
    target = local / "model.py"
    target.write_text("LR = 0.01\n", encoding="utf-8")

    k = InProcRemoteKernel(remote)
    calls = {"n": 0}

    def _probe():
        calls["n"] += 1
        if calls["n"] == 1:
            # Mutate file locally AFTER snapshot pinned while kernel reports busy!
            target.write_text("LR = 999.0\n", encoding="utf-8")
            return {"state": "busy", "kernel_id": "kid-v2", "source": "proxy_rest", "observed_at": 1.0}
        return {"state": "idle", "kernel_id": "kid-v2", "source": "proxy_rest", "observed_at": 1.5}

    eng = SyncEngine(k, local, remote_root=str(remote), probe_fn=_probe)
    res = eng.publish(SyncOptions(wait=3.0))
    assert (remote / "model.py").read_text() == "LR = 0.01\n"
    assert any("Newer local edits" in w for w in res.publication.warnings)


def test_sync_lock_blocks_overlapping_local_writer(tmp_path):
    rnt_dir = tmp_path / ".rnt"
    lock1 = SyncLock(rnt_dir, timeout=0.5)
    lock2 = SyncLock(rnt_dir, timeout=0.1)
    with lock1:
        with pytest.raises(SyncLockError):
            with lock2:
                pass


def test_rest_probe_exact_kernel_id_match_and_no_fake_idle(monkeypatch):
    def fake_probe_kernels(base, *, timeout=3.0):
        return [
            {"id": "other-1", "execution_state": "idle"},
            {"id": "target-2", "execution_state": "busy"},
        ]

    monkeypatch.setattr(KaggleKernel, "probe_kernels", staticmethod(fake_probe_kernels))
    rep = KaggleKernel.probe_kernel_state("https://proxy/k/1/JWE/proxy", "target-2")
    assert rep["state"] == "busy" and rep["kernel_id"] == "target-2"

    # Missing target ID must report not_found, NEVER idle
    missing = KaggleKernel.probe_kernel_state("https://proxy/k/1/JWE/proxy", "missing-9")
    assert missing["state"] == "not_found"

    # Unreachable proxy must report unavailable, NEVER idle
    def boom(*a, **k):
        raise TimeoutError("timed out")

    monkeypatch.setattr(KaggleKernel, "probe_kernels", staticmethod(boom))
    down = KaggleKernel.probe_kernel_state("https://proxy/k/1/JWE/proxy", "target-2")
    assert down["state"] == "unavailable"


# ── Gate 6: CAS SnapshotStore & CLI surface ───────────────────────────────────

def test_no_history_or_source_restore(tmp_path):
    local = tmp_path / "local"
    local.mkdir()
    (local / "model.py").write_text("v=1")
    k = InProcRemoteKernel(tmp_path / "remote")
    e = SyncEngine(k, local, str(k.remote_root), probe_fn=k.next_probe)
    e.publish()
    assert not (e.rnt_dir / "objects").exists()
    assert not (e.rnt_dir / "snapshots").exists()
    assert not hasattr(SnapshotStore, "restore_snapshot")


def test_cli_sync_uses_bootstrap_false_and_sync_status_uses_no_ws(tmp_path, monkeypatch):
    (tmp_path / "hello.py").write_text("print(1)\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    r_dry = CliRunner().invoke(cli_main.cli, ["--json", "sync", "--dry-run"])
    assert r_dry.exit_code == EXIT.OK
    dry_env = json.loads(r_dry.stdout)
    assert dry_env["ok"] is True and dry_env["data"]["summary"] == "+1"

    r_stat = CliRunner().invoke(cli_main.cli, ["--json", "sync-status", "--local-only"])
    assert r_stat.exit_code == EXIT.OK
    st_env = json.loads(r_stat.stdout)
    assert st_env["ok"] is True
    assert st_env["data"]["execution_state"] == "local_only"
    assert st_env["data"]["local_dirty"] is True

    # Live CLI `rnt sync` MUST pass bootstrap=False
    remote = tmp_path / "remote"
    k = InProcRemoteKernel(remote)
    sess = InteractiveSession(k, ProjectConfig(remote_root=str(remote)), tmp_path, run_id="55")
    seen_bootstrap = []

    def fake_get_session(project_dir=None, *, bootstrap=True):
        seen_bootstrap.append(bootstrap)
        return sess

    monkeypatch.setattr(cli_main, "_get_session", fake_get_session)
    r_sync = CliRunner().invoke(cli_main.cli, ["--json", "sync"])
    assert r_sync.exit_code == EXIT.OK
    assert seen_bootstrap == [False]
    sync_env = json.loads(r_sync.stdout)
    assert sync_env["data"]["files_synced"] == 1
    assert sync_env["data"]["summary"] == "+1"


def test_cli_exec_sync_call_and_reload(tmp_path, monkeypatch):
    remote = tmp_path / "remote"
    local = tmp_path / "local"
    local.mkdir()
    pkg = local / "callpkg_v2"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "train.py").write_text("def fit():\n    return 'v1'\n", encoding="utf-8")

    monkeypatch.chdir(local)
    monkeypatch.syspath_prepend(str(remote))

    k = InProcRemoteKernel(remote)
    sess = InteractiveSession(k, ProjectConfig(remote_root=str(remote)), local, run_id="88")
    sess._sync.probe_fn = k.next_probe
    monkeypatch.setattr(cli_main, "_get_session", lambda project_dir=None, *, bootstrap=True: sess)

    try:
        r1 = CliRunner().invoke(
            cli_main.cli, ["--json", "exec", "--sync", "--call", "callpkg_v2.train:fit", "print(fit())"]
        )
        assert r1.exit_code == EXIT.OK, r1.output
        env1 = json.loads(r1.stdout)
        assert env1["data"]["stdout"].strip() == "v1"
        assert not (local / ".rnt" / "runs.jsonl").exists()

        # Modify file while callpkg_v2.train is already loaded -> check policy blocks cleanly
        (pkg / "train.py").write_text("def fit():\n    return 'v2_updated'\n", encoding="utf-8")
        r_stale = CliRunner().invoke(
            cli_main.cli, ["--json", "exec", "--sync", "--call", "callpkg_v2.train:fit", "print(fit())"]
        )
        assert r_stale.exit_code == EXIT.CONFLICT
        assert json.loads(r_stale.stdout)["error"]["type"] == "conflict"

        # Opt-in reload refreshes module and resolves fresh entrypoint
        r2 = CliRunner().invoke(
            cli_main.cli,
            ["--json", "exec", "--sync", "--reload", "callpkg_v2.train", "--call", "callpkg_v2.train:fit", "print(fit())"],
        )
        assert r2.exit_code == EXIT.OK
        env2 = json.loads(r2.stdout)
        assert env2["data"]["stdout"].strip() == "v2_updated"
        assert "callpkg_v2.train" in env2["data"]["sync"]["activation"]["reloaded"]

        # Malformed --call identifier rejected before running
        r_bad = CliRunner().invoke(
            cli_main.cli, ["--json", "exec", "--sync", "--call", "callpkg_v2.train:bad;import os"]
        )
        assert r_bad.exit_code == EXIT.USAGE
    finally:
        for name in list(sys.modules):
            if name == "callpkg_v2" or name.startswith("callpkg_v2."):
                sys.modules.pop(name, None)


def test_cli_snapshot_commands_read_only(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(cli_main.cli, ["snapshot", "restore", "abcdef"])
    assert result.exit_code != 0
    assert "No such command" in (result.output + result.stderr)
    assert CliRunner().invoke(cli_main.cli, ["snapshot", "list"]).exit_code == 0


def test_atomic_write_text_recovers_transient_windows_access_denied_and_cleans_persistent_lock(tmp_path, monkeypatch):
    """Regression for I01: recover brief WinError 5/32 scans while failing closed with 0 debris on held handles."""
    from rnt.sync.manifest import atomic_write_text

    target = tmp_path / ".rnt" / "state.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text('{"rev":"v1"}', encoding="utf-8")

    # 1. Transient WinError 5 (2 attempts) on Windows recovers seamlessly
    class _WinError5(PermissionError):
        winerror = 5

    real_replace = os.replace
    attempts = {"n": 0}

    def _transient_deny(src, dst):
        attempts["n"] += 1
        if attempts["n"] <= 2:
            raise _WinError5(13, "Access is denied", str(src))
        return real_replace(src, dst)

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(os, "replace", _transient_deny)
    atomic_write_text(target, '{"rev":"v2"}')
    assert target.read_text(encoding="utf-8") == '{"rev":"v2"}'
    assert not list(target.parent.glob(".state.json.*.tmp"))

    # 2. Persistent WinError 5 still fails closed, preserves original state.json, and cleans .tmp debris
    def _persistent_deny(src, dst):
        raise _WinError5(13, "Access is denied", str(src))

    monkeypatch.setattr(os, "replace", _persistent_deny)
    with pytest.raises(PermissionError):
        atomic_write_text(target, '{"rev":"v3"}')
    assert target.read_text(encoding="utf-8") == '{"rev":"v2"}'
    assert not list(target.parent.glob(".state.json.*.tmp"))
    monkeypatch.undo()

    # 3. Genuine held Windows file handle causes `rnt sync` to exit 1 (permission_error) with zero debris
    if sys.platform == "win32":
        remote = tmp_path / "remote"
        proj = tmp_path / "proj"
        proj.mkdir()
        (proj / "a.py").write_text("X=1\n", encoding="utf-8")
        (proj / "rnt.toml").write_text(
            '[project]\nname="held"\n[sync]\nremote_root="' + str(remote).replace("\\", "\\\\") + '"\n',
            encoding="utf-8",
        )
        k = InProcRemoteKernel(remote)
        sess = InteractiveSession(k, ProjectConfig.load(proj), proj, run_id="1")
        sess.publish()
        monkeypatch.setattr(cli_main, "_get_session", lambda project_dir=None, *, bootstrap=True: sess)
        monkeypatch.chdir(proj)
        (proj / "a.py").write_text("X=2\n", encoding="utf-8")
        sf = proj / ".rnt" / "state.json"
        prior_bytes = sf.read_bytes()
        with sf.open("rb"):
            res = CliRunner().invoke(cli_main.cli, ["--json", "sync"])
        assert res.exit_code == 1, res.output
        assert json.loads(res.stdout)["error"]["reason"] == "permission_error"
        assert sf.read_bytes() == prior_bytes
        assert not list(sf.parent.glob(".state.json.*.tmp"))
        res_rec = CliRunner().invoke(cli_main.cli, ["--json", "sync"])
        assert res_rec.exit_code == 0, res_rec.output
        assert (remote / "a.py").read_text(encoding="utf-8") == "X=2\n"

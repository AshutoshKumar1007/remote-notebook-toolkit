"""Explicit publication and Issue 6 (bootstrap opt-out)."""

from __future__ import annotations

from pathlib import Path

from rnt.config import ProjectConfig
from rnt.kernel.execution import ExecState
from rnt.session import InteractiveSession
from rnt.sync.manifest import SyncDiff
from tests.conftest import FakeKernel


def test_plain_execution_does_not_sync(tmp_path, fake_kernel):
    s = InteractiveSession(fake_kernel, ProjectConfig(), tmp_path)
    s.execute("print(1)")
    assert fake_kernel.exec_calls == ["print(1)"]
    assert not fake_kernel.silent_calls


def test_sync_busy_fails_without_post_cell_upload(tmp_path, fake_kernel):
    import pytest
    from rnt.sync import KernelBusyError
    s = InteractiveSession(fake_kernel, ProjectConfig(), tmp_path)
    fake_kernel.exec_state = ExecState.RUNNING
    with pytest.raises(KernelBusyError):
        s.sync()
    s.execute("x")
    assert not fake_kernel.silent_calls


# ── Issue 6 ───────────────────────────────────────────────────
def test_connect_respects_bootstrap_flag(tmp_path, monkeypatch):
    import rnt.session as sess_mod

    created = {}

    def fake_from_url(url):
        k = FakeKernel()
        created["kernel"] = k
        return k

    monkeypatch.setattr(sess_mod.KaggleKernel, "from_url", staticmethod(fake_from_url))
    monkeypatch.setattr(sess_mod.CredentialStore, "save_session", lambda self, s: None)

    url = "https://kkb-production.jupyter-proxy.kaggle.net/k/370/JWE/proxy"

    InteractiveSession.connect(url, project_dir=tmp_path, bootstrap=False)
    assert created["kernel"].silent_calls == []   # no autoreload/bootstrap code run

    created.clear()
    (tmp_path / "rnt.toml").write_text("[bootstrap]\nautoreload=true\n")
    InteractiveSession.connect(url, project_dir=tmp_path, bootstrap=True)
    assert created["kernel"].silent_calls        # bootstrap ran autoreload setup

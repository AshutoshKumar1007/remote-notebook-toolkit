"""CLI coverage for the new M2 control-plane commands (via a fake ControlPlane)."""

from __future__ import annotations

import pytest
from tests.conftest import make_cli_runner as CliRunner

import rnt.cli.control as ctl
from rnt.cli.main import cli
from rnt.kaggle.models import DatasetHit, KernelVersion, OutputFile


class FakeCP:
    def __init__(self):
        self.calls = []

    def _kernel_id_for_session(self, sid):
        return 145

    def search_datasets(self, query, *, page=1, page_size=20, sort_by="RELEVANCE"):
        self.calls.append(("search", query, sort_by))
        return [DatasetHit(ref="me/ds", title="T", owner="me",
                           total_bytes=2 * 1024 * 1024, file_count=1,
                           dataset_id=2, version_id=9, raw={})]

    def list_versions(self, kid):
        return [KernelVersion(6, "v6", "BATCH", "COMPLETE", 120.0, {})]

    def list_session_output(self, session_id, *, page_size=50):
        self.calls.append(("out", session_id))
        return [OutputFile("model.pkl", 2048, None)]

    def list_output_tree(self, session_id):
        self.calls.append(("tree", session_id))
        return [OutputFile("sub/a.csv", 1024, None)]

    def competitions_requiring_acceptance(self, *, kernel_id=None, session_id=None):
        self.calls.append(("rules", kernel_id, session_id))
        return []

    def accept_rules(self, competition_id, *, kernel_id=None, session_id=None):
        self.calls.append(("accept", competition_id))
        return {}


@pytest.fixture
def fake_cp(monkeypatch):
    cp = FakeCP()
    monkeypatch.setattr(ctl, "_control", lambda: cp)
    monkeypatch.setattr(ctl, "_need_sid", lambda run_id: run_id or 370)
    return cp


def test_input_search(fake_cp):
    r = CliRunner().invoke(cli, ["input", "search", "titanic", "--sort", "VOTES"])
    assert r.exit_code == 0
    assert "me/ds" in r.output and "2.0MB" in r.output
    assert fake_cp.calls[0] == ("search", "titanic", "VOTES")


def test_versions(fake_cp):
    r = CliRunner().invoke(cli, ["versions", "--kernel-id", "145"])
    assert r.exit_code == 0
    assert "v6" in r.output and "BATCH" in r.output and "COMPLETE" in r.output


def test_output_ls_flat_uses_session_id(fake_cp):
    r = CliRunner().invoke(cli, ["output", "ls", "--run-id", "370"])
    assert r.exit_code == 0 and "model.pkl" in r.output
    assert ("out", 370) in fake_cp.calls          # session id, not notebook id


def test_output_ls_tree(fake_cp):
    r = CliRunner().invoke(cli, ["output", "ls", "--tree", "--run-id", "370"])
    assert r.exit_code == 0 and "sub/a.csv" in r.output
    assert ("tree", 370) in fake_cp.calls


def test_rules_status_and_accept(fake_cp):
    r = CliRunner().invoke(cli, ["rules", "status", "--kernel-id", "145"])
    assert r.exit_code == 0 and "accepted" in r.output.lower()
    assert ("rules", 145, None) in fake_cp.calls
    r = CliRunner().invoke(cli, ["rules", "accept", "--competition-id", "7"])
    assert r.exit_code == 0 and "Accepted" in r.output
    assert ("accept", 7) in fake_cp.calls

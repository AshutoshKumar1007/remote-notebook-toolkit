"""Phase 5 / §8.1: uniform --json contract — envelope shape, stdout purity,
stderr separation, and stable exit codes."""

from __future__ import annotations

import json

import pytest
from tests.conftest import make_cli_runner as CliRunner

import rnt.cli.control as ctl
from rnt.cli._io import EXIT
from rnt.cli.main import cli
from rnt.kaggle.models import DatasetHit, KernelVersion, OutputFile


class FakeCP:
    def _kernel_id_for_session(self, sid):
        return 145

    def get_quota(self):
        class Q:
            class gpu: remaining_h, used_h, reserved_h, total_h = 20.0, 10.0, 0.0, 30.0
            class tpu: remaining_h, total_h = 0.0, 0.0
            refresh_time = "2026-11-21T00:00:00Z"
        return Q()

    def list_sessions(self):
        from rnt.kaggle.models import SessionList
        return SessionList.from_api({"sessions": [
            {"kernelId": 55, "kernelRunId": 370, "type": "QUICK", "title": "nb"}],
            "quotaLimits": {"gpuInteractive": 1, "gpuBatch": 2}})

    def list_versions(self, kid):
        return [KernelVersion(6, "v6", "BATCH", "COMPLETE", 10.5, {})]

    def search_datasets(self, query, *, page=1, page_size=20, sort_by="RELEVANCE"):
        return [DatasetHit("o/s", "T", "o", 1048576, 2, 1, 2, {})]

    def list_session_output(self, sid, *, page_size=50):
        return [OutputFile("model.pkl", 2048, None)]

    def competitions_requiring_acceptance(self, *, kernel_id=None, session_id=None):
        return []


@pytest.fixture
def fake(monkeypatch):
    cp = FakeCP()
    monkeypatch.setattr(ctl, "_control", lambda: cp)
    monkeypatch.setattr(ctl, "_cached_run_id", lambda: 370)
    return cp


def _json_stdout(result):
    """stdout (not the combined output) must be exactly one JSON object."""
    return json.loads(result.stdout.strip())


# ── success envelope ──────────────────────────────────────────
def test_versions_json_envelope(fake):
    r = CliRunner().invoke(cli, ["--json", "versions", "--kernel-id", "145"])
    assert r.exit_code == EXIT.OK
    env = _json_stdout(r)
    assert env["ok"] is True and env["command"] == "versions"
    v = env["data"]["versions"][0]
    assert v["version_number"] == 6 and v["status"] == "COMPLETE"
    assert "raw" not in v                      # noisy passthrough dropped


def test_top_json_envelope(fake):
    r = CliRunner().invoke(cli, ["--json", "top"])
    assert r.exit_code == 0
    env = _json_stdout(r)
    assert env["ok"] and env["data"]["quota"]["gpu"]["remaining_h"] == 20.0
    assert env["data"]["sessions"][0]["run_id"] == 370


def test_input_search_json(fake):
    r = CliRunner().invoke(cli, ["--json", "input", "search", "titanic"])
    env = _json_stdout(r)
    assert env["data"]["results"][0]["ref"] == "o/s"


def test_output_ls_json_uses_session(fake):
    r = CliRunner().invoke(cli, ["--json", "output", "ls", "--run-id", "370"])
    env = _json_stdout(r)
    assert env["ok"] and env["data"]["run_id"] == 370
    assert env["data"]["files"][0]["path"] == "model.pkl"


def test_rules_status_json(fake):
    r = CliRunner().invoke(cli, ["--json", "rules", "status", "--kernel-id", "145"])
    env = _json_stdout(r)
    assert env["data"]["accepted"] is True and env["data"]["pending"] == []


# ── error envelope + exit codes ───────────────────────────────
def test_json_error_envelope_not_connected(tmp_path, monkeypatch):
    import rnt.auth.credentials as creds_mod
    monkeypatch.setattr(creds_mod, "_CONFIG_DIR", tmp_path)
    r = CliRunner().invoke(cli, ["--json", "url"])
    assert r.exit_code == EXIT.NOT_CONNECTED
    env = _json_stdout(r)
    assert env["ok"] is False
    assert env["error"]["type"] == "not_connected" and env["error"]["code"] == EXIT.NOT_CONNECTED


def test_json_mode_rejects_interactive_down(fake):
    # down without --yes in --json mode must be a structured usage error, not a prompt.
    r = CliRunner().invoke(cli, ["--json", "down", "--run-id", "370"])
    assert r.exit_code == EXIT.USAGE
    env = _json_stdout(r)
    assert env["ok"] is False and env["error"]["type"] == "usage"


# ── stdout purity / stderr separation ─────────────────────────
def test_stdout_is_pure_json_progress_on_stderr(fake, monkeypatch):
    # sync emits a "Syncing..." progress line — it must go to stderr, leaving
    # stdout a single clean JSON object.
    class DevSession:
        def publish(self, opts):
            from types import SimpleNamespace
            return SimpleNamespace(ok=True, to_dict=lambda: {"summary": "+1 ~0 -0"})
    import rnt.cli.main as main_mod
    monkeypatch.setattr(main_mod, "_get_session", lambda *a, **k: DevSession())

    r = CliRunner().invoke(cli, ["--json", "sync"])
    assert r.exit_code == 0
    env = _json_stdout(r)                      # parses => stdout had ONLY json
    assert env["data"]["summary"] == "+1 ~0 -0"
    assert "Syncing" in r.stderr               # progress went to stderr


def test_human_mode_unaffected(fake):
    r = CliRunner().invoke(cli, ["versions", "--kernel-id", "145"])
    assert r.exit_code == 0
    assert "v6" in r.stdout and r.stdout.lstrip()[:1] != "{"   # not JSON

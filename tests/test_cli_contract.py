"""Stage 6 CLI `--json` contract, root parsing, projection, and release-hygiene regressions."""

from __future__ import annotations

import dataclasses
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import click
import pytest
from tests.conftest import FakeKernel, make_cli_runner as CliRunner, mkdir_private

import rnt
import rnt.auth.credentials as creds_mod
import rnt.auth.lifecycle as life_mod
import rnt.cli._io as io_mod
import rnt.cli.control as ctl_mod
import rnt.cli.main as cli_main
from rnt.auth._private_store import (
    PrivateStateStore,
    ScopedCookie,
    StatePermissionError,
    VerifiedAccount,
    WebAuthSnapshot,
)
from rnt.auth.credentials import CredentialStore, KaggleSession
from rnt.cli._io import (
    EXIT,
    RntCommand,
    RntGroup,
    RntRootGroup,
    SCHEMA_VERSION,
    emit,
    fail,
    jsonable,
)
from rnt.cli.main import cli
from rnt.config import ProjectConfig
from rnt.kaggle.control import ControlPlane, DataSourceSeedError
from rnt.kaggle.models import DatasetHit, KernelVersion, OutputFile, SessionInfo, SessionList, QuotaLimits
from rnt.kaggle.state import DataSourceStore
from rnt.kernel.execution import ExecutionResult
from rnt.session import InteractiveSession
from rnt.sync.engine import (
    InterruptError_,
    KernelBusyError,
    ReloadError,
    StaleModuleError,
    SyncAckError,
)
from rnt.sync.state import SnapshotStore, SyncLockError
from rnt.sync.transfer import TransferTooLarge


EXPECTED_COMMAND_PATHS = (
    ("auth login", "login"),
    ("auth logout", "logout"),
    ("auth status", "status"),
    ("commit", "commit"),
    ("connect", "connect"),
    ("diff", "diff"),
    ("disconnect", "disconnect"),
    ("down", "down"),
    ("exec", "exec"),
    ("init", "init"),
    ("input add", "add"),
    ("input add-competition", "add-competition"),
    ("input list", "list"),
    ("input rm", "rm"),
    ("input search", "search"),
    ("interrupt", "interrupt"),
    ("keepalive", "keepalive"),
    ("logs", "logs"),
    ("output ls", "ls"),
    ("ps", "ps"),
    ("pull", "pull"),
    ("repl", "repl"),
    ("restart", "restart"),
    ("rules accept", "accept"),
    ("rules status", "status"),
    ("session set", "set"),
    ("session show", "show"),
    ("snapshot diff", "diff"),
    ("snapshot list", "list"),
    ("snapshot show", "show"),
    ("status", "status"),
    ("sync", "sync"),
    ("sync-status", "sync-status"),
    ("top", "top"),
    ("up", "up"),
    ("url", "url"),
    ("versions", "versions"),
)


def walk_leaf_commands(cmd: click.Command, prefix: tuple[str, ...] = ()) -> list[tuple[str, str]]:
    """Return canonical sorted `(command_path, leaf_name)` entries from Click tree."""
    if isinstance(cmd, click.Group):
        out: list[tuple[str, str]] = []
        for name in sorted(cmd.commands):
            out.extend(walk_leaf_commands(cmd.commands[name], (*prefix, name)))
        return out
    return [(" ".join(prefix), str(cmd.name))]


def walk_all_nodes(cmd: click.Command, prefix: tuple[str, ...] = ()) -> list[tuple[str, click.Command]]:
    out = [(" ".join(prefix), cmd)]
    if isinstance(cmd, click.Group):
        for name in sorted(cmd.commands):
            out.extend(walk_all_nodes(cmd.commands[name], (*prefix, name)))
    return out


def _parse_single_json_stdout(result) -> dict:
    raw = result.stdout
    assert "\ufeff" not in raw
    assert "\x1b" not in raw
    lines = [ln for ln in raw.strip().splitlines() if ln.strip()]
    assert len(lines) == 1, f"Expected exactly 1 JSON document on stdout, got: {raw!r}"
    env = json.loads(lines[0])
    assert env["schema_version"] == SCHEMA_VERSION
    assert isinstance(env["ok"], bool)
    assert "command" in env and "command_path" in env
    if env["ok"]:
        assert result.exit_code == 0
        assert "data" in env
    else:
        assert result.exit_code != 0
        assert env["error"]["code"] == result.exit_code
    return env


def test_registered_cli_command_inventory_and_click_classes():
    actual = tuple(walk_leaf_commands(cli))
    assert len(actual) == 37
    assert actual == EXPECTED_COMMAND_PATHS

    assert isinstance(cli, RntRootGroup)
    for path, node in walk_all_nodes(cli):
        if isinstance(node, click.Group):
            assert isinstance(node, RntGroup), f"Group {path!r} must subclass RntGroup"
        else:
            assert isinstance(node, RntCommand), f"Command {path!r} must subclass RntCommand"


def test_all_37_commands_and_groups_support_json_help_and_unknown_flag_errors():
    runner = CliRunner()
    for path, node in walk_all_nodes(cli):
        parts = path.split() if path else []
        for argv in (["--json", *parts, "--help"], [*parts, "--help", "--json"]):
            r = runner.invoke(cli, argv)
            assert r.exit_code == EXIT.OK, (argv, r.output)
            env = _parse_single_json_stdout(r)
            assert env["ok"] is True
            assert env["command"] == "help"
            assert env["command_path"] == (f"{path} help" if path else "help")
            assert env["data"]["target_command"] == path
            assert "Usage:" in env["data"]["text"]

        if not isinstance(node, click.Group):
            r_bad = runner.invoke(cli, ["--json", *parts, "--bogus-contract-flag"])
            assert r_bad.exit_code == EXIT.USAGE, (path, r_bad.output)
            env_bad = _parse_single_json_stdout(r_bad)
            assert env_bad["ok"] is False
            assert env_bad["command"] == parts[-1]
            assert env_bad["command_path"] == path
            assert env_bad["error"]["type"] == "usage"
            assert env_bad["error"]["reason"] == "unknown_option"


def _seed_legacy_snapshot(proj: Path, rev: str = "abc123456789") -> str:
    snaps = proj / ".rnt" / "snapshots"
    snaps.mkdir(parents=True, exist_ok=True)
    row = {"rev": rev, "created_at": 1700000000.0, "summary": "+1", "state": "synced"}
    (snaps / "index.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    doc = {
        "rev": rev,
        "created_at": 1700000000.0,
        "summary": "+1",
        "run_id": "370",
        "files": {"main.py": {"size": 6, "sha256": "a" * 64}},
    }
    (snaps / f"{rev}.json").write_text(json.dumps(doc), encoding="utf-8")
    return rev


def test_all_37_commands_representative_json_outcomes(tmp_path: Path, monkeypatch):
    cfg = tmp_path / "cfg"
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "main.py").write_text("print('ok')\n", encoding="utf-8")
    (proj / "rnt.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")
    monkeypatch.setenv("RNT_CONFIG_DIR", str(cfg))
    monkeypatch.setattr(life_mod, "resolve_config_dir", lambda config_dir=None: cfg)
    monkeypatch.chdir(proj)

    ps = PrivateStateStore(cfg)
    now = time.time()
    ps.commit_verified_login(
        snapshot=WebAuthSnapshot("g1", (ScopedCookie("ka_sessionid", "tok", ".kaggle.com"),), "UA", now, "xs"),
        account=VerifiedAccount(101, "alice", "Alice", now),
    )
    ps.bind_project(
        project_root=proj,
        account_key="101",
        notebook_id=501,
        owner="alice",
        slug="nb-a",
        notebook_url="https://www.kaggle.com/code/alice/nb-a",
    )
    ps.save_route(
        project_root=proj,
        account_key="101",
        notebook_id=501,
        run_id="370",
        host="kkb-production.jupyter-proxy.kaggle.net",
        proxy_url="https://kkb-production.jupyter-proxy.kaggle.net/k/370/JWE_SECRET/proxy",
        kernel_id="k-1",
        bound_mode="bound",
    )

    fk = FakeKernel()
    sess = InteractiveSession(fk, ProjectConfig.load(proj), proj, run_id="370")
    sess.publish = lambda opts=None: SimpleNamespace(
        ok=True,
        to_dict=lambda: {"ok": True, "summary": "+1", "publication": {"status": "verified"}, "activation": {"policy": "files"}},
    )
    sess.interrupt = lambda wait=True, timeout=30.0: {"interrupted": True, "state": "idle"}
    sess.restart = lambda timeout=60.0: {"restarted": True, "session_changed": True}
    sess.pull_report = lambda *a, **kw: SimpleNamespace(
        files=[], written=[], unchanged=[], matched=[], skipped=[], warnings=[], source="http", dest_dir=proj / "outputs",
        plan=None, to_public_dict=lambda: {"files": [], "count": 0, "source": "http", "dry_run": True},
    )
    monkeypatch.setattr(cli_main, "_get_session", lambda *a, **k: sess)

    class FakeCP:
        def get_quota(self):
            return SimpleNamespace(
                gpu=SimpleNamespace(remaining_h=10.0, used_h=2.0, reserved_h=0.0, total_h=12.0, present=True),
                tpu=SimpleNamespace(remaining_h=0.0, total_h=0.0, present=False),
                refresh_time=None,
            )

        def list_sessions(self):
            return SessionList(
                sessions=[SessionInfo(kernel_id=501, run_id=370, type="INTERACTIVE", title="nb-a")],
                limits=QuotaLimits(gpu_interactive=1, gpu_batch=2),
                total_count=1,
            )

        def session_status_readonly(self):
            return self.list_sessions()

        def resolve_kernel_by_id(self, kid):
            return {"id": kid, "slug": "nb-a", "mostRecentRunId": 370, "dockerImagePinningType": "ORIGINAL"}

        def list_versions(self, kid):
            return [KernelVersion(1, "v1", "QUICK", "COMPLETE", 2.0, {"noisy": 1})]

        def compute_diff(self, kid, ver):
            return {"changed": False}

        def get_session_log(self, sid):
            return "done"

        def quick_save(self, sid):
            return {}

        def keepalive(self, sid):
            return None

        def cancel_session(self, sid):
            return None

        def attach_datasets(self, sid, refs):
            return ([SimpleNamespace(mount_slug="ds", dataset_id=11, version_id=22)], SimpleNamespace(status="verified"))

        def detach_dataset(self, sid, slug):
            return SimpleNamespace(status="verified", warnings=[])

        def attach_competition(self, sid, cid, slug):
            return []

        def list_sources(self, sid):
            return []

        def search_datasets_page(self, q, *, page=1, page_size=10, sort_by="RELEVANCE"):
            from rnt.kaggle.models import SearchPage
            return SearchPage(items=[DatasetHit("u/d", "DS", "u", 10, 1, 11, 22)], page=page, total_results=1, has_more=False)

        def list_session_output_checked(self, sid):
            return SimpleNamespace(files=[OutputFile("pred.csv", 5, None)], complete=True, incomplete_reason=None)

        def competitions_requiring_acceptance(self, **kw):
            return []

        def accept_rules(self, cid, **kw):
            return None

        def update_draft_settings(self, kid, **kw):
            return {}

    monkeypatch.setattr(ctl_mod, "_control", lambda: FakeCP())
    monkeypatch.setattr("rnt.auth.launcher.auth_login", lambda **kw: VerifiedAccount(101, "alice", "Alice", now))
    monkeypatch.setattr("rnt.auth.lifecycle.reconnect_project", lambda **kw: SimpleNamespace(
        to_public_dict=lambda: {"action": "reconnected", "run_id": "370", "kernel_id": "k-1"},
        session=sess,
        binding=ps.get_binding(proj),
        run_id="370",
        warnings=(),
    ))
    monkeypatch.setattr("rnt.auth.lifecycle.attach_proxy_url", lambda *a, **kw: (sess, ps.get_route(proj)))

    snap_rev = _seed_legacy_snapshot(proj)

    cases: list[tuple[str, list[str], int]] = [
        ("auth login", ["auth", "login"], EXIT.OK),
        ("auth logout", ["auth", "logout"], EXIT.OK),
        ("auth status", ["auth", "status", "--local-only"], EXIT.OK),
        ("commit", ["commit", "--quick", "--run-id", "370"], EXIT.OK),
        ("connect", ["connect", "--cached"], EXIT.OK),
        ("diff", ["diff", "--kernel-id", "501", "--version", "1"], EXIT.OK),
        ("disconnect", ["disconnect"], EXIT.OK),
        ("down", ["down", "--run-id", "370", "--yes"], EXIT.OK),
        ("exec", ["exec", "1+1"], EXIT.OK),
        ("init", ["init", "--name", "demo2"], EXIT.OK),
        ("input add", ["input", "add", "u/d", "--run-id", "370"], EXIT.OK),
        ("input add-competition", ["input", "add-competition", "--competition-id", "9", "--mount-slug", "c", "--run-id", "370"], EXIT.OK),
        ("input list", ["input", "list", "--run-id", "370"], EXIT.OK),
        ("input rm", ["input", "rm", "ds", "--run-id", "370"], EXIT.OK),
        ("input search", ["input", "search", "titanic"], EXIT.OK),
        ("interrupt", ["interrupt"], EXIT.OK),
        ("keepalive", ["keepalive", "--run-id", "370", "--once"], EXIT.OK),
        ("logs", ["logs", "--run-id", "370"], EXIT.OK),
        ("output ls", ["output", "ls", "--run-id", "370"], EXIT.OK),
        ("ps", ["ps"], EXIT.OK),
        ("pull", ["pull", "--dry-run"], EXIT.OK),
        ("repl", ["repl"], EXIT.USAGE),
        ("restart", ["restart"], EXIT.OK),
        ("rules accept", ["rules", "accept", "--competition-id", "9", "--kernel-id", "501"], EXIT.OK),
        ("rules status", ["rules", "status", "--kernel-id", "501"], EXIT.OK),
        ("session set", ["session", "set", "--kernel-id", "501", "--no-internet"], EXIT.OK),
        ("session show", ["session", "show", "--kernel-id", "501"], EXIT.OK),
        ("snapshot diff", ["snapshot", "diff", snap_rev], EXIT.OK),
        ("snapshot list", ["snapshot", "list"], EXIT.OK),
        ("snapshot show", ["snapshot", "show", snap_rev], EXIT.OK),
        ("status", ["status", "--local-only"], EXIT.OK),
        ("sync", ["sync", "--dry-run"], EXIT.OK),
        ("sync-status", ["sync-status", "--local-only"], EXIT.OK),
        ("top", ["top"], EXIT.OK),
        ("up", ["up"], EXIT.OK),
        ("url", ["url"], EXIT.OK),
        ("versions", ["versions", "--kernel-id", "501"], EXIT.OK),
    ]
    assert tuple(c[0] for c in cases) == tuple(p for p, _ in EXPECTED_COMMAND_PATHS)

    runner = CliRunner()
    # Keep route cached across disconnect/down for url test
    for cpath, argv, expected_ec in cases:
        if cpath == "down":
            # `auth logout` ran earlier in alphabetical order; restore verified identity + route before testing `down`.
            ps.commit_verified_login(
                snapshot=WebAuthSnapshot("g1b", (ScopedCookie("ka_sessionid", "tok", ".kaggle.com"),), "UA", now, "xs"),
                account=VerifiedAccount(101, "alice", "Alice", now),
            )
        if cpath == "url":
            ps.save_route(
                project_root=proj, account_key="101", notebook_id=501, run_id="370",
                host="kkb-production.jupyter-proxy.kaggle.net",
                proxy_url="https://kkb-production.jupyter-proxy.kaggle.net/k/370/JWE_SECRET/proxy",
                bound_mode="bound",
            )
        r = runner.invoke(cli, ["--json", *argv])
        assert r.exit_code == expected_ec, (cpath, r.output)
        env = _parse_single_json_stdout(r)
        assert env["command_path"] == cpath
        assert env["command"] == cpath.split()[-1]
        assert "JWE_SECRET" not in r.stdout


def test_json_flag_placement_literals_and_ambiguity_guards(tmp_path: Path, monkeypatch):
    cfg = tmp_path / "cfg"
    monkeypatch.setenv("RNT_CONFIG_DIR", str(cfg))
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()

    # Valid leading, subgroup, trailing, duplicate placement
    for argv in (
        ["--json", "auth", "status", "--local-only"],
        ["auth", "--json", "status", "--local-only"],
        ["auth", "status", "--local-only", "--json"],
        ["--json", "auth", "--json", "status", "--local-only", "--json"],
        ["status", "--local-only", "--json"],
    ):
        r = runner.invoke(cli, argv)
        assert r.exit_code == EXIT.OK, (argv, r.output)
        env = _parse_single_json_stdout(r)
        assert env["ok"] is True

    # --version in both orders
    for argv in (["--json", "--version"], ["--version", "--json"]):
        r = runner.invoke(cli, argv)
        assert r.exit_code == 0
        env = _parse_single_json_stdout(r)
        assert env["command"] == "version"
        assert env["command_path"] == "version"
        assert env["data"]["version"] == rnt.__version__ == "0.4.0b2"

    # `--` separator protects literal `--json` as code argument
    seen_code: list[str] = []
    fk = FakeKernel()
    sess = InteractiveSession(fk, ProjectConfig(), tmp_path)

    def _rec_exec(code, **kw):
        seen_code.append(code)
        return ExecutionResult(msg_id="m", got_reply=True, got_idle=True, status="ok")

    sess.execute = _rec_exec
    monkeypatch.setattr(cli_main, "_get_session", lambda *a, **k: sess)

    r_lit_on = runner.invoke(cli, ["--json", "exec", "--", "--json"])
    assert r_lit_on.exit_code == 0
    _parse_single_json_stdout(r_lit_on)
    r_lit_off = runner.invoke(cli, ["exec", "--", "--json"])
    assert r_lit_off.exit_code == 0
    assert not r_lit_off.stdout.strip().startswith("{")
    assert seen_code == ["--json", "--json"]

    # Option values matching `--json` MUST NOT turn JSON mode on
    d1 = tmp_path / "d1"
    d1.mkdir()
    monkeypatch.chdir(d1)
    r_eq = runner.invoke(cli, ["init", "--name=--json"])
    assert r_eq.exit_code == 0 and not r_eq.stdout.lstrip().startswith("{")
    assert 'name = "--json"' in (d1 / "rnt.toml").read_text(encoding="utf-8")

    d2 = tmp_path / "d2"
    d2.mkdir()
    monkeypatch.chdir(d2)
    r_val = runner.invoke(cli, ["init", "--name", "--json"])
    assert r_val.exit_code == 0 and not r_val.stdout.lstrip().startswith("{")
    assert 'name = "--json"' in (d2 / "rnt.toml").read_text(encoding="utf-8")

    # Ambiguous trailing `--json` after unknown command / unknown option MUST NOT assume JSON mode
    r_amb1 = runner.invoke(cli, ["unknowncmd", "--json"])
    assert r_amb1.exit_code == EXIT.USAGE and not r_amb1.stdout.lstrip().startswith("{")
    r_amb2 = runner.invoke(cli, ["commit", "--bogus-opt", "--json"])
    assert r_amb2.exit_code == EXIT.USAGE and not r_amb2.stdout.lstrip().startswith("{")

    # Leading --json malformed commands produce strict JSON usage errors and NEVER echo canary secrets
    secret_canary = "SECRET_CANARY_TOKEN_4242"
    malformed_cases = [
        (["--json"], "", "", "missing_command"),
        (["--json", "auth"], "auth", "auth", "missing_command"),
        (["auth", "--json"], "auth", "auth", "missing_command"),
        (["--json", f"unknown-{secret_canary}"], "", "", "unknown_command"),
        (["--json", "commit", "--quick", f"--message={secret_canary}"], "commit", "commit", "unknown_option"),
        (["--json", "input", "add-competition", "--competition-id", secret_canary, "--mount-slug", "m"], "add-competition", "input add-competition", "invalid_parameter"),
        (["--json", "diff"], "diff", "diff", "missing_parameter"),
        (["--json", "up", "--project-dir", str(tmp_path / secret_canary)], "up", "up", "invalid_parameter"),
    ]
    for argv, exp_leaf, exp_path, exp_reason in malformed_cases:
        r = runner.invoke(cli, argv)
        assert r.exit_code == EXIT.USAGE, (argv, r.output)
        env = _parse_single_json_stdout(r)
        assert env["ok"] is False
        assert env["command"] == exp_leaf
        assert env["command_path"] == exp_path
        assert env["error"]["type"] == "usage"
        assert env["error"]["reason"] == exp_reason
        assert secret_canary not in (r.output + r.stderr)


def test_numeric_flag_validation_rejects_invalid_values_before_session(monkeypatch):
    monkeypatch.setattr(cli_main, "_get_session", lambda *a, **k: (_ for _ in ()).throw(AssertionError("Must not attach session")))
    monkeypatch.setattr(ctl_mod, "_control", lambda: (_ for _ in ()).throw(AssertionError("Must not call ControlPlane")))
    runner = CliRunner()

    invalid = [
        ["--json", "up", "--wait", "nan"],
        ["--json", "up", "--wait", "-1"],
        ["--json", "sync", "--wait", "inf"],
        ["--json", "exec", "1", "--timeout", "0"],
        ["--json", "exec", "1", "--wait", "-0.5"],
        ["--json", "pull", "--max-bytes", "0"],
        ["--json", "pull", "--wait", "nan"],
        ["--json", "interrupt", "--timeout", "0"],
        ["--json", "restart", "--timeout", "-2"],
        ["--json", "auth", "login", "--timeout", "0"],
        ["--json", "keepalive", "--interval", "0"],
        ["--json", "keepalive", "--interval", "nan"],
        ["--json", "input", "search", "x", "--limit", "0"],
        ["--json", "input", "search", "x", "--page", "0"],
        ["--json", "snapshot", "list", "--limit", "0"],
        ["--json", "diff", "--version", "0"],
    ]
    for argv in invalid:
        r = runner.invoke(cli, argv)
        assert r.exit_code == EXIT.USAGE, (argv, r.output)
        env = _parse_single_json_stdout(r)
        assert env["error"]["type"] == "usage"


def test_public_projection_redaction_and_nested_dataclass_safety(tmp_path: Path, monkeypatch):
    @dataclasses.dataclass
    class InnerSecret:
        label: str
        secret: str

        def to_public_dict(self):
            return {"label": self.label}

    @dataclasses.dataclass
    class OuterHolder:
        title: str
        inner: InnerSecret
        raw: dict

    projected = jsonable(OuterHolder("ok", InnerSecret("safe", "SECRET_NESTED_MARKER"), {"dump": 1}))
    assert projected == {"title": "ok", "inner": {"label": "safe"}}
    assert "SECRET_NESTED_MARKER" not in json.dumps(projected)

    # Metadata secret keys case/spelling variants stripped while normal user values survive
    meta_proj = jsonable({"proxyUrl": "http://bad", "Authorization": "Bearer abc", "ok": 1, "name": "cookie.csv"})
    assert meta_proj == {"ok": 1, "name": "cookie.csv"}

    # Unprojected internal secret dataclass rejected cleanly
    ck = ScopedCookie("ka_sessionid", "SECRET_COOKIE", ".kaggle.com")
    with pytest.raises(TypeError):
        jsonable(ck)

    # Non-finite floats, bytes, cyclic containers, colliding keys trigger safe fallback in _io
    for bad in (
        {"x": float("nan")},
        {"x": float("inf")},
        {"b": b"rawbytes"},
        {1: "a", "1": "b"},
        object(),
    ):
        with pytest.raises((ValueError, TypeError)):
            jsonable(bad)

    cyc: dict = {}
    cyc["self"] = cyc
    with pytest.raises(ValueError):
        jsonable(cyc)

    # url --json vs url --reveal --json never duplicates proxy_url
    cfg = tmp_path / "cfg"
    monkeypatch.setenv("RNT_CONFIG_DIR", str(cfg))
    monkeypatch.chdir(tmp_path)
    raw_url = "https://kkb-production.jupyter-proxy.kaggle.net/k/77/JWE_REVEAL_CANARY/proxy"
    CredentialStore(cfg).save_session(KaggleSession.from_url(raw_url), project_root=tmp_path)
    runner = CliRunner()
    r_meta = runner.invoke(cli, ["--json", "url"])
    assert r_meta.exit_code == 0 and "JWE_REVEAL_CANARY" not in (r_meta.output + r_meta.stderr)
    r_rev = runner.invoke(cli, ["--json", "url", "--reveal"])
    env_rev = _parse_single_json_stdout(r_rev)
    assert env_rev["data"]["url"] == raw_url
    assert "proxy_url" not in env_rev["data"]


def test_down_all_partial_auth_unknown_and_cleanup_failures_atomic_json(tmp_path: Path, monkeypatch):
    cfg = tmp_path / "cfg"
    monkeypatch.setenv("RNT_CONFIG_DIR", str(cfg))
    monkeypatch.setattr(life_mod, "resolve_config_dir", lambda config_dir=None: cfg)
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()

    scenarios = [
        (
            {"succeeded": [101], "failed": {102: "rpc_error"}, "unattempted": [], "auth_lost": False, "outcome_unknown": False, "reconciled": {}},
            False,
            EXIT.REMOTE,
            "bulk_cancel_failed",
        ),
        (
            {"succeeded": [101], "failed": {102: "outcome_unknown"}, "unattempted": [103], "auth_lost": False, "outcome_unknown": True, "reconciled": {}},
            False,
            EXIT.REMOTE,
            "outcome_unknown",
        ),
        (
            {"succeeded": [101], "failed": {102: "auth_expired"}, "unattempted": [103], "auth_lost": True, "outcome_unknown": False, "reconciled": {}},
            False,
            EXIT.AUTH,
            "auth_lost",
        ),
        (
            {"succeeded": [101], "failed": {}, "unattempted": [], "auth_lost": False, "outcome_unknown": False, "reconciled": {}},
            True,
            EXIT.ERROR,
            "local_cleanup_failed",
        ),
    ]

    class _FakePS:
        def __init__(self, fail_clear: bool):
            self.fail_clear = fail_clear

        def get_verified_account(self):
            return VerifiedAccount(101, "alice", "Alice", 0.0)

        def get_generation(self):
            return "g"

        def clear_routes_for_run(self, *a, **kw):
            if self.fail_clear:
                raise PermissionError("locked")
            return 1

    import rnt.auth._private_store as ps_mod
    for summary_obj, fail_cleanup, exp_ec, exp_reason in scenarios:
        class _CP:
            def list_sessions(self):
                return SessionList(
                    sessions=[SessionInfo(kernel_id=1, run_id=101, type="INTERACTIVE", title="a")],
                    limits=QuotaLimits(),
                    total_count=1,
                )

            def cancel_sessions_checked(self, targets):
                return dict(summary_obj)

        monkeypatch.setattr(ctl_mod, "_control", lambda: _CP())
        monkeypatch.setattr(ps_mod, "PrivateStateStore", lambda _c: _FakePS(fail_cleanup))
        r = runner.invoke(cli, ["--json", "down", "--all", "--yes"])
        assert r.exit_code == exp_ec, r.output
        env = _parse_single_json_stdout(r)
        assert env["ok"] is False
        assert env["error"]["reason"] == exp_reason
        assert env["data"]["cancelled"] == [101]

    # Empty down --all retains full consistent bulk keys (with verified identity present)
    PrivateStateStore(cfg).commit_verified_login(
        snapshot=WebAuthSnapshot("g1", (ScopedCookie("ka_sessionid", "tok", ".kaggle.com"),), "UA", time.time(), "xs"),
        account=VerifiedAccount(101, "alice", "Alice", time.time()),
    )
    class _EmptyCP:
        def list_sessions(self):
            return SessionList(sessions=[], limits=QuotaLimits(), total_count=0)

    monkeypatch.setattr(ctl_mod, "_control", lambda: _EmptyCP())
    r_empty = runner.invoke(cli, ["--json", "down", "--all", "--yes"])
    assert r_empty.exit_code == 0, r_empty.output
    env_empty = _parse_single_json_stdout(r_empty)
    assert env_empty["ok"] is True
    assert env_empty["data"] == {
        "cancelled": [],
        "failed": {},
        "unattempted": [],
        "reconciled": None,
        "cleanup_failures": {},
        "auth_lost": False,
        "outcome_unknown": False,
    }


def test_status_precedence_disconnect_guard_sync_reasons_and_double_emit_safety(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()

    # Double-emit guard, serialization fallback, and BrokenPipeError never write twice
    st = io_mod._InvocationState(json_mode=True, command="status", command_path="status")
    tok = io_mod._INVOCATION_STATE.set(st)
    seen_writes: list[str] = []
    monkeypatch.setattr(io_mod.click, "echo", lambda msg="", **kw: seen_writes.append(msg))
    try:
        c1 = io_mod._write_json_envelope(lambda: {"schema_version": 1, "ok": True, "data": {"bad": float("nan")}}, command="status", command_path="status", code=0)
        assert c1 == EXIT.ERROR
        assert len(seen_writes) == 1
        fb = json.loads(seen_writes[0])
        assert fb["ok"] is False and fb["error"]["type"] == "serialization_error"
        # Second write ignored cleanly
        c2 = io_mod._write_json_envelope(lambda: {"schema_version": 1, "ok": True, "data": {}}, command="status", command_path="status", code=0)
        assert len(seen_writes) == 1 and c2 == EXIT.ERROR
    finally:
        io_mod._INVOCATION_STATE.reset(tok)

    def _pipe_boom(*a, **kw):
        raise BrokenPipeError("broken")

    st_bp = io_mod._InvocationState(json_mode=True, command="status", command_path="status")
    tok_bp = io_mod._INVOCATION_STATE.set(st_bp)
    monkeypatch.setattr(io_mod.click, "echo", _pipe_boom)
    try:
        c_bp = io_mod._write_json_envelope(lambda: {"schema_version": 1, "ok": True, "data": {}}, command="status", command_path="status", code=0)
        assert c_bp == 0 and st_bp.emitted is True
    finally:
        io_mod._INVOCATION_STATE.reset(tok_bp)

    monkeypatch.undo()
    monkeypatch.chdir(tmp_path)

    # 1. status precedence regardless of failures tuple ordering: local > conflict > auth > remote > not_connected
    def _rep(failures):
        return SimpleNamespace(
            local=SimpleNamespace(error="state_corrupt" if "local:corrupt" in failures else None, legacy_auth_present=False, legacy_session_present=False, project_root=str(tmp_path), binding=None),
            web=SimpleNamespace(checked=True, ready=False, reason="auth_required", account=None, quota_gpu_remaining_h=None, quota_gpu_total_h=None),
            target=SimpleNamespace(run_id=None, kernel_id=None, execution_state="unknown", runtime_continuity="none", reason="multiple_active"),
            setup=SimpleNamespace(mode="explicit_only", reason="not_run"),
            failures=tuple(failures),
            to_public_dict=lambda: {"failures": list(failures)},
        )

    for fails, exp_code in (
        (("target:proxy_not_found", "web:auth_required", "target:multiple_active", "local:corrupt"), EXIT.ERROR),
        (("web:auth_required", "target:multiple_active"), EXIT.CONFLICT),
        (("target:proxy_not_found", "web:auth_required"), EXIT.AUTH),
        (("target:proxy_not_found", "web:timeout"), EXIT.REMOTE),
        (("target:proxy_not_found",), EXIT.NOT_CONNECTED),
    ):
        monkeypatch.setattr(life_mod, "status_report", lambda **kw: _rep(fails))
        r = runner.invoke(cli, ["--json", "status"])
        assert r.exit_code == exp_code
        env = _parse_single_json_stdout(r)
        assert env["ok"] is False

    # 2. disconnect --forget guards StatePermissionError cleanly
    monkeypatch.setattr(CredentialStore, "clear", lambda *a, **kw: (_ for _ in ()).throw(StatePermissionError("acl_error", "Bad ACL")))
    r_disc = runner.invoke(cli, ["--json", "disconnect", "--forget"])
    assert r_disc.exit_code == EXIT.ERROR
    env_disc = _parse_single_json_stdout(r_disc)
    assert env_disc["error"]["type"] == "permission_error"
    assert env_disc["error"]["reason"] == "acl_error"

    # 3. Sync error taxonomy & DataSourceSeedError reasons + safe unexpected Exception fallback
    monkeypatch.setattr(cli_main, "_get_session", lambda *a, **k: SimpleNamespace(
        publish=lambda *pa, **pkw: (_ for _ in ()).throw(KernelBusyError("kernel busy now"))
    ))
    r_busy = runner.invoke(cli, ["--json", "sync"])
    assert r_busy.exit_code == EXIT.CONFLICT
    assert _parse_single_json_stdout(r_busy)["error"]["reason"] == "kernel_busy"

    for exc_obj, exp_ec, exp_reason in (
        (SyncLockError("locked"), EXIT.CONFLICT, "sync_lock_busy"),
        (StaleModuleError("stale"), EXIT.CONFLICT, "stale_module"),
        (SyncAckError("ack"), EXIT.REMOTE, "sync_ack_failed"),
        (ReloadError("reload"), EXIT.REMOTE, "reload_failed"),
        (InterruptError_("int"), EXIT.REMOTE, "interrupt_failed"),
        (TransferTooLarge("big"), EXIT.CONFLICT, "transfer_too_large"),
        (DataSourceSeedError("seed"), EXIT.CONFLICT, "datasource_schema_error"),
        (RuntimeError("UNEXPECTED_CANARY"), EXIT.ERROR, "unexpected_exception"),
    ):
        monkeypatch.setattr(cli_main, "_get_session", lambda *a, _e=exc_obj, **k: (_ for _ in ()).throw(_e))
        r_e = runner.invoke(cli, ["--json", "sync"])
        assert r_e.exit_code == exp_ec
        env_e = _parse_single_json_stdout(r_e)
        assert env_e["error"]["reason"] == exp_reason


def test_snapshot_subdir_resolution_and_cross_home_isolation(tmp_path: Path, monkeypatch):
    proj = tmp_path / "proj"
    sub = proj / "pkg" / "deep"
    sub.mkdir(parents=True)
    (proj / "rnt.toml").write_text('[project]\nname = "snap"\n', encoding="utf-8")
    (proj / "main.py").write_text("x = 1\n", encoding="utf-8")
    _seed_legacy_snapshot(proj)

    monkeypatch.chdir(sub)
    runner = CliRunner()
    r_sub = runner.invoke(cli, ["--json", "snapshot", "list"])
    assert r_sub.exit_code == 0
    assert len(_parse_single_json_stdout(r_sub)["data"]["snapshots"]) == 1
    assert not (sub / ".rnt").exists()

    # Cross-HOME isolation inside the same process
    h1 = tmp_path / "h1"
    h2 = tmp_path / "h2"
    mkdir_private(h1 / ".config")
    mkdir_private(h1 / ".config" / "rnt")
    mkdir_private(h2 / ".config")
    mkdir_private(h2 / ".config" / "rnt")
    monkeypatch.delenv("RNT_CONFIG_DIR", raising=False)
    monkeypatch.setattr(creds_mod, "_CONFIG_DIR", creds_mod._IMPORT_DEFAULT_CONFIG_DIR)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: h1))
    CredentialStore().save_session(
        KaggleSession.from_url("https://kkb-production.jupyter-proxy.kaggle.net/k/111/JWE_H1/proxy"),
        project_root=proj,
    )
    r1 = runner.invoke(cli, ["-vv", "--json", "url"])
    assert r1.exit_code == 0
    assert _parse_single_json_stdout(r1)["data"]["run_id"] == "111"

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: h2))
    r2 = runner.invoke(cli, ["-vv", "--json", "url"])
    assert r2.exit_code == EXIT.NOT_CONNECTED
    assert _parse_single_json_stdout(r2)["error"]["type"] == "not_connected"


def test_real_subprocess_pipe_contract_and_exit_code_parity(tmp_path: Path):
    home = tmp_path / "home"
    proj = tmp_path / "ünicode_proj"
    proj.mkdir()
    (proj / "rnt.toml").write_text('[project]\nname = "u"\n', encoding="utf-8")
    home.mkdir()
    env = dict(os.environ)
    env.pop("PYTHONUTF8", None)
    env.pop("PYTHONIOENCODING", None)
    env["HOME"] = str(home)
    env["USERPROFILE"] = str(home)
    env["RNT_CONFIG_DIR"] = str(home / ".config" / "rnt")

    def _run(argv: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-B", "-c", "from rnt.cli.main import cli; cli()", *argv],
            cwd=str(proj),
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )

    for argv, exp_rc in (
        (["--json", "--version"], 0),
        (["-vv", "--json", "status", "--local-only"], 0),
        (["--json", "commit", "--quick", "--message", "SECRET_ARG_CANARY"], 2),
        (["--json", "down", "--run-id", "0", "--yes"], 2),
        (["--json", "exec", "--", "--json"], 3),
        (["--json", "url"], 3),
        (["--json", "pull", "--transport", "http"], 3),
    ):
        proc = _run(argv)
        assert proc.returncode == exp_rc, (argv, proc.stdout, proc.stderr)
        assert "\ufeff" not in proc.stdout and "\x1b" not in proc.stdout
        assert "SECRET_ARG_CANARY" not in proc.stdout and "SECRET_ARG_CANARY" not in proc.stderr
        parsed = json.loads(proc.stdout.strip())
        assert parsed["schema_version"] == SCHEMA_VERSION
        if exp_rc != 0:
            assert parsed["ok"] is False and parsed["error"]["code"] == exp_rc
            # D10: `error.reason` must always be a non-empty string per docs/cli.md
            assert isinstance(parsed["error"].get("reason"), str) and parsed["error"]["reason"]
            if argv == ["-vv", "--json", "status", "--local-only"]:
                assert "ünicode_proj" in parsed["data"]["local"]["project_root"]
        else:
            assert parsed["ok"] is True

    # D09: Closing stdout pipe consumer before process exit must never exit 120 or emit Tracebacks/finalizer errors
    for pipe_argv, exp_pipe_rc in (
        (["--json", "--help"], 0),
        (["--help"], 0),
        (["--version"], 0),
        (["--json", "exec", "--", "--json"], 3),
    ):
        p_closed = subprocess.Popen(
            [sys.executable, "-B", "-c", "from rnt.cli.main import cli; cli()", *pipe_argv],
            cwd=str(proj),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert p_closed.stdout is not None and p_closed.stderr is not None
        p_closed.stdout.close()
        rc_closed = p_closed.wait(timeout=15)
        err_closed = p_closed.stderr.read()
        assert rc_closed == exp_pipe_rc, (pipe_argv, rc_closed, err_closed)
        assert b"Traceback" not in err_closed and b"Exception ignored" not in err_closed

    # D09 one-effect mutation with closed stdout consumer runs once cleanly in both JSON and human modes
    for mode_idx, extra_flag in enumerate((["--json"], [])):
        one_eff_dir = tmp_path / f"one_effect_pipe_{mode_idx}"
        one_eff_dir.mkdir()
        p_mut = subprocess.Popen(
            [sys.executable, "-B", "-c", "from rnt.cli.main import cli; cli()", *extra_flag, "init", "--name", "pipe_once"],
            cwd=str(one_eff_dir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert p_mut.stdout is not None and p_mut.stderr is not None
        p_mut.stdout.close()
        rc_mut = p_mut.wait(timeout=15)
        err_mut = p_mut.stderr.read()
        assert rc_mut == 0, (extra_flag, rc_mut, err_mut)
        assert b"Traceback" not in err_mut and b"Exception ignored" not in err_mut
        assert 'name = "pipe_once"' in (one_eff_dir / "rnt.toml").read_text(encoding="utf-8")


def test_c12_release_metadata_consistency():
    import importlib.metadata as md

    assert rnt.__version__ == "0.4.0b2"

    repo_root = Path(__file__).resolve().parents[1]
    pyproject_path = repo_root / "pyproject.toml"
    if pyproject_path.is_file():
        try:
            import tomllib  # type: ignore[import-not-found]
        except ModuleNotFoundError:  # Python < 3.11
            import tomli as tomllib  # type: ignore[no-redef]

        doc = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
        proj = doc["project"]
        assert proj["name"] == "remote-notebook-toolkit"
        assert proj["scripts"]["rnt"] == "rnt.cli.main:cli"
        assert proj["version"] == rnt.__version__
        assert proj["requires-python"] == ">=3.9"
        assert proj["license"] == "MIT"
        assert "LICENSE" in proj["license-files"]
        assert proj["authors"] == [
            {"name": "Ashutosh Kumar", "email": "kumarashutosh949520@gmail.com"}
        ]
        urls = proj["urls"]
        assert urls["Homepage"] == "https://github.com/AshutoshKumar1007/remote-notebook-toolkit"
        assert urls["Repository"] == "https://github.com/AshutoshKumar1007/remote-notebook-toolkit"
        assert urls["Issues"] == "https://github.com/AshutoshKumar1007/remote-notebook-toolkit/issues"

        lic_file = repo_root / "LICENSE"
        assert lic_file.is_file()
        lic_text = lic_file.read_text(encoding="utf-8")
        assert "MIT License" in lic_text and "Ashutosh Kumar" in lic_text
        manifest_text = (repo_root / "MANIFEST.in").read_text(encoding="utf-8")
        assert "include LICENSE" in manifest_text

    try:
        dist = md.distribution("remote-notebook-toolkit")
    except md.PackageNotFoundError:
        # A plain source checkout can run without installed distribution metadata.
        assert pyproject_path.is_file()
        return

    meta = dist.metadata
    assert meta["Name"] == "remote-notebook-toolkit"
    assert meta["Version"] == rnt.__version__
    assert meta.get("License-Expression") == "MIT"
    assert "kumarashutosh949520@gmail.com" in (meta.get("Author-email") or "")
    project_urls = meta.get_all("Project-URL") or []
    assert any("https://github.com/AshutoshKumar1007/remote-notebook-toolkit" in u for u in project_urls)
    assert [(ep.name, ep.value) for ep in dist.entry_points if ep.group == "console_scripts"] == [
        ("rnt", "rnt.cli.main:cli")
    ]

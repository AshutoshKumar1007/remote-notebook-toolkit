"""Issue 11 (pull remote-root wiring) and Issue 12 (`rnt url`)."""

from __future__ import annotations

from pathlib import Path

from rnt.config import ProjectConfig
from rnt.session import InteractiveSession
from tests.conftest import FakeKernel, make_cli_runner as CliRunner


# ── Issue 11: remote output root is explicit & configurable ───
def test_config_default_remote_output_dir():
    assert ProjectConfig().remote_output_dir == "/kaggle/working"


def test_config_parses_remote_output_dir(tmp_path):
    (tmp_path / "rnt.toml").write_text(
        '[project]\nname = "demo"\n\n[sync]\nremote_output_dir = "/kaggle/working/outputs"\n'
    )
    cfg = ProjectConfig.load(tmp_path)
    assert cfg.remote_output_dir == "/kaggle/working/outputs"


def test_session_puller_uses_configured_remote_root(tmp_path, fake_kernel):
    cfg = ProjectConfig(remote_output_dir="/kaggle/working/outputs")
    s = InteractiveSession(fake_kernel, cfg, tmp_path)
    # The puller must target the configured remote dir, NOT a path derived from
    # the local output_dir (which caused the redundant nesting in Issue 11).
    assert s._puller.remote_root == "/kaggle/working/outputs"


# ── Issue 12 / Stage 2: `rnt url` safe metadata default + deliberate `--reveal` ──
def test_rnt_url_metadata_default_and_explicit_reveal(tmp_path, monkeypatch):
    import json
    import rnt.auth.credentials as creds_mod
    from rnt.auth.credentials import CredentialStore, KaggleSession
    from rnt.cli.main import cli

    monkeypatch.setattr(creds_mod, "_CONFIG_DIR", tmp_path)
    url = "https://kkb-production.jupyter-proxy.kaggle.net/k/370/SECRET_JWE_MARKER/proxy"
    CredentialStore().save_session(KaggleSession.from_url(url))

    # Default `rnt url` returns metadata only — never echoes capability URL/token.
    res_meta = CliRunner().invoke(cli, ["--json", "url"])
    assert res_meta.exit_code == 0
    assert "SECRET_JWE_MARKER" not in res_meta.output
    data = json.loads(res_meta.stdout)["data"]
    assert data["run_id"] == "370"
    assert data["host"] == "kkb-production.jupyter-proxy.kaggle.net"
    assert data["proxy_configured"] is True

    # Explicit `--reveal` deliberately emits the raw capability URL.
    res_reveal = CliRunner().invoke(cli, ["url", "--reveal"])
    assert res_reveal.exit_code == 0
    assert res_reveal.output.strip() == url


def test_rnt_url_errors_without_session(tmp_path, monkeypatch):
    import rnt.auth.credentials as creds_mod
    from rnt.cli.main import cli

    monkeypatch.setattr(creds_mod, "_CONFIG_DIR", tmp_path)
    result = CliRunner().invoke(cli, ["url"])
    assert result.exit_code == 3   # EXIT.NOT_CONNECTED
    assert "No cached session" in (result.output + result.stderr)

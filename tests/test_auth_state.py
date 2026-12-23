"""Stage 2 regression tests for private state storage, atomic writes, permissions,
generation isolation, legacy handling, and bidirectional project bindings (Plan 07 §5).
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from rnt.auth._private_store import (
    MAX_STATE_BYTES,
    BindingConflictError,
    GenerationConflictError,
    PrivateStateStore,
    ScopedCookie,
    StateCorruptError,
    StatePermissionError,
    StateVersionError,
    VerifiedAccount,
    WebAuthSnapshot,
)
from rnt.auth.credentials import CredentialStore, KaggleSession
from rnt.auth.session_store import SessionStore
from rnt.kaggle.state import DataSourceStore
from tests.conftest import mkdir_private


def _make_snapshot(generation: str = "g1", xsrf: str = "tok_1", *, expires: float | None = None) -> WebAuthSnapshot:
    return WebAuthSnapshot(
        generation=generation,
        cookies=(
            ScopedCookie(name="XSRF-TOKEN", value=xsrf, domain=".kaggle.com", path="/", secure=True, expires=expires),
            ScopedCookie(name="cf_clearance", value="cf_val_1", domain=".kaggle.com", path="/", secure=True, expires=expires),
            ScopedCookie(name="kaggle_session", value="ks_val_1", domain="www.kaggle.com", path="/", secure=True, expires=expires),
        ),
        user_agent="Mozilla/5.0 UnitTestChrome/131.0",
        harvested_at=time.time(),
    )


def _make_account(uid: int = 101, username: str = "alice") -> VerifiedAccount:
    return VerifiedAccount(user_id=uid, username=username, display_name=username.title(), verified_at=time.time())


def test_corrupt_and_unsupported_version_never_overwritten(tmp_path: Path):
    cfg = mkdir_private(tmp_path / "cfg")
    state_file = cfg / "private_state.json"

    # Corrupt JSON preserved & rejected explicitly
    state_file.write_text("{not valid json", encoding="utf-8")
    store = PrivateStateStore(cfg)
    with pytest.raises(StateCorruptError):
        store.load_state()
    assert state_file.read_text(encoding="utf-8") == "{not valid json"

    # Unsupported future version preserved & never silently replaced
    future_payload = json.dumps({"version": 999, "generation": "x", "state_revision": 1})
    state_file.write_text(future_payload, encoding="utf-8")
    with pytest.raises(StateVersionError):
        store.load_state()
    with pytest.raises(StateVersionError):
        store.clear_logout()
    assert json.loads(state_file.read_text(encoding="utf-8"))["version"] == 999


def test_oversized_state_rejected(tmp_path: Path):
    cfg = mkdir_private(tmp_path / "cfg")
    state_file = cfg / "private_state.json"
    state_file.write_text("{" + (" " * (MAX_STATE_BYTES + 64)) + "}", encoding="utf-8")
    store = PrivateStateStore(cfg)
    with pytest.raises(StateCorruptError, match="maximum size"):
        store.load_state()


def test_same_size_atomic_update_and_concurrent_writers_no_tmp_left(tmp_path: Path):
    cfg = tmp_path / "cfg"
    store = PrivateStateStore(cfg)
    # Initialize private state
    store.commit_verified_login(snapshot=_make_snapshot("init", "xsrf_a"), account=_make_account())

    # Same-size mutation bumps generation and revision cleanly
    rev_before, _ = store.load_state()
    store.commit_verified_login(snapshot=_make_snapshot("init2", "xsrf_b"), account=_make_account())
    rev_after, _ = store.load_state()
    assert rev_after["state_revision"] > rev_before["state_revision"]
    assert rev_after["generation"] != rev_before["generation"]

    # Concurrent writers increment revision atomically without losing updates or leaking .tmp files
    def _worker(i: int) -> None:
        store.save_route(
            project_root=tmp_path / f"proj_{i}",
            account_key="101",
            notebook_id=1000 + i,
            run_id=str(5000 + i),
            host="kkb-production.jupyter-proxy.kaggle.net",
            proxy_url=f"https://kkb-production.jupyter-proxy.kaggle.net/k/{5000 + i}/JWE_{i}/proxy",
            bound_mode="bound",
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(_worker, range(12)))

    final_state, _ = store.load_state()
    assert len(final_state["routes"]) == 12
    assert not list(cfg.glob("*.tmp"))


def test_logout_generation_prevents_stale_resurrection(tmp_path: Path):
    cfg = tmp_path / "cfg"
    store = PrivateStateStore(cfg)
    store.commit_verified_login(snapshot=_make_snapshot("g0", "x0"), account=_make_account())
    gen_before_logout = store.get_generation()

    # Concurrent logout clears credentials & rotates generation
    store.clear_logout()

    # Delayed commit using pre-logout generation must be rejected cleanly
    with pytest.raises(GenerationConflictError):
        store.commit_verified_login(
            snapshot=_make_snapshot(gen_before_logout, "x_old"),
            account=_make_account(),
            expected_generation=gen_before_logout,
        )
    assert store.get_web_snapshot() is None
    assert store.get_verified_account() is None


def test_legacy_auth_json_never_promoted_and_legacy_session_isolated(tmp_path: Path):
    cfg = mkdir_private(tmp_path / "cfg")
    (cfg / "auth.json").write_text(
        json.dumps({"cookies": {"XSRF-TOKEN": "legacy", "foo": "bar"}, "xsrf_token": "legacy"}),
        encoding="utf-8",
    )
    (cfg / "session.json").write_text(
        json.dumps({"proxy_url": "https://kkb-production.jupyter-proxy.kaggle.net/k/370/OLD/proxy"}),
        encoding="utf-8",
    )

    s_store = SessionStore(config_dir=cfg)
    assert s_store.is_present() is False
    assert s_store.snapshot() is None
    assert s_store.legacy_auth_present() is True

    c_store = CredentialStore(config_dir=cfg)
    assert c_store.load_session(project_root=tmp_path / "proj") is None
    # Explicit manual migration helper reads legacy session.json on demand
    assert c_store.import_legacy_session().run_id == "370"

    # Logout clears legacy markers and removes legacy files
    s_store.clear(remove_legacy=True)
    assert not (cfg / "auth.json").exists()
    assert not (cfg / "session.json").exists()
    assert s_store.legacy_auth_present() is False


def test_cookie_scoping_expiry_and_ambiguous_xsrf_rejection():
    now = 1_700_000_000.0
    snap = WebAuthSnapshot(
        generation="g1",
        cookies=(
            ScopedCookie(name="XSRF-TOKEN", value="tok%2B1", domain=".kaggle.com", path="/", secure=True, expires=now + 600),
            ScopedCookie(name="expired", value="dead", domain=".kaggle.com", path="/", secure=True, expires=now - 10),
            ScopedCookie(name="other_dom", value="nope", domain=".evil.example", path="/", secure=True, expires=now + 600),
            ScopedCookie(name="wrong_path", value="nope", domain="www.kaggle.com", path="/competitions", secure=True),
            ScopedCookie(name="ok_host", value="yes", domain="www.kaggle.com", path="/api", secure=True),
        ),
        user_agent="UA",
        harvested_at=now,
    )
    jar = snap.cookies_for_url("https://www.kaggle.com/api/i/users.UsersService/GetCurrentUser", now=now)
    assert jar["XSRF-TOKEN"] == "tok%2B1"
    assert jar["ok_host"] == "yes"
    assert "expired" not in jar
    assert "other_dom" not in jar
    assert "wrong_path" not in jar
    assert snap.xsrf_for_url("https://www.kaggle.com/api/i/x", now=now) == "tok+1"

    # Conflicting XSRF tokens across scopes fail closed
    ambig = WebAuthSnapshot(
        generation="g2",
        cookies=(
            ScopedCookie(name="XSRF-TOKEN", value="tokA", domain=".kaggle.com", path="/", secure=True),
            ScopedCookie(name="XSRF-TOKEN", value="tokB", domain="www.kaggle.com", path="/api", secure=True),
        ),
        user_agent="UA",
        harvested_at=now,
    )
    with pytest.raises(ValueError, match="Ambiguous"):
        ambig.xsrf_for_url("https://www.kaggle.com/api/i/x", now=now)


def test_bidirectional_project_binding_uniqueness(tmp_path: Path):
    cfg = tmp_path / "cfg"
    store = PrivateStateStore(cfg)
    p1 = tmp_path / "cv_project"
    p2 = tmp_path / "nlp_project"
    p1.mkdir()
    p2.mkdir()

    b1, _ = store.bind_project(
        project_root=p1,
        account_key="101",
        notebook_id=9001,
        owner="alice",
        slug="vision-nb",
        notebook_url="https://www.kaggle.com/code/alice/vision-nb",
    )
    assert b1.binding_version == 1

    # Second project cannot bind to the same notebook under the same account
    with pytest.raises(BindingConflictError, match="already bound to another project"):
        store.bind_project(
            project_root=p2,
            account_key="101",
            notebook_id=9001,
            owner="alice",
            slug="vision-nb",
            notebook_url="https://www.kaggle.com/code/alice/vision-nb",
        )

    # First project cannot silently switch notebook without rebind=True
    with pytest.raises(BindingConflictError, match="already bound") as exc_rebind:
        store.bind_project(
            project_root=p1,
            account_key="101",
            notebook_id=9002,
            owner="alice",
            slug="other-nb",
            notebook_url="https://www.kaggle.com/code/alice/other-nb",
            rebind=False,
        )
    assert "--rebind" in (exc_rebind.value.remediation or "")

    # Rebind clears previous cached route for p1 only and increments binding_version
    store.save_route(
        project_root=p1,
        account_key="101",
        notebook_id=9001,
        run_id="370",
        host="kkb-production.jupyter-proxy.kaggle.net",
        proxy_url="https://kkb-production.jupyter-proxy.kaggle.net/k/370/JWE/proxy",
    )
    b2, prev = store.bind_project(
        project_root=p1,
        account_key="101",
        notebook_id=9002,
        owner="alice",
        slug="other-nb",
        notebook_url="https://www.kaggle.com/code/alice/other-nb",
        rebind=True,
    )
    assert prev.notebook_id == 9001
    assert b2.binding_version == 2
    assert store.get_route(p1) is None


def test_acl_rejection_on_broad_permissions(tmp_path: Path):
    cfg = tmp_path / "cfg"
    store = PrivateStateStore(cfg)
    store.commit_verified_login(snapshot=_make_snapshot(), account=_make_account())
    sf = cfg / "private_state.json"

    if sys.platform == "win32":
        # Grant Everyone (S-1-1-0) read access via SID so it fails fail-closed
        subprocess.run(["icacls", str(sf), "/grant", "*S-1-1-0:(R)"], check=True, capture_output=True)
        try:
            with pytest.raises(StatePermissionError):
                store.load_state()
        finally:
            subprocess.run(["icacls", str(sf), "/remove", "*S-1-1-0"], check=False, capture_output=True)
    else:
        os.chmod(sf, 0o644)
        with pytest.raises(StatePermissionError):
            store.load_state()


def test_datasource_store_isolates_account_project_and_generation(tmp_path: Path):
    ds = DataSourceStore(tmp_path / "datasources.json")
    src = [{"sourceType": "DATA_SOURCE_TYPE_DATASET_VERSION", "sourceId": 1}]
    ds.set(370, src, account_key="101", project_root=tmp_path / "p1", generation="genA")

    assert ds.get(370, account_key="101", project_root=tmp_path / "p1", generation="genA") == src
    # Different generation invalidates entry cleanly
    assert ds.get(370, account_key="101", project_root=tmp_path / "p1", generation="genB") == []
    # Different account or project sees empty
    assert ds.get(370, account_key="202", project_root=tmp_path / "p1", generation="genA") == []
    assert ds.get(370, account_key="101", project_root=tmp_path / "p2", generation="genA") == []


def test_account_switch_and_logout_revoke_both_route_buckets_and_block_racing_attach(tmp_path: Path, monkeypatch):
    """Regressions for D02 (racing logout attach) and D03 (account switch route revocation)."""
    from types import SimpleNamespace
    import rnt.auth.lifecycle as life_mod
    from rnt.kaggle.rpc import AuthExpired
    from rnt.session import InteractiveSession

    cfg = tmp_path / "cfg"
    p_bound = tmp_path / "proj_bound"
    p_manual = tmp_path / "proj_manual"
    p_bound.mkdir()
    p_manual.mkdir()
    (p_bound / "rnt.toml").write_text('[project]\nname="b"\n', encoding="utf-8")
    (p_manual / "rnt.toml").write_text('[project]\nname="m"\n', encoding="utf-8")

    st_a = PrivateStateStore(cfg)
    sess_a = SessionStore(config_dir=cfg)
    creds_a = CredentialStore(config_dir=cfg)
    # Separate handles representing another client instance reading private state from disk
    st_b = PrivateStateStore(cfg)
    creds_b = CredentialStore(config_dir=cfg)

    url_1 = "https://kkb-production.jupyter-proxy.kaggle.net/k/701/JWE_1/proxy"
    url_2 = "https://kkb-production.jupyter-proxy.kaggle.net/k/702/JWE_2/proxy"

    st_a.commit_verified_login(snapshot=_make_snapshot("g1", "x1"), account=_make_account(1, "acct1"))
    st_a.bind_project(
        project_root=p_bound,
        account_key="1",
        notebook_id=17,
        owner="acct1",
        slug="nb1",
        notebook_url="https://www.kaggle.com/code/acct1/nb1",
    )
    st_a.save_route(
        project_root=p_bound, account_key="1", notebook_id=17, run_id="701",
        host="kkb-production.jupyter-proxy.kaggle.net", proxy_url=url_1, bound_mode="bound",
    )
    st_a.save_route(
        project_root=p_manual, account_key=None, notebook_id=None, run_id="702",
        host="kkb-production.jupyter-proxy.kaggle.net", proxy_url=url_2, bound_mode="manual_unbound",
    )

    # Same-account renewal preserves both active route buckets
    sess_a.save_verified_candidate(_make_snapshot("g1b", "x1b"), _make_account(1, "acct1"))
    assert creds_b.load_session(project_root=p_bound, allow_unbound=False) is not None
    assert creds_b.load_session(project_root=p_manual, allow_unbound=True) is not None

    # Switching to account 2 revokes both bound and manual_unbound routes atomically for all handles
    sess_a.save_verified_candidate(_make_snapshot("g2", "x2"), _make_account(2, "acct2"), allow_account_switch=True)
    assert st_b.get_verified_account().user_id == 2
    assert creds_b.load_session(project_root=p_bound, allow_unbound=False) is None
    assert creds_b.load_session(project_root=p_manual, allow_unbound=True) is None

    # Explicit logout + switch back to account 1 never resurrects old routes
    sess_a.save_verified_candidate(_make_snapshot("g3", "x3"), _make_account(1, "acct1"), allow_account_switch=True)
    st_a.clear_logout()
    st_a.commit_verified_login(snapshot=_make_snapshot("g4", "x4"), account=_make_account(1, "acct1"))
    assert creds_b.load_session(project_root=p_bound, allow_unbound=False) is None
    assert creds_b.load_session(project_root=p_manual, allow_unbound=True) is None

    # D02: Racing clear_logout between connect() and save_route() must abort save and disconnect socket
    disconnected: list[bool] = []
    fake_rpc = SimpleNamespace(call=lambda *a, **kw: (_ for _ in ()).throw(AuthExpired("expired")))

    def _connect_then_logout(*args, **kwargs):
        st_b.clear_logout()
        return SimpleNamespace(
            kernel=SimpleNamespace(kernel_id="k-702"),
            disconnect=lambda: disconnected.append(True),
        )

    monkeypatch.setattr(InteractiveSession, "connect", staticmethod(_connect_then_logout))
    with pytest.raises(GenerationConflictError):
        life_mod.attach_proxy_url(url_2, project_dir=p_manual, config_dir=cfg, rpc=fake_rpc)

    assert disconnected == [True]
    assert st_a.load_state()[0]["logged_out"] is True
    assert creds_a.load_session(project_root=p_manual, allow_unbound=True) is None
    assert creds_b.load_session(project_root=p_manual, allow_unbound=True) is None

    # D02: Racing account switch between connect() and save_route() must also abort save & disconnect
    st_a.commit_verified_login(snapshot=_make_snapshot("g5", "x5"), account=_make_account(1, "acct1"), allow_account_switch=True)
    disconnected_sw: list[bool] = []

    def _connect_then_switch(*args, **kwargs):
        sess_a.save_verified_candidate(_make_snapshot("g6", "x6"), _make_account(2, "acct2"), allow_account_switch=True)
        return SimpleNamespace(
            kernel=SimpleNamespace(kernel_id="k-702"),
            disconnect=lambda: disconnected_sw.append(True),
        )

    monkeypatch.setattr(InteractiveSession, "connect", staticmethod(_connect_then_switch))
    with pytest.raises(GenerationConflictError):
        life_mod.attach_proxy_url(url_2, project_dir=p_manual, config_dir=cfg, rpc=fake_rpc)
    assert disconnected_sw == [True]
    assert creds_b.load_session(project_root=p_manual, allow_unbound=True) is None

    # D02 positive control: Ordinary manual attach succeeds cleanly when state does not race
    disconnected_ok: list[bool] = []
    monkeypatch.setattr(
        InteractiveSession,
        "connect",
        staticmethod(lambda *a, **kw: SimpleNamespace(kernel=SimpleNamespace(kernel_id="k-702"), disconnect=lambda: disconnected_ok.append(True))),
    )
    sess_ok, saved_ok = life_mod.attach_proxy_url(url_2, project_dir=p_manual, config_dir=cfg, rpc=fake_rpc)
    assert not disconnected_ok and saved_ok.bound_mode == "manual_unbound"
    assert creds_b.load_session(project_root=p_manual, allow_unbound=True) is not None

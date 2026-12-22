"""Phase 4: the unified SDK facade (rnt.Rnt)."""

from __future__ import annotations

import pytest

import rnt
from rnt import Rnt, resolve_accelerator
from rnt.kaggle.control import ControlPlane
from rnt.kaggle.models import DatasetHit, KernelVersion, OutputFile, QuotaStats, SessionInfo
from rnt.kaggle.rpc import RpcError
from rnt.kaggle.state import DataSourceStore
from tests.conftest import FakeRPC

_KS = "kernels.KernelsService"
_DS = "datasets.DatasetService"


def _rnt(tmp_path, responses=None, retries=None) -> Rnt:
    cp = ControlPlane(rpc=FakeRPC(responses or {}), state=DataSourceStore(tmp_path / "ds.json"))
    return Rnt(control=cp, retries=retries)


# ── public surface ────────────────────────────────────────────
def test_top_level_exports():
    assert hasattr(rnt, "Rnt") and hasattr(rnt, "connect") and hasattr(rnt, "errors")


def test_resolve_accelerator():
    assert resolve_accelerator("gpu") == "NVIDIA_TESLA_T4"
    assert resolve_accelerator("CPU") == "ACCELERATOR_TYPE_NONE"
    with pytest.raises(ValueError):
        resolve_accelerator("quantum")


def test_namespaces_present(tmp_path):
    r = _rnt(tmp_path)
    for ns in ("sessions", "inputs", "versions", "outputs", "compute", "rules"):
        assert hasattr(r, ns)
    assert isinstance(r.control, ControlPlane)


# ── typed returns, no raw payloads exposed ────────────────────
def test_quota_returns_typed(tmp_path):
    r = _rnt(tmp_path, {f"{_KS}/GetAcceleratorQuotaStatistics": {
        "gpuQuota": {"totalTimeAllowed": "108000s", "timeUsed": "36000s"},
        "tpuQuota": {}, "quotaRefreshTime": "2026-11-21T00:00:00Z"}})
    q = r.quota()
    assert isinstance(q, QuotaStats) and q.gpu.remaining_h == 20.0


def test_sessions_active_typed(tmp_path):
    r = _rnt(tmp_path, {f"{_KS}/ListKernelSessions": {
        "sessions": [{"kernelId": 55, "kernelRunId": 370, "type": "QUICK", "title": "nb"}],
        "quotaLimits": {"gpuInteractive": 1}}})
    active = r.sessions.active()
    assert len(active) == 1 and isinstance(active[0], SessionInfo)
    assert active[0].run_id == 370 and active[0].kernel_id == 55


def test_inputs_search_typed(tmp_path):
    r = _rnt(tmp_path, {f"{_DS}/SearchDatasets": {"datasetList": {"items": [
        {"datasetUrl": "/datasets/o/s", "datasource": {"title": "T", "datasetId": 1,
         "currentDatasetVersionId": 2}}]}}})
    hits = r.inputs.search("titanic", limit=5)
    assert len(hits) == 1 and isinstance(hits[0], DatasetHit) and hits[0].ref == "o/s"


def test_versions_and_outputs_typed(tmp_path):
    r = _rnt(tmp_path, {
        f"{_KS}/ListKernelVersions": {"versions": [
            {"version": {"versionNumber": 6, "versionType": "BATCH"},
             "run": {"status": "COMPLETE"}}]},
        f"{_KS}/ListKernelSessionOutput": {"items": [{"fullPath": "m.pkl", "size": 10}]}})
    vs = r.versions.list(55)
    assert isinstance(vs[0], KernelVersion) and vs[0].version_number == 6
    outs = r.outputs.list(370)
    assert isinstance(outs[0], OutputFile) and outs[0].path == "m.pkl"


# ── facade resolves names / seeds / stays non-destructive ─────
def test_compute_set_accelerator_resolves_name(tmp_path):
    r = _rnt(tmp_path, {f"{_KS}/GetOrCreateKernelSession": {
        "draft": {"sequence": 2, "blob": {"settings": {"language": "LANGUAGE_PYTHON"}}}}})
    r.compute.set_accelerator(145, "gpu")
    p = r.control.rpc.last_payload(f"{_KS}/UpdateKernelDraft")
    assert p["settings"]["accelerator"] == "NVIDIA_TESLA_T4"


def test_compute_set_accelerator_rejects_bad_name(tmp_path):
    with pytest.raises(ValueError):
        _rnt(tmp_path).compute.set_accelerator(145, "nope")


def test_inputs_attach_is_non_destructive(tmp_path):
    rpc = FakeRPC({
        f"{_DS}/GetDatasetByUrl": {"dataset": {
            "datasource": {"datasetId": 100, "currentDatasetVersionId": 200},
            "datasetSlug": "new"}},
        f"{_KS}/ListKernelSessions": {"sessions": [{"kernelId": 55, "kernelRunId": 370}],
                                      "quotaLimits": {}},
        f"{_KS}/GetKernelSessionDataSources": {"dataSources": [
            {"sourceType": "DATA_SOURCE_TYPE_DATASET_VERSION", "sourceId": 1,
             "datasetId": 2, "mountSlug": "keep"}]},
        f"{_KS}/UpdateKernelSession": {}})
    r = Rnt(control=ControlPlane(rpc=rpc, state=DataSourceStore(tmp_path / "ds.json")))
    r.inputs.attach(370, "owner/new")
    pushed = rpc.last_payload(f"{_KS}/UpdateKernelSession")["dataSources"]
    assert {s["mountSlug"] for s in pushed} == {"keep", "new"}


def test_rules_pending_and_accepted(tmp_path):
    r = _rnt(tmp_path, {f"{_KS}/HasAcceptedKernelCompetitionRules":
                        {"competitionsRequiringAcceptance": [{"competitionId": 7}]}})
    assert r.rules.accepted(kernel_id=145) is False
    assert r.rules.pending(kernel_id=145) == [{"competitionId": 7}]


# ── retry policy: KaggleRPC sole retry authority, zero doubling ─
def test_read_op_retried_once_by_kaggle_rpc_and_honors_retries_zero(tmp_path):
    import time
    import httpx
    from rnt.auth._private_store import PrivateStateStore, ScopedCookie, VerifiedAccount, WebAuthSnapshot
    from rnt.auth.session_store import SessionStore
    from rnt.kaggle.rpc import KaggleRPC

    cfg = tmp_path / "cfg"
    snap = WebAuthSnapshot(
        generation="g1",
        cookies=(
            ScopedCookie(name="XSRF-TOKEN", value="xs", domain=".kaggle.com", path="/", secure=True),
            ScopedCookie(name="kaggle_session", value="ks", domain="www.kaggle.com", path="/", secure=True),
        ),
        user_agent="Mozilla/5.0 Chrome/131.0",
        harvested_at=time.time(),
    )
    PrivateStateStore(cfg).commit_verified_login(
        snapshot=snap,
        account=VerifiedAccount(user_id=1, username="u", display_name="U", verified_at=time.time()),
        allow_account_switch=True,
    )

    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, json={"message": "temporarily down"})
        return httpx.Response(200, json={"gpuQuota": {"totalTimeAllowed": "3600s"}, "tpuQuota": {}})

    rpc = KaggleRPC(SessionStore(cfg), transport=httpx.MockTransport(handler))
    r = Rnt(control=ControlPlane(rpc=rpc, state=DataSourceStore(tmp_path / "ds.json")))
    q = r.quota()
    assert calls["n"] == 2 and q.gpu.total_h == 1.0

    # retries=0 disables even KaggleRPC's single retry cleanly (deprecated kwarg honored)
    calls["n"] = 0
    rpc0 = KaggleRPC(SessionStore(cfg), transport=httpx.MockTransport(lambda req: (calls.__setitem__("n", calls["n"] + 1) or httpx.Response(503, json={"message": "down"}))))
    with pytest.warns(DeprecationWarning):
        r0 = Rnt(control=ControlPlane(rpc=rpc0, state=DataSourceStore(tmp_path / "ds2.json")), retries=0)
    with pytest.raises(RpcError):
        r0.quota()
    assert calls["n"] == 1


def test_read_op_not_retried_on_4xx(tmp_path):
    calls = {"n": 0}

    def forbidden(_payload):
        calls["n"] += 1
        raise RpcError("ListKernelSessions", 403, "PERMISSION_DENIED")

    r = _rnt(tmp_path, {f"{_KS}/ListKernelSessions": forbidden})
    with pytest.raises(RpcError):
        r.sessions.list()
    assert calls["n"] == 1             # 403 is not retryable


# ── context manager closes the transport ──────────────────────
def test_context_manager_closes(tmp_path):
    closed = {"v": False}

    class RPC(FakeRPC):
        def close(self):
            closed["v"] = True

    cp = ControlPlane(rpc=RPC(), state=DataSourceStore(tmp_path / "ds.json"))
    with Rnt(control=cp):
        pass
    assert closed["v"] is True


def test_sdk_str_project_dir_and_search_page_contract(tmp_path, monkeypatch):
    from pathlib import Path
    from rnt.config import ProjectConfig, init_config
    from rnt.kaggle.models import SearchPage, SessionList
    from rnt.session import InteractiveSession
    from tests.conftest import FakeKernel
    import rnt.auth.credentials as creds_mod
    import rnt.kernel.connection as conn_mod

    cfg_dir = tmp_path / "cfg"
    proj = tmp_path / "proj"
    proj.mkdir()
    monkeypatch.setattr(creds_mod, "_CONFIG_DIR", cfg_dir)
    monkeypatch.setenv("RNT_CONFIG_DIR", str(cfg_dir))
    monkeypatch.chdir(proj)

    toml_path = init_config(".", "demo")
    assert toml_path == Path("rnt.toml")
    cfg = ProjectConfig.load(".")
    assert cfg.name == "demo"

    r = _rnt(
        tmp_path,
        {
            f"{_KS}/ListKernelSessions": {"sessions": [], "quotaLimits": {"gpuInteractive": 1}},
            f"{_DS}/SearchDatasets": {
                "datasetList": {
                    "totalResults": 1,
                    "items": [
                        {
                            "datasetUrl": "/datasets/o/s",
                            "datasource": {"title": "T", "datasetId": 1, "currentDatasetVersionId": 2},
                        }
                    ],
                },
                "hasMore": False,
            },
        },
    )

    rep = r.status(project_dir=".", local_only=True)
    assert rep.local.project_root is not None
    assert isinstance(r.sessions.list(), SessionList)
    assert r.sessions.status(55) == "inactive"
    page = r.inputs.search_page("titanic", page=1)
    assert isinstance(page, SearchPage) and len(page.items) == 1 and page.has_more is False

    fk = FakeKernel()
    monkeypatch.setattr(conn_mod.KaggleKernel, "from_url", staticmethod(lambda _u: fk))
    sess_direct = InteractiveSession(fk, cfg, ".")
    assert sess_direct.project_dir == proj.resolve()
    sess = r.connect("https://kkb-production.jupyter-proxy.kaggle.net/k/370/JWE_TOK/proxy", project_dir=".")
    assert sess.project_dir == proj.resolve()
    sess.disconnect()

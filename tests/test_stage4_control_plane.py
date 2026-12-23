"""Stage 4 fault reproductions & regressions (ControlPlane, models, search, sources, Rnt)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import httpx
import pytest
from click.testing import CliRunner

import rnt.cli.control as ctl_mod
from rnt import Rnt
from rnt.auth._private_store import PrivateStateStore, ScopedCookie, VerifiedAccount, WebAuthSnapshot
from rnt.auth.session_store import SessionStore
from rnt.cli._io import EXIT
from rnt.cli.main import cli
from rnt.kaggle.control import ControlPlane, DataSourceSeedError, transform_raw_sources
from rnt.kaggle.models import SessionList
from rnt.kaggle.rpc import KaggleRPC, RpcError
from rnt.kaggle.state import DataSourceStore
from tests.conftest import FakeRPC

_KS = "kernels.KernelsService"
_DS = "datasets.DatasetService"


def test_session_list_completeness_rejects_empty_null_dup_and_mismatch_but_allows_quota_zero():
    # Live Kaggle returns {"quotaLimits": {...}} when zero active sessions exist -> complete
    zero_live = SessionList.from_api({"quotaLimits": {"gpuInteractive": 1, "cpuInteractive": 5}})
    assert zero_live.is_complete is True
    assert zero_live.sessions == []

    # Completely bare empty {} lacks inventory structure -> incomplete!
    bare_empty = SessionList.from_api({})
    assert bare_empty.is_complete is False

    # Null/malformed entry -> incomplete!
    null_row = SessionList.from_api({"sessions": [None], "quotaLimits": {}})
    assert null_row.is_complete is False

    # Duplicate run_id=42 matching totalCount=2 -> incomplete!
    dup_rows = SessionList.from_api({
        "sessions": [
            {"kernelId": 1, "kernelRunId": 42},
            {"kernelId": 1, "kernelRunId": 42},
        ],
        "totalCount": 2,
        "quotaLimits": {},
    })
    assert dup_rows.is_complete is False

    # Total count strictly less than returned rows -> incomplete (contradiction)!
    extra_row = SessionList.from_api({
        "sessions": [{}],
        "totalCount": 0,
        "quotaLimits": {},
    })
    assert extra_row.is_complete is False


def test_transform_raw_sources_rejects_malformed_envelopes_and_unsupported_types():
    with pytest.raises(DataSourceSeedError):
        transform_raw_sources({"unexpected": []})

    with pytest.raises(DataSourceSeedError):
        transform_raw_sources({"dataSources": "bad"})

    # Future sourceType with extra required fields must NOT drop unknown keys and pass
    sources, unknown = transform_raw_sources({
        "dataSources": [{"sourceType": "DATA_SOURCE_TYPE_FUTURE", "sourceId": 99, "customField": "x"}]
    })
    assert unknown > 0 or sources == []


def test_detach_missing_and_stale_cache_and_unmapped_session_never_mutate(tmp_path):
    # 1. Unmapped session (_kernel_id_for_session -> None) must refuse, NOT assume []
    rpc_unmapped = FakeRPC({
        f"{_DS}/GetDatasetByUrl": {"dataset": {
            "datasource": {"datasetId": 100, "currentDatasetVersionId": 200},
            "datasetSlug": "new-ds",
        }},
        f"{_KS}/ListKernelSessions": {"sessions": [], "quotaLimits": {"gpuInteractive": 1}},
        f"{_KS}/UpdateKernelSession": {},
    })
    cp_unmapped = ControlPlane(rpc=rpc_unmapped, state=DataSourceStore(tmp_path / "ds1.json"))
    with pytest.raises(DataSourceSeedError):
        cp_unmapped.attach_dataset(999, "owner/new-ds")
    assert rpc_unmapped.payloads_for(f"{_KS}/UpdateKernelSession") == []

    # 2. Removing a nonexistent mount must NOT send UpdateKernelSession(dataSources=[])
    rpc_missing = FakeRPC({
        f"{_KS}/ListKernelSessions": {"sessions": [{"kernelId": 55, "kernelRunId": 123}], "quotaLimits": {}},
        f"{_KS}/GetKernelSessionDataSources": {},
        f"{_KS}/UpdateKernelSession": {},
    })
    cp_missing = ControlPlane(rpc=rpc_missing, state=DataSourceStore(tmp_path / "ds2.json"))
    with pytest.raises(ValueError, match="not attached"):
        cp_missing.detach_dataset(123, "missing")
    assert rpc_missing.payloads_for(f"{_KS}/UpdateKernelSession") == []

    # 3. Stale local cache must NEVER override UI-added source on live session
    store = DataSourceStore(tmp_path / "ds3.json")
    store.set(370, [{"sourceType": "DATA_SOURCE_TYPE_DATASET_VERSION", "sourceId": 1, "datasetId": 2, "mountSlug": "cached"}])
    rpc_ui = FakeRPC({
        f"{_DS}/GetDatasetByUrl": {"dataset": {
            "datasource": {"datasetId": 100, "currentDatasetVersionId": 200},
            "datasetSlug": "new-ds",
        }},
        f"{_KS}/ListKernelSessions": {"sessions": [{"kernelId": 55, "kernelRunId": 370}], "quotaLimits": {}},
        f"{_KS}/GetKernelSessionDataSources": {"dataSources": [
            {"sourceType": "DATA_SOURCE_TYPE_DATASET_VERSION", "sourceId": 5, "datasetId": 6, "mountSlug": "ui-added"}
        ]},
        f"{_KS}/UpdateKernelSession": {},
    })
    cp_ui = ControlPlane(rpc=rpc_ui, state=store)
    cp_ui.attach_dataset(370, "owner/new-ds")
    pushed = rpc_ui.last_payload(f"{_KS}/UpdateKernelSession")["dataSources"]
    assert {s["mountSlug"] for s in pushed} == {"ui-added", "new-ds"}


def test_search_datasets_uses_search_key_and_search_all_preserves_20_item_pages(tmp_path):
    pages = {
        1: {
            "datasetList": {
                "totalResults": 40,
                "items": [
                    {"datasetSlug": f"ds-{i}", "ownerName": "o", "datasource": {"datasetId": 100 + i, "currentDatasetVersionId": 200 + i}}
                    for i in range(1, 21)
                ],
            },
            "hasMore": True,
        },
        2: {
            "datasetList": {
                "totalResults": 40,
                "items": [
                    {"datasetSlug": f"ds-{i}", "ownerName": "o", "datasource": {"datasetId": 100 + i, "currentDatasetVersionId": 200 + i}}
                    for i in range(21, 41)
                ],
            },
            "hasMore": False,
        },
    }
    calls = []

    def search_fn(payload):
        calls.append(dict(payload))
        assert "search" in payload and "query" not in payload
        return pages[payload["page"]]

    rpc = FakeRPC({f"{_DS}/SearchDatasets": search_fn})
    cp = ControlPlane(rpc=rpc, state=DataSourceStore(tmp_path / "ds.json"))
    r = Rnt(control=cp)

    hits_5 = r.inputs.search("titanic", limit=5)
    assert len(hits_5) == 5

    # search_all must consume full 20-item pages rather than losing items 4..20 when page_size=3
    all_25 = r.inputs.search_all("titanic", max_results=25, page_size=3)
    assert [h.dataset_id for h in all_25] == list(range(101, 126))


def test_id_coercion_rejects_bool_float_zero_negative():
    from rnt.kaggle.models import _as_int, SessionInfo

    assert _as_int(1.9) is None or SessionInfo.from_api({"kernelId": 1.9, "kernelRunId": 1}).kernel_id is None
    for bad in (True, False, 0, -5, 1.5):
        s = SessionInfo.from_api({"kernelId": bad, "kernelRunId": bad})
        assert s.kernel_id is None and s.run_id is None


def test_cancel_sessions_checked_auth_loss_marks_attempted_vs_unattempted(tmp_path):
    from rnt.kaggle.rpc import AuthExpired

    calls = []

    def fake_cancel(payload):
        sid = payload["kernelSessionId"]
        calls.append(sid)
        if sid == 2:
            raise AuthExpired("CancelKernelSession", 401)
        return {}

    rpc = FakeRPC({f"{_KS}/CancelKernelSession": fake_cancel})
    cp = ControlPlane(rpc=rpc, state=DataSourceStore(tmp_path / "ds.json"))
    summary = cp.cancel_sessions_checked([1, 2, 3])
    assert summary["succeeded"] == [1]
    assert 2 in summary["failed"]
    assert summary["unattempted"] == [3]  # NOT [2, 3]!


def test_rnt_facade_no_double_retry_and_status_read_only(tmp_path):
    cfg = tmp_path / "cfg"
    snap = WebAuthSnapshot(
        generation="seed",
        cookies=(
            ScopedCookie(name="XSRF-TOKEN", value="tok_1", domain=".kaggle.com", path="/", secure=True),
            ScopedCookie(name="kaggle_session", value="ks_1", domain="www.kaggle.com", path="/", secure=True),
        ),
        user_agent="Mozilla/5.0 UnitTestChrome/131.0",
        harvested_at=time.time(),
    )
    PrivateStateStore(cfg).commit_verified_login(
        snapshot=snap,
        account=VerifiedAccount(user_id=1, username="u", display_name="U", verified_at=time.time()),
        allow_account_switch=True,
    )
    http_calls = {"quota": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("GetAcceleratorQuotaStatistics"):
            http_calls["quota"] += 1
            if http_calls["quota"] == 1:
                return httpx.Response(503, json={"message": "busy"})
            return httpx.Response(200, json={"gpuQuota": {"totalTimeAllowed": "3600s"}, "tpuQuota": {}})
        if req.url.path.endswith("ListKernelSessions"):
            return httpx.Response(200, json={"quotaLimits": {"gpuInteractive": 1}})
        raise AssertionError(f"Unexpected RPC call: {req.url.path}")

    rpc = KaggleRPC(SessionStore(cfg), transport=httpx.MockTransport(handler))
    with Rnt(control=ControlPlane(rpc=rpc, state=DataSourceStore(tmp_path / "ds.json"))) as r:
        q = r.quota()
        assert q.gpu.total_h == 1.0
        # KaggleRPC handles 1 safe-read retry -> MUST NOT multiply retries in Rnt._safe
        assert http_calls["quota"] == 2
        # Rnt.sessions.status MUST project over ListKernelSessions without GetOrCreateKernelSession
        assert r.sessions.status(153668532) == "inactive"


def test_bound_stopped_notebook_supports_versions_session_show_and_rules_and_rejects_conflicts(tmp_path, monkeypatch):
    import rnt.auth.lifecycle as life_mod

    cfg = tmp_path / "cfg"
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "rnt.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")

    snap = WebAuthSnapshot(
        generation="g1",
        cookies=(ScopedCookie(name="XSRF-TOKEN", value="xs", domain=".kaggle.com", path="/", secure=True),),
        user_agent="Mozilla/5.0 Chrome/131.0",
        harvested_at=time.time(),
    )
    ps = PrivateStateStore(cfg)
    ps.commit_verified_login(
        snapshot=snap,
        account=VerifiedAccount(user_id=7, username="bob", display_name="Bob", verified_at=time.time()),
        allow_account_switch=True,
    )
    ps.bind_project(
        project_root=proj,
        account_key="7",
        notebook_id=153668532,
        owner="bob",
        slug="nb",
        notebook_url="https://www.kaggle.com/code/bob/nb",
    )

    monkeypatch.setenv("XDG_CONFIG_HOME", str(cfg.parent))
    monkeypatch.setattr(life_mod, "resolve_config_dir", lambda config_dir=None: cfg)
    monkeypatch.chdir(proj)

    rpc = FakeRPC({
        f"{_KS}/ListKernelSessions": {"quotaLimits": {"gpuInteractive": 1}},
        f"{_KS}/ListKernelVersions": {},
        f"{_KS}/GetKernel": {"id": 153668532, "slug": "nb", "dockerImagePinningType": "ORIGINAL", "mostRecentRunId": 100},
        f"{_KS}/HasAcceptedKernelCompetitionRules": {},
        f"{_KS}/GetOrCreateKernelSession": {
            "draft": {"sequence": 4, "blob": {"settings": {"accelerator": "NVIDIA_TESLA_T4", "isGpuEnabled": True, "isInternetEnabled": True}}},
        },
        f"{_KS}/UpdateKernelDraft": {},
    })
    cp = ControlPlane(rpc=rpc, state=DataSourceStore(tmp_path / "ds.json"))
    monkeypatch.setattr(ctl_mod, "_control", lambda: cp)

    # Stopped bound notebook resolves cleanly with zero GetOrCreate calls
    r_ver = CliRunner().invoke(cli, ["--json", "versions"])
    assert r_ver.exit_code == EXIT.OK
    assert json.loads(r_ver.stdout)["data"]["kernelId"] == 153668532

    r_show = CliRunner().invoke(cli, ["--json", "session", "show"])
    assert r_show.exit_code == EXIT.OK
    show_env = json.loads(r_show.stdout)["data"]
    assert show_env["kernelId"] == 153668532 and show_env["draftIncluded"] is False
    assert rpc.payloads_for(f"{_KS}/GetOrCreateKernelSession") == []

    # Conflicting explicit --kernel-id refused against bound notebook
    r_conf = CliRunner().invoke(cli, ["--json", "versions", "--kernel-id", "999999"])
    assert r_conf.exit_code == EXIT.CONFLICT

    # Internet-only draft update MUST NOT clobber accelerator or synthesize CPU
    r_net = CliRunner().invoke(cli, ["--json", "session", "set", "--no-internet"])
    assert r_net.exit_code == EXIT.OK
    draft_payload = rpc.last_payload(f"{_KS}/UpdateKernelDraft")
    assert draft_payload["settings"]["accelerator"] == "NVIDIA_TESLA_T4"
    assert draft_payload["settings"]["isInternetEnabled"] is False


def test_atomic_multi_input_add_preserves_pins_order_and_blocks_conflicts(tmp_path):
    rpc = FakeRPC({
        f"{_DS}/GetDatasetByUrl": lambda p: {
            "dataset": {
                "datasource": {
                    "datasetId": 10 if p["url"].endswith("a") else 20,
                    "currentDatasetVersionId": 110 if p["url"].endswith("a") else 220,
                },
                "datasetSlug": "ds-a" if p["url"].endswith("a") else "ds-b",
            }
        },
        f"{_KS}/ListKernelSessions": {"sessions": [{"kernelId": 55, "kernelRunId": 370}], "quotaLimits": {}},
        f"{_KS}/GetKernelSessionDataSources": {"dataSources": [
            {"sourceType": "DATA_SOURCE_TYPE_COMPETITION", "sourceId": 9, "mountSlug": "comp-pin", "isSourceIdPinned": True},
        ]},
        f"{_KS}/UpdateKernelSession": {},
    })
    cp = ControlPlane(rpc=rpc, state=DataSourceStore(tmp_path / "ds.json"))
    infos, outcome = cp.attach_datasets(370, ["owner/a", "owner/b"])
    assert len(infos) == 2
    assert outcome.added_slugs == ["ds-a", "ds-b"]
    # Single UpdateKernelSession for entire batch; no unrequested internet flip
    updates = rpc.payloads_for(f"{_KS}/UpdateKernelSession")
    assert len(updates) == 1
    assert "isInternetEnabled" not in updates[0]
    assert [s["mountSlug"] for s in updates[0]["dataSources"]] == ["comp-pin", "ds-a", "ds-b"]
    assert updates[0]["dataSources"][0]["isSourceIdPinned"] is True

    # Invalid dataset URL host rejected BEFORE any UpdateKernelSession
    with pytest.raises(ValueError):
        cp.attach_datasets(370, ["https://evil-kaggle.com/datasets/o/x"])
    assert len(rpc.payloads_for(f"{_KS}/UpdateKernelSession")) == 1


def test_models_bounds_docker_placeholder_and_search_contradictions(tmp_path):
    from rnt.kaggle.models import DockerImageInfo, QuotaStats, flatten_output_tree, parse_docker_images
    from rnt.kaggle.rpc import ProtocolError

    # Live empty {} docker entry + dateCreated parsed without crashing
    imgs = parse_docker_images({
        "selectedVersionType": "DOCKER_IMAGE_VERSION_TYPE_ORIGINAL",
        "images": [
            {"type": "DOCKER_IMAGE_VERSION_TYPE_ORIGINAL", "dateCreated": "2026-11-18T18:24:09Z"},
            {},
        ],
    })
    assert len(imgs) == 2
    assert imgs[0].selected is True and imgs[0].selectable is False and imgs[0].date_created == "2026-11-18T18:24:09Z"
    assert imgs[1].selectable is False

    # Malformed non-finite quota rejected
    with pytest.raises(ValueError):
        QuotaStats.from_api({"gpuQuota": {"totalTimeAllowed": "NaN"}, "tpuQuota": {}})
    q_missing = QuotaStats.from_api({})
    assert q_missing.gpu.present is False

    # Deep nested tree blocked cleanly (> max_depth) rather than RecursionError
    deep: dict = {"name": "leaf", "files": []}
    for i in range(80):
        deep = {"name": f"d{i}", "files": [], "directories": [deep]}
    with pytest.raises(ValueError, match="depth"):
        flatten_output_tree(deep)

    # search_all raises ProtocolError when page=2 returns empty + hasMore=True
    rpc_bad_search = FakeRPC({
        f"{_DS}/SearchDatasets": {"datasetList": {"totalResults": 10, "items": []}, "hasMore": True},
    })
    with pytest.raises(ProtocolError):
        Rnt(control=ControlPlane(rpc=rpc_bad_search, state=DataSourceStore(tmp_path / "ds.json"))).inputs.search_all("titanic")


def test_bulk_cancel_error_restricted_diff_logs_and_commit_allowlist(tmp_path, monkeypatch):
    from rnt.kaggle.control import BulkCancellationError
    from rnt.kaggle.rpc import ForbiddenError

    rpc = FakeRPC({
        f"{_KS}/ListKernelSessions": {
            "sessions": [{"kernelId": 1, "kernelRunId": 10}, {"kernelId": 2, "kernelRunId": 20}],
            "quotaLimits": {},
        },
        f"{_KS}/CancelKernelSession": lambda p: (
            (_ for _ in ()).throw(ForbiddenError("CancelKernelSession", 403, "PERMISSION_DENIED"))
            if p["kernelSessionId"] == 20
            else {}
        ),
        f"{_KS}/ComputeKernelDiff": lambda p: (_ for _ in ()).throw(ForbiddenError("ComputeKernelDiff", 403, "PERMISSION_DENIED")),
        f"{_KS}/GetKernelSessionLog": lambda p: (_ for _ in ()).throw(ForbiddenError("GetKernelSessionLog", 403, "PERMISSION_DENIED")),
    })
    cp = ControlPlane(rpc=rpc, state=DataSourceStore(tmp_path / "ds.json"))
    with pytest.raises(BulkCancellationError) as exc_info:
        Rnt(control=cp).sessions.cancel_all()
    assert exc_info.value.summary["succeeded"] == [10]
    assert 20 in exc_info.value.summary["failed"]

    # Reject unsafe CommitAndRun extras or invalid compute accelerator
    with pytest.raises(ValueError):
        cp.commit(1, "print(1)", "t", 1, compute={"accelerator": "BAD"}, scriptId=999)

    monkeypatch.setattr(ctl_mod, "_control", lambda: cp)
    r_diff = CliRunner().invoke(cli, ["--json", "diff", "--kernel-id", "1", "--version", "1"])
    assert r_diff.exit_code == EXIT.REMOTE
    assert json.loads(r_diff.stdout)["error"]["type"] == "restricted_endpoint"

    r_set_mix = CliRunner().invoke(cli, ["--json", "session", "set", "--kernel-id", "1", "--persist", "--accelerator", "gpu"])
    assert r_set_mix.exit_code == EXIT.USAGE

    r_docker_gate = CliRunner().invoke(cli, ["--json", "session", "set", "--kernel-id", "1", "--docker-image", "31522"])
    assert r_docker_gate.exit_code == EXIT.USAGE

    r_down_mix = CliRunner().invoke(cli, ["--json", "down", "--all", "--run-id", "10", "--yes"])
    assert r_down_mix.exit_code == EXIT.USAGE



def test_cli_top_and_ps_report_incomplete_inventory_warning(monkeypatch) -> None:
    import json
    from click.testing import CliRunner
    from rnt.cli.main import cli
    from rnt.kaggle.models import AcceleratorQuota, QuotaLimits, QuotaStats, SessionList

    q = QuotaStats(
        gpu=AcceleratorQuota(name="gpu", present=True, total_h=10.0, used_h=0.0, reserved_h=0.0),
        tpu=AcceleratorQuota(name="tpu", present=True, total_h=10.0, used_h=0.0, reserved_h=0.0),
        refresh_time="2026-12-22T00:00:00Z",
    )
    incomplete = SessionList(
        sessions=[],
        limits=QuotaLimits(gpu_interactive=1, gpu_batch=2, cpu_interactive=1, cpu_batch=2, tpu_interactive=1, tpu_batch=2),
        total_count=0,
        incomplete_reason="non-empty payload missing sessions array",
        _complete_flag=False,
    )

    class _FakeCP:
        def get_quota(self):
            return q

        def list_sessions(self):
            return incomplete

    import rnt.cli.control as cli_ctrl

    monkeypatch.setattr(cli_ctrl, "_control", lambda: _FakeCP())
    runner = CliRunner()

    res_top_json = runner.invoke(cli, ["--json", "top"])
    assert res_top_json.exit_code == 0, res_top_json.output
    top_env = json.loads(res_top_json.output)
    assert top_env["ok"] is True
    assert top_env["data"]["complete"] is False
    assert "missing sessions array" in top_env["data"]["incomplete_reason"]

    res_ps_json = runner.invoke(cli, ["--json", "ps"])
    assert res_ps_json.exit_code == 0, res_ps_json.output
    ps_env = json.loads(res_ps_json.output)
    assert ps_env["ok"] is True
    assert ps_env["data"]["complete"] is False
    assert "missing sessions array" in ps_env["data"]["incomplete_reason"]

    res_top_txt = runner.invoke(cli, ["top"])
    assert res_top_txt.exit_code == 0
    assert "incomplete" in res_top_txt.output.lower()

    res_ps_txt = runner.invoke(cli, ["ps"])
    assert res_ps_txt.exit_code == 0
    assert "incomplete" in res_ps_txt.output.lower()


def test_down_uses_atomic_clear_routes_for_run_preserving_replacement_routes(tmp_path, monkeypatch) -> None:
    import json
    import time
    from click.testing import CliRunner
    import rnt.auth.lifecycle as life_mod
    import rnt.cli.control as cli_ctrl
    from rnt.auth._private_store import (
        PrivateStateStore,
        ScopedCookie,
        VerifiedAccount,
        WebAuthSnapshot,
    )
    from rnt.cli.main import cli
    from rnt.kaggle.models import QuotaLimits, SessionInfo, SessionList

    cfg = tmp_path / "cfg"
    proj_a = tmp_path / "proj_a"
    proj_b = tmp_path / "proj_b"
    proj_u = tmp_path / "proj_u"
    for p in (proj_a, proj_b, proj_u):
        p.mkdir(parents=True)
        (p / "rnt.toml").write_text("[project]\n", encoding="utf-8")

    monkeypatch.setattr(life_mod, "resolve_config_dir", lambda config_dir=None: cfg)
    monkeypatch.chdir(proj_a)

    store = PrivateStateStore(cfg)
    now = time.time()
    store.commit_verified_login(
        snapshot=WebAuthSnapshot(
            generation="g0",
            cookies=(ScopedCookie(name="ka_sessionid", value="tok", domain=".kaggle.com"),),
            user_agent="ua",
            harvested_at=now,
            explicit_xsrf="x",
        ),
        account=VerifiedAccount(user_id=20220753, username="tester", display_name="Tester", verified_at=now),
    )
    store.bind_project(
        project_root=proj_a,
        account_key="20220753",
        notebook_id=101,
        owner="tester",
        slug="nb-a",
        notebook_url="https://www.kaggle.com/code/tester/nb-a",
    )
    store.bind_project(
        project_root=proj_b,
        account_key="20220753",
        notebook_id=202,
        owner="tester",
        slug="nb-b",
        notebook_url="https://www.kaggle.com/code/tester/nb-b",
    )
    old_url = "https://old.kaggleusercontent.com/k/777/aaa/proxy"
    store.save_route(
        project_root=proj_a,
        account_key="20220753",
        notebook_id=101,
        run_id="777",
        host="old.kaggleusercontent.com",
        proxy_url=old_url,
        bound_mode="bound",
    )
    store.save_route(
        project_root=proj_b,
        account_key="20220753",
        notebook_id=202,
        run_id="888",
        host="keep.kaggleusercontent.com",
        proxy_url="https://keep.kaggleusercontent.com/k/888/bbb/proxy",
        bound_mode="bound",
    )
    # Generation-checked clear_routes_for_run refuses stale generation and preserves replacement generation routes
    from rnt.auth._private_store import GenerationConflictError
    import pytest
    with pytest.raises(GenerationConflictError):
        store.clear_routes_for_run("777", expected_account_key="20220753", expected_generation="stale-gen")
    assert store.get_route(proj_a, expected_account_key="20220753", expected_notebook_id=101) is not None

    # Unconditional clear for run_id=777 removes both bound (proj_a) and unbound (proj_u) routes atomically while leaving run 888 intact
    store.save_route(
        project_root=proj_u,
        account_key="20220753",
        notebook_id=None,
        run_id="777",
        host="old.kaggleusercontent.com",
        proxy_url=old_url,
        bound_mode="unbound",
    )
    removed = store.clear_routes_for_run("777", expected_account_key="20220753", expected_generation=store.get_generation())
    assert removed == 2
    assert store.get_route(proj_a, expected_account_key="20220753", expected_notebook_id=101) is None
    assert store.get_route(proj_u, allow_unbound=True) is None
    assert store.get_route(proj_b, expected_account_key="20220753", expected_notebook_id=202) is not None

    # Re-seed proj_a and proj_u for `777` and exercise `rnt down --run-id 777 --yes`
    store.save_route(
        project_root=proj_a,
        account_key="20220753",
        notebook_id=101,
        run_id="777",
        host="old.kaggleusercontent.com",
        proxy_url=old_url,
        bound_mode="bound",
    )
    store.save_route(
        project_root=proj_u,
        account_key="20220753",
        notebook_id=None,
        run_id="777",
        host="old.kaggleusercontent.com",
        proxy_url=old_url,
        bound_mode="unbound",
    )

    class _FakeCP:
        def session_status_readonly(self):
            return SessionList(
                sessions=[
                    SessionInfo(kernel_id=101, run_id=777, type="INTERACTIVE", title="a", raw={"status": "RUNNING"}),
                    SessionInfo(kernel_id=202, run_id=888, type="INTERACTIVE", title="b", raw={"status": "RUNNING"}),
                ],
                limits=QuotaLimits(),
                total_count=2,
            )

        def cancel_session(self, run_id: int) -> None:
            assert run_id == 777

    monkeypatch.setattr(cli_ctrl, "_control", lambda: _FakeCP())
    runner = CliRunner()
    res = runner.invoke(cli, ["--json", "down", "--run-id", "777", "--yes"])
    assert res.exit_code == 0, res.output
    env = json.loads(res.output)
    assert env["data"]["cancelled"] == [777]

    # proj_a and proj_u cleared for cancelled run 777; proj_b unrelated run 888 untouched
    assert store.get_route(proj_a, expected_account_key="20220753", expected_notebook_id=101) is None
    assert store.get_route(proj_u, allow_unbound=True) is None
    kept_b = store.get_route(proj_b, expected_account_key="20220753", expected_notebook_id=202)
    assert kept_b is not None and kept_b.run_id == "888"


def test_keepalive_rejects_invalid_interval_and_returns_130_on_interrupt(tmp_path, monkeypatch) -> None:
    import time as time_mod
    from click.testing import CliRunner
    import rnt.cli.control as cli_ctrl
    from rnt.cli.main import cli
    from rnt.kaggle.models import QuotaLimits, SessionInfo, SessionList

    calls: list[int] = []

    class _FakeCP:
        def session_status_readonly(self):
            return SessionList(
                sessions=[SessionInfo(kernel_id=10, run_id=555, type="INTERACTIVE", title="x", raw={"status": "RUNNING"})],
                limits=QuotaLimits(),
                total_count=1,
            )

        def keepalive(self, run_id: int) -> None:
            calls.append(run_id)

    monkeypatch.setenv("RNT_CONFIG_DIR", str(tmp_path / "cfg_keepalive"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli_ctrl, "_control", lambda: _FakeCP())
    runner = CliRunner()

    bad0 = runner.invoke(cli, ["keepalive", "--run-id", "555", "--interval", "0"])
    assert bad0.exit_code == 2
    bad_nan = runner.invoke(cli, ["keepalive", "--run-id", "555", "--interval", "nan"])
    assert bad_nan.exit_code == 2
    assert calls == []

    def _raise_interrupt(_secs: float) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(time_mod, "sleep", _raise_interrupt)
    res_int = runner.invoke(cli, ["keepalive", "--run-id", "555", "--interval", "0.5"])
    assert res_int.exit_code == 130
    assert calls == [555]


def test_input_add_batch_failure_makes_zero_update_calls(tmp_path, monkeypatch) -> None:
    from click.testing import CliRunner
    import rnt.cli.control as cli_ctrl
    from rnt.cli.main import cli
    from rnt.kaggle.control import ControlPlane
    from rnt.kaggle.rpc import RpcError

    seen: list[str] = []

    class _FakeRPC:
        def call(self, endpoint, payload=None, *, timeout=30.0):
            seen.append(endpoint)
            if endpoint.endswith("ListKernelSessions"):
                return {
                    "sessions": [
                        {"kernelRunId": 555, "kernelId": 10, "status": "RUNNING", "accelerator": "ACCELERATOR_TYPE_NONE"}
                    ],
                    "totalCount": 1,
                    "quotaLimits": {"gpuInteractive": 1, "gpuBatch": 2, "cpuInteractive": 1, "cpuBatch": 2, "tpuInteractive": 1, "tpuBatch": 2},
                }
            if endpoint.endswith("GetKernelSessionDataSources"):
                return {"dataSources": []}
            if endpoint.endswith("GetDatasetByUrl"):
                url = (payload or {}).get("url", "")
                if "/bad/" in url:
                    raise RpcError(endpoint, 404, "dataset not found: bad/missing")
                return {
                    "dataset": {
                        "datasetSlug": "good",
                        "datasource": {"datasetId": 100, "currentDatasetVersionId": 999},
                    }
                }
            if endpoint.endswith("UpdateKernelSession"):
                raise AssertionError("UpdateKernelSession must never be called on batch lookup failure")
            return {}

    monkeypatch.setenv("RNT_CONFIG_DIR", str(tmp_path / "cfg_keepalive"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli_ctrl, "_control", lambda: ControlPlane(_FakeRPC()))
    runner = CliRunner()
    res = runner.invoke(cli, ["input", "add", "owner/good", "bad/missing", "--run-id", "555"])
    assert res.exit_code != 0
    assert "UpdateKernelSession" not in seen
    assert "bad/missing" in res.output or "not found" in res.output.lower()


def test_readonly_cli_works_with_minimal_fakecp_for_extension_compat(tmp_path, monkeypatch) -> None:
    import json
    from click.testing import CliRunner
    import rnt.cli.control as cli_ctrl
    from rnt.cli.main import cli
    from rnt.kaggle.models import DatasetHit, KernelVersion, OutputFile, QuotaLimits, SessionInfo, SessionList

    class _MinimalFakeCP:
        def list_sessions(self):
            return SessionList(
                sessions=[SessionInfo(kernel_id=10, run_id=555, type="INTERACTIVE", title="x", raw={"status": "RUNNING"})],
                limits=QuotaLimits(),
                total_count=1,
            )

        def search_datasets(self, query: str, *, page: int = 1, page_size: int = 20, sort_by: str = "RELEVANCE"):
            return [
                DatasetHit(
                    ref="z/t",
                    title="Titanic",
                    owner="z",
                    total_bytes=1024,
                    file_count=3,
                    dataset_id=1,
                    version_id=1,
                )
            ]

        def list_versions(self, kernel_id: int):
            return [KernelVersion(version_number=1, version_name="v1", version_type="QUICK", status="COMPLETE", run_seconds=5.0)]

        def list_session_output(self, session_id: int, *, page_size: int = 50):
            return [OutputFile(path="out.csv", size=12, url="https://example/out.csv", file_type="file")]

        def competitions_requiring_acceptance(self, *, kernel_id=None, session_id=None):
            return []

    monkeypatch.setenv("RNT_CONFIG_DIR", str(tmp_path / "cfg_keepalive"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli_ctrl, "_control", lambda: _MinimalFakeCP())
    runner = CliRunner()

    r_search = runner.invoke(cli, ["--json", "input", "search", "titanic", "--limit", "3"])
    assert r_search.exit_code == 0, r_search.output
    s_data = json.loads(r_search.output)["data"]
    assert set(s_data["results"][0].keys()) >= {"ref", "title", "owner", "total_bytes", "file_count", "dataset_id", "version_id"}

    r_ver = runner.invoke(cli, ["--json", "versions", "--kernel-id", "10"])
    assert r_ver.exit_code == 0, r_ver.output
    v_data = json.loads(r_ver.output)["data"]
    assert set(v_data["versions"][0].keys()) >= {"version_number", "version_name", "version_type", "status", "run_seconds"}

    r_out = runner.invoke(cli, ["--json", "output", "ls", "--run-id", "555"])
    assert r_out.exit_code == 0, r_out.output
    o_data = json.loads(r_out.output)["data"]
    assert set(o_data["files"][0].keys()) >= {"path", "size", "url", "file_type"}

    r_rules = runner.invoke(cli, ["--json", "rules", "status", "--kernel-id", "10"])
    assert r_rules.exit_code == 0, r_rules.output
    ru_data = json.loads(r_rules.output)["data"]
    assert set(ru_data.keys()) >= {"accepted", "pending"}



def test_update_kernel_session_preserves_live_is_internet_enabled(tmp_path) -> None:
    from rnt.kaggle.control import ControlPlane
    from rnt.kaggle.state import DataSourceStore

    updates: list[dict] = []
    remote_sources: list[dict] = [
        {
            "sourceType": "DATA_SOURCE_TYPE_DATASET_VERSION",
            "sourceId": 11,
            "datasetId": 1,
            "mountSlug": "existing",
            "isSourceIdPinned": False,
        }
    ]

    class _LiveMetaRPC:
        def call(self, endpoint, payload=None, *, timeout=30.0):
            if endpoint.endswith("ListKernelSessions"):
                return {
                    "sessions": [
                        {
                            "kernelRunId": 700,
                            "kernelId": 70,
                            "status": "RUNNING",
                            "isInternetEnabled": True,
                        }
                    ],
                    "totalCount": 1,
                    "quotaLimits": {"gpuInteractive": 1, "gpuBatch": 2, "cpuInteractive": 5, "cpuBatch": 5, "tpuInteractive": 1, "tpuBatch": 1},
                }
            if endpoint.endswith("GetKernelSessionDataSources"):
                return {"dataSources": list(remote_sources)}
            if endpoint.endswith("GetDatasetByUrl"):
                slug = "second" if "second" in str((payload or {}).get("url", "")) else "added"
                did = 3 if slug == "second" else 2
                return {
                    "dataset": {
                        "datasetSlug": slug,
                        "datasource": {"datasetId": did, "currentDatasetVersionId": did * 11},
                    }
                }
            if endpoint.endswith("UpdateKernelSession"):
                updates.append(dict(payload or {}))
                remote_sources[:] = list((payload or {}).get("dataSources", []))
                return {}
            return {}

    cp = ControlPlane(rpc=_LiveMetaRPC(), state=DataSourceStore(tmp_path / "ds.json"))
    cp.attach_datasets(700, ["owner/added"])
    cp.detach_dataset(700, "existing")
    cp.attach_datasets(700, ["owner/second"], internet=False)

    assert len(updates) == 3
    assert updates[0]["isInternetEnabled"] is True
    assert updates[1]["isInternetEnabled"] is True
    assert updates[2]["isInternetEnabled"] is False


def test_rules_accept_no_replay_and_down_authority_preconditions(tmp_path, monkeypatch) -> None:
    """Regressions for D01 (consent replay), D04 (missing kernelId on down), D05 (explicit down without identity)."""
    import json
    import time
    import httpx
    from click.testing import CliRunner
    import rnt.auth.lifecycle as life_mod
    import rnt.cli.control as cli_ctrl
    from rnt.auth._private_store import PrivateStateStore, ScopedCookie, VerifiedAccount, WebAuthSnapshot
    from rnt.cli.main import cli
    from rnt.kaggle.control import ControlPlane
    from rnt.kaggle.models import QuotaLimits, SessionInfo, SessionList
    from rnt.kaggle.rpc import KaggleRPC

    cfg = tmp_path / "cfg"
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "rnt.toml").write_text('[project]\nname = "d0145"\n', encoding="utf-8")
    monkeypatch.setenv("RNT_CONFIG_DIR", str(cfg))
    monkeypatch.setattr(life_mod, "resolve_config_dir", lambda config_dir=None: cfg)
    monkeypatch.chdir(proj)

    store = PrivateStateStore(cfg)
    now = time.time()
    snap = WebAuthSnapshot("g1", (ScopedCookie("XSRF-TOKEN", "x", ".kaggle.com"), ScopedCookie("session", "s", ".kaggle.com")), "ua", now)
    store.commit_verified_login(snapshot=snap, account=VerifiedAccount(1, "user1", "User 1", now))
    store.bind_project(
        project_root=proj,
        account_key="1",
        notebook_id=17,
        owner="user1",
        slug="nb17",
        notebook_url="https://www.kaggle.com/code/user1/nb17",
    )
    store.save_route(
        project_root=proj,
        account_key="1",
        notebook_id=17,
        run_id="701",
        host="kkb-production.jupyter-proxy.kaggle.net",
        proxy_url="https://kkb-production.jupyter-proxy.kaggle.net/k/701/JWE/proxy",
        bound_mode="bound",
    )

    calls: list[tuple[str, dict]] = []
    mode = "ok"

    def _handler(req: httpx.Request) -> httpx.Response:
        ep = req.url.path.rsplit("/", 1)[-1]
        body = json.loads(req.content)
        calls.append((ep, body))
        if ep == "AcceptKernelCompetitionRules" and mode == "unknown":
            raise httpx.ReadError("lost reply after dispatch", request=req)
        return httpx.Response(200, json={})

    from rnt.auth.session_store import SessionStore
    cp = ControlPlane(rpc=KaggleRPC(store=SessionStore(config_dir=cfg), transport=httpx.MockTransport(_handler)))
    monkeypatch.setattr(cli_ctrl, "_control", lambda: cp)
    runner = CliRunner()

    # D01: Positive control (one POST with kernelId=17)
    calls.clear()
    r_ok = runner.invoke(cli, ["--json", "rules", "accept", "--competition-id", "22"])
    assert r_ok.exit_code == 0, r_ok.output
    assert calls == [("AcceptKernelCompetitionRules", {"competitionId": 22, "kernelId": 17})]

    # D01: Unknown reply must execute ONCE and return exit 7 outcome_unknown (NEVER fall back to sessionId)
    mode = "unknown"
    calls.clear()
    r_unk = runner.invoke(cli, ["--json", "rules", "accept", "--competition-id", "22"])
    assert r_unk.exit_code == 7, r_unk.output
    env_unk = json.loads(r_unk.stdout)
    assert env_unk["ok"] is False and env_unk["error"]["reason"] == "outcome_unknown"
    assert calls == [("AcceptKernelCompetitionRules", {"competitionId": 22, "kernelId": 17})]
    mode = "ok"

    # D01: Unbound/unconnected refusal and invalid target make ZERO acceptance RPCs
    p_unbound = tmp_path / "unbound"
    p_unbound.mkdir()
    (p_unbound / "rnt.toml").write_text('[project]\nname="unb"\n', encoding="utf-8")
    calls.clear()
    with monkeypatch.context() as mp:
        mp.chdir(p_unbound)
        r_unb = runner.invoke(cli, ["--json", "rules", "accept", "--competition-id", "22"])
    assert r_unb.exit_code == 3 and not calls

    # D04: Implicit bound `down` must refuse missing/null, mismatched, partial, and duplicate inventory
    for bad_inv, exp_ec in (
        (SessionList.from_api({"sessions": [{"kernelRunId": 701}], "totalCount": 1}), 6),
        (SessionList.from_api({"sessions": [{"kernelId": 18, "kernelRunId": 701}], "totalCount": 1}), 6),
        (SessionList.from_api({"sessions": [{"kernelId": 17, "kernelRunId": 701}], "totalCount": 2}), 7),
        (SessionList.from_api({"sessions": [{"kernelId": 17, "kernelRunId": 701}, {"kernelId": 17, "kernelRunId": 701}], "totalCount": 2}), 7),
    ):
        calls.clear()
        with monkeypatch.context() as mp:
            mp.setattr(cp, "list_sessions", lambda _i=bad_inv: _i)
            r_down_bad = runner.invoke(cli, ["--json", "down", "--yes"])
        assert r_down_bad.exit_code == exp_ec, (bad_inv, r_down_bad.output)
        assert not calls
        assert store.get_route(proj, expected_account_key="1", expected_notebook_id=17) is not None

    # D04 positive control: verified matching kernel_id == 17 succeeds
    inv_good = SessionList(
        sessions=[SessionInfo(kernel_id=17, run_id=701, type="INTERACTIVE", title="x")],
        limits=QuotaLimits(),
        total_count=1,
    )
    calls.clear()
    with monkeypatch.context() as mp:
        mp.setattr(cp, "list_sessions", lambda: inv_good)
        r_down_ok = runner.invoke(cli, ["--json", "down", "--yes"])
    assert r_down_ok.exit_code == 0, r_down_ok.output
    assert calls == [("CancelKernelSession", {"kernelSessionId": 701})]

    # D05: Explicit `down --run-id 987 --yes` with web snapshot but missing verified account must fail closed
    store.mutate(lambda s: s.update({"account": None}))
    calls.clear()
    r_no_id = runner.invoke(cli, ["--json", "down", "--run-id", "987", "--yes"])
    assert r_no_id.exit_code == 4, r_no_id.output
    assert json.loads(r_no_id.stdout)["error"]["reason"] == "identity_unknown"
    assert not calls

    # D05: Mid-flight generation change (racing logout during confirmation) refuses dispatch
    store.commit_verified_login(snapshot=snap, account=VerifiedAccount(1, "user1", "User 1", now))

    def _confirm_and_logout(_prompt: str) -> bool:
        store.clear_logout()
        return True

    calls.clear()
    with monkeypatch.context() as mp:
        mp.setattr("click.confirm", _confirm_and_logout)
        r_race_down = runner.invoke(cli, ["down", "--run-id", "987"])
    assert r_race_down.exit_code == 4 and not calls

    # D05: Unconfirmed --run-id also refused without dispatch, confirmed with identity succeeds
    store.commit_verified_login(snapshot=snap, account=VerifiedAccount(1, "user1", "User 1", now))
    r_no_yes = runner.invoke(cli, ["--json", "down", "--run-id", "987"])
    assert r_no_yes.exit_code == 2 and not calls

    r_exp_ok = runner.invoke(cli, ["--json", "down", "--run-id", "987", "--yes"])
    assert r_exp_ok.exit_code == 0, r_exp_ok.output
    assert calls == [("CancelKernelSession", {"kernelSessionId": 987})]

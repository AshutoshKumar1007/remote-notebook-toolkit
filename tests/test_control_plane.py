"""Issues 2, 3, 13 (data sources) + Issue 1 draft accelerator."""

from __future__ import annotations

import pytest

from rnt.kaggle.control import (
    ControlPlane,
    DataSourceSeedError,
    build_draft_settings,
    transform_raw_sources,
)
from rnt.kaggle.models import _as_int
from rnt.kaggle.state import DataSourceStore
from tests.conftest import FakeRPC

_KS = "kernels.KernelsService"
_DS = "datasets.DatasetService"


# ── Issue 13: ID normalization ────────────────────────────────
def test_as_int_normalizes_str_and_int():
    assert _as_int("370459324") == 370459324
    assert _as_int(370459324) == 370459324
    assert _as_int(None) is None
    assert _as_int("not-a-number") is None
    assert _as_int(True) is None  # guard against bool sneaking through


def test_kernel_id_for_session_matches_across_str_int(tmp_path):
    rpc = FakeRPC({f"{_KS}/ListKernelSessions": {
        "sessions": [{"kernelId": 145494757, "kernelRunId": 370459324, "type": "QUICK"}],
        "quotaLimits": {},
    }})
    cp = ControlPlane(rpc=rpc, state=DataSourceStore(tmp_path / "ds.json"))
    # session id arrives as a str (as cached in session.json) — must still match.
    assert cp._kernel_id_for_session("370459324") == 145494757
    assert cp._kernel_id_for_session(370459324) == 145494757
    assert cp._kernel_id_for_session(999) is None


# ── Issue 13: schema transformer ──────────────────────────────
def test_transform_documented_dataset_shape():
    raw = {"dataSources": [{
        "databundle": {"datasetInfo": {"datasetId": 42, "datasetVersionId": 99,
                                       "datasetSlug": "my-ds"}},
        "mountSlug": "my-ds",
    }]}
    sources, unknown = transform_raw_sources(raw)
    assert unknown == 0
    assert sources == [{
        "sourceType": "DATA_SOURCE_TYPE_DATASET_VERSION",
        "sourceId": 99, "datasetId": 42, "mountSlug": "my-ds", "isSourceIdPinned": False,
    }]


def test_transform_raw_shapes_from_appjs_serializer():
    # Shapes grounded in Kaggle Web's A(e)/R(e) serializer (schema spec).
    raw = {"dataSources": [
        {  # dataset
            "sourceType": "DATASET",
            "databundle": {"datasetInfo": {"datasetId": 42, "datasetSlug": "ds"}},
            "databundleVersion": {"datasetVersionInfo": {"datasetVersionId": 99}},
            "mountSlug": "ds", "isPinned": True,
        },
        {  # competition
            "sourceType": "COMPETITION",
            "databundle": {"competitionInfo": {"competitionId": 7}},
            "mountSlug": "titanic",
        },
        {  # model instance
            "sourceType": "MODEL_INSTANCE_VERSION",
            "databundle": {"modelInstanceInfo": {"modelInstanceId": 500, "modelId": 12}},
            "slug": "bert",
        },
        {  # notebook output
            "sourceType": "NOTEBOOK_OUTPUT", "sourceId": 888, "mountSlug": "prev-out",
        },
    ]}
    sources, unknown = transform_raw_sources(raw)
    assert unknown == 0
    by_type = {s["sourceType"]: s for s in sources}
    assert by_type["DATA_SOURCE_TYPE_DATASET_VERSION"] == {
        "sourceType": "DATA_SOURCE_TYPE_DATASET_VERSION", "sourceId": 99,
        "datasetId": 42, "mountSlug": "ds", "isSourceIdPinned": True}
    assert by_type["DATA_SOURCE_TYPE_COMPETITION"]["sourceId"] == 7
    model = by_type["DATA_SOURCE_TYPE_MODEL_INSTANCE_VERSION"]
    assert model["sourceId"] == 500 and model["modelId"] == 12 and model["mountSlug"] == "bert"
    assert by_type["DATA_SOURCE_TYPE_KERNEL_VERSION"]["sourceId"] == 888


def test_transform_dataset_version_fallback_chain():
    # No datasetVersionInfo -> fall back to databundleInfo.currentDatabundleVersionId.
    raw = {"items": [{
        "sourceType": "DATASET",
        "databundle": {"datasetInfo": {"datasetId": 1},
                       "databundleInfo": {"currentDatabundleVersionId": 333}},
        "databundleVersion": {},
        "mountSlug": "d",
    }]}
    sources, unknown = transform_raw_sources(raw)
    assert unknown == 0
    assert sources[0]["sourceId"] == 333 and sources[0]["datasetId"] == 1


def test_transform_passthrough_valid_and_counts_unknown():
    raw = {"dataSources": [
        {"sourceType": "DATA_SOURCE_TYPE_COMPETITION", "sourceId": 7, "mountSlug": "titanic"},
        {"totally": "unrecognized"},
    ]}
    sources, unknown = transform_raw_sources(raw)
    assert sources == [{"sourceType": "DATA_SOURCE_TYPE_COMPETITION",
                        "sourceId": 7, "mountSlug": "titanic"}]
    assert unknown == 1


# ── Issue 3: accelerator no longer hardcoded / forced ─────────
def test_set_datasources_omits_accelerator_when_none(tmp_path):
    rpc = FakeRPC()
    cp = ControlPlane(rpc=rpc, state=DataSourceStore(tmp_path / "ds.json"))
    cp.set_datasources(370459324, [{"sourceType": "DATA_SOURCE_TYPE_COMPETITION",
                                    "sourceId": 1, "mountSlug": "c"}])
    payload = rpc.last_payload(f"{_KS}/UpdateKernelSession")
    assert "accelerator" not in payload   # <- the whole point of Issue 3
    assert payload["dataSources"][0]["sourceId"] == 1


def test_set_datasources_includes_accelerator_when_explicit(tmp_path):
    rpc = FakeRPC()
    cp = ControlPlane(rpc=rpc, state=DataSourceStore(tmp_path / "ds.json"))
    cp.set_datasources(370459324, [], accelerator="NVIDIA_TESLA_P100")
    assert rpc.last_payload(f"{_KS}/UpdateKernelSession")["accelerator"] == "NVIDIA_TESLA_P100"


# ── Issue 2/13: seeding prevents the accidental wipe ──────────
def _attach_rpc(existing_raw):
    return FakeRPC({
        f"{_DS}/GetDatasetByUrl": {"dataset": {
            "datasource": {"datasetId": 100, "currentDatasetVersionId": 200},
            "datasetSlug": "new-ds"}},
        f"{_KS}/ListKernelSessions": {
            "sessions": [{"kernelId": 55, "kernelRunId": 370, "type": "QUICK"}],
            "quotaLimits": {}},
        f"{_KS}/GetKernelSessionDataSources": existing_raw,
        f"{_KS}/UpdateKernelSession": {},
    })


def test_attach_seeds_existing_sources_before_pushing(tmp_path):
    # Session already has one dataset attached (via the UI); local cache empty.
    existing_raw = {"dataSources": [{
        "sourceType": "DATA_SOURCE_TYPE_DATASET_VERSION", "sourceId": 11,
        "datasetId": 10, "mountSlug": "pre-existing"}]}
    rpc = _attach_rpc(existing_raw)
    cp = ControlPlane(rpc=rpc, state=DataSourceStore(tmp_path / "ds.json"))

    cp.attach_dataset(370, "owner/new-ds")

    pushed = rpc.last_payload(f"{_KS}/UpdateKernelSession")["dataSources"]
    slugs = {s["mountSlug"] for s in pushed}
    assert slugs == {"pre-existing", "new-ds"}   # existing NOT wiped (Issue 2)


def test_attach_refuses_to_wipe_unreconstructable_sources(tmp_path):
    # Live session has sources we can't parse -> must abort, never wipe.
    existing_raw = {"dataSources": [{"mysteryShape": True}, {"another": 1}]}
    rpc = _attach_rpc(existing_raw)
    cp = ControlPlane(rpc=rpc, state=DataSourceStore(tmp_path / "ds.json"))

    with pytest.raises(DataSourceSeedError):
        cp.attach_dataset(370, "owner/new-ds")
    # Crucially, no destructive UpdateKernelSession was sent.
    assert rpc.payloads_for(f"{_KS}/UpdateKernelSession") == []


def test_attach_always_prefers_live_sources_over_stale_cache(tmp_path):
    store = DataSourceStore(tmp_path / "ds.json")
    store.set(370, [{"sourceType": "DATA_SOURCE_TYPE_DATASET_VERSION",
                     "sourceId": 1, "datasetId": 2, "mountSlug": "stale-cached"}])
    rpc = _attach_rpc({
        "dataSources": [{"sourceType": "DATA_SOURCE_TYPE_DATASET_VERSION",
                         "sourceId": 9, "datasetId": 8, "mountSlug": "live-ui-ds"}]
    })
    cp = ControlPlane(rpc=rpc, state=store)
    cp.attach_dataset(370, "owner/new-ds")
    # Live GetKernelSessionDataSources is authoritative even when cache exists
    assert len(rpc.payloads_for(f"{_KS}/GetKernelSessionDataSources")) >= 1
    pushed = rpc.last_payload(f"{_KS}/UpdateKernelSession")["dataSources"]
    assert {s["mountSlug"] for s in pushed} == {"live-ui-ds", "new-ds"}


# ── Issue 1: draft accelerator ────────────────────────────────
def test_build_draft_settings_preserves_and_sets_gpu():
    existing = {"dockerImageVersionId": 31508, "language": "LANGUAGE_PYTHON",
                "sourceType": "EDITOR_TYPE_NOTEBOOK"}
    s = build_draft_settings(existing, "NVIDIA_TESLA_T4", internet=True)
    assert s["dockerImageVersionId"] == 31508      # preserved
    assert s["accelerator"] == "NVIDIA_TESLA_T4"
    assert s["isGpuEnabled"] is True
    assert s["isInternetEnabled"] is True


def test_build_draft_settings_cpu_not_gpu():
    s = build_draft_settings({}, "ACCELERATOR_TYPE_NONE")
    assert s["isGpuEnabled"] is False


def test_set_draft_accelerator_issues_updatekerneldraft(tmp_path):
    rpc = FakeRPC({f"{_KS}/GetOrCreateKernelSession": {
        "draft": {"sequence": 2, "blob": {"settings": {
            "dockerImageVersionId": 31508, "language": "LANGUAGE_PYTHON"}}},
        "sessionId": 370, "sessionStatus": "RUNNING"}})
    cp = ControlPlane(rpc=rpc, state=DataSourceStore(tmp_path / "ds.json"))
    cp.set_draft_accelerator(145494757, "NVIDIA_TESLA_T4")
    p = rpc.last_payload(f"{_KS}/UpdateKernelDraft")
    assert p["kernelId"] == 145494757
    assert p["sequence"] == 2
    assert p["settings"]["accelerator"] == "NVIDIA_TESLA_T4"
    assert p["settings"]["dockerImageVersionId"] == 31508  # merged, not clobbered

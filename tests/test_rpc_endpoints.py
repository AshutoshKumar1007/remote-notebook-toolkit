"""M2 Phase 3: RPC endpoint payloads, response models, and registry integrity."""

from __future__ import annotations

import inspect

import pytest

from rnt.kaggle import registry
from rnt.kaggle.control import ControlPlane
from rnt.kaggle.models import (
    flatten_output_tree,
    parse_dataset_hits,
    parse_docker_images,
    parse_output_files,
    parse_versions,
)
from rnt.kaggle.state import DataSourceStore
from tests.conftest import FakeRPC

_KS = "kernels.KernelsService"
_DS = "datasets.DatasetService"
_RV = "users.RecentlyViewedService"


def _cp(tmp_path, responses=None):
    return ControlPlane(rpc=FakeRPC(responses or {}), state=DataSourceStore(tmp_path / "ds.json"))


# ── registry integrity ───────────────────────────────────────
def test_every_registered_sdk_method_exists():
    for e in registry.REGISTRY:
        if e.sdk_method:
            assert hasattr(ControlPlane, e.sdk_method), f"missing {e.sdk_method}"


def test_registry_has_no_duplicate_methods():
    fulls = [e.full for e in registry.REGISTRY]
    assert len(fulls) == len(set(fulls))


def test_registry_lookup_and_filters():
    assert registry.get("ListKernelSessions").sdk_method == "list_sessions"
    assert registry.get(f"{_KS}/UpdateKernelDraft").verification == registry.LIVE
    # Still-unverified endpoints are honestly flagged for live capture.
    unverified = {e.method for e in registry.needs_live_capture()}
    assert {"ComputeKernelDiff", "GetKernelSessionLog", "UpdateDockerImageVersion",
            "GetDatasetSuggestions", "AcceptKernelCompetitionRules"} <= unverified


def test_m2_live_audit_endpoints_no_longer_unverified():
    # Regression guard: the 5 endpoints corrected from the M2 live audit must
    # stay LIVE and never silently slip back to UNVERIFIED.
    for method in ("SearchDatasets", "ListKernelVersions", "UpdateKernelPersistence",
                   "HasAcceptedKernelCompetitionRules", "ListKernelSessionOutput",
                   "ListKernelSessionOutputFilesHierarchical"):
        assert registry.get(method).verification == registry.LIVE, method


def test_registry_identifiers_use_session_id_for_outputs():
    for method in ("ListKernelSessionOutput", "ListKernelSessionOutputFilesHierarchical"):
        assert "kernelSessionId" in registry.get(method).identifiers


def test_captured_endpoints_not_marked_unverified():
    # Anything we actually saw on the wire must not be UNVERIFIED.
    for e in registry.REGISTRY:
        if e.evidence.startswith("captured_traffic.json") and "empty" not in e.evidence:
            assert e.verification != registry.UNVERIFIED


# ── payload construction ──────────────────────────────────────
def test_commit_payload_uses_bundle_shape(tmp_path):
    # Live/bundle ground truth: cloud batch runner needs script text + sequence.
    cp = _cp(tmp_path)
    cp.commit(145, "print(1)", "run-1", 3, compute={"accelerator": "NVIDIA_TESLA_T4"})
    p = cp.rpc.last_payload(f"{_KS}/CommitAndRun")
    assert p["scriptId"] == 145 and p["newText"] == "print(1)"
    assert p["newTitle"] == "run-1" and p["sequence"] == 3
    assert p["compute"] == {"accelerator": "NVIDIA_TESLA_T4"}
    assert "kernelId" not in p and "title" not in p   # old wrong shape gone


def test_quick_save_payload(tmp_path):
    cp = _cp(tmp_path)
    cp.quick_save(370)
    assert cp.rpc.last_payload(f"{_KS}/CompleteQuickSession") == {"kernelSessionId": 370}


def test_set_persistence_payload_is_boolean(tmp_path):
    # Live ground truth: enablePersistence bool, NOT a 'persistence' enum string.
    cp = _cp(tmp_path)
    cp.set_persistence(145, files_and_variables=True)
    p = cp.rpc.last_payload(f"{_KS}/UpdateKernelPersistence")
    assert p == {"kernelId": 145, "enablePersistence": True}
    cp.set_persistence(145, files_and_variables=False)
    assert cp.rpc.last_payload(f"{_KS}/UpdateKernelPersistence")["enablePersistence"] is False


def test_search_datasets_payload(tmp_path):
    cp = _cp(tmp_path, {f"{_DS}/SearchDatasets": {"datasetList": {"items": []}}})
    cp.search_datasets("titanic", page=2, page_size=10, sort_by="VOTES")
    assert cp.rpc.last_payload(f"{_DS}/SearchDatasets") == {
        "search": "titanic", "page": 2, "pageSize": 10, "sortBy": "VOTES"}


def test_recently_viewed_payload(tmp_path):
    cp = _cp(tmp_path, {f"{_RV}/GetRecentlyViewedItems": {"recentlyViewedItems": [{"id": 1}]}})
    out = cp.recently_viewed(20220753, item_count=5)
    assert cp.rpc.last_payload(f"{_RV}/GetRecentlyViewedItems")["userId"] == 20220753
    assert out == [{"id": 1}]


def test_competition_rules_live_shape(tmp_path):
    # Target is the notebook/session; response is competitionsRequiringAcceptance[].
    cp = _cp(tmp_path, {f"{_KS}/HasAcceptedKernelCompetitionRules":
                        {"competitionsRequiringAcceptance": []}})
    assert cp.has_accepted_rules(kernel_id=145) is True
    assert cp.rpc.last_payload(f"{_KS}/HasAcceptedKernelCompetitionRules") == {"kernelId": 145}

    cp2 = _cp(tmp_path, {f"{_KS}/HasAcceptedKernelCompetitionRules":
                         {"competitionsRequiringAcceptance": [{"competitionId": 3136}]}})
    assert cp2.has_accepted_rules(session_id=370) is False
    assert cp2.rpc.last_payload(f"{_KS}/HasAcceptedKernelCompetitionRules") == {
        "kernelSessionId": 370}


def test_has_accepted_rules_requires_target(tmp_path):
    with pytest.raises(ValueError):
        _cp(tmp_path).has_accepted_rules()


def test_attach_competition_seeds_and_is_non_destructive(tmp_path):
    rpc = FakeRPC({
        f"{_KS}/ListKernelSessions": {"sessions": [{"kernelId": 55, "kernelRunId": 370}],
                                      "quotaLimits": {}},
        f"{_KS}/GetKernelSessionDataSources": {"dataSources": [
            {"sourceType": "DATA_SOURCE_TYPE_DATASET_VERSION", "sourceId": 1,
             "datasetId": 2, "mountSlug": "keep"}]},
        f"{_KS}/UpdateKernelSession": {},
    })
    cp = ControlPlane(rpc=rpc, state=DataSourceStore(tmp_path / "ds.json"))
    cp.attach_competition(370, 888, "titanic")
    pushed = rpc.last_payload(f"{_KS}/UpdateKernelSession")["dataSources"]
    slugs = {s["mountSlug"] for s in pushed}
    assert slugs == {"keep", "titanic"}         # pre-existing dataset preserved
    assert "accelerator" not in rpc.last_payload(f"{_KS}/UpdateKernelSession")  # Issue 3


# ── response models (live shapes) ─────────────────────────────
def test_parse_versions_nested_live_shape():
    vs = parse_versions({"versions": [
        {"version": {"versionNumber": 6, "versionType": "BATCH"},
         "run": {"status": "COMPLETE", "title": "Titanic Tutorial",
                 "runInfo": {"runTimeSeconds": 10.57}}}]})
    v = vs[0]
    assert v.version_number == 6 and v.version_type == "BATCH"
    assert v.status == "COMPLETE" and v.version_name == "Titanic Tutorial"
    assert v.run_seconds == 10.57          # not None -> no more "vNone"


def test_parse_dataset_hits_live_shape():
    hits = parse_dataset_hits({"datasetList": {"totalResults": 787323, "items": [
        {"datasetUrl": "/datasets/owner/slug", "datasetSlug": "slug",
         "ownerName": "owner", "datasetSize": 10054309,
         "datasource": {"title": "Dataset Title", "datasetId": 2806930,
                        "currentDatasetVersionId": 4843221}}]}})
    assert len(hits) == 1                   # not 0 — the real defect
    h = hits[0]
    assert h.ref == "owner/slug" and h.title == "Dataset Title"
    assert h.dataset_id == 2806930 and h.version_id == 4843221
    assert h.total_bytes == 10054309


def test_parse_docker_images_marks_selection():
    imgs = parse_docker_images({"images": [
        {"type": "DOCKER_IMAGE_VERSION_TYPE_ORIGINAL", "versionId": 31508},
        {"type": "DOCKER_IMAGE_VERSION_TYPE_LATEST", "versionId": 40000}],
        "selectedVersionType": "DOCKER_IMAGE_VERSION_TYPE_ORIGINAL"})
    sel = [i for i in imgs if i.selected]
    assert len(sel) == 1 and sel[0].version_id == 31508


def test_flatten_output_tree_live_root():
    # Live root has top-level directories + files; file entries carry fullPath.
    tree = {"files": [{"fullPath": "a.csv", "size": 10, "fileType": "file"}],
            "directories": [{"name": "sub",
                             "files": [{"fullPath": "sub/b.txt", "size": 5}]}]}
    rows = flatten_output_tree(tree)
    assert sorted(r.path for r in rows) == ["a.csv", "sub/b.txt"]


def test_list_session_output_uses_session_id(tmp_path):
    cp = _cp(tmp_path, {f"{_KS}/ListKernelSessionOutput": {
        "items": [{"fullPath": "model.pkl", "fileType": "file", "size": 100}]}})
    rows = cp.list_session_output(370459408)
    assert cp.rpc.last_payload(f"{_KS}/ListKernelSessionOutput") == {
        "kernelSessionId": 370459408, "pageSize": 50}   # NOT kernelId (was 403)
    assert [r.path for r in rows] == ["model.pkl"]


def test_list_output_tree_uses_session_id(tmp_path):
    cp = _cp(tmp_path, {f"{_KS}/ListKernelSessionOutputFilesHierarchical": {
        "directories": [], "files": [{"fullPath": "model.pkl", "size": 100}]}})
    rows = cp.list_output_tree(370459408)
    assert cp.rpc.last_payload(f"{_KS}/ListKernelSessionOutputFilesHierarchical") == {
        "kernelSessionId": 370459408}
    assert [r.path for r in rows] == ["model.pkl"]


# ── every public control method is registered (traceability) ──
def test_public_rpc_methods_are_registered():
    registered = {e.sdk_method for e in registry.REGISTRY if e.sdk_method}
    # sanity: the methods we added this milestone are all catalogued
    for name in ("commit", "quick_save", "list_versions", "search_datasets",
                 "list_output_tree", "set_persistence", "has_accepted_rules",
                 "list_docker_images", "recently_viewed"):
        assert name in registered, f"{name} not in registry"

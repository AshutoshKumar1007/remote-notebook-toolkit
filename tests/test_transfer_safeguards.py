"""Handover §5.3 transfer safeguards + archive path safety.

  #1 cumulative pull budget      -> select_within_budget
  #2 bounded-memory pull         -> decode_pull_stream (streams via temp files)
  #3 SHA-256 handshake           -> create_bundle sha + decode_pull_stream verify
  #4 push preflight              -> preflight_push_size + SyncEngine ordering
  path safety                    -> _safe_members drops traversal/absolute members
"""

from __future__ import annotations

import base64
import hashlib
import io
import tarfile
from pathlib import Path

import pytest

from rnt.artifacts import pull as pullmod
from rnt.artifacts.destination import StagingArea, validate_portable_rel_path
from rnt.artifacts.plan import (
    ArtifactIntegrityError,
    ArtifactItem,
    ArtifactPortabilityError,
    PullPlan,
    normalize_relative_posix_path,
    select_within_budget,
)
from rnt.artifacts.pull import decode_framed_pull
from rnt.sync import engine as enginemod
from rnt.sync.transfer import (
    MAX_PUSH_BYTES,
    Bundle,
    TransferTooLarge,
    create_bundle,
    preflight_push_size,
)


# ── #3 push: bundle carries a correct digest of the raw archive ─
def test_create_bundle_sha_matches_decoded_bytes(tmp_path):
    (tmp_path / "a.py").write_text("print(1)\n")
    (tmp_path / "b.py").write_text("print(2)\n")
    bundle = create_bundle(tmp_path, ["a.py", "b.py"])
    assert isinstance(bundle, Bundle)
    raw = base64.b64decode(bundle.b64)
    assert hashlib.sha256(raw).hexdigest() == bundle.sha256
    assert bundle.num_files == 2


# ── #4 push preflight ─────────────────────────────────────────
def test_preflight_push_size_raises_over_limit(tmp_path):
    (tmp_path / "big.bin").write_bytes(b"\0" * 2048)
    with pytest.raises(TransferTooLarge):
        preflight_push_size(tmp_path, ["big.bin"], limit=1024)


def test_preflight_push_size_ok_under_limit(tmp_path):
    (tmp_path / "small.bin").write_bytes(b"\0" * 100)
    assert preflight_push_size(tmp_path, ["small.bin"], limit=1024) == 100


def test_default_push_limit_is_20mb():
    assert MAX_PUSH_BYTES == 20 * 1024 * 1024


def test_sync_runs_preflight_before_compression(tmp_path, monkeypatch):
    """The preflight must gate create_bundle — never compress an oversized
    payload (5.3 #4 ordering)."""
    from rnt.kernel.execution import ExecutionResult
    from rnt.sync.engine import SyncEngine

    class HelperOKKernel:
        exec_state = "idle"
        connected = True
        def execute_silent(self, code, *, timeout=60):
            out = "__rnt_helper_present__" if "_rnt_apply_bundle" in code else ""
            return ExecutionResult(msg_id="x", got_reply=True, got_idle=True,
                                   outputs=[__import__("rnt.kernel.execution", fromlist=["StreamOutput"]).StreamOutput("stdout", out)])

    (tmp_path / "f.py").write_text("x=1\n")
    eng = SyncEngine(HelperOKKernel(), sync_root=tmp_path, rnt_dir=tmp_path / ".rnt")

    monkeypatch.setattr(eng, "get_remote_manifest_and_epoch", lambda paths: ({}, "epoch"))
    compressed = {"called": False}
    def boom(*a, **k):
        raise TransferTooLarge("too big")
    def spy_bundle(*a, **k):
        compressed["called"] = True
        return Bundle("", "", 0, 0)
    monkeypatch.setattr(enginemod, "preflight_push_size", boom)
    monkeypatch.setattr(enginemod, "create_bundle_from_blobs", spy_bundle)

    with pytest.raises(TransferTooLarge):
        eng.sync()
    assert compressed["called"] is False   # aborted before compression


# ── #1 cumulative pull budget ─────────────────────────────────
def test_select_within_budget_cumulative():
    files = [{"path": "a", "size": 10}, {"path": "b", "size": 10}, {"path": "c", "size": 10}]
    selected, skipped = select_within_budget(files, limit=25)
    assert [f["path"] for f in selected] == ["a", "b"]   # 20 <= 25, third would be 30
    assert [f["path"] for f in skipped] == ["c"]


def test_select_within_budget_skips_single_oversized():
    files = [{"path": "huge", "size": 999}, {"path": "ok", "size": 1}]
    selected, skipped = select_within_budget(files, limit=10)
    assert [f["path"] for f in selected] == ["ok"]
    assert [f["path"] for f in skipped] == ["huge"]


# ── #2/#3 framed pull decode: stream to disk + verify sha ─────
def _framed_lines(
    files: dict[str, bytes],
    *,
    op_id: str = "op1234567890",
    sha_override: str | None = None,
    drop_end: bool = False,
) -> tuple[PullPlan, list[str]]:
    items = [ArtifactItem(path=k, size=len(v)) for k, v in files.items()]
    plan = PullPlan(
        source="ws",
        run_id="1",
        remote_root="/kaggle/working",
        dest_dir=".",
        patterns=("*",),
        overwrite_policy="conflict",
        allow_partial=False,
        include_synced=False,
        byte_limit=25 * 1024 * 1024,
        file_limit=100,
        discovery_complete=True,
        symlink_visibility="excluded",
        matched=items,
        selected=items,
        requested_bytes=sum(len(v) for v in files.values()),
        selected_bytes=sum(len(v) for v in files.values()),
    )
    lines = [
        f'{pullmod._P2_START_MARK} {{"v": 2, "op": "{op_id}", "count": {len(items)}, "total_bytes": {plan.selected_bytes}}}'
    ]
    for idx, (name, data) in enumerate(files.items()):
        lines.append(f'{pullmod._P2_FILE_MARK} {{"idx": {idx}, "path": "{name}", "size": {len(data)}}}')
        for i in range(0, len(data), 4):
            b64 = base64.b64encode(data[i:i + 4]).decode("ascii")
            lines.append(f"{pullmod._P2_CHUNK_MARK} {idx} {b64}")
        sha = sha_override or hashlib.sha256(data).hexdigest()
        lines.append(f'{pullmod._P2_FEND_MARK} {{"idx": {idx}, "bytes": {len(data)}, "sha256": "{sha}", "mtime_ns": 1}}')
    if not drop_end:
        lines.append(f'{pullmod._P2_END_MARK} {{"v": 2, "op": "{op_id}", "count": {len(items)}, "total_bytes": {plan.selected_bytes}}}')
    return plan, lines


def test_decode_framed_pull_roundtrip(tmp_path):
    files = {"out/result.csv": b"col\n1\n", "log.txt": b"done\n"}
    plan, lines = _framed_lines(files)
    dest = tmp_path / "outputs"
    with StagingArea(dest) as st:
        nbytes, shas = decode_framed_pull(lines, op_id="op1234567890", plan=plan, staging=st)
        res = st.publish_all(overwrite_policy="conflict", result_template=pullmod.PullResult(
            source="ws", run_id="1", remote_root="/kaggle/working", dest_dir=str(dest)
        ))
    assert nbytes == len(b"col\n1\n") + len(b"done\n")
    assert set(shas) == {"out/result.csv", "log.txt"}
    assert (dest / "out" / "result.csv").read_bytes() == b"col\n1\n"
    assert (dest / "log.txt").read_bytes() == b"done\n"
    assert len(res.files) == 2


def test_decode_framed_pull_rejects_sha_mismatch_and_missing_end(tmp_path):
    plan, bad_sha_lines = _framed_lines({"a.txt": b"hello"}, sha_override="0" * 64)
    with StagingArea(tmp_path / "outputs") as st:
        with pytest.raises(ArtifactIntegrityError, match="integrity check failed"):
            decode_framed_pull(bad_sha_lines, op_id="op1234567890", plan=plan, staging=st)

    plan2, drop_end_lines = _framed_lines({"a.txt": b"hello"}, drop_end=True)
    with StagingArea(tmp_path / "outputs2") as st2:
        with pytest.raises(ArtifactIntegrityError, match="Incomplete pull transfer"):
            decode_framed_pull(drop_end_lines, op_id="op1234567890", plan=plan2, staging=st2)


# ── path safety & Windows portability ─────────────────────────
@pytest.mark.parametrize(
    "bad_name",
    ["../evil.py", "/abs.py", "nested/../x.py", "sub\\..\\evil.py", "C:\\evil.py", "ckpt:step=10.pt", "CON.txt"],
)
def test_portable_path_validation_rejects_unsafe_and_windows_names(bad_name):
    with pytest.raises(ArtifactPortabilityError):
        validate_portable_rel_path(bad_name, enforce_windows_names=True)


def test_normalize_relative_posix_path_allows_clean_paths():
    assert normalize_relative_posix_path("ok/a.py") == "ok/a.py"

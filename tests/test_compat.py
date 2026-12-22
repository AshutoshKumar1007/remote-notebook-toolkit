"""Issue 8 (Python 3.12+ compat: imp shim + tarfile data filter) and Issue 10
(import cache invalidation). The remote helper is plain Python, so we exec it
here and exercise it directly — real coverage, not string-matching alone."""

from __future__ import annotations

import base64
import hashlib
import io
import sys
import tarfile

import pytest

from rnt.session import _IMP_POLYFILL
from rnt.sync import remote_helper


# ── Issue 8: imp polyfill works on a runtime without `imp` (3.12+) ──
def test_imp_polyfill_installs_shim(monkeypatch):
    # Ensure a clean slate, then run the exact code rnt injects remotely.
    monkeypatch.delitem(sys.modules, "imp", raising=False)
    ns: dict = {}
    exec(_IMP_POLYFILL, ns)
    assert "imp" in sys.modules
    import imp  # noqa: E402  — resolves to our shim on 3.12+
    assert callable(imp.reload)
    imp.acquire_lock(); imp.release_lock()  # must not raise
    monkeypatch.delitem(sys.modules, "imp", raising=False)


# ── Remote helper: load it the way the kernel would ───────────
@pytest.fixture
def helper_ns(capsys):
    ns: dict = {}
    exec(remote_helper.REMOTE_HELPER_SOURCE, ns)
    capsys.readouterr()  # swallow the __rnt_helper_ready__ print
    return ns


def _make_bundle(files: dict[str, bytes]) -> tuple[str, str]:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    raw = buf.getvalue()
    return base64.b64encode(raw).decode(), hashlib.sha256(raw).hexdigest()


def test_apply_bundle_extracts_with_correct_sha(helper_ns, tmp_path):
    b64, sha = _make_bundle({"pkg/mod.py": b"x = 1\n"})
    root = tmp_path / "src"
    manifest = helper_ns["_rnt_apply_bundle"](b64, str(root), sha)
    assert (root / "pkg" / "mod.py").read_text() == "x = 1\n"
    assert "pkg/mod.py" in manifest


def test_apply_bundle_rejects_sha_mismatch(helper_ns, tmp_path):
    b64, _ = _make_bundle({"a.py": b"a"})
    with pytest.raises(ValueError, match="__rnt_sha_mismatch__"):
        helper_ns["_rnt_apply_bundle"](b64, str(tmp_path / "src"), "deadbeef")


def test_apply_bundle_blocks_path_traversal(helper_ns, tmp_path):
    b64, sha = _make_bundle({"../escape.py": b"evil", "ok.py": b"good"})
    root = tmp_path / "src"
    helper_ns["_rnt_apply_bundle"](b64, str(root), sha)
    assert (root / "ok.py").exists()
    assert not (tmp_path / "escape.py").exists()   # traversal member dropped


def test_remote_helper_source_pins_issue_fixes():
    src = remote_helper.REMOTE_HELPER_SOURCE
    assert "importlib.invalidate_caches()" in src          # Issue 10
    assert 'filter="data"' in src                          # Issue 8
    # invalidate_caches appears in both apply and remove paths
    assert src.count("importlib.invalidate_caches()") >= 2


def test_apply_bundle_code_includes_expected_sha():
    code = remote_helper.make_apply_bundle_code("B64", "/root", "abc123")
    assert "'abc123'" in code and "/root" in code

"""Isolated overlay helper for a single Jupyter interpreter."""

from __future__ import annotations

import json

REMOTE_HELPER_SOURCE = r'''
import base64
import functools
import glob
import hashlib
import importlib
import importlib.util
import io
import json
import linecache
import os
import shutil
import sys
import tarfile
import tempfile
import uuid

_RNT_BOOT_ID = ""
try:
    with open("/proc/sys/kernel/random/boot_id", "r", encoding="utf-8") as _bf:
        _RNT_BOOT_ID = _bf.read().strip()
except OSError:
    _RNT_BOOT_ID = "local"

_RNT_EPOCH = f"{_RNT_BOOT_ID}:{os.getpid()}:{uuid.uuid4().hex[:8]}"
_RNT_PROTOCOL = 4
_RNT_PENDING = {}
_RNT_PENDING_REMOVED = {}
_RNT_CURRENT = None

def _rnt_callable(module, name):
    spec = importlib.util.find_spec(module)
    if not spec or not spec.origin or os.path.realpath(spec.origin) not in _RNT_SOURCES:
        raise ImportError(f"{module} is outside the verified project")
    return getattr(importlib.import_module(module), name)


def _rnt_require(operation):
    if _RNT_CURRENT != operation:
        raise RuntimeError("Publication changed before execution. Sync again.")
_RNT_STAGES = {}       # stage_id -> temp_b64_file_path


def _rnt_safe_members(tar):
    """Regular files with traversal-safe relative paths only."""
    out = []
    for m in tar.getmembers():
        if m.isfile() and not m.name.startswith(("/", "\\", "..")) and ".." not in m.name.replace("\\", "/").split("/"):
            out.append(m)
    return out


def _rnt_extract(tar, root, members):
    """extractall with the 3.12+ data filter; fall back on older runtimes."""
    try:
        tar.extractall(root, members=members, filter="data")
    except TypeError:
        tar.extractall(root, members=members)


def _rnt_sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _rnt_is_safe_rel(rel_path):
    if not rel_path or rel_path.startswith(("/", "\\")):
        return False
    parts = rel_path.replace("\\", "/").split("/")
    if any(part in ("", ".", "..") for part in parts):
        return False
    return True


def _rnt_purge_pyc(paths, root):
    """Delete cached __pycache__/*.pyc files for changed/deleted Python sources.

    Prevents stale bytecode reuse on rapid same-size saves or tar mtime matches.
    """
    removed = []
    root_abs = os.path.abspath(root)
    for rel in paths:
        if not rel.endswith(".py") or not _rnt_is_safe_rel(rel):
            continue
        full = os.path.join(root_abs, rel.replace("/", os.sep))
        candidates = set()
        try:
            candidates.add(importlib.util.cache_from_source(full))
        except Exception:
            pass
        stem = os.path.splitext(os.path.basename(full))[0]
        pycache_dir = os.path.join(os.path.dirname(full), "__pycache__")
        if os.path.isdir(pycache_dir):
            for hit in glob.glob(os.path.join(pycache_dir, f"{stem}.*.pyc")):
                candidates.add(hit)
        for pyc in candidates:
            if pyc and os.path.isfile(pyc):
                try:
                    os.remove(pyc)
                    removed.append(pyc)
                except OSError:
                    pass
    return removed


def _rnt_get_manifest(root="/kaggle/working/src", paths=None):
    """Return {relative_path: sha256} for all files under root."""
    manifest = {}
    if not os.path.isdir(root):
        return manifest
    if paths is not None:
        for rel in paths:
            dest = _rnt_destination(root, rel)
            if os.path.isfile(dest):
                manifest[rel] = _rnt_sha256_file(dest)
        return manifest
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != "__pycache__" and not d.startswith(".rnt_stage_")]
        for f in filenames:
            if f.endswith((".pyc", ".pyo")):
                continue
            full = os.path.join(dirpath, f)
            rel = os.path.relpath(full, root).replace("\\", "/")
            try:
                manifest[rel] = _rnt_sha256_file(full)
            except (OSError, PermissionError):
                pass
    return manifest


def _rnt_apply_bundle(b64_tar, root="/kaggle/working/src", expected_sha=None):
    """Extract a base64-encoded tar.gz bundle into root and return full manifest.

    Retained for backward compatibility; `_rnt_apply_sync` provides atomic staging,
    O(changed) verification, runtime checks, and structured SyncAck output.
    """
    os.makedirs(root, exist_ok=True)
    data = base64.b64decode(b64_tar)
    if expected_sha is not None:
        got = hashlib.sha256(data).hexdigest()
        if got != expected_sha:
            raise ValueError("__rnt_sha_mismatch__ expected %s got %s" % (expected_sha, got))
    buf = io.BytesIO(data)
    with tarfile.open(fileobj=buf, mode="r:gz") as tar:
        members = _rnt_safe_members(tar)
        _rnt_extract(tar, root, members)
        _rnt_purge_pyc([m.name for m in members], root)
    linecache.clearcache()
    importlib.invalidate_caches()
    return _rnt_get_manifest(root)


def _rnt_remove_files(paths, root="/kaggle/working/src"):
    """Safely remove previously tracked relative paths inside root."""
    removed = []
    root_abs = os.path.abspath(root)
    for p in paths:
        dest = _rnt_destination(root_abs, p)
        if os.path.isfile(dest) or os.path.islink(dest):
            os.remove(dest)
            removed.append(p)
            parent = os.path.dirname(dest)
            while parent != root_abs and parent:
                try:
                    if not os.listdir(parent):
                        os.rmdir(parent)
                        parent = os.path.dirname(parent)
                    else:
                        break
                except OSError:
                    break
    _rnt_purge_pyc(paths, root_abs)
    linecache.clearcache()
    importlib.invalidate_caches()
    return removed


def _rnt_user_ns():
    try:
        ip = get_ipython()  # noqa: F821
        if ip is not None and hasattr(ip, "user_ns"):
            return ip.user_ns
    except NameError:
        pass
    return {}


def _rnt_path_to_module_candidates(rel_path):
    if not rel_path.endswith(".py"):
        return []
    no_ext = rel_path[:-3].replace("\\", "/")
    parts = [p for p in no_ext.split("/") if p]
    if not parts:
        return []
    if parts[-1] == "__init__":
        parts = parts[:-1]
    if not parts:
        return []
    return [".".join(parts)]


@functools.lru_cache(maxsize=8192)
def _rnt_import_origin(module_id, absolute_file):
    """Remember the observed origin of an already loaded module, never its contents."""
    return os.path.realpath(absolute_file)


def _rnt_inspect_loaded_modules(touched_py_paths, root_real):
    """Map loaded sys.modules entries against root_real and touched .py files."""
    touched_real = {}
    candidate_names = set()
    for rel in touched_py_paths:
        full_real = os.path.realpath(os.path.join(root_real, rel.replace("/", os.sep)))
        touched_real[full_real] = rel
        for cand in _rnt_path_to_module_candidates(rel):
            candidate_names.add(cand)

    loaded_matching = []
    shadow_modules = []
    for mod_name, mod in list(sys.modules.items()):
        if mod is None or mod_name == "_rnt_sync":
            continue
        mod_file = getattr(mod, "__file__", None)
        if not mod_file:
            continue
        # Recheck explicitly selected names. Avoid resolving every dependency
        # through the filesystem again for each edit in a warm interpreter.
        if mod_name in candidate_names:
            mod_real = os.path.realpath(mod_file)
        else:
            mod_real = _rnt_import_origin(id(mod), os.path.abspath(mod_file))
        if mod_real in touched_real:
            loaded_matching.append({
                "module": mod_name,
                "rel_path": touched_real[mod_real],
                "file": mod_real,
            })
        elif mod_name in candidate_names:
            try:
                in_root = os.path.commonpath([root_real, mod_real]) == root_real
            except ValueError:
                in_root = False
            if not in_root:
                shadow_modules.append({
                    "module": mod_name,
                    "file": mod_real,
                    "expected_root": root_real,
                })
    return loaded_matching, shadow_modules


def _rnt_detect_hazards(reloaded_names):
    """Inspect user_ns for stale copied bindings or live instances of old classes."""
    hazards = []
    if not reloaded_names:
        return hazards
    reloaded_set = set(reloaded_names)
    user_ns = _rnt_user_ns()
    for var_name, val in list(user_ns.items()):
        if var_name.startswith("_"):
            continue
        # Live object instance whose class came from a reloaded module
        cls = type(val)
        cls_mod_name = getattr(cls, "__module__", None)
        if cls_mod_name in reloaded_set:
            mod = sys.modules.get(cls_mod_name)
            cur_cls = getattr(mod, cls.__name__, None) if mod else None
            if cur_cls is not None and cur_cls is not cls:
                hazards.append({
                    "kind": "live_instance",
                    "var": var_name,
                    "module": cls_mod_name,
                    "symbol": cls.__name__,
                    "advice": f"Existing `{var_name}` holds pre-reload {cls_mod_name}.{cls.__name__}; re-instantiate `{var_name}` or restart.",
                })
            continue

        # Copied function / class binding from `from pkg.mod import sym`
        val_mod_name = getattr(val, "__module__", None)
        val_name = getattr(val, "__name__", None)
        if val_mod_name in reloaded_set and val_name:
            mod = sys.modules.get(val_mod_name)
            cur_obj = getattr(mod, val_name, None) if mod else None
            if cur_obj is not None and cur_obj is not val:
                hazards.append({
                    "kind": "stale_binding",
                    "var": var_name,
                    "module": val_mod_name,
                    "symbol": val_name,
                    "advice": f"`{var_name}` still references pre-reload {val_mod_name}.{val_name}; re-import or use `{val_mod_name}.{val_name}`.",
                })
    return hazards


def _rnt_activate_runtime(root, touched_paths, delete_paths, policy="files", reload_modules=None):
    """Ensure sys.path visibility and apply the declared activation policy."""
    root_abs = os.path.abspath(root)
    if root_abs not in sys.path:
        sys.path.insert(0, root_abs)

    py_touched = [p for p in (list(touched_paths) + list(delete_paths)) if p.endswith(".py")]
    if policy == "files":
        return {
            "policy": "files",
            "ok": True,
            "checked": False,
            "on_sys_path": root_abs in sys.path,
            "reloaded": [],
            "not_loaded": [],
            "stale_loaded": [],
            "shadow_modules": [],
            "hazards": [],
            "failed": None,
        }

    root_real = os.path.realpath(root_abs)
    loaded_matching, shadow_modules = _rnt_inspect_loaded_modules(py_touched, root_real)
    loaded_by_rel = {item["rel_path"]: item["module"] for item in loaded_matching}
    not_loaded = [p for p in py_touched if p not in loaded_by_rel]

    if policy == "check":
        stale_names = sorted({item["module"] for item in loaded_matching})
        ok = (len(stale_names) == 0 and len(shadow_modules) == 0)
        return {
            "policy": "check",
            "ok": ok,
            "checked": True,
            "on_sys_path": True,
            "reloaded": [],
            "not_loaded": not_loaded,
            "stale_loaded": stale_names,
            "shadow_modules": shadow_modules,
            "hazards": [],
            "failed": None,
        }

    if policy == "reload":
        allowlist = list(reload_modules or [])
        # Pre-compile all modified Python sources before mutating any live module
        for rel in touched_paths:
            if rel.endswith(".py"):
                src_path = os.path.join(root_abs, rel.replace("/", os.sep))
                if os.path.isfile(src_path):
                    with open(src_path, "r", encoding="utf-8") as fh:
                        compile(fh.read(), src_path, "exec")

        reloaded = []
        skipped_unloaded = []
        for mod_name in allowlist:
            mod = sys.modules.get(mod_name)
            if mod is None:
                skipped_unloaded.append(mod_name)
                continue
            mod_file = getattr(mod, "__file__", None)
            if not mod_file:
                return {
                    "policy": "reload",
                    "ok": False,
                    "checked": True,
                    "on_sys_path": True,
                    "reloaded": reloaded,
                    "not_loaded": skipped_unloaded,
                    "stale_loaded": [],
                    "shadow_modules": shadow_modules,
                    "hazards": _rnt_detect_hazards(reloaded),
                    "failed": {"module": mod_name, "error": "module has no __file__ (cannot verify origin)"},
                }
            mod_real = os.path.realpath(mod_file)
            try:
                in_root = os.path.commonpath([root_real, mod_real]) == root_real
            except ValueError:
                in_root = False
            if not in_root:
                return {
                    "policy": "reload",
                    "ok": False,
                    "checked": True,
                    "on_sys_path": True,
                    "reloaded": reloaded,
                    "not_loaded": skipped_unloaded,
                    "stale_loaded": [],
                    "shadow_modules": shadow_modules + [{"module": mod_name, "file": mod_real, "expected_root": root_real}],
                    "hazards": _rnt_detect_hazards(reloaded),
                    "failed": {"module": mod_name, "error": f"refusing reload: origin {mod_real} is outside {root_real}"},
                }
            try:
                importlib.reload(mod)
                reloaded.append(mod_name)
            except Exception as exc:
                return {
                    "policy": "reload",
                    "ok": False,
                    "checked": True,
                    "partial": bool(reloaded),
                    "on_sys_path": True,
                    "reloaded": reloaded,
                    "not_loaded": skipped_unloaded,
                    "stale_loaded": [],
                    "shadow_modules": shadow_modules,
                    "hazards": _rnt_detect_hazards(reloaded),
                    "failed": {"module": mod_name, "error": f"{type(exc).__name__}: {exc}"},
                }

        remaining_stale = sorted({
            item["module"] for item in loaded_matching
            if item["module"] not in reloaded
        })
        hazards = _rnt_detect_hazards(reloaded)
        ok = (len(remaining_stale) == 0 and len(shadow_modules) == 0)
        return {
            "policy": "reload",
            "ok": ok,
            "checked": True,
            "on_sys_path": True,
            "reloaded": reloaded,
            "not_loaded": skipped_unloaded + [p for p in not_loaded if p not in skipped_unloaded],
            "stale_loaded": remaining_stale,
            "shadow_modules": shadow_modules,
            "hazards": hazards,
            "failed": None,
        }

    raise ValueError(f"Unknown reload policy: {policy!r}")


def _rnt_destination(root, rel):
    root = os.path.abspath(root)
    dest = os.path.abspath(os.path.join(root, rel))
    if (not _rnt_is_safe_rel(rel) or os.path.realpath(dest) != dest
            or os.path.commonpath([root, dest]) != root):
        raise ValueError(f"Unsafe or redirected path: {rel}")
    return dest


def _rnt_apply_sync(req):
    """Stage, verify, and apply tracked adds/updates/removals inside `remote_root`."""
    global _RNT_CURRENT, _RNT_SOURCES
    sync_id = req["sync_id"]
    root = os.path.abspath(req["remote_root"])
    if req.get("expected_epoch") != _RNT_EPOCH:
        return {"ok": False, "reason": "epoch_mismatch", "sync_id": sync_id}
    selected = req["selected"]
    delete_paths = list(req.get("delete_paths") or [])
    if os.path.realpath(root) != root:
        raise ValueError("Refusing redirected remote root")
    for rel in selected:
        _rnt_destination(root, rel)
    for rel in delete_paths:
        _rnt_destination(root, rel)
    if not set(delete_paths).isdisjoint(set(selected)):
        raise ValueError("Delete paths cannot overlap selected files")
    _RNT_CURRENT = None
    expected_hashes = dict(req.get("expected_hashes") or {})
    if not set(expected_hashes) <= set(selected):
        raise ValueError("Unexpected file outside selection")
    # Remember loaded sources across files-only syncs, retries, and failed reloads.
    first_for_root = root not in _RNT_PENDING
    pending = _RNT_PENDING.setdefault(root, set())
    pending_removed = _RNT_PENDING_REMOVED.setdefault(root, set())
    deleted_py = [p for p in delete_paths if p.endswith(".py")]
    if deleted_py:
        loaded_del, _ = _rnt_inspect_loaded_modules(deleted_py, root)
        pending_removed.update(item["module"] for item in loaded_del)
    candidates = selected if first_for_root else expected_hashes
    python_changes = [p for p in candidates if p.endswith(".py")]
    if python_changes:
        loaded, _ = _rnt_inspect_loaded_modules(python_changes, root)
        pending.update(item["rel_path"] for item in loaded)
    b64_tar = req.get("b64_tar")
    expected_archive_sha = req.get("expected_archive_sha")
    archive_file = req.get("archive_file")

    os.makedirs(root, exist_ok=True)
    parent_dir = os.path.dirname(root) or root
    os.makedirs(parent_dir, exist_ok=True)

    verified_files = {}
    if expected_hashes:
        if archive_file:
            with open(archive_file, "r", encoding="ascii") as af:
                data = base64.b64decode(af.read())
        elif b64_tar is not None:
            data = base64.b64decode(b64_tar)
        else:
            return {
                "ok": False,
                "sync_id": sync_id,
                "remote_epoch": _RNT_EPOCH,
                "remote_root": root,
                "reason": "missing_payload",
            }

        if expected_archive_sha is not None:
            got_sha = hashlib.sha256(data).hexdigest()
            if got_sha != expected_archive_sha:
                raise ValueError("__rnt_sha_mismatch__ expected %s got %s" % (expected_archive_sha, got_sha))

        stage_dir = tempfile.mkdtemp(prefix=".rnt_stage_", dir=parent_dir)
        try:
            buf = io.BytesIO(data)
            with tarfile.open(fileobj=buf, mode="r:gz") as tar:
                members = _rnt_safe_members(tar)
                _rnt_extract(tar, stage_dir, members)

            # Verify staged files match expected SHA-256 BEFORE swapping into root
            staged_to_swap = []
            for rel, exp_sha in expected_hashes.items():
                if not _rnt_is_safe_rel(rel):
                    raise ValueError(f"Unsafe target path: {rel!r}")
                staged_path = os.path.join(stage_dir, rel.replace("/", os.sep))
                if not os.path.isfile(staged_path):
                    raise ValueError(f"Missing file in extracted staging archive: {rel}")
                got_file_sha = _rnt_sha256_file(staged_path)
                if got_file_sha != exp_sha:
                    raise ValueError(f"File SHA mismatch for {rel}: expected {exp_sha}, got {got_file_sha}")
                staged_to_swap.append((rel, staged_path, got_file_sha))

            # Atomic same-filesystem replacement into root
            for rel, staged_path, got_file_sha in staged_to_swap:
                dest_path = os.path.join(root, rel.replace("/", os.sep))
                os.makedirs(os.path.dirname(dest_path), exist_ok=True)
                os.replace(staged_path, dest_path)

        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)

    deleted_files = []
    failed_deletes = []
    if delete_paths:
        deleted_files = _rnt_remove_files(delete_paths, root)
        pending.difference_update(delete_paths)
        for p in delete_paths:
            if os.path.exists(_rnt_destination(root, p)):
                failed_deletes.append(p)

    _rnt_purge_pyc(list(expected_hashes) + delete_paths, root)
    linecache.clearcache()
    importlib.invalidate_caches()
    verified_files = {rel: _rnt_sha256_file(_rnt_destination(root, rel)) for rel in selected}
    if verified_files != selected:
        raise ValueError("Remote workspace drifted during publication")
    policy = req.get("reload_policy") or "files"
    runtime = _rnt_activate_runtime(root, sorted(pending | set(expected_hashes)), delete_paths,
                                    policy=policy, reload_modules=req.get("reload_modules"))
    removed_live = sorted(m for m in pending_removed if m in sys.modules)
    pending_removed.clear()
    pending_removed.update(removed_live)
    if policy != "files":
        # An installed package may shadow a selected path even on a no-op.
        _, shadows = _rnt_inspect_loaded_modules([p for p in selected if p.endswith(".py")], root)
        if shadows:
            runtime.update(ok=False, shadow_modules=shadows)
        if removed_live:
            runtime["stale_loaded"] = sorted(set(runtime.get("stale_loaded") or []) | set(removed_live))
            runtime["ok"] = False
            if policy == "reload" and runtime.get("failed") is None:
                runtime["failed"] = {
                    "module": removed_live[0],
                    "error": f"Deleted/renamed module(s) still loaded in sys.modules: {', '.join(removed_live)}. Run `rnt restart` to clear old imports.",
                }
    if policy != "files" and runtime["ok"] and not failed_deletes:
        pending.clear()
        _RNT_SOURCES = {os.path.realpath(_rnt_destination(root, p)) for p in selected if p.endswith(".py")}
        _RNT_CURRENT = sync_id
    ack = {
        "ok": len(failed_deletes) == 0,
        "sync_id": sync_id,
        "remote_epoch": _RNT_EPOCH,
        "remote_root": root,
        "verified_files": verified_files,
        "deleted_files": deleted_files,
        "failed_deletes": failed_deletes,
        "runtime": runtime,
        "idempotent_replay": False,
    }
    return ack


def _rnt_stage_begin(stage_id):
    fd, path = tempfile.mkstemp(prefix=f".rnt_chunk_{stage_id}_", suffix=".b64")
    os.close(fd)
    _RNT_STAGES[stage_id] = path
    return path


def _rnt_stage_abort(stage_id):
    path = _RNT_STAGES.pop(stage_id, None)
    if path:
        try:
            os.remove(path)
        except FileNotFoundError:
            pass


def _rnt_stage_chunk(stage_id, chunk_b64):
    path = _RNT_STAGES[stage_id]
    with open(path, "a", encoding="ascii") as fh:
        fh.write(chunk_b64)
    return len(chunk_b64)


def _rnt_stage_commit(stage_id, req):
    path = _RNT_STAGES.pop(stage_id)
    try:
        req = dict(req)
        req["archive_file"] = path
        return _rnt_apply_sync(req)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


print("__rnt_helper_ready__")
'''

HELPER_CHECK = (
    "print('__rnt_helper_present__' if getattr(__import__('sys').modules.get('_rnt_sync'), "
    "'_RNT_PROTOCOL', None) == 4 else '__rnt_helper_absent__')"
)


def make_inject_helper_code() -> str:
    """Wrap REMOTE_HELPER_SOURCE into isolated `sys.modules['_rnt_sync']`."""
    return (
        "import sys as _s, types as _t\n"
        "_mod = _t.ModuleType('_rnt_sync')\n"
        f"exec({REMOTE_HELPER_SOURCE!r}, _mod.__dict__)\n"
        "_s.modules['_rnt_sync'] = _mod\n"
    )


def make_apply_bundle_code(
    b64_tar: str,
    remote_root: str = "/kaggle/working/src",
    expected_sha: str | None = None,
) -> str:
    """Backward-compatible helper call for single-bundle extraction."""
    return (
        "import json as _j, sys as _s\n"
        "_fn = getattr(_s.modules.get('_rnt_sync'), '_rnt_apply_bundle', None) or globals()['_rnt_apply_bundle']\n"
        f"_m = _fn({b64_tar!r}, {remote_root!r}, {expected_sha!r})\n"
        'print("__rnt_manifest__" + _j.dumps(_m))'
    )


def make_get_manifest_code(remote_root: str = "/kaggle/working/src", paths=None) -> str:
    """Generate code to retrieve the remote workspace manifest and current epoch."""
    return (
        "import json as _j, sys as _s\n"
        "_mod = _s.modules.get('_rnt_sync')\n"
        "_fn = getattr(_mod, '_rnt_get_manifest', None) or globals()['_rnt_get_manifest']\n"
        "_ep = getattr(_mod, '_RNT_EPOCH', None) or globals().get('_RNT_EPOCH')\n"
        f"_m = _fn({remote_root!r}, {paths!r})\n"
        'print("__rnt_manifest__" + _j.dumps(_m))\n'
        'print("__rnt_epoch__" + _j.dumps({"remote_epoch": _ep}))'
    )


def make_apply_sync_code(req: dict) -> str:
    """Generate V2 sync apply code returning structured __rnt_ack__ JSON."""
    req_json = json.dumps(req, sort_keys=True)
    return (
        "import json as _j, sys as _s\n"
        "_mod = _s.modules['_rnt_sync']\n"
        f"_ack = _mod._rnt_apply_sync(_j.loads({req_json!r}))\n"
        'print("__rnt_ack__" + _j.dumps(_ack))'
    )


def make_stage_begin_code(stage_id: str) -> str:
    return (
        "import sys as _s\n"
        f"_s.modules['_rnt_sync']._rnt_stage_begin({stage_id!r})\n"
        'print("__rnt_stage_ok__")'
    )


def make_stage_chunk_code(stage_id: str, chunk_b64: str) -> str:
    return (
        "import sys as _s\n"
        f"_s.modules['_rnt_sync']._rnt_stage_chunk({stage_id!r}, {chunk_b64!r})\n"
        'print("__rnt_chunk_ok__")'
    )


def make_stage_commit_code(stage_id: str, req: dict) -> str:
    req_json = json.dumps(req, sort_keys=True)
    return (
        "import json as _j, sys as _s\n"
        "_mod = _s.modules['_rnt_sync']\n"
        f"_ack = _mod._rnt_stage_commit({stage_id!r}, _j.loads({req_json!r}))\n"
        'print("__rnt_ack__" + _j.dumps(_ack))'
    )

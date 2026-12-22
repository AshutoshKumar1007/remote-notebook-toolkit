"""Artifact retrieval coordinator and qualified HTTP / WebSocket transports."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import logging
import os
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Sequence
from urllib.parse import quote

import httpx

from rnt.artifacts.destination import (
    StagingArea,
    inspect_plan_destination,
    validate_destination_root,
    validate_portable_rel_path,
)
from rnt.artifacts.plan import (
    DEFAULT_MAX_DEPTH,
    DEFAULT_MAX_DIRS,
    DEFAULT_MAX_DISCOVERY_ENTRIES,
    DEFAULT_MAX_FILES,
    DEFAULT_MAX_META_BYTES,
    DEFAULT_PULL_BYTES,
    MAX_HTTP_PULL_BYTES,
    MAX_WS_PULL_BYTES,
    WS_CHUNK_RAW_BYTES,
    WS_PRIVATE_SAFE_BYTES,
    ArtifactBudgetError,
    ArtifactConflictError,
    ArtifactError,
    ArtifactIntegrityError,
    ArtifactItem,
    ArtifactPortabilityError,
    ArtifactUsageError,
    PullPlan,
    PullResult,
    SkippedArtifact,
    build_pull_plan,
    is_kaggle_working_subpath,
    normalize_relative_posix_path,
    normalize_remote_output_root,
    select_within_budget,
    validate_nonneg_int,
)
from rnt.kernel.connection import ConnectionError_, KaggleKernel, validate_proxy_base_url
from rnt.kernel.execution import ExecutionResult, PRIVATE_MAX_BYTES, StreamOutput
from rnt.sync.manifest import IgnoreRules
from rnt.sync.state import SyncLock, SyncLockError

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

# Re-exported constant matching previous default pull budget
_MAX_PULL_BYTES = DEFAULT_PULL_BYTES

_P2_LIST_MARK = "__rnt_p2_list__"
_P2_START_MARK = "__rnt_p2_start__"
_P2_FILE_MARK = "__rnt_p2_file__"
_P2_CHUNK_MARK = "__rnt_p2_chunk__"
_P2_FEND_MARK = "__rnt_p2_fend__"
_P2_END_MARK = "__rnt_p2_end__"
_P2_ERR_MARK = "__rnt_p2_err__"

_HTML_LOGIN_MARKERS = (
    "<!doctype html",
    "<html",
    "/account/login",
    "challenge-platform",
    "just a moment",
)


def _encode_rel_url_path(rel_posix: str) -> str:
    if not rel_posix:
        return ""
    return "/".join(quote(seg, safe="") for seg in rel_posix.split("/"))


def _looks_like_html_interstitial(head_bytes: bytes, content_type: str, rel_posix: str) -> bool:
    if rel_posix.lower().endswith((".html", ".htm", ".xhtml")):
        return False
    ct = (content_type or "").lower()
    head_l = head_bytes[:512].lstrip().decode("utf-8", errors="ignore").lower()
    if "text/html" in ct and any(m in head_l for m in _HTML_LOGIN_MARKERS):
        return True
    if any(m in head_l for m in ("/account/login", "challenge-platform", "cf-browser-verification")):
        return True
    return False


# Isolated private helper scripts invoked via temporary scoped function (touches zero user globals).
_WS_DISCOVER_FUNC = '''\
def {fn_name}():
    import json as _json, os as _os, stat as _stat
    root = {root!r}
    max_entries = {max_entries}
    max_dirs = {max_dirs}
    max_depth = {max_depth}
    items = []
    warnings = []
    symlinks_skipped = 0
    inaccessible_dirs = 0
    total_entries = 0
    dir_count = 0
    try:
        root_lstat = _os.lstat(root)
    except FileNotFoundError:
        print("{mark}" + _json.dumps({{"missing_root": True, "items": [], "warnings": ["Remote directory does not exist."], "complete": True, "symlinks_skipped": 0, "inaccessible_dirs": 0}}))
        return
    except OSError as exc:
        print("{err_mark}" + _json.dumps({{"code": "inaccessible_root", "message": str(exc)}}))
        return
    if _stat.S_ISLNK(root_lstat.st_mode) or not _stat.S_ISDIR(root_lstat.st_mode):
        print("{err_mark}" + _json.dumps({{"code": "invalid_root", "message": "Remote output root must be a regular directory, not a symlink or file."}}))
        return
    # Verify ancestor components above root are not symlinks
    cur = "/"
    for seg in [s for s in root.split("/") if s]:
        cur = _os.path.join(cur, seg)
        try:
            if _stat.S_ISLNK(_os.lstat(cur).st_mode):
                print("{err_mark}" + _json.dumps({{"code": "symlink_ancestor", "message": "Remote output root contains symlinked ancestor."}}))
                return
        except OSError as exc:
            print("{err_mark}" + _json.dumps({{"code": "inaccessible_root", "message": str(exc)}}))
            return

    stack = [(root, "", 0)]
    complete = True
    while stack:
        abs_dir, rel_dir, depth = stack.pop()
        if depth > max_depth:
            complete = False
            warnings.append("Discovery depth limit reached.")
            break
        dir_count += 1
        if dir_count > max_dirs:
            complete = False
            warnings.append("Discovery directory limit reached.")
            break
        try:
            with _os.scandir(abs_dir) as it:
                entries = sorted(it, key=lambda e: e.name)
        except OSError as exc:
            inaccessible_dirs += 1
            complete = False
            warnings.append(f"Inaccessible directory {{rel_dir or '.'}}: {{exc}}")
            continue
        for entry in entries:
            total_entries += 1
            if total_entries > max_entries:
                complete = False
                warnings.append("Discovery entry limit reached.")
                break
            rel_posix = f"{{rel_dir}}/{{entry.name}}" if rel_dir else entry.name
            try:
                st = _os.lstat(entry.path)
            except OSError:
                complete = False
                warnings.append(f"Disappeared or unreadable entry: {{rel_posix}}")
                continue
            if _stat.S_ISLNK(st.st_mode):
                symlinks_skipped += 1
                continue
            if _stat.S_ISDIR(st.st_mode):
                stack.append((entry.path, rel_posix, depth + 1))
            elif _stat.S_ISREG(st.st_mode):
                items.append({{
                    "path": rel_posix,
                    "size": int(st.st_size),
                    "mtime_ns": int(st.st_mtime_ns),
                }})
            else:
                warnings.append(f"Skipped special non-regular file: {{rel_posix}}")
        if not complete:
            break
    print("{mark}" + _json.dumps({{
        "missing_root": False,
        "items": items,
        "warnings": warnings,
        "complete": complete,
        "symlinks_skipped": symlinks_skipped,
        "inaccessible_dirs": inaccessible_dirs,
    }}))

try:
    {fn_name}()
finally:
    globals().pop("{fn_name}", None)
'''


_WS_PULL_FUNC = '''\
def {fn_name}():
    import base64 as _b64, hashlib as _hl, json as _json, os as _os, stat as _stat
    root = {root!r}
    op_id = {op_id!r}
    plan_items = {plan_items!r}
    chunk_raw = {chunk_raw}
    wire_cap = {wire_cap}
    o_nofollow = getattr(_os, "O_NOFOLLOW", 0)
    dir_flags = _os.O_RDONLY | getattr(_os, "O_DIRECTORY", 0) | o_nofollow

    def _open_root_fd():
        cur = root if _os.name == "nt" else "/"
        if _os.name != "nt":
            for seg in [s for s in root.split("/") if s]:
                cur = _os.path.join(cur, seg)
                if _stat.S_ISLNK(_os.lstat(cur).st_mode):
                    raise RuntimeError("symlink_ancestor")
            fd = _os.open(root, dir_flags)
            st = _os.fstat(fd)
            if not _stat.S_ISDIR(st.st_mode):
                _os.close(fd)
                raise RuntimeError("invalid_root")
            return fd
        st = _os.lstat(root)
        if _stat.S_ISLNK(st.st_mode) or not _stat.S_ISDIR(st.st_mode):
            raise RuntimeError("invalid_root")
        return None

    def _open_rel_file_fd(root_fd, rel_posix):
        segs = rel_posix.split("/")
        if _os.name == "nt":
            cur = root
            for seg in segs:
                cur = _os.path.join(cur, seg)
                if _stat.S_ISLNK(_os.lstat(cur).st_mode):
                    raise RuntimeError("symlink_target")
            return _os.open(cur, _os.O_RDONLY | getattr(_os, "O_BINARY", 0))
        cur_fd = root_fd
        opened_dirs = []
        try:
            for dseg in segs[:-1]:
                nxt = _os.open(dseg, dir_flags, dir_fd=cur_fd)
                opened_dirs.append(nxt)
                cur_fd = nxt
            ffd = _os.open(segs[-1], _os.O_RDONLY | o_nofollow, dir_fd=cur_fd)
            return ffd
        finally:
            for dfd in opened_dirs:
                try:
                    _os.close(dfd)
                except OSError:
                    pass

    total_expected = sum(int(x[1]) for x in plan_items)
    wire_sent = 0
    print("{start_mark} " + _json.dumps({{"v": 2, "op": op_id, "count": len(plan_items), "total_bytes": total_expected}}))
    root_fd = None
    try:
        root_fd = _open_root_fd()
        total_sent = 0
        for idx, (rel_posix, exp_size, exp_mtime_ns) in enumerate(plan_items):
            ffd = _open_rel_file_fd(root_fd, rel_posix)
            try:
                st0 = _os.fstat(ffd)
                if not _stat.S_ISREG(st0.st_mode):
                    raise RuntimeError("non_regular:" + rel_posix)
                if int(st0.st_size) != int(exp_size):
                    raise RuntimeError("source_changed:" + rel_posix)
                if exp_mtime_ns is not None and int(st0.st_mtime_ns) != int(exp_mtime_ns):
                    raise RuntimeError("source_changed:" + rel_posix)
                print("{file_mark} " + _json.dumps({{"idx": idx, "path": rel_posix, "size": int(exp_size)}}))
                h = _hl.sha256()
                read_bytes = 0
                while True:
                    chunk = _os.read(ffd, chunk_raw)
                    if not chunk:
                        break
                    read_bytes += len(chunk)
                    if read_bytes > int(exp_size):
                        raise RuntimeError("source_changed:" + rel_posix)
                    h.update(chunk)
                    enc = _b64.b64encode(chunk).decode("ascii")
                    wire_sent += len(enc) + 32
                    if wire_sent > wire_cap:
                        raise RuntimeError("wire_cap_exceeded:" + rel_posix)
                    print("{chunk_mark} " + str(idx) + " " + enc)
                st1 = _os.fstat(ffd)
                if read_bytes != int(exp_size) or (st1.st_dev, st1.st_ino, st1.st_size, st1.st_mtime_ns) != (st0.st_dev, st0.st_ino, st0.st_size, st0.st_mtime_ns):
                    raise RuntimeError("source_changed:" + rel_posix)
                total_sent += read_bytes
                print("{fend_mark} " + _json.dumps({{"idx": idx, "bytes": read_bytes, "sha256": h.hexdigest(), "mtime_ns": int(st1.st_mtime_ns)}}))
            finally:
                try:
                    _os.close(ffd)
                except OSError:
                    pass
        print("{end_mark} " + _json.dumps({{"v": 2, "op": op_id, "count": len(plan_items), "total_bytes": total_sent}}))
    except Exception as exc:
        print("{err_mark} " + _json.dumps({{"op": op_id, "message": str(exc)}}))
    finally:
        if root_fd is not None:
            try:
                _os.close(root_fd)
            except OSError:
                pass

try:
    {fn_name}()
finally:
    globals().pop("{fn_name}", None)
'''


def _iter_stdout_lines(result: ExecutionResult) -> Iterable[str]:
    """Yield stdout lines sequentially from StreamOutput records without full-buffer join."""
    carry = ""
    for rec in getattr(result, "outputs", ()):
        if isinstance(rec, StreamOutput) and rec.name == "stdout":
            buf = carry + rec.text
            lines = buf.split("\n")
            carry = lines.pop()
            for ln in lines:
                yield ln.rstrip("\r")
    if carry:
        yield carry.rstrip("\r")


def decode_framed_pull(
    lines: Iterable[str],
    *,
    op_id: str,
    plan: PullPlan,
    staging: StagingArea,
) -> tuple[int, dict[str, str]]:
    """Decode and strictly verify an `_RNT_PULL_V2` stream directly into *staging*.

    Returns `(bytes_received, sha256_by_path)`. Fails closed on any missing marker,
    out-of-order frame, mismatched item/size/SHA-256, invalid base64, or trailing data.
    """
    expected = list(plan.selected)
    started = False
    ended = False
    cur_idx: int | None = None
    cur_fh = None
    cur_hasher = None
    cur_bytes = 0
    seen_files: set[int] = set()
    sha_by_path: dict[str, str] = {}
    total_received = 0

    def _close_cur() -> None:
        nonlocal cur_fh
        if cur_fh is not None:
            try:
                cur_fh.close()
            finally:
                cur_fh = None

    try:
        for raw_line in lines:
            line = raw_line.strip()
            if not line:
                continue

            if line.startswith(_P2_ERR_MARK):
                payload = line[len(_P2_ERR_MARK):].strip()
                msg = payload
                try:
                    obj = json.loads(payload)
                    msg = str(obj.get("message") or payload)
                except Exception:
                    pass
                if "source_changed" in msg:
                    raise ArtifactConflictError(
                        f"Remote source changed during WebSocket pull: {msg}",
                        reason="source_changed",
                    )
                if "wire_cap_exceeded" in msg:
                    raise ArtifactBudgetError(
                        f"Remote transfer exceeded private WebSocket wire cap: {msg}",
                        reason="ws_wire_budget_exceeded",
                    )
                raise ArtifactIntegrityError(
                    f"Remote pull helper failed: {msg}",
                    reason="remote_error",
                )

            if line.startswith(_P2_START_MARK):
                if started or ended:
                    raise ArtifactIntegrityError("Duplicate transfer start marker.", reason="truncated_transfer")
                try:
                    meta = json.loads(line[len(_P2_START_MARK):].strip())
                except Exception as exc:
                    raise ArtifactIntegrityError(f"Malformed transfer start frame: {exc}", reason="truncated_transfer") from None
                if meta.get("v") != 2 or meta.get("op") != op_id:
                    raise ArtifactIntegrityError("Transfer start op/protocol mismatch.", reason="truncated_transfer")
                if meta.get("count") != len(expected) or meta.get("total_bytes") != plan.selected_bytes:
                    raise ArtifactIntegrityError(
                        "Transfer start counts do not match planned pull selection.",
                        reason="incomplete_listing",
                    )
                started = True
                continue

            if line.startswith(_P2_FILE_MARK):
                if not started or ended or cur_idx is not None:
                    raise ArtifactIntegrityError("Unexpected file header ordering in stream.", reason="truncated_transfer")
                try:
                    fmeta = json.loads(line[len(_P2_FILE_MARK):].strip())
                except Exception as exc:
                    raise ArtifactIntegrityError(f"Malformed file header frame: {exc}", reason="truncated_transfer") from None
                idx = fmeta.get("idx")
                if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0 or idx >= len(expected):
                    raise ArtifactIntegrityError("Out-of-range file index in transfer.", reason="incomplete_listing")
                if idx in seen_files or idx != len(seen_files):
                    raise ArtifactIntegrityError("Duplicate or reordered file index in transfer.", reason="truncated_transfer")
                exp_item = expected[idx]
                if fmeta.get("path") != exp_item.path or fmeta.get("size") != exp_item.size:
                    raise ArtifactIntegrityError(
                        f"Remote file metadata mismatch for index {idx} ({fmeta.get('path')!r}).",
                        reason="incomplete_listing",
                    )
                stage_path = staging.alloc_stage_file(idx)
                cur_fh = open(stage_path, "wb")
                cur_hasher = hashlib.sha256()
                cur_idx = idx
                cur_bytes = 0
                seen_files.add(idx)
                continue

            if line.startswith(_P2_CHUNK_MARK):
                if not started or ended or cur_idx is None or cur_fh is None or cur_hasher is None:
                    raise ArtifactIntegrityError("Data chunk received outside an active file record.", reason="truncated_transfer")
                rest = line[len(_P2_CHUNK_MARK):].strip()
                sp_idx = rest.find(" ")
                if sp_idx <= 0:
                    raise ArtifactIntegrityError("Malformed data chunk header.", reason="truncated_transfer")
                try:
                    c_idx = int(rest[:sp_idx])
                except ValueError:
                    raise ArtifactIntegrityError("Invalid chunk file index.", reason="truncated_transfer") from None
                if c_idx != cur_idx:
                    raise ArtifactIntegrityError("Chunk file index mismatch.", reason="truncated_transfer")
                b64_part = rest[sp_idx + 1:].strip()
                try:
                    raw = base64.b64decode(b64_part, validate=True)
                except (binascii.Error, ValueError) as exc:
                    raise ArtifactIntegrityError(
                        f"Corrupted base64 payload in transfer chunk: {exc}",
                        reason="digest_mismatch",
                    ) from None
                exp_item = expected[cur_idx]
                if cur_bytes + len(raw) > exp_item.size:
                    raise ArtifactIntegrityError(
                        f"Payload exceeded declared size for {exp_item.path!r}.",
                        reason="digest_mismatch",
                    )
                cur_fh.write(raw)
                cur_hasher.update(raw)
                cur_bytes += len(raw)
                total_received += len(raw)
                continue

            if line.startswith(_P2_FEND_MARK):
                if not started or ended or cur_idx is None or cur_fh is None or cur_hasher is None:
                    raise ArtifactIntegrityError("Unexpected file trailer ordering.", reason="truncated_transfer")
                try:
                    fend = json.loads(line[len(_P2_FEND_MARK):].strip())
                except Exception as exc:
                    raise ArtifactIntegrityError(f"Malformed file trailer: {exc}", reason="truncated_transfer") from None
                exp_item = expected[cur_idx]
                if fend.get("idx") != cur_idx:
                    raise ArtifactIntegrityError("File trailer index mismatch.", reason="truncated_transfer")
                if fend.get("bytes") != exp_item.size or cur_bytes != exp_item.size:
                    raise ArtifactIntegrityError(
                        f"Truncated file {exp_item.path!r}: expected {exp_item.size} B, got {cur_bytes} B.",
                        reason="truncated_transfer",
                    )
                exp_sha = fend.get("sha256")
                got_sha = cur_hasher.hexdigest()
                if not isinstance(exp_sha, str) or len(exp_sha) != 64 or got_sha != exp_sha:
                    raise ArtifactIntegrityError(
                        f"pull integrity check failed: sha256 mismatch for {exp_item.path!r}",
                        reason="digest_mismatch",
                    )
                cur_fh.flush()
                try:
                    os.fsync(cur_fh.fileno())
                except OSError:
                    pass
                _close_cur()
                staging.register_staged(
                    cur_idx,
                    exp_item.path,
                    staging.alloc_stage_file(cur_idx),
                    cur_bytes,
                    got_sha,
                    "ws_source_sha256_verified",
                )
                sha_by_path[exp_item.path] = got_sha
                cur_idx = None
                cur_hasher = None
                cur_bytes = 0
                continue

            if line.startswith(_P2_END_MARK):
                if not started or ended or cur_idx is not None:
                    raise ArtifactIntegrityError("Unexpected transfer end marker.", reason="truncated_transfer")
                try:
                    emeta = json.loads(line[len(_P2_END_MARK):].strip())
                except Exception as exc:
                    raise ArtifactIntegrityError(f"Malformed transfer end frame: {exc}", reason="truncated_transfer") from None
                if emeta.get("v") != 2 or emeta.get("op") != op_id:
                    raise ArtifactIntegrityError("Transfer end protocol/op mismatch.", reason="truncated_transfer")
                if emeta.get("count") != len(expected) or emeta.get("total_bytes") != plan.selected_bytes:
                    raise ArtifactIntegrityError("Transfer end total mismatch.", reason="truncated_transfer")
                ended = True
                continue

            if ended:
                # Never allow stray protocol frames after __rnt_p2_end__
                if line.startswith("__rnt_p2_"):
                    raise ArtifactIntegrityError("Trailing protocol frame after transfer end.", reason="truncated_transfer")
    finally:
        _close_cur()

    if not started or not ended or len(seen_files) != len(expected):
        raise ArtifactIntegrityError(
            f"Incomplete pull transfer: received {len(seen_files)}/{len(expected)} expected file(s).",
            reason="truncated_transfer",
        )
    return total_received, sha_by_path


class ArtifactPuller:
    """Retrieves output files from a Kaggle kernel cleanly across HTTP or WebSocket."""

    def __init__(
        self,
        kernel: KaggleKernel | Any | None = None,
        remote_output_root: str = "/kaggle/working",
        local_output_dir: Path | None = None,
        *,
        proxy_base: str | None = None,
        run_id: str | None = None,
        sync_root: Path | None = None,
        remote_sync_roots: Sequence[str] = (),
        ignore_rules: IgnoreRules | None = None,
        rnt_dir: Path | None = None,
        transport: str = "auto",
        http_transport: httpx.BaseTransport | None = None,
        route_validator: Any = None,
    ) -> None:
        self.kernel = kernel
        self.remote_root = normalize_remote_output_root(remote_output_root)
        self.local_output_dir = Path(local_output_dir) if local_output_dir is not None else Path("./outputs")
        self._explicit_proxy = proxy_base
        self.run_id = run_id
        self.sync_root = sync_root
        self.remote_sync_roots = tuple(remote_sync_roots)
        self.ignore_rules = ignore_rules
        self.rnt_dir = rnt_dir
        self.default_transport = transport
        self._http_transport = http_transport
        self._route_validator = route_validator

    @classmethod
    def from_route(
        cls,
        proxy_base: str,
        *,
        remote_output_root: str = "/kaggle/working",
        local_output_dir: Path | None = None,
        run_id: str | None = None,
        sync_root: Path | None = None,
        remote_sync_roots: Sequence[str] = (),
        ignore_rules: IgnoreRules | None = None,
        rnt_dir: Path | None = None,
        http_transport: httpx.BaseTransport | None = None,
        route_validator: Any = None,
    ) -> "ArtifactPuller":
        """Construct an out-of-band HTTP ArtifactPuller without connecting a WebSocket."""
        return cls(
            None,
            remote_output_root=remote_output_root,
            local_output_dir=local_output_dir,
            proxy_base=proxy_base,
            run_id=run_id,
            sync_root=sync_root,
            remote_sync_roots=remote_sync_roots,
            ignore_rules=ignore_rules,
            rnt_dir=rnt_dir,
            transport="http",
            http_transport=http_transport,
            route_validator=route_validator,
        )

    def _effective_proxy_base(self) -> str | None:
        raw = self._explicit_proxy or (getattr(self.kernel, "proxy_base", None) if self.kernel is not None else None)
        if not raw or not isinstance(raw, str):
            return None
        try:
            return validate_proxy_base_url(raw)
        except ConnectionError_:
            return None

    def _resolve_transport(self, transport: str | None) -> str:
        req = (transport or self.default_transport or "auto").strip().lower()
        if req not in ("auto", "http", "ws"):
            raise ArtifactUsageError(
                f"Unsupported transport {req!r}; expected auto, http, or ws.",
                reason="invalid_option",
            )
        under_working, _ = is_kaggle_working_subpath(self.remote_root)
        proxy = self._effective_proxy_base()
        has_ws = self.kernel is not None and callable(getattr(self.kernel, "execute_internal", None))

        if req == "http":
            if not under_working:
                raise ArtifactUsageError(
                    f"Proxy HTTP contents retrieval only covers `/kaggle/working` subpaths (configured `{self.remote_root}`). "
                    "Pass `--transport ws` for custom remote roots.",
                    reason="unsupported_transport",
                )
            if not proxy:
                raise ArtifactError(
                    "No valid HTTPS proxy route available for HTTP pull. Run `rnt up` or `rnt connect --url-stdin`.",
                    reason="not_connected",
                    exit_code=3,
                )
            return "http"

        if req == "ws":
            if self.kernel is None:
                raise ArtifactError(
                    "No active kernel WebSocket connection for WS pull.",
                    reason="not_connected",
                    exit_code=3,
                )
            if not has_ws:
                raise ArtifactIntegrityError(
                    "Kernel connection lacks `execute_internal` private transfer channel.",
                    reason="unsupported_transport",
                )
            return "ws"

        # auto selection upfront prior to discovery: HTTP when proxy + /kaggle/working valid, else WS.
        if under_working and proxy:
            return "http"
        if has_ws:
            return "ws"
        if self.kernel is not None:
            raise ArtifactIntegrityError(
                "Kernel connection lacks `execute_internal` private transfer channel.",
                reason="unsupported_transport",
            )
        raise ArtifactError(
            "No active route or kernel session available for artifact pull.",
            reason="not_connected",
            exit_code=3,
        )

    def _new_http_client(self, timeout: float = 30.0) -> httpx.Client:
        kw: dict[str, Any] = {
            "timeout": timeout,
            "follow_redirects": False,
            "verify": True,
        }
        if self._http_transport is not None:
            kw["transport"] = self._http_transport
        return httpx.Client(**kw)

    def _http_discover(
        self,
        proxy_base: str,
        remote_root: str,
        *,
        timeout: float = 30.0,
    ) -> tuple[list[ArtifactItem], list[str], bool]:
        under_working, sub_root = is_kaggle_working_subpath(remote_root)
        if not under_working:
            raise ArtifactUsageError("HTTP discovery requires `/kaggle/working` subpath.", reason="unsupported_transport")

        deadline = time.monotonic() + max(5.0, timeout)
        items: list[ArtifactItem] = []
        warnings: list[str] = []
        seen_dirs: set[str] = set()
        meta_bytes = 0
        dir_count = 0
        entry_count = 0

        def _http_json(url: str) -> tuple[int, Any]:
            nonlocal meta_bytes
            rem = max(1.0, deadline - time.monotonic())
            with client.stream("GET", url, headers={"Accept": "application/json"}, timeout=min(15.0, rem)) as resp:
                if 300 <= resp.status_code < 400:
                    raise ArtifactIntegrityError("Unexpected redirect from proxy Contents API.", reason="remote_error")
                ct = resp.headers.get("content-type", "")
                chunks: list[bytes] = []
                sz = 0
                for b in resp.iter_bytes(65536):
                    sz += len(b)
                    meta_bytes += len(b)
                    if meta_bytes > DEFAULT_MAX_META_BYTES:
                        raise ArtifactIntegrityError(
                            "Proxy directory metadata exceeded 8 MiB discovery cap.",
                            reason="incomplete_listing",
                        )
                    chunks.append(b)
                raw = b"".join(chunks)
                if resp.status_code in (401, 403):
                    raise ArtifactError(
                        f"Proxy rejected Contents API access (HTTP {resp.status_code}). Reconnect via `rnt up` or `rnt connect --url-stdin`.",
                        reason="not_connected",
                        exit_code=3,
                    )
                if resp.status_code == 404:
                    return 404, None
                if resp.status_code != 200:
                    raise ArtifactIntegrityError(
                        f"Proxy Contents API returned HTTP {resp.status_code}.",
                        reason="remote_error",
                    )
                if "json" not in ct.lower():
                    raise ArtifactIntegrityError(
                        f"Proxy Contents API returned unexpected content-type {ct!r}.",
                        reason="remote_error",
                    )
                try:
                    return 200, json.loads(raw.decode("utf-8"))
                except Exception as exc:
                    raise ArtifactIntegrityError(f"Malformed proxy Contents JSON: {exc}", reason="incomplete_listing") from None

        with self._new_http_client(timeout=min(15.0, timeout)) as client:
            # Verify base route health before treating sub_root 404 as missing directory
            base_url = f"{proxy_base}/api/contents" + (f"/{_encode_rel_url_path(sub_root)}" if sub_root else "") + "?content=1"
            st, body = _http_json(base_url)
            if st == 404:
                if sub_root:
                    r_st, _ = _http_json(f"{proxy_base}/api/contents?content=0")
                    if r_st == 200:
                        warnings.append(f"Remote output directory {remote_root!r} does not exist.")
                        return [], warnings, True
                raise ArtifactError(
                    "Proxy route expired or unreachable (HTTP 404 on /api/contents).",
                    reason="not_connected",
                    exit_code=3,
                )

            if not isinstance(body, dict) or body.get("type") != "directory":
                raise ArtifactIntegrityError(
                    f"Expected directory at {remote_root!r}, got {body.get('type') if isinstance(body, dict) else type(body).__name__}.",
                    reason="incomplete_listing",
                )

            stack: list[tuple[str, str, int, dict[str, Any] | None]] = [(sub_root, "", 0, body)]
            while stack:
                api_dir, rel_prefix, depth, preloaded = stack.pop()
                if depth > DEFAULT_MAX_DEPTH:
                    raise ArtifactIntegrityError("HTTP directory traversal exceeded max depth (32).", reason="incomplete_listing")
                if api_dir in seen_dirs:
                    raise ArtifactIntegrityError("Cycle detected in HTTP directory listing.", reason="incomplete_listing")
                seen_dirs.add(api_dir)
                dir_count += 1
                if dir_count > DEFAULT_MAX_DIRS:
                    raise ArtifactIntegrityError("HTTP discovery exceeded 1,000 directory limit.", reason="incomplete_listing")

                if preloaded is not None:
                    d_body = preloaded
                else:
                    d_url = f"{proxy_base}/api/contents" + (f"/{_encode_rel_url_path(api_dir)}" if api_dir else "") + "?content=1"
                    dst, d_body = _http_json(d_url)
                    if dst == 404:
                        raise ArtifactIntegrityError(
                            f"Subdirectory {api_dir!r} vanished during HTTP listing.",
                            reason="incomplete_listing",
                        )
                if not isinstance(d_body, dict) or d_body.get("type") != "directory":
                    raise ArtifactIntegrityError(
                        f"Expected directory model for {api_dir!r}.",
                        reason="incomplete_listing",
                    )
                children = d_body.get("content")
                if not isinstance(children, list):
                    raise ArtifactIntegrityError(
                        f"Directory {api_dir!r} missing `content` array in Contents API response.",
                        reason="incomplete_listing",
                    )

                for ch in children:
                    entry_count += 1
                    if entry_count > DEFAULT_MAX_DISCOVERY_ENTRIES:
                        raise ArtifactIntegrityError(
                            "HTTP discovery exceeded 10,000 entry limit.",
                            reason="incomplete_listing",
                        )
                    if not isinstance(ch, dict):
                        raise ArtifactIntegrityError("Malformed Contents API child entry.", reason="incomplete_listing")
                    cname = ch.get("name")
                    ctype = ch.get("type")
                    cpath = ch.get("path")
                    if not isinstance(cname, str) or not cname or "/" in cname or "\\" in cname or cname in (".", "..") or "\x00" in cname:
                        raise ArtifactIntegrityError(
                            f"Unsafe child entry name {cname!r} in Contents API.",
                            reason="incomplete_listing",
                        )
                    expected_api_path = f"{api_dir}/{cname}".strip("/") if api_dir else cname
                    if isinstance(cpath, str) and cpath.strip("/") != expected_api_path:
                        raise ArtifactIntegrityError(
                            f"Contents child path {cpath!r} escapes directory {api_dir!r}.",
                            reason="incomplete_listing",
                        )
                    rel_posix = f"{rel_prefix}/{cname}" if rel_prefix else cname
                    if ctype == "directory":
                        stack.append((expected_api_path, rel_posix, depth + 1, None))
                    elif ctype in ("file", "notebook"):
                        raw_sz = ch.get("size")
                        if raw_sz is None:
                            # Fetch lightweight ?content=0 metadata once when directory omitted file size
                            m_st, m_body = _http_json(f"{proxy_base}/api/contents/{_encode_rel_url_path(expected_api_path)}?content=0")
                            if m_st != 200 or not isinstance(m_body, dict) or m_body.get("size") is None:
                                raise ArtifactIntegrityError(
                                    f"Missing size metadata for remote file {rel_posix!r}.",
                                    reason="incomplete_listing",
                                )
                            raw_sz = m_body.get("size")
                            ch = m_body
                        sz = validate_nonneg_int(raw_sz, field_name=f"size({rel_posix})")
                        src_hash = ch.get("hash") if isinstance(ch.get("hash"), str) and ch.get("hash") else None
                        hash_alg = ch.get("hash_algorithm") if isinstance(ch.get("hash_algorithm"), str) else None
                        last_mod = ch.get("last_modified") if isinstance(ch.get("last_modified"), str) else None
                        items.append(
                            ArtifactItem(
                                path=rel_posix,
                                size=sz,
                                last_modified=last_mod,
                                source_hash=src_hash,
                                hash_algorithm=hash_alg,
                                source_type=str(ctype),
                            )
                        )
                    else:
                        raise ArtifactIntegrityError(
                            f"Unsupported remote entry type {ctype!r} for {rel_posix!r}.",
                            reason="incomplete_listing",
                        )

        return items, warnings, True

    def _http_fetch_all(
        self,
        proxy_base: str,
        plan: PullPlan,
        staging: StagingArea,
        *,
        timeout: float = 120.0,
    ) -> tuple[int, dict[str, str]]:
        _, sub_root = is_kaggle_working_subpath(plan.remote_root)
        deadline = time.monotonic() + max(10.0, timeout)
        total_received = 0
        labels: dict[str, str] = {}

        with self._new_http_client(timeout=min(60.0, timeout)) as client:
            for idx, item in enumerate(plan.selected):
                if callable(self._route_validator):
                    self._route_validator()
                api_rel = f"{sub_root}/{item.path}".strip("/") if sub_root else item.path
                enc = _encode_rel_url_path(api_rel)
                file_url = f"{proxy_base}/files/{enc}"
                meta_url = f"{proxy_base}/api/contents/{enc}?content=0"

                rem = max(1.0, deadline - time.monotonic())
                stage_path = staging.alloc_stage_file(idx)
                h = hashlib.sha256()
                got_bytes = 0
                head_sample = b""

                with client.stream(
                    "GET",
                    file_url,
                    headers={"Accept-Encoding": "identity"},
                    timeout=min(60.0, rem),
                ) as resp:
                    if 300 <= resp.status_code < 400:
                        raise ArtifactIntegrityError("Unexpected redirect during artifact fetch.", reason="remote_error")
                    if resp.status_code in (401, 403):
                        raise ArtifactError(
                            f"Proxy rejected download (HTTP {resp.status_code}).",
                            reason="not_connected",
                            exit_code=3,
                        )
                    if resp.status_code == 404:
                        raise ArtifactConflictError(
                            f"Remote artifact vanished before/during download: {item.path!r}",
                            reason="source_changed",
                        )
                    if resp.status_code != 200:
                        raise ArtifactIntegrityError(
                            f"HTTP download failed for {item.path!r} (status {resp.status_code}).",
                            reason="remote_error",
                        )

                    ct = resp.headers.get("content-type", "")
                    ce = (resp.headers.get("content-encoding") or "").strip().lower()
                    if ce and ce != "identity":
                        raise ArtifactIntegrityError(
                            f"Unexpected HTTP content-encoding {ce!r} for {item.path!r}.",
                            reason="remote_error",
                        )

                    cl_raw = resp.headers.get("content-length")
                    declared_cl: int | None = None
                    if cl_raw is not None:
                        try:
                            declared_cl = int(cl_raw)
                        except ValueError:
                            raise ArtifactIntegrityError(f"Invalid Content-Length header {cl_raw!r}.", reason="remote_error") from None
                        if declared_cl != item.size:
                            # Check for HTML login/interstitial responses before blaming source size drift
                            if not item.path.lower().endswith((".html", ".htm", ".xhtml")):
                                sample = b""
                                for chunk in resp.iter_bytes(512):
                                    sample += chunk
                                    if len(sample) >= 512:
                                        break
                                if _looks_like_html_interstitial(sample, ct, item.path):
                                    raise ArtifactIntegrityError(
                                        f"Unexpected HTML login/challenge response when fetching {item.path!r}.",
                                        reason="remote_error",
                                    )
                            raise ArtifactConflictError(
                                f"Remote size changed before download for {item.path!r} (planned {item.size}, server {declared_cl}).",
                                reason="source_changed",
                            )

                    with open(stage_path, "wb") as out_f:
                        for chunk in resp.iter_bytes(65536):
                            if not chunk:
                                continue
                            if len(head_sample) < 512:
                                head_sample += chunk[: 512 - len(head_sample)]
                                if _looks_like_html_interstitial(head_sample, ct, item.path):
                                    raise ArtifactIntegrityError(
                                        f"Unexpected HTML login/challenge response when fetching {item.path!r}.",
                                        reason="remote_error",
                                    )
                            got_bytes += len(chunk)
                            total_received += len(chunk)
                            if got_bytes > item.size or total_received > plan.byte_limit:
                                raise ArtifactConflictError(
                                    f"Stream exceeded planned size/budget while fetching {item.path!r} (source may be growing).",
                                    reason="source_changed",
                                )
                            h.update(chunk)
                            out_f.write(chunk)
                        out_f.flush()
                        try:
                            os.fsync(out_f.fileno())
                        except OSError:
                            pass

                    if _looks_like_html_interstitial(head_sample, ct, item.path):
                        raise ArtifactIntegrityError(
                            f"Unexpected HTML login/challenge response for {item.path!r}.",
                            reason="remote_error",
                        )
                    if declared_cl is not None and got_bytes != declared_cl:
                        raise ArtifactIntegrityError(
                            f"Truncated HTTP download for {item.path!r}: {got_bytes} != {declared_cl}.",
                            reason="truncated_transfer",
                        )
                    if got_bytes != item.size:
                        raise ArtifactConflictError(
                            f"File {item.path!r} changed size during download (expected {item.size}, got {got_bytes}).",
                            reason="source_changed",
                        )

                # Post-download ?content=0 check to detect concurrent file modifications on Kaggle
                rem2 = max(1.0, deadline - time.monotonic())
                mr = client.get(meta_url, headers={"Accept": "application/json"}, timeout=min(15.0, rem2))
                if mr.status_code != 200:
                    raise ArtifactConflictError(
                        f"Post-fetch metadata check failed for {item.path!r} (HTTP {mr.status_code}).",
                        reason="source_changed",
                    )
                try:
                    mdata = mr.json()
                except Exception:
                    raise ArtifactIntegrityError(f"Invalid post-fetch metadata JSON for {item.path!r}.", reason="remote_error") from None
                if not isinstance(mdata, dict) or mdata.get("type") not in ("file", "notebook"):
                    raise ArtifactConflictError(f"Remote target {item.path!r} changed type.", reason="source_changed")
                if validate_nonneg_int(mdata.get("size"), field_name="post_size") != got_bytes:
                    raise ArtifactConflictError(
                        f"Remote artifact {item.path!r} modified during download (size changed).",
                        reason="source_changed",
                    )
                if item.last_modified is not None and mdata.get("last_modified") != item.last_modified:
                    raise ArtifactConflictError(
                        f"Remote artifact {item.path!r} modified during download (last_modified changed).",
                        reason="source_changed",
                    )

                digest = h.hexdigest()
                ver_label = "metadata_checked"
                mhash = mdata.get("hash") or item.source_hash
                malg = (mdata.get("hash_algorithm") or item.hash_algorithm or "").lower()
                if isinstance(mhash, str) and mhash and malg == "sha256":
                    if digest != mhash.lower():
                        raise ArtifactIntegrityError(
                            f"pull integrity check failed: sha256 mismatch for {item.path!r}",
                            reason="digest_mismatch",
                        )
                    ver_label = "source_digest_verified"

                staging.register_staged(idx, item.path, stage_path, got_bytes, digest, ver_label)
                labels[item.path] = ver_label

        return total_received, labels

    def _acquire_ws_gate(self, *, wait: float = 0.0) -> None:
        if self.kernel is None:
            raise ArtifactError("No kernel connected.", reason="not_connected", exit_code=3)

        probe_fn = getattr(self.kernel, "health", None)
        deadline = time.monotonic() + max(0.0, float(wait or 0.0))

        def _read_state() -> str:
            if callable(probe_fn):
                st = probe_fn(timeout=3.0)
                if isinstance(st, dict):
                    rstate = str(st.get("remote_state") or st.get("local_exec_hint") or "unknown").lower()
                    return rstate
            es = getattr(self.kernel, "exec_state", None)
            if es is not None:
                val = getattr(es, "value", es)
                return str(val).lower()
            return "idle"

        while True:
            state = _read_state()
            if state == "idle":
                return
            if state == "busy":
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise ArtifactConflictError(
                        "Kernel is currently busy; retry when idle, pass `--wait <sec>`, or use HTTP proxy transport.",
                        reason="kernel_busy",
                        remediation="Use HTTP transport (`--transport auto`) for busy-kernel pulls or pass `--wait`.",
                    )
                time.sleep(min(0.5, rem))
                continue
            # Fail closed on unknown execution state when proxy health check fails
            if callable(probe_fn):
                raise ArtifactConflictError(
                    f"Cannot confirm idle kernel before WebSocket pull (state={state!r}).",
                    reason="kernel_busy",
                )
            return

    def _ws_lock_context(self):
        if self.rnt_dir is not None:
            return SyncLock(self.rnt_dir, timeout=5.0)
        from contextlib import nullcontext
        return nullcontext()

    def _ws_discover(self, *, wait: float = 0.0, timeout: float = 30.0) -> tuple[list[ArtifactItem], list[str], bool]:
        self._acquire_ws_gate(wait=wait)
        exec_fn = getattr(self.kernel, "execute_internal", None)
        if not callable(exec_fn):
            raise ArtifactIntegrityError(
                "Kernel lacks `execute_internal` private execution channel.",
                reason="unsupported_transport",
            )
        fn_name = f"_rnt_p2_ls_{uuid.uuid4().hex[:8]}"
        code = _WS_DISCOVER_FUNC.format(
            fn_name=fn_name,
            root=self.remote_root,
            max_entries=DEFAULT_MAX_DISCOVERY_ENTRIES,
            max_dirs=DEFAULT_MAX_DIRS,
            max_depth=DEFAULT_MAX_DEPTH,
            mark=_P2_LIST_MARK,
            err_mark=_P2_ERR_MARK,
        )
        with self._ws_lock_context():
            self._acquire_ws_gate(wait=wait)
            result = exec_fn(code, timeout=timeout, max_output_bytes=PRIVATE_MAX_BYTES)

        if not getattr(result, "complete", True) or getattr(result, "truncated", False) or getattr(result, "dropped_bytes", 0) or getattr(result, "dropped_events", 0):
            raise ArtifactIntegrityError(
                "Remote WS artifact listing was incomplete or truncated.",
                reason="incomplete_listing",
            )
        if not result.success:
            raise ArtifactIntegrityError(
                f"List failed: {result.stderr or result.plain_text() or result.status}",
                reason="remote_error",
            )

        payload: dict[str, Any] | None = None
        for line in _iter_stdout_lines(result):
            if line.startswith(_P2_ERR_MARK):
                err = line[len(_P2_ERR_MARK):].strip()
                raise ArtifactIntegrityError(f"Remote listing error: {err}", reason="incomplete_listing")
            if line.startswith(_P2_LIST_MARK):
                try:
                    payload = json.loads(line[len(_P2_LIST_MARK):].strip())
                except Exception as exc:
                    raise ArtifactIntegrityError(f"Invalid WS listing JSON: {exc}", reason="incomplete_listing") from None
                break

        if not isinstance(payload, dict):
            raise ArtifactIntegrityError("Remote WS listing produced no structured inventory record.", reason="incomplete_listing")

        if not payload.get("complete", False):
            warn_txt = "; ".join(str(w) for w in payload.get("warnings", []))
            raise ArtifactIntegrityError(
                f"Remote WS listing incomplete ({warn_txt or 'limit/access error'}).",
                reason="incomplete_listing",
            )

        warnings = [str(w) for w in payload.get("warnings", [])]
        if payload.get("symlinks_skipped"):
            warnings.append(f"Skipped {payload['symlinks_skipped']} remote symlink(s).")

        items: list[ArtifactItem] = []
        for raw in payload.get("items", []):
            if not isinstance(raw, dict):
                raise ArtifactIntegrityError("Malformed WS listing entry.", reason="incomplete_listing")
            rel = normalize_relative_posix_path(str(raw.get("path") or ""))
            sz = validate_nonneg_int(raw.get("size"), field_name=f"size({rel})")
            mns = raw.get("mtime_ns")
            items.append(
                ArtifactItem(
                    path=rel,
                    size=sz,
                    mtime_ns=int(mns) if isinstance(mns, int) and not isinstance(mns, bool) else None,
                )
            )
        return items, warnings, True

    def _ws_fetch_all(
        self,
        plan: PullPlan,
        staging: StagingArea,
        *,
        wait: float = 0.0,
        timeout: float = 120.0,
    ) -> tuple[int, dict[str, str]]:
        self._acquire_ws_gate(wait=wait)
        exec_fn = getattr(self.kernel, "execute_internal", None)
        if not callable(exec_fn):
            raise ArtifactIntegrityError(
                "Kernel lacks `execute_internal` private execution channel.",
                reason="unsupported_transport",
            )

        op_id = uuid.uuid4().hex[:12]
        fn_name = f"_rnt_p2_get_{op_id}"
        plan_tuples = [(it.path, it.size, it.mtime_ns) for it in plan.selected]
        code = _WS_PULL_FUNC.format(
            fn_name=fn_name,
            root=plan.remote_root,
            op_id=op_id,
            plan_items=plan_tuples,
            chunk_raw=WS_CHUNK_RAW_BYTES,
            wire_cap=WS_PRIVATE_SAFE_BYTES,
            start_mark=_P2_START_MARK,
            file_mark=_P2_FILE_MARK,
            chunk_mark=_P2_CHUNK_MARK,
            fend_mark=_P2_FEND_MARK,
            end_mark=_P2_END_MARK,
            err_mark=_P2_ERR_MARK,
        )
        with self._ws_lock_context():
            self._acquire_ws_gate(wait=wait)
            result = exec_fn(code, timeout=timeout, max_output_bytes=PRIVATE_MAX_BYTES)

        if not getattr(result, "complete", True) or getattr(result, "truncated", False) or getattr(result, "dropped_bytes", 0) or getattr(result, "dropped_events", 0):
            raise ArtifactIntegrityError(
                "WebSocket artifact transfer output was truncated or dropped; retry with smaller selection or HTTP transport.",
                reason="truncated_transfer",
            )
        if not result.success:
            raise ArtifactIntegrityError(
                f"Pull failed: {result.stderr or result.plain_text() or result.status}",
                reason="remote_error",
            )

        total_received, sha_by_path = decode_framed_pull(
            _iter_stdout_lines(result),
            op_id=op_id,
            plan=plan,
            staging=staging,
        )
        labels = {p: "ws_source_sha256_verified" for p in sha_by_path}
        return total_received, labels

    def _plan_internal(
        self,
        pattern: str | Sequence[str] | None = "*",
        *,
        remote_root: str | None = None,
        output_dir: Path | None = None,
        include_synced: bool = False,
        max_bytes: int | None = None,
        max_files: int = DEFAULT_MAX_FILES,
        allow_partial: bool = False,
        overwrite_policy: str = "conflict",
        transport: str | None = None,
        wait: float = 0.0,
        validate_dest: bool = True,
    ) -> PullPlan:
        eff_root = normalize_remote_output_root(remote_root or self.remote_root)
        eff_dest_raw = Path(output_dir) if output_dir is not None else self.local_output_dir
        if validate_dest:
            eff_dest = validate_destination_root(
                eff_dest_raw,
                sync_root=self.sync_root,
                ignore_rules=self.ignore_rules,
            )
        else:
            eff_dest = eff_dest_raw

        orig_root = self.remote_root
        self.remote_root = eff_root
        try:
            eff_transport = self._resolve_transport(transport)
            if eff_transport == "http":
                proxy = self._effective_proxy_base()
                assert proxy is not None
                items, disc_warnings, complete = self._http_discover(proxy, eff_root)
                sym_vis = "unverified_http"
            else:
                items, disc_warnings, complete = self._ws_discover(wait=wait)
                sym_vis = "excluded"
        finally:
            self.remote_root = orig_root

        plan = build_pull_plan(
            items=items,
            pattern=pattern,
            remote_root=eff_root,
            dest_dir=eff_dest,
            transport=eff_transport,
            run_id=self.run_id,
            excluded_subtrees=self.remote_sync_roots,
            include_synced=include_synced,
            max_bytes=max_bytes,
            max_files=max_files,
            allow_partial=allow_partial,
            overwrite_policy=overwrite_policy,
            discovery_complete=complete,
            symlink_visibility=sym_vis,
        )
        if disc_warnings:
            plan.warnings = list(disc_warnings) + list(plan.warnings)

        # Inspect host destination portability, collisions & potential conflicts before pulling anything.
        check_paths = [it.path for it in (plan.selected if plan.selected else plan.matched)]
        non_portable, conflicts, unchanged_cand, dest_warnings = inspect_plan_destination(
            check_paths,
            eff_dest,
            overwrite_policy=overwrite_policy,
        )
        plan.non_portable = non_portable
        plan.conflicts = conflicts
        plan.unchanged_candidates = unchanged_cand
        if dest_warnings:
            plan.warnings.extend(dest_warnings)
        return plan

    def list_files(
        self,
        pattern: str | Sequence[str] | None = "*",
        remote_root: str | None = None,
        *,
        include_synced: bool = False,
        transport: str | None = None,
        wait: float = 0.0,
    ) -> list[dict]:
        """List matching remote output files cleanly using normalized POSIX globs."""
        plan = self._plan_internal(
            pattern,
            remote_root=remote_root,
            output_dir=self.local_output_dir,
            include_synced=include_synced,
            allow_partial=True,
            transport=transport,
            wait=wait,
            validate_dest=False,
        )
        return [it.to_legacy_dict() for it in plan.matched]

    def plan_pull(
        self,
        pattern: str | Sequence[str] | None = "*",
        *,
        remote_root: str | None = None,
        output_dir: Path | None = None,
        include_synced: bool = False,
        max_bytes: int | None = None,
        allow_partial: bool = False,
        overwrite: bool = False,
        skip_existing: bool = False,
        transport: str | None = None,
        wait: float = 0.0,
    ) -> PullPlan:
        """Build a dry-run PullPlan with zero downloads or local directory writes."""
        if overwrite and skip_existing:
            raise ArtifactUsageError("Cannot combine `--overwrite` and `--skip-existing`.", reason="invalid_option")
        policy = "overwrite" if overwrite else ("skip_existing" if skip_existing else "conflict")
        return self._plan_internal(
            pattern,
            remote_root=remote_root,
            output_dir=output_dir,
            include_synced=include_synced,
            max_bytes=max_bytes,
            allow_partial=allow_partial,
            overwrite_policy=policy,
            transport=transport,
            wait=wait,
            validate_dest=True,
        )

    def pull_report(
        self,
        pattern: str | Sequence[str] | None = "*",
        *,
        remote_root: str | None = None,
        output_dir: Path | None = None,
        include_synced: bool = False,
        max_bytes: int | None = None,
        allow_partial: bool = False,
        overwrite: bool = False,
        skip_existing: bool = False,
        dry_run: bool = False,
        transport: str | None = None,
        wait: float = 0.0,
    ) -> PullResult:
        """Execute (or dry-run) an artifact pull and return a complete PullResult."""
        if overwrite and skip_existing:
            raise ArtifactUsageError("Cannot combine `--overwrite` and `--skip-existing`.", reason="invalid_option")
        policy = "overwrite" if overwrite else ("skip_existing" if skip_existing else "conflict")

        plan = self._plan_internal(
            pattern,
            remote_root=remote_root,
            output_dir=output_dir,
            include_synced=include_synced,
            max_bytes=max_bytes,
            allow_partial=allow_partial,
            overwrite_policy=policy,
            transport=transport,
            wait=wait,
            validate_dest=True,
        )

        if dry_run:
            return PullResult(
                source=plan.source,
                run_id=plan.run_id,
                remote_root=plan.remote_root,
                dest_dir=plan.dest_dir,
                matched=[m.path for m in plan.matched],
                skipped=list(plan.skipped),
                excluded=list(plan.excluded),
                warnings=list(plan.warnings),
                symlink_visibility=plan.symlink_visibility,
                complete=plan.budget_ok and not plan.non_portable and not plan.conflicts,
                partial=bool(plan.skipped) and bool(plan.selected),
                dry_run=True,
                phase="dry_run",
                reason="ok" if plan.can_apply else (
                    "non_portable_filename" if plan.non_portable else (
                        "budget_exceeded" if not plan.budget_ok else "destination_conflict"
                    )
                ),
                plan=plan,
            )

        base_result = PullResult(
            source=plan.source,
            run_id=plan.run_id,
            remote_root=plan.remote_root,
            dest_dir=plan.dest_dir,
            matched=[m.path for m in plan.matched],
            skipped=list(plan.skipped),
            excluded=list(plan.excluded),
            warnings=list(plan.warnings),
            symlink_visibility=plan.symlink_visibility,
            complete=True,
            partial=False,
            dry_run=False,
            phase="preflight",
            reason="ok",
            plan=plan,
        )

        if plan.non_portable:
            bad_p, bad_r = plan.non_portable[0]
            base_result.complete = False
            base_result.reason = "non_portable_filename"
            raise ArtifactPortabilityError(
                f"Cannot pull {bad_p!r}: {bad_r}",
                reason="non_portable_filename",
                result=base_result,
            )

        if not plan.budget_ok and not plan.allow_partial:
            base_result.complete = False
            base_result.reason = "budget_exceeded"
            raise ArtifactBudgetError(
                f"Selection of {len(plan.matched)} file(s) ({plan.requested_bytes} B) exceeds pull budget "
                f"({plan.byte_limit} B). Pass `--allow-partial` or narrow the pattern.",
                reason="budget_exceeded",
                remediation="Narrow the glob pattern, pass `--allow-partial`, or use external/Kaggle API export for huge checkpoints.",
                result=base_result,
            )

        if not plan.selected:
            base_result.phase = "complete"
            if plan.skipped and plan.allow_partial:
                base_result.complete = False
                base_result.partial = True
                base_result.reason = "budget_exceeded"
                raise ArtifactBudgetError(
                    "Every matching file exceeded the pull budget; nothing pulled.",
                    reason="budget_exceeded",
                    result=base_result,
                )
            return base_result

        dest_path = Path(plan.dest_dir)
        with StagingArea(dest_path, expected_bytes=plan.selected_bytes) as staging:
            if plan.source == "http":
                proxy = self._effective_proxy_base()
                assert proxy is not None
                received, labels = self._http_fetch_all(proxy, plan, staging)
            else:
                received, labels = self._ws_fetch_all(plan, staging, wait=wait)

            base_result.bytes_received = received
            base_result.verification = labels
            base_result.phase = "publish"
            res = staging.publish_all(
                overwrite_policy=plan.overwrite_policy,
                recheck_fn=self._route_validator,
                result_template=base_result,
            )

        if res.skipped:
            budget_skips = [s for s in res.skipped if s.reason in ("budget_exceeded", "file_limit_exceeded", "ws_wire_budget_exceeded")]
            if budget_skips:
                res.complete = False
                res.partial = True
                res.reason = "budget_exceeded"
                raise ArtifactBudgetError(
                    f"Partial pull completed ({len(res.files)} pulled, {len(budget_skips)} skipped over budget).",
                    reason="budget_exceeded",
                    result=res,
                )
        res.phase = "complete"
        return res

    def pull(
        self,
        pattern: str | Sequence[str] | None = "*",
        *,
        remote_root: str | None = None,
        output_dir: Path | None = None,
        include_synced: bool = False,
        max_bytes: int | None = None,
        allow_partial: bool = False,
        overwrite: bool = False,
        skip_existing: bool = False,
        transport: str | None = None,
        wait: float = 0.0,
    ) -> list[str]:
        """Pull matching files safely and return local paths written/verified."""
        res = self.pull_report(
            pattern,
            remote_root=remote_root,
            output_dir=output_dir,
            include_synced=include_synced,
            max_bytes=max_bytes,
            allow_partial=allow_partial,
            overwrite=overwrite,
            skip_existing=skip_existing,
            transport=transport,
            wait=wait,
        )
        return res.files

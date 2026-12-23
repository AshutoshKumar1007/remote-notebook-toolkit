"""Safe destination validation, private staging, and atomic artifact publication."""

from __future__ import annotations

import hashlib
import os
import shutil
import stat as stat_mod
import time
import unicodedata
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Sequence

from rnt.artifacts.plan import (
    ArtifactConflictError,
    ArtifactIntegrityError,
    ArtifactPortabilityError,
    PullResult,
    SkippedArtifact,
    normalize_relative_posix_path,
)
from rnt.auth._private_store import StatePermissionError, StateStoreError, check_no_symlink_or_reparse
from rnt.auth.lifecycle import resolve_config_dir
from rnt.sync.manifest import IgnoreRules

_WIN_FORBIDDEN_CHARS = frozenset('<>:"/\\|?*')
_WIN_RESERVED_STEMS = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
_MAX_REL_PATH_LEN = 240
_DEST_LOCK_TIMEOUT = 5.0


def validate_portable_rel_path(
    rel_posix: str,
    dest_root: Path | None = None,
    *,
    enforce_windows_names: bool = (os.name == "nt"),
) -> str:
    """Validate relative POSIX artifact path against traversal and host portability rules."""
    norm = normalize_relative_posix_path(rel_posix)
    if len(norm) > _MAX_REL_PATH_LEN:
        raise ArtifactPortabilityError(
            f"Relative path exceeds portability length limit ({_MAX_REL_PATH_LEN}): {norm!r}",
            reason="non_portable_filename",
        )

    parts = norm.split("/")
    for seg in parts:
        if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in seg):
            raise ArtifactPortabilityError(
                f"Filename contains control characters: {norm!r}",
                reason="non_portable_filename",
            )
        if enforce_windows_names:
            bad_chars = [ch for ch in seg if ch in _WIN_FORBIDDEN_CHARS]
            if bad_chars:
                raise ArtifactPortabilityError(
                    f"Filename {norm!r} contains characters disallowed on Windows ({''.join(sorted(set(bad_chars)))!r}).",
                    reason="non_portable_filename",
                    remediation="Rename the file inside the kernel without '<>:\"/\\|?*' before pulling.",
                )
            if seg.endswith((" ", ".")):
                raise ArtifactPortabilityError(
                    f"Filename segment in {norm!r} ends with a space or dot, which is unsafe on Windows.",
                    reason="non_portable_filename",
                )
            stem = seg.split(".", 1)[0].upper()
            if stem in _WIN_RESERVED_STEMS:
                raise ArtifactPortabilityError(
                    f"Filename segment {seg!r} in {norm!r} uses a Windows reserved device name.",
                    reason="non_portable_filename",
                )

    if dest_root is not None:
        full_str = str(dest_root / Path(*parts))
        if enforce_windows_names and len(full_str) > 250:
            raise ArtifactPortabilityError(
                f"Destination path exceeds Windows MAX_PATH margin ({len(full_str)} chars): {norm!r}",
                reason="non_portable_filename",
                remediation="Pass a shorter `-o` output directory path.",
            )
    return norm


def _ensure_not_reparse(path: Path) -> None:
    try:
        check_no_symlink_or_reparse(path)
    except (StatePermissionError, StateStoreError) as exc:
        raise ArtifactPortabilityError(
            f"Refusing unsafe symlink/reparse point at destination path {path}: {exc}",
            reason="unsafe_destination",
            remediation="Replace symlinks or junctions in the destination path with regular directories.",
        ) from None


def _ensure_no_reparse_ancestors(path: Path) -> None:
    """Validate every existing path component from anchor to leaf without resolving links."""
    abs_path = Path(os.path.abspath(path))
    chain: list[Path] = []
    cur = abs_path
    while True:
        chain.append(cur)
        parent = cur.parent
        if parent == cur or str(cur) == cur.anchor:
            break
        cur = parent
    for component in reversed(chain):
        if os.path.lexists(component):
            _ensure_not_reparse(component)


def _safe_mkdir_parents(target_dir: Path) -> None:
    """Create missing directories segment-by-segment without traversing links or junctions."""
    abs_target = Path(os.path.abspath(target_dir))
    _ensure_no_reparse_ancestors(abs_target)
    chain: list[Path] = []
    cur = abs_target
    while True:
        if cur.parent == cur or str(cur) == cur.anchor:
            break
        chain.append(cur)
        cur = cur.parent
    for component in reversed(chain):
        if os.path.lexists(component):
            _ensure_not_reparse(component)
        else:
            component.mkdir(exist_ok=True)
            _ensure_not_reparse(component)
        st = os.lstat(component)
        if not stat_mod.S_ISDIR(st.st_mode):
            raise ArtifactPortabilityError(
                f"Destination component {component} exists and is not a directory.",
                reason="unsafe_destination",
            )


def validate_destination_root(
    dest_dir: Path,
    *,
    project_dir: Path | None = None,
    sync_root: Path | None = None,
    ignore_rules: IgnoreRules | None = None,
) -> Path:
    """Validate destination root before discovery/write (blocks links, git, private state, synced tree)."""
    raw_path = Path(dest_dir)
    _ensure_no_reparse_ancestors(raw_path)
    if os.path.lexists(raw_path):
        _ensure_not_reparse(raw_path)
        st = os.lstat(raw_path)
        if not stat_mod.S_ISDIR(st.st_mode):
            raise ArtifactPortabilityError(
                f"Output destination {raw_path} exists and is not a directory.",
                reason="unsafe_destination",
            )

    parts_cf = [p.casefold() for p in raw_path.parts]
    if ".git" in parts_cf or ".rnt" in parts_cf:
        raise ArtifactConflictError(
            f"Refusing to pull outputs into internal repository/state directory: {raw_path}",
            reason="sync_overlap",
            remediation="Choose `./outputs` or another directory outside `.git` and `.rnt`.",
        )

    resolved = raw_path.resolve()

    try:
        cfg_dir = resolve_config_dir().resolve()
        if resolved == cfg_dir or cfg_dir in resolved.parents:
            raise ArtifactConflictError(
                f"Refusing to pull outputs into RNT private config directory: {resolved}",
                reason="sync_overlap",
            )
    except Exception as exc:
        if isinstance(exc, ArtifactConflictError):
            raise

    if sync_root is not None:
        sync_res = sync_root.resolve()
        if resolved == sync_res:
            raise ArtifactConflictError(
                f"Destination directory {resolved} equals sync_root; pulled files would be uploaded back on sync.",
                reason="sync_overlap",
                remediation="Pull into `./outputs` or pass `-o <ignored_dir>` outside sync_root.",
            )
        try:
            rel_to_sync = resolved.relative_to(sync_res).as_posix()
        except ValueError:
            rel_to_sync = ""
        if rel_to_sync:
            rules = ignore_rules or IgnoreRules()
            if not rules.should_ignore(rel_to_sync, is_dir=True):
                raise ArtifactConflictError(
                    f"Destination directory `-o {dest_dir}` is inside synced directory `{sync_res}` and is NOT ignored.",
                    reason="sync_overlap",
                    remediation="Add this output directory to `.rntignore` or pull into `./outputs`.",
                )

    return resolved


def inspect_plan_destination(
    rel_paths: Sequence[str],
    dest_root: Path,
    *,
    overwrite_policy: str,
    enforce_windows_names: bool = (os.name == "nt"),
) -> tuple[list[tuple[str, str]], list[str], list[str], list[str]]:
    """Pre-check portability, collisions, and existing target paths before downloading."""
    non_portable: list[tuple[str, str]] = []
    conflicts: list[str] = []
    unchanged_candidates: list[str] = []
    warnings: list[str] = []

    seen_cf: dict[str, str] = {}
    norm_list: list[str] = []
    for rel in rel_paths:
        try:
            norm = validate_portable_rel_path(
                rel,
                dest_root=dest_root,
                enforce_windows_names=enforce_windows_names,
            )
        except ArtifactPortabilityError as exc:
            non_portable.append((rel, str(exc)))
            continue
        key = unicodedata.normalize("NFC", norm).casefold()
        if key in seen_cf and seen_cf[key] != norm:
            non_portable.append((rel, f"Case/Unicode collision with {seen_cf[key]!r}"))
            continue
        seen_cf[key] = norm
        norm_list.append(norm)

    # Check file/directory prefix conflicts across plan items
    path_set = set(norm_list)
    for p in norm_list:
        segs = p.split("/")
        for i in range(1, len(segs)):
            anc = "/".join(segs[:i])
            if anc in path_set:
                non_portable.append((p, f"Path prefix {anc!r} collides with a planned file"))
                break

    _ensure_no_reparse_ancestors(dest_root)
    if dest_root.exists():
        _ensure_not_reparse(dest_root)
        for p in norm_list:
            segs = p.split("/")
            cur = dest_root
            blocked = False
            for parent_seg in segs[:-1]:
                cur = cur / parent_seg
                if cur.exists() or cur.is_symlink():
                    _ensure_not_reparse(cur)
                    st = os.lstat(cur)
                    if not stat_mod.S_ISDIR(st.st_mode):
                        non_portable.append((p, f"Ancestor {cur} exists as a non-directory"))
                        blocked = True
                        break
            if blocked:
                continue

            target = dest_root / Path(*segs)
            if target.exists() or target.is_symlink():
                _ensure_not_reparse(target)
                st = os.lstat(target)
                if not stat_mod.S_ISREG(st.st_mode):
                    non_portable.append((p, f"Target path {target} exists and is not a regular file"))
                    continue
                if overwrite_policy == "conflict":
                    # Existing regular file might differ; actual byte compare runs after staging
                    # unless dry-run needs potential conflict awareness.
                    conflicts.append(p)
                elif overwrite_policy == "skip_existing":
                    unchanged_candidates.append(p)

    return non_portable, conflicts, unchanged_candidates, warnings


def _sha256_regular_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


@contextmanager
def _destination_lock(lock_path: Path, timeout: float = _DEST_LOCK_TIMEOUT) -> Iterator[None]:
    _safe_mkdir_parents(lock_path.parent)
    _ensure_not_reparse(lock_path.parent)
    if lock_path.is_symlink():
        raise ArtifactPortabilityError(f"Refusing symlinked lock file: {lock_path}", reason="unsafe_destination")
    fh = open(lock_path, "a+b")
    deadline = time.monotonic() + max(0.0, timeout)
    acquired = False
    try:
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    fh.seek(0)
                    if os.fstat(fh.fileno()).st_size == 0:
                        fh.write(b"\0")
                        fh.flush()
                        fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise ArtifactConflictError(
                        f"Another `rnt pull` holds destination lock {lock_path.name}; retry shortly.",
                        reason="destination_conflict",
                    ) from None
                time.sleep(0.05)
        yield
    finally:
        if acquired:
            try:
                if os.name == "nt":
                    import msvcrt
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        try:
            fh.close()
        except OSError:
            pass


def _copy_exclusive_new(src: Path, dst: Path) -> None:
    """Create *dst* with O_EXCL (fail if created concurrently) or atomic hardlink when absent."""
    try:
        os.link(src, dst)
        return
    except FileExistsError:
        raise
    except OSError:
        pass

    fd = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(fd, "wb") as out_f, open(src, "rb") as in_f:
            while True:
                buf = in_f.read(65536)
                if not buf:
                    break
                out_f.write(buf)
            out_f.flush()
            try:
                os.fsync(out_f.fileno())
            except OSError:
                pass
    except Exception:
        try:
            dst.unlink()
        except OSError:
            pass
        raise


def _atomic_replace_verified(src: Path, dst: Path, expected_stat: tuple[int, int, int]) -> None:
    """Replace existing regular *dst* atomically after verifying stat did not race."""
    _ensure_not_reparse(dst)
    cur = os.lstat(dst)
    if not stat_mod.S_ISREG(cur.st_mode):
        raise ArtifactPortabilityError(f"Destination {dst} changed to non-regular file.", reason="unsafe_destination")
    if (cur.st_dev, cur.st_ino, cur.st_size) != expected_stat:
        raise ArtifactConflictError(
            f"Destination {dst} was modified concurrently before publication.",
            reason="destination_conflict",
        )
    # Create sibling temp on same directory, write, fsync, replace
    import tempfile
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    try:
        with os.fdopen(fd, "wb") as out_f, open(src, "rb") as in_f:
            while True:
                buf = in_f.read(65536)
                if not buf:
                    break
                out_f.write(buf)
            out_f.flush()
            try:
                os.fsync(out_f.fileno())
            except OSError:
                pass
        cur2 = os.lstat(dst)
        if (cur2.st_dev, cur2.st_ino, cur2.st_size) != expected_stat:
            raise ArtifactConflictError(
                f"Destination {dst} was modified concurrently before replace.",
                reason="destination_conflict",
            )
        os.replace(tmp_name, dst)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


@dataclass
class StagedArtifact:
    rel_posix: str
    stage_path: Path
    size: int
    sha256: str
    verification_label: str


class StagingArea:
    """Private operation-owned staging workspace guaranteeing no early destination writes."""

    def __init__(self, dest_root: Path, expected_bytes: int = 0) -> None:
        self.dest_root = dest_root
        self.op_id = uuid.uuid4().hex[:10]
        # Stage under dest_root if dest_root already exists, else dest_root.parent so failed runs leave 0 dirs.
        parent = dest_root if dest_root.exists() else dest_root.parent
        self.parent = parent
        self.stage_dir = parent / f".rnt-pull-stage-{self.op_id}"
        self.lock_path = parent / ".rnt-pull-dest.lock"
        self.expected_bytes = expected_bytes
        self.items: dict[int, StagedArtifact] = {}

    def __enter__(self) -> "StagingArea":
        _ensure_no_reparse_ancestors(self.dest_root)
        _safe_mkdir_parents(self.parent)
        _ensure_not_reparse(self.parent)
        try:
            usage = shutil.disk_usage(self.parent)
            if self.expected_bytes > 0 and usage.free < self.expected_bytes:
                raise ArtifactPortabilityError(
                    f"Insufficient free disk space in {self.parent} ({usage.free} B free, need {self.expected_bytes} B).",
                    reason="disk_full",
                )
        except OSError:
            pass
        self.stage_dir.mkdir(parents=False, exist_ok=False)
        _ensure_not_reparse(self.stage_dir)
        return self

    def alloc_stage_file(self, index: int) -> Path:
        return self.stage_dir / f"item_{index}.bin"

    def register_staged(
        self,
        index: int,
        rel_posix: str,
        stage_path: Path,
        size: int,
        sha256: str,
        verification_label: str,
    ) -> None:
        self.items[index] = StagedArtifact(
            rel_posix=rel_posix,
            stage_path=stage_path,
            size=size,
            sha256=sha256,
            verification_label=verification_label,
        )

    def publish_all(
        self,
        *,
        overwrite_policy: str,
        recheck_fn: Any = None,
        result_template: PullResult,
    ) -> PullResult:
        """Validate all destinations under lock, then commit each staged file cleanly."""
        ordered = [self.items[idx] for idx in sorted(self.items)]
        if not ordered:
            return result_template

        with _destination_lock(self.lock_path):
            _ensure_no_reparse_ancestors(self.dest_root)
            if callable(recheck_fn):
                recheck_fn()

            # Pre-commit check over ALL files before publishing the first one!
            actions: list[tuple[StagedArtifact, Path, str, tuple[int, int, int] | None]] = []
            conflict_paths: list[str] = []

            for art in ordered:
                validate_portable_rel_path(art.rel_posix, dest_root=self.dest_root)
                target = self.dest_root / Path(*art.rel_posix.split("/"))
                _ensure_no_reparse_ancestors(self.dest_root)
                cur = self.dest_root
                for seg in art.rel_posix.split("/")[:-1]:
                    cur = cur / seg
                    if cur.exists() or cur.is_symlink():
                        _ensure_not_reparse(cur)
                        st_anc = os.lstat(cur)
                        if not stat_mod.S_ISDIR(st_anc.st_mode):
                            raise ArtifactPortabilityError(
                                f"Ancestor path {cur} is not a directory.",
                                reason="unsafe_destination",
                            )
                if target.exists() or target.is_symlink():
                    _ensure_not_reparse(target)
                    st = os.lstat(target)
                    if not stat_mod.S_ISREG(st.st_mode):
                        raise ArtifactPortabilityError(
                            f"Target path {target} exists and is not a regular file.",
                            reason="unsafe_destination",
                        )
                    local_sha = _sha256_regular_file(target)
                    if local_sha == art.sha256:
                        actions.append((art, target, "unchanged", None))
                    elif overwrite_policy == "skip_existing":
                        actions.append((art, target, "skip", None))
                    elif overwrite_policy == "conflict":
                        conflict_paths.append(art.rel_posix)
                    else:  # overwrite
                        actions.append((art, target, "replace", (st.st_dev, st.st_ino, st.st_size)))
                else:
                    actions.append((art, target, "create", None))

            if conflict_paths:
                result_template.complete = False
                result_template.phase = "preflight_destination"
                result_template.reason = "destination_conflict"
                raise ArtifactConflictError(
                    f"Existing local artifact(s) differ from remote: {conflict_paths}. "
                    "Pass `--overwrite` to replace or `--skip-existing` to keep local files.",
                    reason="destination_conflict",
                    result=result_template,
                )

            # Create destination directories & commit each verified file
            if any(act in ("create", "replace") for _, _, act, _ in actions):
                _safe_mkdir_parents(self.dest_root)
                _ensure_not_reparse(self.dest_root)

            written: list[str] = []
            unchanged: list[str] = list(result_template.unchanged)
            files_out: list[str] = list(result_template.files)
            skipped: list[SkippedArtifact] = list(result_template.skipped)
            verification: dict[str, str] = dict(result_template.verification)
            bytes_pub = 0

            for art, target, act, exp_stat in actions:
                if act == "unchanged":
                    target_str = str(target)
                    unchanged.append(target_str)
                    files_out.append(target_str)
                    verification[art.rel_posix] = art.verification_label
                    continue
                if act == "skip":
                    skipped.append(
                        SkippedArtifact(
                            path=art.rel_posix,
                            size=art.size,
                            reason="existing_different",
                            detail="skipped by --skip-existing policy",
                        )
                    )
                    continue

                try:
                    # Verify each intermediate directory without following symlinks
                    cur_dir = self.dest_root
                    for seg in art.rel_posix.split("/")[:-1]:
                        cur_dir = cur_dir / seg
                        cur_dir.mkdir(exist_ok=True)
                        _ensure_not_reparse(cur_dir)

                    if act == "create":
                        _copy_exclusive_new(art.stage_path, target)
                    else:
                        assert exp_stat is not None
                        _atomic_replace_verified(art.stage_path, target, exp_stat)
                    target_str = str(target)
                    written.append(target_str)
                    files_out.append(target_str)
                    bytes_pub += art.size
                    verification[art.rel_posix] = art.verification_label
                except Exception as exc:
                    result_template.written = written
                    result_template.unchanged = unchanged
                    result_template.files = files_out
                    result_template.skipped = skipped
                    result_template.bytes_published = bytes_pub
                    result_template.verification = verification
                    result_template.complete = False
                    result_template.partial = bool(written)
                    result_template.phase = "publish"
                    result_template.reason = "partial_publish" if written else "local_io_error"
                    result_template.failures.append({"path": art.rel_posix, "error": str(exc)})
                    if isinstance(exc, ArtifactConflictError):
                        raise ArtifactConflictError(
                            str(exc), reason="destination_conflict", result=result_template
                        ) from None
                    if written:
                        raise ArtifactIntegrityError(
                            f"Partial publication failure at {art.rel_posix}: {exc}",
                            reason="partial_publish",
                            result=result_template,
                            exit_code=1,
                        ) from None
                    raise ArtifactPortabilityError(
                        f"Failed writing artifact {art.rel_posix}: {exc}",
                        reason="local_io_error",
                        result=result_template,
                    ) from None

            result_template.written = written
            result_template.unchanged = unchanged
            result_template.files = files_out
            result_template.skipped = skipped
            result_template.bytes_published = bytes_pub
            result_template.verification = verification
            return result_template

    def __exit__(self, *exc: object) -> None:
        try:
            shutil.rmtree(self.stage_dir, ignore_errors=True)
        except OSError:
            pass

"""Typed data models for the Kaggle control plane."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

_INT_STR_RE = re.compile(r"^-?[0-9]+$")
_POS_INT_STR_RE = re.compile(r"^[0-9]+$")
_MAX_TREE_DEPTH = 64
_MAX_TREE_NODES = 10_000


def _as_int(v: object) -> int | None:
    """Coerce an int or canonical decimal integer string (rejects bool and float)."""
    if v is None or isinstance(v, (bool, float)):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, str):
        s = v.strip()
        if not s or not _INT_STR_RE.match(s):
            return None
        try:
            return int(s, 10)
        except ValueError:
            return None
    return None


def _pos_id(v: object) -> int | None:
    """Coerce a strictly positive entity ID (> 0; rejects bool, float, zero, negative)."""
    if v is None or isinstance(v, (bool, float)):
        return None
    if isinstance(v, int):
        return v if v > 0 else None
    if isinstance(v, str):
        s = v.strip()
        if not s or not _POS_INT_STR_RE.match(s):
            return None
        try:
            val = int(s, 10)
            return val if val > 0 else None
        except ValueError:
            return None
    return None


def _nonneg_int(v: object) -> int | None:
    """Coerce a non-negative integer count (>= 0; rejects bool, float, negative)."""
    val = _as_int(v)
    return val if val is not None and val >= 0 else None


def _secs(v: object) -> float:
    """Kaggle encodes durations as '108000s' strings. Rejects NaN/Inf/malformed non-empty values."""
    if v is None or v == "":
        return 0.0
    if isinstance(v, bool):
        raise ValueError(f"Invalid quota duration bool: {v!r}")
    raw = str(v).strip()
    if not raw:
        return 0.0
    if raw.endswith(("s", "S")):
        raw = raw[:-1]
    val = float(raw)
    if not math.isfinite(val) or val < 0:
        raise ValueError(f"Invalid non-finite or negative quota duration: {v!r}")
    return val


@dataclass
class AcceleratorQuota:
    name: str
    total_h: float
    used_h: float
    reserved_h: float
    present: bool = True

    @property
    def remaining_h(self) -> float:
        return max(0.0, self.total_h - self.used_h - self.reserved_h)

    @classmethod
    def from_block(cls, name: str, block: object) -> "AcceleratorQuota":
        if block is None:
            return cls(name, 0.0, 0.0, 0.0, present=False)
        if not isinstance(block, dict):
            raise ValueError(f"Invalid {name} quota block type")
        present = bool(block)
        return cls(
            name,
            _secs(block.get("totalTimeAllowed")) / 3600,
            _secs(block.get("timeUsed")) / 3600,
            _secs(block.get("timeReserved")) / 3600,
            present=present,
        )


@dataclass
class QuotaStats:
    gpu: AcceleratorQuota
    tpu: AcceleratorQuota
    refresh_time: str | None

    @classmethod
    def from_api(cls, d: object) -> "QuotaStats":
        if not isinstance(d, dict):
            raise ValueError("Invalid QuotaStats envelope")
        refresh = d.get("quotaRefreshTime")
        return cls(
            gpu=AcceleratorQuota.from_block("GPU", d.get("gpuQuota")),
            tpu=AcceleratorQuota.from_block("TPU", d.get("tpuQuota")),
            refresh_time=refresh if isinstance(refresh, str) else None,
        )


@dataclass
class QuotaLimits:
    gpu_interactive: int | None = None
    gpu_batch: int | None = None
    cpu_interactive: int | None = None
    cpu_batch: int | None = None
    tpu_interactive: int | None = None
    tpu_batch: int | None = None

    @classmethod
    def from_api(cls, d: object) -> "QuotaLimits":
        if d is None:
            return cls()
        if not isinstance(d, dict):
            raise ValueError("Invalid QuotaLimits envelope")
        return cls(
            gpu_interactive=_nonneg_int(d.get("gpuInteractive")),
            gpu_batch=_nonneg_int(d.get("gpuBatch")),
            cpu_interactive=_nonneg_int(d.get("cpuInteractive")),
            cpu_batch=_nonneg_int(d.get("cpuBatch")),
            tpu_interactive=_nonneg_int(d.get("tpuInteractive")),
            tpu_batch=_nonneg_int(d.get("tpuBatch")),
        )


@dataclass
class SessionInfo:
    """An active kernel session. run_id == sessionId == kernelRunId == kernelSessionId."""
    kernel_id: int | None
    run_id: int | None
    type: str | None
    title: str | None
    raw: dict = field(default_factory=dict)

    @classmethod
    def from_api(cls, s: dict) -> "SessionInfo":
        return cls(
            kernel_id=_pos_id(s.get("kernelId")),
            run_id=_pos_id(s.get("kernelRunId")),
            type=s.get("type") if isinstance(s.get("type"), str) else None,
            title=s.get("title") if isinstance(s.get("title"), str) else None,
            raw=s,
        )


@dataclass
class SessionList:
    sessions: list[SessionInfo]
    limits: QuotaLimits
    total_count: int | None = None
    incomplete_reason: str | None = None
    _complete_flag: bool | None = field(default=None, repr=False)

    @property
    def is_complete(self) -> bool:
        if self.incomplete_reason is not None:
            return False
        if self._complete_flag is not None:
            return self._complete_flag
        run_ids = [s.run_id for s in self.sessions if s.run_id is not None]
        if len(run_ids) != len(set(run_ids)):
            return False
        if self.total_count is None:
            return True
        return len(self.sessions) == self.total_count

    @classmethod
    def from_api(cls, d: object) -> "SessionList":
        if not isinstance(d, dict):
            raise ValueError("Invalid SessionList envelope")

        raw_sessions = d.get("sessions")
        if raw_sessions is not None and not isinstance(raw_sessions, list):
            raise ValueError("Invalid SessionList.sessions field")

        raw_limits = d.get("quotaLimits")
        if raw_limits is not None and not isinstance(raw_limits, dict):
            raise ValueError("Invalid SessionList.quotaLimits field")

        incomplete_reason: str | None = None
        if (
            bool(d.get("nextPageToken"))
            or bool(d.get("next_page_token"))
            or d.get("hasMore") is True
        ):
            incomplete_reason = "continuation_pending"
        elif (
            "quotaLimits" not in d
            and "sessions" not in d
            and "totalCount" not in d
        ):
            # Bare {} omits both inventory and quota metadata -> cannot verify empty state.
            incomplete_reason = "missing_inventory_fields"

        sessions: list[SessionInfo] = []
        seen_runs: set[int] = set()
        malformed = 0
        duplicates = 0

        for item in (raw_sessions or []):
            if not isinstance(item, dict):
                malformed += 1
                continue
            rid = _pos_id(item.get("kernelRunId"))
            has_kid = "kernelId" in item and item.get("kernelId") is not None
            kid = _pos_id(item.get("kernelId")) if has_kid else None
            if rid is None or (has_kid and kid is None):
                malformed += 1
                continue
            if rid in seen_runs:
                duplicates += 1
                continue
            seen_runs.add(rid)
            sessions.append(SessionInfo.from_api(item))

        has_total = "totalCount" in d and d.get("totalCount") is not None
        total_count = _nonneg_int(d.get("totalCount")) if has_total else None

        if incomplete_reason is None:
            if malformed > 0:
                incomplete_reason = "malformed_session_entry"
            elif duplicates > 0:
                incomplete_reason = "duplicate_run_id"
            elif has_total and (total_count is None or total_count != len(sessions)):
                incomplete_reason = "total_count_mismatch"

        return cls(
            sessions=sessions,
            limits=QuotaLimits.from_api(raw_limits),
            total_count=total_count,
            incomplete_reason=incomplete_reason,
            _complete_flag=(incomplete_reason is None),
        )


@dataclass(frozen=True)
class UserProfile:
    """Verified Kaggle account identity from `users.UsersService/GetCurrentUser`."""
    user_id: int
    username: str
    display_name: str

    @classmethod
    def from_api(cls, d: object) -> "UserProfile":
        if not isinstance(d, dict):
            raise ValueError("Invalid GetCurrentUser response envelope.")
        uid = _pos_id(d.get("id"))
        username = d.get("userName")
        if uid is None or not isinstance(username, str) or not username.strip():
            raise ValueError("Guest or unauthenticated user response.")
        display = d.get("displayName")
        return cls(
            user_id=uid,
            username=username.strip(),
            display_name=str(display).strip() if isinstance(display, str) and display.strip() else username.strip(),
        )


@dataclass
class DatasetInfo:
    dataset_id: int | None
    version_id: int | None   # currentDatasetVersionId == sourceId
    mount_slug: str | None

    @classmethod
    def from_api(cls, d: object) -> "DatasetInfo":
        if not isinstance(d, dict):
            raise ValueError("Invalid GetDatasetByUrl response envelope")
        ds = d.get("dataset")
        if ds is None:
            ds = {}
        elif not isinstance(ds, dict):
            raise ValueError("Invalid dataset block")
        src = ds.get("datasource")
        if src is None:
            src = {}
        elif not isinstance(src, dict):
            raise ValueError("Invalid datasource block")
        slug = ds.get("datasetSlug")
        return cls(
            dataset_id=_pos_id(src.get("datasetId")),
            version_id=_pos_id(src.get("currentDatasetVersionId")),
            mount_slug=slug.strip() if isinstance(slug, str) and slug.strip() else None,
        )

    def to_source(self, pinned: bool = False) -> dict:
        """Verified dataSources[] element. databundleVersionId omitted (Kaggle resolves it)."""
        return {
            "sourceType": "DATA_SOURCE_TYPE_DATASET_VERSION",
            "sourceId": self.version_id,
            "datasetId": self.dataset_id,
            "mountSlug": self.mount_slug,
            "isSourceIdPinned": pinned,
        }


# ── Milestone 2/4 models — grounded against live Kaggle wire shapes ──

def _num(v: object) -> float | None:
    """Parse a numeric that may be int/float or a '120s' duration string."""
    if v is None or isinstance(v, bool):
        return None
    try:
        val = float(str(v).strip().rstrip("sS"))
        return val if math.isfinite(val) else None
    except (TypeError, ValueError):
        return None


def _normalize_dataset_ref(url: object, owner: object, slug: object) -> str | None:
    own = owner.strip() if isinstance(owner, str) and owner.strip() else None
    sl = slug.strip().strip("/") if isinstance(slug, str) and slug.strip().strip("/") else None
    if isinstance(url, str) and url.strip():
        raw = url.strip().split("?", 1)[0].split("#", 1)[0].rstrip("/")
        if raw.startswith(("https://www.kaggle.com/", "http://www.kaggle.com/", "https://kaggle.com/")):
            raw = "/" + raw.split("/", 3)[3] if len(raw.split("/", 3)) > 3 else ""
        trimmed = raw.lstrip("/")
        if trimmed.startswith("datasets/"):
            trimmed = trimmed[len("datasets/"):]
        parts = [p for p in trimmed.split("/") if p]
        if len(parts) >= 2 and "/" not in parts[0]:
            return f"{parts[0]}/{parts[1]}"
    if own and sl and "/" not in own and "/" not in sl:
        return f"{own}/{sl}"
    if sl and "/" not in sl:
        return sl
    return None


@dataclass
class KernelVersion:
    """One entry from ListKernelVersions."""
    version_number: int | None
    version_name: str | None
    version_type: str | None      # QUICK | BATCH
    status: str | None            # COMPLETE | QUEUED | RUNNING | ERROR
    run_seconds: float | None
    raw: dict = field(default_factory=dict)

    @classmethod
    def from_api(cls, v: dict) -> "KernelVersion":
        ver = v.get("version") or {}
        run = v.get("run") or {}
        run_info = run.get("runInfo") or {}
        if not isinstance(ver, dict):
            ver = {}
        if not isinstance(run, dict):
            run = {}
        if not isinstance(run_info, dict):
            run_info = {}
        return cls(
            version_number=_nonneg_int(ver.get("versionNumber") if ver.get("versionNumber") is not None else v.get("versionNumber")),
            version_name=run.get("title") or v.get("versionName") or v.get("title"),
            version_type=ver.get("versionType") or v.get("versionType"),
            status=run.get("status") or v.get("status"),
            run_seconds=_num(
                run_info.get("runTimeSeconds")
                if run_info.get("runTimeSeconds") is not None
                else (v.get("runtimeSeconds") if v.get("runtimeSeconds") is not None else v.get("totalRuntimeSeconds"))
            ),
            raw=v,
        )


def parse_versions(d: object) -> list["KernelVersion"]:
    if not isinstance(d, dict):
        raise ValueError("Invalid ListKernelVersions response envelope")
    items = d.get("versions") or d.get("kernelVersions") or d.get("items") or []
    if not isinstance(items, list):
        raise ValueError("Invalid ListKernelVersions items list")
    return [KernelVersion.from_api(v) for v in items if isinstance(v, dict)]


@dataclass
class DatasetHit:
    """One result card from SearchDatasets."""
    ref: str | None               # owner/slug
    title: str | None
    owner: str | None
    total_bytes: int | None
    file_count: int | None
    dataset_id: int | None
    version_id: int | None
    raw: dict = field(default_factory=dict)

    @classmethod
    def from_api(cls, d: dict) -> "DatasetHit":
        src = d.get("datasource") or {}
        if not isinstance(src, dict):
            src = {}
        owner_user = d.get("ownerUser")
        owner = (
            d.get("ownerName")
            or (owner_user.get("userName") if isinstance(owner_user, dict) else None)
            or d.get("owner")
        )
        slug = d.get("datasetSlug") or d.get("slug")
        url = d.get("datasetUrl")
        ref = _normalize_dataset_ref(url, owner, slug)
        tb = d.get("datasetSize")
        if tb is None:
            tb = d.get("totalBytes")
        if tb is None:
            tb = d.get("totalSize")
        fc = d.get("fileCount")
        if fc is None:
            fc = d.get("totalFiles")
        vid = src.get("currentDatasetVersionId")
        if vid is None:
            vid = d.get("currentDatasetVersionId")
        if vid is None:
            vid = d.get("versionId")
        return cls(
            ref=ref,
            title=src.get("title") or d.get("title") or d.get("name"),
            owner=owner.strip() if isinstance(owner, str) and owner.strip() else None,
            total_bytes=_nonneg_int(tb),
            file_count=_nonneg_int(fc),
            dataset_id=_pos_id(src.get("datasetId") if src.get("datasetId") is not None else d.get("datasetId")),
            version_id=_pos_id(vid),
            raw=d,
        )


@dataclass
class SearchPage:
    """Validated server page returned by datasets.DatasetService/SearchDatasets."""
    items: list[DatasetHit]
    page: int
    total_results: int | None
    has_more: bool
    client_truncated: bool = False
    incomplete_reason: str | None = None


def parse_search_page(d: object, *, page: int = 1) -> SearchPage:
    if not isinstance(d, dict):
        raise ValueError("Invalid SearchDatasets response envelope")
    dl = d.get("datasetList")
    if dl is not None and not isinstance(dl, dict):
        raise ValueError("Invalid SearchDatasets.datasetList envelope")
    dl_obj = dl or {}
    if dl_obj and "items" in dl_obj and dl_obj["items"] is not None and not isinstance(dl_obj["items"], list):
        raise ValueError("Invalid SearchDatasets.datasetList.items list")
    raw_items = (
        dl_obj.get("items")
        if dl_obj
        else (d.get("datasets") or d.get("results") or d.get("items") or [])
    )
    if raw_items is None:
        raw_items = []
    if not isinstance(raw_items, list):
        raise ValueError("Invalid SearchDatasets items list")
    hits = [DatasetHit.from_api(x) for x in raw_items if isinstance(x, dict)]
    total_raw = dl_obj.get("totalResults") if isinstance(dl_obj, dict) else None
    if total_raw is None:
        total_raw = d.get("totalResults")
    total_results = _nonneg_int(total_raw) if total_raw is not None else None
    has_more = bool(d.get("hasMore", False))
    return SearchPage(
        items=hits,
        page=page,
        total_results=total_results,
        has_more=has_more,
    )


def parse_dataset_hits(d: object) -> list["DatasetHit"]:
    return parse_search_page(d, page=1).items


@dataclass
class OutputFile:
    """A file under /kaggle/working. Live ListKernelSessionOutput returns `{items: [{fullPath, fileType}]}`."""
    path: str | None
    size: int | None
    url: str | None
    file_type: str | None = None
    raw: dict = field(default_factory=dict)

    @classmethod
    def from_api(cls, d: dict) -> "OutputFile":
        sz = d.get("size")
        if sz is None:
            sz = d.get("sizeBytes")
        return cls(
            path=d.get("fullPath") or d.get("path") or d.get("fileName") or d.get("name"),
            size=_nonneg_int(sz),
            url=d.get("url") or d.get("downloadUrl"),
            file_type=d.get("fileType"),
            raw=d,
        )


@dataclass
class OutputListPage:
    """Paginated/checked result from ListKernelSessionOutput."""

    files: list[OutputFile]
    next_page_token: str | None = None
    has_more: bool = False
    total_count: int | None = None
    complete: bool = True
    incomplete_reason: str | None = None


def parse_output_files(d: object) -> list["OutputFile"]:
    if not isinstance(d, dict):
        raise ValueError("Invalid ListKernelSessionOutput response envelope")
    items = d.get("items")
    if items is None:
        items = d.get("files") if d.get("files") is not None else d.get("outputFiles")
    if items is None:
        return []
    if not isinstance(items, list):
        raise ValueError("Invalid output file list")
    return [OutputFile.from_api(x) for x in items if isinstance(x, dict)]


def parse_output_page(d: object) -> OutputListPage:
    if not isinstance(d, dict):
        raise ValueError("Invalid ListKernelSessionOutput response envelope")
    items = d.get("items")
    if items is None:
        items = d.get("files") if d.get("files") is not None else d.get("outputFiles")
    if items is not None and not isinstance(items, list):
        raise ValueError("Invalid output file list")

    files: list[OutputFile] = []
    malformed = 0
    for x in (items or []):
        if not isinstance(x, dict):
            malformed += 1
            continue
        files.append(OutputFile.from_api(x))

    tok_raw = d.get("nextPageToken") or d.get("next_page_token")
    next_tok = str(tok_raw).strip() if isinstance(tok_raw, str) and tok_raw.strip() else None
    has_more = bool(d.get("hasMore") is True or next_tok)
    has_total = "totalCount" in d and d.get("totalCount") is not None
    total_count = _nonneg_int(d.get("totalCount")) if has_total else None

    inc_reason: str | None = None
    if malformed > 0:
        inc_reason = "malformed_output_entry"
    elif has_more:
        inc_reason = "continuation_pending"
    elif has_total and (total_count is None or total_count != len(files)):
        inc_reason = "total_count_mismatch"

    return OutputListPage(
        files=files,
        next_page_token=next_tok,
        has_more=has_more,
        total_count=total_count,
        complete=(inc_reason is None),
        incomplete_reason=inc_reason,
    )


def flatten_output_tree(
    node: object,
    _prefix: str = "",
    *,
    max_depth: int = _MAX_TREE_DEPTH,
    max_nodes: int = _MAX_TREE_NODES,
) -> list["OutputFile"]:
    """Iteratively flatten ListKernelSessionOutputFilesHierarchical within depth/node bounds."""
    if not isinstance(node, dict):
        raise ValueError("Invalid output tree node")
    out: list[OutputFile] = []
    stack: list[tuple[dict, str, int]] = [(node, _prefix, 0)]
    seen_nodes = 0

    while stack:
        cur, prefix, depth = stack.pop()
        if depth > max_depth:
            raise ValueError(f"Output tree exceeded max depth ({max_depth})")
        seen_nodes += 1
        if seen_nodes > max_nodes:
            raise ValueError(f"Output tree exceeded max node count ({max_nodes})")

        name = cur.get("name") or ""
        if not isinstance(name, str):
            name = ""
        here = f"{prefix}/{name}".strip("/") if name else prefix

        files = cur.get("files") or []
        if not isinstance(files, list):
            raise ValueError("Invalid output tree files list")
        for f in files:
            if not isinstance(f, dict):
                continue
            of = OutputFile.from_api(f)
            if f.get("fullPath"):
                of.path = str(f["fullPath"])
            elif of.path:
                of.path = f"{here}/{of.path}".strip("/")
            else:
                of.path = here
            out.append(of)
            if len(out) > max_nodes:
                raise ValueError(f"Output tree exceeded max file entries ({max_nodes})")

        dirs = cur.get("directories")
        if dirs is None:
            dirs = cur.get("dirs") if cur.get("dirs") is not None else cur.get("children")
        if dirs is not None:
            if not isinstance(dirs, list):
                raise ValueError("Invalid output tree directories list")
            # Push reversed to preserve pre-order traversal matching recursive walk
            for d in reversed(dirs):
                if isinstance(d, dict):
                    stack.append((d, here, depth + 1))

    return out


@dataclass
class DockerImageInfo:
    """One entry from ListDockerImages (`type`, `dateCreated`, and optional `versionId`)."""
    version_id: int | None
    image_type: str | None
    selected: bool
    date_created: str | None = None
    selectable: bool = False
    raw: dict = field(default_factory=dict)

    @classmethod
    def from_api(cls, d: dict, selected_type: str | None = None) -> "DockerImageInfo":
        t = d.get("type") if isinstance(d.get("type"), str) else None
        vid = _pos_id(d.get("versionId") if d.get("versionId") is not None else d.get("dockerImageVersionId"))
        dc = d.get("dateCreated") if isinstance(d.get("dateCreated"), str) else None
        return cls(
            version_id=vid,
            image_type=t,
            selected=(t is not None and t == selected_type),
            date_created=dc,
            selectable=bool(vid is not None),
            raw=d,
        )


def parse_docker_images(d: object) -> list["DockerImageInfo"]:
    if not isinstance(d, dict):
        raise ValueError("Invalid ListDockerImages response envelope")
    sel = d.get("selectedVersionType") if isinstance(d.get("selectedVersionType"), str) else None
    imgs = d.get("images") or []
    if not isinstance(imgs, list):
        raise ValueError("Invalid ListDockerImages.images list")
    return [DockerImageInfo.from_api(x, sel) for x in imgs if isinstance(x, dict)]

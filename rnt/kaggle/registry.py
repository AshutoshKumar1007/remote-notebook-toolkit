"""Endpoint registry for Kaggle's internal `/api/i/` RPC surface.

Separates evidence provenance (LIVE / CAPTURED / BUNDLE / UNVERIFIED), runtime
availability (SUPPORTED / EXPERIMENTAL / RESTRICTED / DISABLED), and operation
semantics (READ / MUTATION). Tests verify every ControlPlane RPC is registered
and consistent with KaggleRPC's safe-read retry allowlist.
"""

from __future__ import annotations

from dataclasses import dataclass

# transport planes
MANAGE, CREATE, DATA = "manage", "create", "data"
# verification evidence provenance
CAPTURED, LIVE, BUNDLE, UNVERIFIED = "CAPTURED", "LIVE", "BUNDLE", "UNVERIFIED"
# runtime availability
SUPPORTED, EXPERIMENTAL, RESTRICTED, DISABLED = "SUPPORTED", "EXPERIMENTAL", "RESTRICTED", "DISABLED"
# operation semantics
READ, MUTATION = "READ", "MUTATION"
# implementation
IMPLEMENTED, PARTIAL, PLANNED = "IMPLEMENTED", "PARTIAL", "PLANNED"


@dataclass(frozen=True)
class EndpointSpec:
    service: str
    method: str
    purpose: str
    request: str
    response: str
    identifiers: tuple[str, ...]
    errors: tuple[str, ...]
    evidence: str
    verification: str
    status: str
    sdk_method: str | None = None
    transport: str = MANAGE
    auth: str = "cookies + X-XSRF-TOKEN (+ cf_clearance)"
    availability: str = SUPPORTED
    operation_kind: str = READ

    @property
    def full(self) -> str:
        return f"{self.service}/{self.method}"


_KS = "kernels.KernelsService"
_DS = "datasets.DatasetService"
_RV = "users.RecentlyViewedService"
_US = "users.UsersService"

REGISTRY: list[EndpointSpec] = [
    # ── identity / account ───────────────────────────────────
    EndpointSpec(_US, "GetCurrentUser",
                 "Verify active web session identity (guest vs authenticated account)",
                 "{includeGroups,includeLogins,includeVerificationStatus,groupTypes[]}",
                 "{id,userName,displayName}",
                 ("userId",), ("AuthExpired",), "captured + S2 live (2026-12-22)", LIVE, IMPLEMENTED,
                 "get_current_user", availability=SUPPORTED, operation_kind=READ),
    # ── session lifecycle & compute ──────────────────────────
    EndpointSpec(_KS, "GetAcceleratorQuotaStatistics",
                 "Remaining weekly GPU/TPU quota + reset time",
                 "{}", "{gpuQuota,tpuQuota,quotaRefreshTime}",
                 (), ("AuthExpired",), "captured + S2 live (2026-12-22)", LIVE, IMPLEMENTED,
                 "get_quota", availability=SUPPORTED, operation_kind=READ),
    EndpointSpec(_KS, "ListKernelSessions",
                 "Active sessions + concurrency limits (omits sessions[] when 0 active)",
                 "{}", "{quotaLimits[,sessions[],totalCount]}",
                 ("kernelRunId", "kernelId"), ("AuthExpired",),
                 "captured + S2/S4 live (2026-12-22)", LIVE, IMPLEMENTED,
                 "list_sessions", availability=SUPPORTED, operation_kind=READ),
    EndpointSpec(_KS, "GetKernel", "Resolve notebook metadata/id from username/slug or kernelId",
                 "{username,slug}|{kernelId}", "{id,mostRecentRunId,slug,dockerImagePinningType,originalDockerImageId}",
                 ("kernelId",), ("AuthExpired", "RpcError"),
                 "captured + S4 live (2026-12-22)", LIVE, IMPLEMENTED,
                 "resolve_kernel", availability=SUPPORTED, operation_kind=READ),
    EndpointSpec(_KS, "GetOrCreateKernelSession",
                 "Draft (sequence+settings) + session status (mutating draft side effect)",
                 "{kernelId}", "{draft{sequence,blob{settings}},sessionId,sessionStatus}",
                 ("kernelId", "sessionId"), ("AuthExpired",),
                 "captured + S2/S3 live (2026-12-22)", LIVE, IMPLEMENTED,
                 "get_session", availability=SUPPORTED, operation_kind=MUTATION),
    EndpointSpec(_KS, "CreateKernelSession",
                 "Provision interactive kernel session from editor",
                 "{kernelId,...}", "{sessionId,...}",
                 ("kernelId", "sessionId"), ("AuthExpired", "Conflict"),
                 "S2 live browser capture (2026-12-22)", CAPTURED, PLANNED,
                 None, CREATE, availability=EXPERIMENTAL, operation_kind=MUTATION),
    EndpointSpec(_KS, "CancelKernelSession", "Terminate a running container",
                 "{kernelSessionId}", "{}",
                 ("kernelSessionId",), ("PERMISSION_DENIED", "AuthExpired"),
                 "design/automation.md + S2/S3 live cancel", LIVE, IMPLEMENTED,
                 "cancel_session", availability=SUPPORTED, operation_kind=MUTATION),
    EndpointSpec(_KS, "UpdateKernelSessionKeepalive", "Reset the idle timer",
                 "{kernelSessionId}", "{}",
                 ("kernelSessionId",), ("AuthExpired",),
                 "design/automation.md (prior capture)", BUNDLE, IMPLEMENTED,
                 "keepalive", availability=EXPERIMENTAL, operation_kind=MUTATION),
    EndpointSpec(_KS, "UpdateKernelSession",
                 "REPLACE data sources / accelerator / internet on a running session",
                 "{kernelSessionId,dataSources[],isInternetEnabled[,accelerator]}", "{}",
                 ("kernelSessionId",), ("AuthExpired", "RpcError"),
                 "captured_traffic.json", CAPTURED, IMPLEMENTED,
                 "set_datasources", availability=SUPPORTED, operation_kind=MUTATION),
    EndpointSpec(_KS, "UpdateKernelDraft",
                 "Mutate the notebook draft (accelerator, internet, docker, persistence)",
                 "{kernelId,sequence,settings{...}[,sourceToken]}", "{sequence,newSettings}",
                 ("kernelId",), ("RpcError",),
                 "captured_traffic.json + live tokenless confirm", LIVE, IMPLEMENTED,
                 "set_draft_accelerator", availability=SUPPORTED, operation_kind=MUTATION),
    EndpointSpec(_KS, "UpdateKernelPersistence",
                 "Toggle draft persistence (variables + files)",
                 "{kernelId,enablePersistence:bool}", "{}",
                 ("kernelId",), ("HTTP 400 if 'persistence' string used",),
                 "M2 live audit (notebook 145494757)", LIVE, IMPLEMENTED,
                 "set_persistence", availability=SUPPORTED, operation_kind=MUTATION),
    EndpointSpec(_KS, "ListDockerImages", "List docker pinning modes + creation dates for a notebook",
                 "{kernelId}|{kernelSessionId}", "{images[{type,dateCreated}|{}],selectedVersionType}",
                 ("kernelId",), ("RpcError",),
                 "captured + S4 live (2026-12-22; no versionId field)", LIVE, IMPLEMENTED,
                 "list_docker_images", availability=SUPPORTED, operation_kind=READ),
    EndpointSpec(_KS, "UpdateDockerImageVersion",
                 "Pin/select a docker image version (standalone endpoint returns 403)",
                 "{kernelId,sequence,settings{dockerImageVersionId}}", "{sequence,newSettings}",
                 ("kernelId",), ("RpcError", "HTTP 403 if called standalone"),
                 "Standalone 403 observed; image IDs absent from ListDockerImages", UNVERIFIED, IMPLEMENTED,
                 "set_docker_image", availability=RESTRICTED, operation_kind=MUTATION),

    # ── versions & commits ───────────────────────────────────
    EndpointSpec(_KS, "CommitAndRun", "Save & Run All (cloud BATCH runner)",
                 "{scriptId,newText,newTitle,sequence,scriptLanguageName,editorType,versionName,versionType,dataSources[],compute{accelerator,internet}}",
                 "{sequence,kernelId,kernelVersionId,kernelRunId,versionNumber}",
                 ("scriptId",), ("RpcError",),
                 "app.js serializer + live confirmation (run 372369202, HTTP 200)", LIVE, IMPLEMENTED,
                 "commit", availability=EXPERIMENTAL, operation_kind=MUTATION),
    EndpointSpec(_KS, "CompleteQuickSession", "Quick Save (frozen snapshot, no re-exec)",
                 "{kernelSessionId}", "{...}",
                 ("kernelSessionId",), ("RpcError",),
                 "M2 live audit — app.js bundle signature", BUNDLE, IMPLEMENTED,
                 "quick_save", availability=EXPERIMENTAL, operation_kind=MUTATION),
    EndpointSpec(_KS, "ListKernelVersions", "Version history (QUICK/BATCH, status, runtime; {} when none)",
                 "{kernelId}", "{}|{versions[{version{versionNumber,versionType},run{status,title,runInfo{runTimeSeconds}}}]}",
                 ("kernelId",), ("RpcError",),
                 "captured + M2/S4 live (2026-12-22)", LIVE, IMPLEMENTED,
                 "list_versions", availability=SUPPORTED, operation_kind=READ),
    EndpointSpec(_KS, "ComputeKernelDiff", "Diff draft vs a previous version (HTTP 403 IAM restricted)",
                 "{kernelId,versionNumber}", "{diff}",
                 ("kernelId",), ("HTTP 403 PERMISSION_DENIED",),
                 "S4 live confirmed 403 PERMISSION_DENIED (2026-12-22)", UNVERIFIED, IMPLEMENTED,
                 "compute_diff", availability=RESTRICTED, operation_kind=READ),
    EndpointSpec(_KS, "GetKernelSessionLog", "Stream batch run console logs (HTTP 403 IAM restricted)",
                 "{kernelSessionId}", "{log|lines}",
                 ("kernelSessionId",), ("HTTP 403 PERMISSION_DENIED",),
                 "S4 live confirmed 403 PERMISSION_DENIED (2026-12-22)", UNVERIFIED, IMPLEMENTED,
                 "get_session_log", availability=RESTRICTED, operation_kind=READ),

    # ── outputs ──────────────────────────────────────────────
    EndpointSpec(_KS, "ListKernelSessionOutput", "List files in /kaggle/working ({} when empty)",
                 "{kernelSessionId,pageSize}", "{}|{items[{fullPath,fileType}]}",
                 ("kernelSessionId",), ("HTTP 403 kernelSessions.get if kernelId used",),
                 "M2/S4 live (2026-12-22)", LIVE, IMPLEMENTED,
                 "list_session_output", availability=SUPPORTED, operation_kind=READ),
    EndpointSpec(_KS, "ListKernelSessionOutputFilesHierarchical",
                 "Nested /kaggle/working tree for a file explorer",
                 "{kernelSessionId}", "{directories[],files[]}",
                 ("kernelSessionId",), ("HTTP 403 kernelSessions.get if kernelId used",),
                 "M2 live audit (notebook 145494757)", LIVE, IMPLEMENTED,
                 "list_output_tree", availability=SUPPORTED, operation_kind=READ),

    # ── inputs / datasets ────────────────────────────────────
    EndpointSpec(_DS, "GetDatasetByUrl", "Resolve owner/slug or URL to ids (slug→id)",
                 "{url}", "{dataset{datasource{datasetId,currentDatasetVersionId},datasetSlug}}",
                 ("datasetId", "datasetVersionId"), ("RpcError",),
                 "design/automation.md (verified)", BUNDLE, IMPLEMENTED,
                 "resolve_dataset", availability=SUPPORTED, operation_kind=READ),
    EndpointSpec(_KS, "GetKernelSessionDataSources", "Current attached sources for a notebook ({} when none)",
                 "{kernelId,includeOutputFiles,hierarchicalOutputFiles}", "{}|{dataSources[]}",
                 ("kernelId",), ("RpcError",),
                 "S4 live (2026-12-22) + app.js serializer", LIVE, IMPLEMENTED,
                 "data_sources", availability=SUPPORTED, operation_kind=READ),
    EndpointSpec(_DS, "SearchDatasets", "Search the public/private dataset catalog via `search` key",
                 "{search,page,pageSize,sortBy}",
                 "{datasetList{totalResults,items[{datasetUrl,datasetSlug,ownerName,datasetSize,datasource{title,datasetId,currentDatasetVersionId}}]},hasMore}",
                 (), ("RpcError",),
                 "S4 live (2026-12-22): `search='titanic'` -> 3976 hits, 20/page", LIVE, IMPLEMENTED,
                 "search_datasets", availability=SUPPORTED, operation_kind=READ),
    EndpointSpec(_DS, "GetDatasetSuggestions",
                 "Autocomplete suggestions (standalone RPC 403; routes to SearchDatasets)",
                 "{search,pageSize=5}", "{datasetList{items[]}}",
                 (), ("HTTP 403 datasets.get denied on GetDatasetSuggestions RPC",),
                 "Standalone RPC returns 403; SearchDatasets used instead", UNVERIFIED, IMPLEMENTED,
                 "dataset_suggestions", availability=RESTRICTED, operation_kind=READ),
    EndpointSpec(_RV, "GetRecentlyViewedItems", "Recently viewed datasets/kernels",
                 "{userId,itemCount,returnedType}", "{recentlyViewedItems[]}",
                 ("userId",), ("AuthExpired",),
                 "captured + S2 live (2026-12-22)", LIVE, IMPLEMENTED,
                 "recently_viewed", availability=SUPPORTED, operation_kind=READ),

    # ── competition rules ────────────────────────────────────
    EndpointSpec(_KS, "HasAcceptedKernelCompetitionRules",
                 "Competitions on THIS notebook whose rules still need accepting ({} when all ok)",
                 "{kernelId}|{kernelSessionId}", "{}|{competitionsRequiringAcceptance[]}",
                 ("kernelId", "kernelSessionId"),
                 ("HTTP 400 'target is required' if competitionId used",),
                 "M2/S4 live (2026-12-22)", LIVE, IMPLEMENTED,
                 "has_accepted_rules", availability=SUPPORTED, operation_kind=READ),
    EndpointSpec(_KS, "AcceptKernelCompetitionRules",
                 "Accept competition rules programmatically (gated pending live target/consent proof)",
                 "{competitionId[,kernelId|kernelSessionId]}", "{}",
                 ("competitionId",), ("RpcError",),
                 "Unverified live request/consent contract; gated by default", UNVERIFIED,
                 IMPLEMENTED, "accept_rules", availability=EXPERIMENTAL, operation_kind=MUTATION),
]

_BY_METHOD = {e.method: e for e in REGISTRY}
_BY_FULL = {e.full: e for e in REGISTRY}


def get(method_or_full: str) -> EndpointSpec | None:
    return _BY_FULL.get(method_or_full) or _BY_METHOD.get(method_or_full)


def implemented() -> list[EndpointSpec]:
    return [e for e in REGISTRY if e.status == IMPLEMENTED]


def needs_live_capture() -> list[EndpointSpec]:
    return [e for e in REGISTRY if e.verification == UNVERIFIED]

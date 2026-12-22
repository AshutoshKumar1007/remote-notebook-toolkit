# rnt — SDK API Surface (`v0.4.0`)

Two clean layers: the **public facade** (`rnt.Rnt` + `rnt.connect`) for everyday programmatic workflows, and the **low-level** building blocks (`rnt.kaggle.ControlPlane`, `rnt.auth`, `rnt.session.InteractiveSession`) underneath. See [`auth.md`](auth.md) for Stage 2 state/transport/logging contracts, [`kernel.md`](kernel.md) for the Stage 3 wire bridge, and [`sync.md`](sync.md) for Frozen Sync V2.

## Facade — `rnt.Rnt`

```python
from rnt import Rnt

with Rnt() as rnt:                         # context-managed; NullHandler logging only
    me = rnt.whoami()                      # UserProfile via GetCurrentUser
    auth_fact = rnt.auth_status()          # WebAuthFact (or local_only=True)
    status = rnt.status(project_dir=".")   # 4-fact ProjectStatusReport (accepts str | Path | None)
    q = rnt.quota()                        # QuotaStats
    inv = rnt.sessions.list()              # read-only SessionList (checks is_complete)
    state = rnt.sessions.status(kernel_id) # 'running' | 'inactive' | 'unknown'
    for s in rnt.sessions.active():        # list[SessionInfo]
        print(s.run_id, s.title)

    hits = rnt.inputs.search("titanic", limit=5)      # list[DatasetHit]
    page = rnt.inputs.search_page("titanic", page=1)  # SearchPage(items, page, total_results, has_more)
    rnt.inputs.attach(run_id, "owner/slug")           # locked, preserves pins & live internet
    rnt.inputs.attach_batch(run_id, ["a/b", "c/d"])   # single UpdateKernelSession
    rnt.inputs.detach(run_id, "mount-slug")
    rnt.inputs.list(run_id)                           # current data sources

    rnt.compute.set_draft(kernel_id, accelerator="gpu", internet=True)
    rnt.compute.set_persistence(kernel_id, True)
    rnt.compute.docker_images(kernel_id)              # list[DockerImageInfo]

    rnt.versions.list(kernel_id)                      # list[KernelVersion]
    rnt.versions.quick_save(run_id)
    rnt.outputs.list(run_id)                          # persisted OutputFile list
    rnt.outputs.list_checked(run_id)                  # paginated OutputListPage + complete flag
    rnt.outputs.tree(run_id)

    rnt.rules.accepted(kernel_id=kernel_id)           # bool
    rnt.rules.accept(competition_id, kernel_id=kernel_id)

    dev = rnt.connect(proxy_url)                      # bootstrap=False on reconnect
    dev.health()                                      # non-blocking /api/kernels + local state
    dev.publish()                                     # verified SyncResult (publication + activation)
    dev.sync_status()                                 # non-blocking out-of-band status
    dev.execute_synced("fit(prep)", call_target="pkg.train:fit")
    dev.interrupt()                                   # out-of-band REST interrupt (preserves memory)
    plan = dev.plan_pull("*.csv")                     # dry-run PullPlan
    res = dev.pull_report("*.csv")                    # PullResult (written/unchanged/skipped)
    dev.pull("*.csv"); dev.disconnect()
```

Namespaces: `sessions`, `inputs`, `versions`, `outputs`, `compute`, `rules`.
Top-level helpers: `whoami()`, `auth_status()`, `status()`, `bind_project()`, `quota()`, `kernel_id_for()`, `resolve_kernel()`, `connect()`.
Low-level escape hatch: `rnt.control` (`ControlPlane`).

**Behaviour & Safety Guarantees:**
- **Single retry authority (read-only only):** `KaggleRPC` owns bounded transient retries (`max_retries <= 1` on explicitly safe read RPCs). `Rnt(retries=...)` is deprecated (no outer retry loop). `GetOrCreateKernelSession`, `CreateKernelSession`, `CancelKernelSession`, `UpdateKernelSession`, and all unknown methods default to mutation risk and fail cleanly (`OutcomeUnknownError` on transport timeout/loss — zero blind replay).
- **Authoritative live source mutations:** Dataset attach/detach resolve all refs before opening a per-target lock (`_sources.source_operation_lock`), read authoritative `GetKernelSessionDataSources` + live `ListKernelSessions` (`isInternetEnabled`), fail closed on unrecognized source schemas (`DataSourceSeedError`), submit one `UpdateKernelSession` preserving active `isInternetEnabled`, and verify via read-back.
- **Zero hidden browser launches:** Neither `ControlPlane`, `ResilientRPC`, nor `Rnt` launches Playwright on `401` or Cloudflare challenges. Interactive sign-in happens solely through explicit `rnt.auth.auth_login()` / `rnt auth login`.
- **Logging isolation:** `rnt` attaches only `logging.NullHandler()` and never calls `logging.basicConfig()` or alters host logger configuration.
- **Path & string compatibility:** Public `project_dir` parameters on `Rnt.status()`, `Rnt.bind_project()`, `Rnt.connect()`, `InteractiveSession.connect()`, and `ProjectConfig` accept both `str` and `pathlib.Path`.
- **Zero bootstrap by default:** `InteractiveSession.connect(..., bootstrap=False)` and `rnt.connect(..., bootstrap=False)` run zero setup/user code on reconnect. Call `session.run_bootstrap()` (or pass `bootstrap=True`) explicitly when intended.
- **Strict hardware resolution:** `rnt.resolve_accelerator(name)` rejects invalid accelerator names with `ValueError`.

## Errors — `rnt.errors`

One import site for every catchable exception (with sanitized strings and **no** raw `.body` storage on `RpcError`):
- **Control / HTTP / Classifier:** `RpcError`, `AuthExpired`, `CloudflareChallenge`, `ForbiddenError`, `ProtocolError`, `RateLimitError`, `OutcomeUnknownError`, `DataSourceSeedError` (plus `BulkCancellationError` on `rnt.kaggle.control`)
- **Data Plane:** `KernelError`, `KernelDiedError`, `KernelConnectionLost`, `KernelTimeoutError`, `DeliveryError`, `BootstrapError`, `ConnectionError_`, `OutcomeDetails`
- **Artifacts:** `ArtifactError`, `ArtifactUsageError`, `ArtifactBudgetError`, `ArtifactConflictError`, `ArtifactPortabilityError`, `ArtifactIntegrityError` (carrying `.result` when partial)
- **Sync:** `TransferTooLarge`, `SyncError`, `SyncAckError`, `KernelBusyError`, `StaleModuleError`, `ReloadError`, `InterruptError_`, `SyncLockError`
- **Auth / Provisioning:** `KernelProvisionError` (plus `AuthFlowError`, `BrowserProfileBusyError`, `PrivateState` store errors under `rnt.auth`)

## Models (`rnt.kaggle.models` & `rnt.artifacts`)

`UserProfile`, `QuotaStats`/`AcceleratorQuota` (`present`), `SessionList`/`SessionInfo` (`total_count`, `is_complete`, `incomplete_reason`), `QuotaLimits`, `DatasetInfo`, `DatasetHit`, `SearchPage`, `KernelVersion`, `OutputFile`, `OutputListPage`, `DockerImageInfo` (`date_created`, `selectable`), plus `ArtifactItem`, `PullPlan`, `PullResult`, `SkippedArtifact`. Each control model `.raw` retains the raw API payload in Python for inspection; `--json` CLI serialization (`rnt.cli._io.jsonable`) strips `.raw` and sensitive keys automatically, and credential/route dataclasses (`KaggleSession`, `CachedRoute`, `ScopedCookie`, `WebAuthSnapshot`) redact secrets across `repr()`, `str()`, `to_public_dict()`, and `dataclasses.asdict()`.

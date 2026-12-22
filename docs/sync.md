# `rnt` Synchronization Engine — Frozen Scope (`v0.4.0`)

Canonical technical specification and developer/operator guide for the frozen `rnt v0.4.0` file synchronization subsystem (`rnt/sync/`).  
For historical evolution and decision benchmarks, see [`audit/01`–`05`](../../audit/05_sync_final_workflow_and_architecture.md).

---

## 1. Frozen Feature Scope & Design Invariants

Because Kaggle exposes Jupyter ZeroMQ channels over WebSocket plus `GET /api/kernels` **without relying on Jupyter Contents API write endpoints** (Kaggle's proxy exposes read-only `/api/contents` and `/files/`, used separately by `rnt pull`), `rnt`'s sync subsystem is intentionally bounded to **explicit, non-destructive, verified one-way source replication and scoped Python activation**:

### What Is Inside Feature Scope
1. **Verified one-way source replication (`local -> remote_root`):** Adds and edits are transferred atomically, verified by SHA-256 against the active target before updating local state.
2. **Scoped tracked-package deletions & renames:** Deleting or renaming a file previously uploaded & tracked on the exact same target `(run_id, remote_root)` (and **not** matching `IgnoreRules`) removes only that tracked path remotely with `os.remove` + empty-dir cleanup + `.pyc` purge.
3. **Bounded local & remote re-hashing (`20 MiB` hard cap, `5 MiB` per-file cap, `10 MiB / 250 files` soft warning):** Size caps are enforced **before** reading/hashing bytes on either side so un-ignored datasets/weights are caught fast.
4. **Live target verification & fail-closed runtime freshness (`files` | `check` | opt-in `reload`):** Separates disk publication from live `sys.modules` safety, persists un-checked dirty modules (`_RNT_PENDING`) and deleted loaded modules (`_RNT_PENDING_REMOVED`) across `files`-only pushes, and pins in-cell execution (`_RNT_CURRENT`, `_rnt_require`) under `SyncLock`.
5. **Non-blocking readiness & observation (`rnt sync-status`, `--wait N`):** Out-of-band REST probing (`GET /api/kernels` exact `kernel_id` match) with pinned pre-wait snapshots.
6. **Read-only inspection of legacy `v0.4.0-alpha` snapshots (`rnt snapshot {list, show, diff}`):** Backward-compatible readers only.

### Explicitly Out of Feature Scope (Frozen)
- **Git / version history, object storage, or working-tree restore:** No automatic CAS object writes (`.rnt/objects/`), snapshot tree creation/GC, `runs.jsonl`, or `rnt snapshot restore`. Use external Git (`git diff` / `git checkout`) for source history and recovery.
- **Unowned or `.rntignore`-d remote files:** Remote runtime outputs (e.g., checkpoints, CSVs), datasets, and any file matching `IgnoreRules`—even if newly added to `.rntignore` after a past sync—are **never deleted** by sync. Retrieve artifacts with `rnt pull`.
- **Automatic background watchers / queues / interrupts:** No `rnt watch`, `FileWatcher`, `queue_sync()`, post-cell flush hooks, `--clean` global pruning, or unverified `sync --interrupt`.

---

## 2. End-to-End Architecture

```text
CLI (`rnt/cli/main.py`, `rnt/cli/snapshot.py`) / SDK (`InteractiveSession`, `SyncEngine`)
  │
  ├──► `rnt sync --dry-run` ───────────► LocalManifest.scan(stat_cache) + warnings (zero network)
  ├──► `rnt sync-status` ──────────────► LocalManifest.scan(stat_cache) + GET /api/kernels (zero shell)
  ├──► `rnt snapshot {list,show,diff}` ► Read-only SnapshotStore for legacy .rnt/snapshots/
  │
  └──► `rnt sync` / `rnt exec --sync` (holds `SyncEngine.reservation()`: threading.Lock + .rnt/sync.lock)
         │
         ▼
   ┌─────────────────────────────────────────────────────────────────────┐
   │ 1. SCAN, SIZE-CAP & CAPTURE (`manifest.py`, `transfer.py`)          │
   │    • IgnoreRules.merge(): defaults + auto output_dir + .rntignore   │
   │      + rnt.toml [sync].ignore (globs, `/`, `**`, `!` negations)     │
   │    • Walk & sum eligible bytes BEFORE hashing                       │
   │    • Hard reject > 5 MiB/file or > 20 MiB total (`TransferTooLarge`)│
   │    • Soft warn >= 10 MiB or >= 250 files (check `.rntignore`/root)  │
   │    • Full live SHA-256 scan (`_scan`) + verify bytes match in `_capture`│
   │    • If `--wait N`, pin full `snapshot_file_blobs` BEFORE waiting   │
   └───────────────────────────────┬─────────────────────────────────────┘
                                   │
         ┌─────────────────────────┴──────────────────────────┐
         │ 2. OUT-OF-BAND READINESS GATE (`connection.py`)    │
         │    • GET {proxy_base}/api/kernels (3.0s timeout)   │
         │    • Exact `kernel_id` match; never fakes `idle`   │
         │    • idle -> proceed | busy + wait=0 -> fail fast  │
         └─────────────────────────┬──────────────────────────┘
                                   │
         ▼                         │
   ┌─────────────────────────────────────────────────────────────────────┐
   │ 3. SINGLE LIVE COMPARISON & ISOLATED APPLY (`engine.py`)            │
   │    • Check `_RNT_PROTOCOL == 4`; inject isolated `_rnt_sync` module │
   │    • Query `_rnt_get_manifest(remote_root, scope)` + `_RNT_EPOCH`   │
   │    • Diff `scan.manifest` vs live remote bytes:                     │
   │        - added/modified -> `tar.gz` (inline <=1MiB | 512KiB chunks) │
   │        - removed & in same-target `state.files` & NOT ignored ->    │
   │          scoped `delete_paths` (unusual tracked-package update)     │
   │        - newly ignored remote paths -> left untouched + warned      │
   │        - unowned `.py` extras -> warned & block `check`/`reload`    │
   │    • Journal `"dispatched"` in `.rnt/state.json` before send        │
   │    • Execute via private `execute_internal(exec(code, {}))`         │
   │      (zero user_ns pollution, no output callbacks, abort on chunk err)│
   └───────────────────────────────┬─────────────────────────────────────┘
                                   │ WebSocket `shell`
                                   ▼
   ┌─────────────────────────────────────────────────────────────────────┐
   │ 4. REMOTE KERNEL AGENT (`sys.modules["_rnt_sync"]`, protocol v4)    │
   │    • Verify `expected_epoch == _RNT_EPOCH`                          │
   │    • Validate destinations (`realpath == dest`, inside `remote_root`)│
   │    • Track dirty loaded `.py` in `_RNT_PENDING` & loaded removed `.py`│
   │      modules in `_RNT_PENDING_REMOVED` before mutating disk         │
   │    • Extract tar -> verify SHA -> `os.replace()`; unlink `delete_paths`│
   │    • `_rnt_purge_pyc()` + `linecache.clearcache()` + `invalidate_caches`│
   │    • Re-hash all `selected` paths on remote disk (`verified_files`) │
   │    • Policy (`files` | `check` | `reload`) + `user_ns` hazard scan  │
   │    • Set `_RNT_SOURCES` & `_RNT_CURRENT = sync_id` when clean       │
   │    • Emit `__rnt_ack__<json>`                                       │
   └───────────────────────────────┬─────────────────────────────────────┘
                                   │
                                   ▼
   ┌─────────────────────────────────────────────────────────────────────┐
   │ 5. CLIENT RECEIPT VALIDATION & ATOMIC COMMIT                        │
   │    • Verify `ack["ok"]`, `sync_id`, `remote_epoch`, `remote_root`,  │
   │      `runtime` schema, `verified_files == scan.manifest`,           │
   │      `deleted_files`, and empty `failed_deletes`                    │
   │    • Clear journal; persist `.rnt/state.json` & `.rnt/manifest.json`│
   │    • For `execute_synced`: still inside `SyncLock`, submit cell     │
   │      prefixed by `_rnt_require(sync_id)` + `_rnt_callable(...)`     │
   └─────────────────────────────────────────────────────────────────────┘
```

### Module Inventory

| Module | Role |
|---|---|
| `rnt/sync/manifest.py` | `IgnoreRules.merge`, pre-hash size-capped `LocalManifest.scan`, Windows junction / symlink checks, `compute_revision`, `SyncDiff`, `atomic_write_text`. |
| `rnt/sync/state.py` | `SyncLock` (`msvcrt`/`fcntl`), `TargetState` + `SyncStateStore` (`.rnt/state.json` + `.rnt/manifest.json` + crash journal), read-only legacy `SnapshotStore`. |
| `rnt/sync/transfer.py` | Caps (`MAX_PUSH_BYTES = MAX_TRACKED_BYTES = 20 MiB`, `SOFT_WARN_BYTES = 10 MiB`, `SOFT_WARN_FILES = 250`), `snapshot_file_blobs`, `create_bundle_from_blobs`, `512 KiB` chunk framing (`> 1 MiB` raw). |
| `rnt/sync/remote_helper.py` | `_RNT_PROTOCOL = 4`, `_rnt_inspect_loaded_modules` with `lru_cache(8192)` `_rnt_import_origin`, `_rnt_apply_sync`, `_rnt_remove_files`, `_rnt_purge_pyc`, `_rnt_detect_hazards`, `_rnt_require`, `_rnt_callable`. |
| `rnt/sync/engine.py` | `SyncEngine` (`plan`, `verify`, `publish`, `status`, `status_async`, `reservation`), structured result types & errors. |
| `rnt/kernel/connection.py` & `execution.py` | Out-of-band `probe_kernel_state`, private `execute_internal`, masked proxy diagnostics, single `origin` header, reader-safe `callback_error` forwarding. |
| `rnt/cli/snapshot.py` | Read-only `rnt snapshot {list, show, diff}` CLI group. |

---

## 3. Configuration & Size Caps (`rnt.toml` & `.rntignore`)

```toml
[project]
name = "my-experiment"
output_dir = "./outputs"         # Auto-ignored by sync when inside sync_root

[sync]
root = "src"                     # Prefer a focused source tree
remote_root = "/kaggle/working/my-experiment"
remote_output_dir = "/kaggle/working"
ignore = ["data/", "*.pt"]       # Merged ON TOP OF .rntignore (never clobbers it)
follow_symlinks = false

[bootstrap]
autoreload = false               # Clean default (opt-in legacy magic only)
setup = [
    "import sys; sys.path.insert(0, '/kaggle/working/my-experiment')",
]
```

### Size Limits & Re-Hashing Guardrails

| Threshold | Default | Behavior |
|---|---|---|
| Per-file limit | `5 MiB` | Live `publish()`/`verify()` refuses with `SyncError` (`EXIT.REMOTE = 7`) + hint to update `.rntignore` or `[sync].ignore`. `--dry-run` warns cleanly without aborting. |
| Total tracked cap (`MAX_TRACKED_BYTES` / `MAX_PUSH_BYTES`) | `20 MiB` | `LocalManifest.scan()` sums eligible file sizes **before hashing**. Exceeding `20 MiB` aborts live `publish()`/`verify()` immediately with `TransferTooLarge` (`EXIT.CONFLICT = 6`; 0 local/remote hashes wasted). `plan()`/`--dry-run` reports warnings without network access. |
| Soft ignore warning (`SOFT_WARN_BYTES` / `SOFT_WARN_FILES`) | `10 MiB` or `250 files` | Emits warning in `SyncPlan.warnings`, `PublicationResult.warnings`, and logger advising to tighten `.rntignore`, `[sync].ignore`, or `[sync].root`. |
| Inline vs. Chunked upload (`SINGLE_CALL_MAX_BYTES`) | `1 MiB` raw archive | `<= 1 MiB` sent in 1 `execute_internal`; `> 1 MiB` streamed in `512 KiB` b64 chunks with `_rnt_stage_abort()` cleanup on mid-stream failure. |

---

## 4. Scoped Package Add / Edit / Delete / Rename Semantics

Because `rnt` verifies all selected and formerly tracked remote paths on every publish (`get_remote_manifest_and_epoch(scope)`), deletes and renames follow strict ownership boundaries:

| Remote Path Case | Tracked by `rnt` Previously? | Matches `IgnoreRules`? | Remote Action & Runtime Effect |
|---|---|---|---|
| Added locally (`not in remote`) | N/A | No | Uploaded atomically & verified by SHA-256. |
| Edited locally (`sha != remote[p]`) | Yes/No | No | Uploaded atomically, `.pyc` purged, tracked in `_RNT_PENDING` until verified cleanly by `check`/`reload`. |
| Deleted or renamed locally (`p in state.files`, `not in scan.manifest`) | **Yes** (same `run_id` & `remote_root`) | **No** | **Unusual tracked-package update:** unlinked safely inside `remote_root` (`_rnt_remove_files`), empty parent dirs pruned, `.pyc` purged, verified absent (`failed_deletes == []`). If `.py` was **unloaded**, subsequent `exec --sync` passes; if **loaded**, `_RNT_PENDING_REMOVED` keeps blocking `check`/`reload` until `rnt restart`. |
| Deleted locally AFTER adding pattern to `.rntignore` | Yes | **Yes** | **Out of feature scope:** preserved on remote untouched; stops being tracked locally (`Preserving newly ignored path(s) remotely`). |
| Unowned remote artifact (e.g. `checkpoint.bin`) | **No** | Yes/No | Never inspected/deleted. Unowned non-ignored `.py` files found inside `scope` warn and block `check`/`reload` until using a clean `remote_root`. |
| Missing `sync_root` directory | N/A | N/A | Raises `FileNotFoundError` / `SyncError` before diffing — never interprets an unmounted folder as deletions. |

---

## 5. Runtime Activation Policies (`files` | `check` | `reload`) & Warm-Kernel Flow

1. **`files` (`rnt sync`):**
   - Inserts `remote_root` onto `sys.path[0]`, replicates adds/updates/tracked-deletes atomically, purges `.pyc`, and verifies every `selected` remote SHA-256.
   - If any modified `.py` file is already loaded in `sys.modules`, records its path in remote `_RNT_PENDING[root]` (and any loaded deleted `.py` module in `_RNT_PENDING_REMOVED[root]`) so a later `exec --sync` cannot forget the stale state even when no new bytes change.
2. **`check` (default for `rnt exec --sync`):**
   - Requires `not pending` (unless listed in `--reload` below), no loaded deleted modules in `_RNT_PENDING_REMOVED`, and no `shadow_modules` importing the same module name from outside `remote_root`.
   - Raises `StaleModuleError` (`EXIT.CONFLICT = 6`) if any conflict remains; clears `pending`, updates `_RNT_SOURCES`, and sets `_RNT_CURRENT = sync_id` when clean.
3. **`reload` (opt-in `--reload pkg.mod`, repeatable in dependency order):**
   - Pre-compiles modified `.py` files before mutating any live module, refuses `__file__`-less or out-of-root modules, runs `importlib.reload(mod)` sequentially, inspects `user_ns` for `live_instance` and `stale_binding` hazards, and still blocks on remaining stale/removed-loaded/shadow modules (`ReloadError`).
4. **In-cell publication lock (`execute_synced`):**
   - Holds `SyncEngine.reservation()` across both publish and `kernel.execute()`, binding `--call pkg.mod:fn` via `_rnt_callable()` and prefixing the submitted cell with `_rnt_require(sync_id)` so concurrent replacements fail fast before user code runs.

---

## 6. CLI & SDK Reference

### CLI Commands (`rnt [--json] [-v] <cmd>`)

| Command | Options | Exit Codes | Behavior |
|---|---|---|---|
| `rnt sync` | `--dry-run`, `--verify-only`, `--full`, `--wait N`, `--reload MOD` | `0` ok, `6` conflict (`TransferTooLarge` / `KernelBusyError` / `SyncLockError` / `drift`), `7` `SyncAckError` / `SyncError` | Connects with `bootstrap=False`. `--dry-run` is zero-network. |
| `rnt sync-status` | `--local-only` | `0` ok | Out-of-band REST readiness (`GET /api/kernels`) + local stat-cached scan; zero shell requests. |
| `rnt exec [CODE]` | `--sync`, `--call mod:fn`, `--wait N`, `--reload MOD`, `--timeout` | `0` ok, `2` bad `--call`, `6` conflict (`StaleModuleError` / `KernelBusyError`), `7` failure | With `--sync`/`--call`/`--reload`, connects `bootstrap=False`, runs under `reservation()` + `_rnt_require`. |
| `rnt snapshot` | `list [--limit N]`, `show <REV>`, `diff <A> [B]` | `0` ok, `5` not found | Read-only inspection of legacy `v0.4.0-alpha` snapshots. |
| `rnt restart` | — | `0` ok, `7` timeout/error | `kernel.restart()` → `full_sync()` → `_bootstrap()`. |

### SDK (`InteractiveSession` & `rnt.errors`)

- Methods: `plan_sync(full=False)`, `publish(options=None, **kwargs)`, `verify_sync()`, `sync_status(local_only=False)`, `await sync_status_async(local_only=False)`, `execute_synced(...)`, plus summary adapters `sync()` and `full_sync()`.
- Errors (`rnt.errors`): `SyncError`, `SyncAckError`, `KernelBusyError`, `SyncLockError`, `StaleModuleError`, `ReloadError`, `InterruptError_` (raised if legacy callers pass `interrupt=True`), `TransferTooLarge`.

---

## 7. Local Qualification & Benchmarking Tools

- Full test suite: `python -B -m pytest -q -rs -p no:cacheprovider`
- Loopback real-IPython + WebSocket end-to-end smoke: `python -B -m tools.qualify_loopback`
- Synthetic in-process benchmarks: `python -B -m tools.bench_sync` and `python -B -m tools.compare_origin_cache`

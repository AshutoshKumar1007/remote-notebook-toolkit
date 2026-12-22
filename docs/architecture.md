# rnt — Architecture (`v0.4.0`: Stages 1–6 Complete — Sync V2, Auth, Kernel Bridge, Control Plane, Artifacts & Public Contract)

A standalone, local-first Python SDK and CLI toolkit that connects local development
workflows to remote Kaggle kernels with strict state isolation, secret safety, and
verified synchronization.

```
          ┌────────────────────────── public surface ──────────────────────────┐
          │   rnt.Rnt (facade)          rnt CLI (--json)         rnt.errors    │
          │   4-fact status / whoami    JSON envelope + exit 0-7/130 · typed errors │
          │   NullHandler() only        redacted stderr handler   no .body leak│
          └───────────────┬──────────────────────┬─────────────────────────────┘
                          │                      │
   ┌──────────────────────┼──────────────────────┼──────────────────────────────┐
   │ AUTH & LIFECYCLE     │ MANAGE PLANE         │ DATA PLANE                   │
   │ rnt/auth/            │ rnt/kaggle/          │ rnt/session.py               │
   │ _private_store.py    │ control.py           │ kernel/connection.py         │
   │   private_state.json │ rpc.py (single HTTP) │   single-reader WS demux     │
   │   ACL/mode + OS lock │   immutable snapshot │ sync/ (Frozen V2)            │
   │   project bindings   │   classifier matrix  │   20 MiB cap, _RNT_PENDING   │
   │ lifecycle.py         │ models.py / state.py │ artifacts/{plan,dest,pull}   │
   │ launcher.py (auth)   │ registry.py (27 RPC) │   30 MiB HTTP / 25 MiB WS    │
   └──────────────────────┴──────────────────────┴──────────────────────────────┘
```

## Subsystems

**Auth & Lifecycle (`rnt/auth/`).**
- `_private_store.py`: Single authoritative `private_state.json` (`version: 2`) guarded by
  `.private_state.lock`, atomic temp-file replacement, symlink/reparse checks, and fail-closed
  Windows DACL / POSIX `0700`/`0600` permission checks. Tracks `generation`, explicit `logged_out`,
  verified `account`, scoped cookies, bidirectional project bindings (`canonical_root <-> (account_key, notebook_id)`),
  and per-project routes.
- `lifecycle.py`: Separates Local State, Web Readiness, Target Connection, and Setup into independent
  typed facts. Enforces zero-code reconnect (`bootstrap=False`), project isolation, passive busy
  attachment, and safe shutdown verification.
- `launcher.py`: Explicit Chromium sign-in (`rnt auth login` -> `/account/login`), serialized by
  `.browser.lock`, validated through live `ControlPlane.get_current_user()` (via `KaggleRPC`) before commit. Automated
  container start (`rnt up --start`) remains gated until live start evidence is collected.
See [`auth.md`](auth.md) for the complete Stage 2 architecture & invariants.

**Manage Plane (`rnt/kaggle/`).**
- `KaggleRPC` is the single HTTP and retry boundary (`max_retries <= 1` for safe reads only,
  `8 MiB` response cap), creating one short-lived `httpx.Client(follow_redirects=False)` per
  operation from an immutable `WebAuthSnapshot` (eliminating A/B cookie/XSRF tears).
  Classifies `401`/login redirects, Cloudflare interstitials, JSON `403`, HTML `200`, `429`, and
  mutation timeouts (`OutcomeUnknownError`) accurately. Automatic Playwright replay inside
  `ResilientRPC` is retired.
- 27 endpoints catalogued in `registry.py` with independent `evidence`, `availability`
  (`SUPPORTED`/`EXPERIMENTAL`/`RESTRICTED`/`DISABLED`), and `operation_kind` (`READ`/`MUTATION`)
  metadata (`CreateKernelSession`, `users.UsersService/GetCurrentUser`, `datasets.DatasetService/SearchDatasets`
  using the live `"search"` field).
- `_target.py` and `_sources.py` unify bound/active/historical target resolution across stopped and
  running notebooks, enforce canonical URL/ID validation, perform locked read-plan-verify
  source mutations (preserving existing pins and active `isInternetEnabled`), and fail closed on
  incomplete inventories (`SessionList.is_complete`) or unknown source schemas (`DataSourceSeedError`).
- `DataSourceStore` (`state.py`) serves strictly as an advisory generation-scoped cache (never as
  an authoritative mutation baseline).

**Data Plane & Frozen Sync V2 (`rnt/kernel/`, `rnt/sync/`, `rnt/artifacts/`).**
- Generation-scoped background WebSocket reader (`connection.py`) demultiplexes Jupyter frames
  by `parent_header.msg_id` with `ws.abort()` teardown, monotonic waits, outside-lock cursor
  callback delivery, strict channel/status validation (`messages.py`), and `httpx` proxy control
  (`health`, live-qualified `interrupt` and `restart` with `header.session` identity checks).
- Dual output retention caps (`4 MiB` user executions vs `40 MiB` private sync/artifact
  transfers via `execute_internal`) keep `ArtifactPuller` functional under heavy logs while
  recording structured `OutcomeDetails` (`outcome_unknown`) on uncertain terminations.
- Sync V2 (`sync.md`) provides OS-locked (`.rnt/sync.lock`), verified one-way file replication under
  a 20 MiB source tree cap (`>1 MiB` chunked), scoped tracked-only delete/rename cleanup,
  non-blocking `/api/kernels` probe gating, and explicit `files` | `check` | `reload` activation.
- Artifacts (`artifacts/{plan,destination,pull}.py`): component POSIX globbing with synced-tree exclusion, preflight budget/portability validation, out-of-band proxy HTTP `/api/contents` + `/files/` streaming (`30 MiB` live-verified, concurrent with active cells), isolated framed `_RNT_PULL_V2` WS fallback (`25 MiB`, zero archive extraction or leaked globals), and atomic conflict-protected publication.
See [`kernel.md`](kernel.md) for the complete Stage 3 wire protocol and execution contracts.

**Logging & Disclosure (`rnt/logging.py`, `rnt/cli/_io.py`).**
- SDK installs only `logging.NullHandler()` (`rnt/__init__.py`); CLI attaches a single idempotent
  `RedactingFilter` + `RedactingFormatter` stderr stream handler.
- Secret carriers (`proxy_url`, `jwe_token`, `xsrf_token`, cookies) are stripped across `repr()`,
  `dataclasses.asdict()`, CLI `jsonable()`, public exceptions, URL errors, probe errors, and default
  `rnt url` output (use `rnt url --reveal` explicitly).

**Standalone Release Boundary.**
- Editor integrations (such as VS Code extensions) live independently outside `rnt v0.4.0` and
  consume `rnt --json` / `rnt.Rnt` without duplicating auth, RPC, project binding, or sync state.

## Verify

```bash
python -B -m pytest -v -rs -p no:cacheprovider
python -B -m tools.qualify_loopback
python -B -m tools.smoke_local_kernel
```

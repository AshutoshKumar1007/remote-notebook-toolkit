# Stage 2 Architecture — Auth, Private State, Project Binding & Safe Logging

This document records the finalized Stage 2 architecture (`rnt/auth/`, `rnt/kaggle/rpc.py`,
`rnt/logging.py`, `rnt/cli/`, `rnt/client.py`) implemented against the Stage 2 audits and design
specifications.

---

## 1. Core Model: Four Separated Facts

RNT never collapses session health into a single boolean `logged_in` flag. Every inspection,
status command, and connection transition evaluates and exposes **four distinct facts** cleanly:

| Fact | Model | Evidence Required | What Failure Does **Not** Imply |
|---|---|---|---|
| **Local material** | `LocalStateFact` | Valid `private_state.json` schema (v2), readable private ACLs/mode, non-logged-out marker, present binding/route | Does not prove cookies or proxy routes still work remotely |
| **Web ready** | `WebAuthFact` | Verified live `users.UsersService/GetCurrentUser` read over `KaggleRPC` returning positive integer `user_id` + non-empty `userName` | Web `401` / `login_redirect` must **never** kill an already reachable Jupyter proxy WebSocket |
| **Target & connection** | `TargetConnectionFact` | Trusted project binding, notebook/run correlation, non-invasive `/api/kernels` REST probe (and WebSocket handshake when attached) | Proxy `404` / timeout must **never** infer container death or wipe web credentials |
| **Project setup** | `ProjectSetupFact` | Explicit execution (`--setup` on idle kernel or `rnt restart`) | Reconnect never executes setup, autoreload, or user scripts (`bootstrap=False` default) |

---

## 2. Single Authoritative Private State (`rnt/auth/_private_store.py`)

Previously, state was fragmented across unsynchronized files (`auth.json`, `session.json`,
`datasources.json`) with global cross-project collisions and flat cookie maps that lost scope.

### Storage layout & OS invariants
* **`~/.config/rnt/private_state.json` (`version: 2`):** Holds opaque `generation`, monotonic
  `state_revision`, explicit `logged_out` marker, verified `account`, scoped web `cookies` +
  `user_agent`, bidirectional project `bindings`, bound `routes`, isolated `unbound_routes`, and
  legacy migration flags (`legacy_migrated`).
* **Sibling OS lock (`.private_state.lock`):** `fcntl.flock` (POSIX) / `msvcrt.locking`
  (Windows) acquired **only** around read-modify-replace memory mutations — never across HTTP
  requests, user prompts, or browser launches.
* **Atomic crash-safe replacement:** Private temporary file (`os.O_CREAT | os.O_EXCL`,
  `0o600` on POSIX / protected Win32 DACL) -> UTF-8 write -> `flush()` + `os.fsync()` -> close ->
  `os.replace()` -> directory sync where supported. Failed temporaries are deleted in `finally`.
* **Permissions & symlink checks:** Rejects symlinks and Windows reparse points (`FILE_ATTRIBUTE_REPARSE_POINT`).
  On POSIX enforces owner match + `0o700`/`0o600`. On Windows inspects Win32 DACLs via `advapi32`
  (`GetNamedSecurityInfoW`) fail-closed and hardens created paths cleanly to `(Current User, SYSTEM, Administrators)`.
* **Bounded corruption & version safety:** Reads fail explicitly with `StateCorruptError`,
  `StateVersionError` (future schema `version != 2`), or `StatePermissionError` and **never**
  overwrite unreadable or newer state files.
* **Generation CAS (`GenerationConflictError`):** Every login commit and logout rotates
  `generation` cleanly; stale in-flight logins or bound/manual route attachments (`reconnect_project`,
  `attach_proxy_url`) capture the starting `generation` at entry, disconnect any newly opened socket
  if state changes before save, and never resurrect credentials or routes after `rnt auth logout`.
* **Account-switch & logout revocation (`rnt/auth/_private_store.py`):** Switching verified
  accounts (or logging in after logout / without an active same-account session) atomically clears
  both `routes` and `unbound_routes` so prior proxy capabilities cannot survive into another
  account or across switch-back transitions. Only same-account active session renewal preserves
  existing route capabilities.

### Legacy isolation & cleanup
* **Legacy `auth.json`:** Lost domain/path/secure/expiry cookie scoping; ignored unconditionally and
  never promoted into active `private_state.json`. Require explicit `rnt auth login`.
* **Legacy `session.json`:** Lacked project binding; never inferred for `rnt up` across projects.
  Readable only via `CredentialStore.import_legacy_session()`.
* **`rnt auth logout`:** Always clears local web auth, routes, `unbound_routes`, and legacy files
  (`auth.json` / `session.json`), rotates `generation`, and sets `logged_out=True` (retaining
  non-secret notebook `bindings`), even if the Chromium profile is open elsewhere.

---

## 3. Project Binding & Reconnection Contract (`rnt/auth/lifecycle.py`)

### Bidirectional uniqueness
* Local projects resolve to the canonical ancestor directory containing `rnt.toml`
  (`canonical_project_root`, normalizing symlinks and Windows case).
* Under the state lock, each verified `(project_root, account_key)` binds to **at most one**
  `(notebook_id, owner, slug)` (`BindingConflictError` unless `--rebind` is passed).
* Two distinct local projects under the same account **cannot** bind the same `notebook_id`,
  `owner/slug`, or active `run_id`.
* Unbound projects **never** inherit another project's session or guess from sole inventory entries.

### Zero-execution reconnect & decision rules

| Condition | Behavior | Rationale |
|---|---|---|
| Bound cached route responds cleanly on `/api/kernels` | Reconnect passively (`bootstrap=False`), save refreshed `kernel_id`, preserve runtime memory (`--wait N` polls bounded `/api/kernels` while `starting`, or while `busy` awaiting `idle` for `--setup`) | Preserves preprocessing variables and running work; runs zero user code |
| Kernel is `busy` (training) | Attach passively; refuse `--setup` with `EXIT.CONFLICT` | Prevents interrupting or corrupting in-progress training |
| Web login lapsed while cached proxy responds | Reuse verified proxy route; mark `management_verified=False` with warning | Web expiry does not kill a working kernel channel |
| Cached route missing / expired (`404`/timeout), active matching `run_id` exists in inventory | Report `proxy_recovery_required` (and `runtime_changed` if prior `run_id` differs); instruct `rnt connect --url-stdin` | Never creates a duplicate container or kills active work when a proxy URL expires |
| Bound notebook has 0 active sessions (confirmed via complete inventory) | Plain `rnt up` returns `inactive`; `--start` performs quota/limit preflight then returns manual-start guidance | Container start stays explicit and gated until live start evidence is verified |
| `rnt down` with bound route | Requires verified account identity (`identity_unknown` / `EXIT.AUTH` if absent), verifies complete `ListKernelSessions` shows the cached `run_id` still active with matching `kernel_id == binding.notebook_id` (rejecting missing/null or mismatched parents and replacement runs), re-confirms generation before dispatch, and clears matching routes after confirmed cancel | Prevents stopping another account's/project's container, unowned runs, or unverified replacement sessions |

---

## 4. Single HTTP Boundary & Response Classifier (`rnt/kaggle/rpc.py`, `transport.py`)

* **`KaggleRPC` is the single HTTP dispatch boundary.** Automatic hidden Playwright replay inside
  `ResilientRPC` is retired (`ResilientRPC` remains solely as a thin compatibility adapter).
* **Immutable snapshot per call:** Each `call()` builds one short-lived `httpx.Client(follow_redirects=False)`
  from one `WebAuthSnapshot`, scopes cookies by `(domain, path, secure, expires)` to the exact
  URL, and derives `X-XSRF-TOKEN` from that same matched jar (rejecting ambiguous duplicates).
  Generation A cookies never tear with generation B XSRF tokens.
* **Strict classification matrix (never coerces HTML `200` to `{}`):**
  - `401` or `3xx` redirect to `/account/login|signin` -> `AuthExpired` (`EXIT.AUTH`)
  - Other `3xx` redirect -> `RpcError("unexpected_redirect")` (redirects never followed)
  - `cf-mitigated` / HTML Cloudflare challenge (`200`/`403`/`503`) -> `CloudflareChallenge` (`EXIT.AUTH`)
  - JSON `403` -> `ForbiddenError` (`EXIT.REMOTE`; preserves credentials intact)
  - HTML `200` / malformed JSON / wrong envelope type / missing error code -> `ProtocolError` (`EXIT.REMOTE`)
  - `429` -> `RateLimitError` (`Retry-After` respected only on safe reads)
  - Network timeout / transport error on **non-read** or **unknown** methods (`GetOrCreateKernelSession`, `CancelKernelSession`, `UpdateKernelSession`, etc.) -> `OutcomeUnknownError` (zero retries, even through `Rnt._safe`)
* **Safe-read retry allowlist (`_SAFE_READ_METHODS`):** Excludes `GetOrCreateKernelSession` and all
  state-mutating RPCs. `SessionList` tracks `totalCount` / `is_complete` to block destructive
  reconciliation when inventory responses are incomplete.
* **Verified identity endpoint:** `users.UsersService/GetCurrentUser` (`CAPTURED` in
  `rnt/kaggle/registry.py`) backs `ControlPlane.get_current_user()` / `Rnt.whoami()`.

---

## 5. Explicit Browser Authentication (`rnt/auth/launcher.py`)

* `auth_login()` is the sole Playwright entrypoint (`DEFAULT_LOGIN_URL = "https://www.kaggle.com/account/login"` — no `/code/new` draft-creation side effects).
* Pre-flight guards fail fast without orphaned browsers: missing Playwright dependency, active running `asyncio` loop, and sibling `.browser.lock` contention (`BrowserProfileBusyError`, without touching Chromium's internal `SingletonLock`).
* Harvests full scoped cookies + actual `navigator.userAgent` into an in-memory candidate, verifies
  identity through live `ControlPlane.get_current_user()` (via `KaggleRPC`), rejects guest sessions and unconfirmed account
  switches (`BindingConflictError` until explicit `rnt auth logout`), and commits atomically against
  the starting generation.
* `parse_notebook_url` strictly accepts canonical `https://www.kaggle.com/code/<owner>/<slug>[/edit]`
  and rejects synthetic `/code/new`, `/code/new/edit`, alternate hosts, userinfo, queries, and fragments.

---

## 6. Secret-Safe Logging, Errors & Disclosure Contract (`rnt/logging.py`)

* **SDK logging isolation:** `rnt/__init__.py` attaches only `logging.NullHandler()` to `"rnt"`.
  It never calls `logging.basicConfig()` or alters root/host loggers.
* **CLI stderr handler:** `configure_cli_logging(verbosity)` attaches one idempotent dynamic
  stderr handler (`WARNING` default, `-v` `INFO`, `-vv` `DEBUG`) backed by `RedactingFilter` and
  `RedactingFormatter`.
* **No secret storage or echoing:**
  - `RpcError` removes `.body` completely and stores only bounded sanitized reason/error codes.
  - `KaggleSession`, `WebAuthSnapshot`, `ScopedCookie`, `CachedRoute` redact tokens/URLs across
    `repr()`, `str()`, and `dataclasses.asdict()` (`KaggleSession`, `WebAuthSnapshot`, and
    `CachedRoute` expose safe `to_public_dict()` projections; `ScopedCookie` intentionally omits public
    projection and raises `TypeError` in CLI `jsonable()` serialization).
  - `KaggleSession.from_url`, `parse_notebook_url`, `KaggleKernel.probe_kernel_state`, and
    `cli._io.guard()` strip control/ANSI chars and redact JWEs, encoded proxy query strings, XSRF
    tokens, Bearer headers, and cookies cleanly.
  - `rnt url` prints non-secret metadata (`host`, `run_id`, `bound_mode`) by default; raw URL output
    requires explicit `rnt url --reveal`.
  - `rnt connect` prefers `--url-stdin` (or hidden interactive prompt); `--url` emits a deprecation
    warning because CLI arguments can appear in OS process tables.

---

## 7. Live Validation & Future Extensions

Automated container startup (`rnt up --start`) remains deliberately gated behind manual Kaggle UI
startup until live validation on an authorized disposable notebook records verified response shapes
for provisioning, proxy correlation, and start-state transitions. Multi-machine locking, automatic
quota eviction, keepalive daemons, and IDE extension integration remain outside the v0.4.0 standalone
SDK/CLI scope.

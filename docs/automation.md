# rnt — Local Automation & Endpoint Design

Status: **live-verified (`v0.4.0` Stages 2–6, 2026-12-22)** · Scope: Kaggle
Last updated: 2026-12-22

Core RPC schemas are live-verified against Kaggle web/API responses and `rnt/kaggle/registry.py`.

---

## 1. Three planes

The browser is needed for **exactly one** call. Everything else is headless HTTP.

| Plane | What | Transport | Auth | Browser? |
|---|---|---|---|---|
| **Create** | `CreateKernelSession` only | HTTP JSON | cookies + XSRF **+ reCAPTCHA v3 token** | **Yes** — token minted by the page's Google enterprise JS |
| **Manage** | quota, list, status, cancel, keepalive, datasources | HTTP JSON | cookies + XSRF (+ `cf_clearance`) | **No** (httpx via `KaggleRPC`; zero silent browser fallback) |
| **Data** | execute, stream | WebSocket (Jupyter) | JWE in proxy URL | No |
| **Artifacts (Live)** | `/api/contents`, `/files/<rel>` | HTTPS Proxy (preferred) or WS `_RNT_PULL_V2` | JWE in proxy URL (no cookies) | No |

Create is reCAPTCHA-gated (`acceleratorSessionV3TokenEnabled: true`), so it stays in the
browser where `grecaptcha.enterprise.execute` mints a real token — never solved or forged.
Every manage call needs only cookies + `X-XSRF-TOKEN`.

---

## 2. Transport & Cloudflare (dual-transport decision)

`POST https://www.kaggle.com/api/i/<package>.<Service>/<Method>`, `application/json`,
`x-xsrf-token` (URL-decoded `XSRF-TOKEN` cookie) + session cookies.

**Cloudflare:** raw httpx passes **only** when the cookie jar carries `cf_clearance` **and**
the `User-Agent` exactly matches the browser that earned it. `SessionStore` harvests both;
`KaggleRPC` sends the stored UA. When CF rotates/expires clearance it serves an HTML
interstitial → `KaggleRPC` raises `CloudflareChallenge` (distinguished from a real JSON 403
like `PERMISSION_DENIED` by content-type).

`ResilientRPC` delegates to `KaggleRPC`, which runs **short-lived** `httpx` clients per logical
operation (`follow_redirects=False`) using one immutable `WebAuthSnapshot` from
`PrivateStateStore`. Automatic silent browser fallback on `401`/`CloudflareChallenge` was
retired in Stage 2: HTTP auth expiry (`AuthExpired`) or challenges (`CloudflareChallenge`)
fail cleanly with explicit instructions to run `rnt auth login`.

Playwright is imported lazily, only inside explicit interactive `rnt auth login`.

**403 is not auth-expiry.** Some endpoints 403 by design when feature-gated
(`GetDriveAccessInfo`) or unauthorized (`CancelKernelSession` on a non-owned id →
`PERMISSION_DENIED`). Only 401 / login-redirect means expired.

---

## 3. Verified endpoint registry

### Management (headless, no reCAPTCHA)

| Method | Request | Returns |
|---|---|---|
| `GetAcceleratorQuotaStatistics` | `{}` | `gpuQuota`/`tpuQuota` (`totalTimeAllowed`,`timeUsed`,`timeReserved` as `"<sec>s"`), `quotaRefreshTime` |
| `ListKernelSessions` | `{}` | active `sessions[]` + `quotaLimits` (note: when 0 sessions active, Kaggle returns `{"quotaLimits": {...}}` omitting `sessions`/`totalCount`) |
| `GetKernel` | `{username,slug}`\|`{kernelId}` | `id`, `slug`, `mostRecentRunId`, `originalDockerImageId`, `dockerImagePinningType` (does **not** return `draft`/`blob`/`settings`) |
| `GetOrCreateKernelSession` | `{kernelId}` | `sessionId`, `sessionStatus`, `draft.sequence`, `draft.blob.settings`, `sessionTimeoutSeconds` (draft-mutating/init semantics) |
| `GetKernelSessionDataSources` | `{kernelId,includeOutputFiles,hierarchicalOutputFiles}` | `{}` when empty, or `{dataSources: [...]}` |
| `UpdateKernelSession` | `{kernelSessionId,isInternetEnabled,dataSources[],accelerator}` | `{}` — replaces live `dataSources[]` (proto3 resets omitted `isInternetEnabled` to `false`, so RNT forwards live `isInternetEnabled`) |
| `UpdateKernelDraft` | `{kernelId,sequence,settings{...},sourceToken}` | `{sequence, kernelVersionId, newSettings}` — updates draft settings |
| `CancelKernelSession` | `{kernelSessionId}` | `{}` (Empty) — terminates; status → `CANCEL_REQUESTED`→`CANCEL_ACKNOWLEDGED` |
| `UpdateKernelSessionKeepalive` | `{kernelSessionId}` | `{}` — resets idle timer |
| `blobs.BlobService/StartBlobUpload` | `{bucket:"KERNEL_BLOB",name,contentLength,lastUpdateTime}` | `{token,createUrl}` |
| `datasets.DatasetService/GetDatasetByUrl` | `{url}` (full URL, or build from `owner/slug`) | `dataset.datasource.{datasetId, currentDatasetVersionId}`, `dataset.datasetSlug` — slug→id |
| `datasets.DatasetService/SearchDatasets` | `{search, page, pageSize, sortBy}` | `{datasetListItems, totalResults, hasMore}` (`search` is required — `query` is ignored; returns 20/page; `page=0` equals `page=1`) |
| `ComputeKernelDiff` / `GetKernelSessionLog` | `{kernelId, versionNumber}` / `{kernelSessionId}` | Restricted on public API (`HTTP 403 PERMISSION_DENIED`) |
| `ListKernelSessionOutput` / `Hierarchical` | `{kernelSessionId}` | Persisted/committed session outputs only (`{}` for live unsaved `/kaggle/working` files) |
| **Proxy Contents & Files** | `GET /api/contents/{sub}`, `GET /files/{rel}` | Live `/kaggle/working` metadata (`?content=0` omits body, `hash=null`) & chunked binary stream (`30 MiB` + busy-cell verified) |

### Create (browser, reCAPTCHA v3)

| Method | Request (key fields) | Returns |
|---|---|---|
| `users.CaptchaService/GetCaptchaConfig` | `{version:"v3"}` | `siteKey`, `acceleratorSessionV3TokenEnabled:true` |
| `CreateKernelSession` | `{versionType:"INTERACTIVE",kernelId,parameters{compute{accelerator,internet}},recaptchaV3Token}` | `{id:runId}` |

### Data handshake
`GetFirebaseConfig` → `GetFirebaseAuthToken` → `UpdateUserKernelFirestoreAuth`
(`{firebaseIdToken,kernelRunId}` → webtier `sessionId`). Proxy URL is brokered via Firestore
(`kkb-production.firebaseio.com`), never in an HTTP body — extracted from the editor DOM.

### `dataSources[]` element schemas (verified)
Mounted at `/kaggle/input/{mountSlug}`.
- **Dataset:** `{sourceType:"DATA_SOURCE_TYPE_DATASET_VERSION", sourceId:<datasetVersionId>, datasetId, mountSlug, isSourceIdPinned}` — `databundleVersionId` **optional on mutation** (Kaggle resolves it from the other ids; verified live)
- **Competition:** `{sourceType:"DATA_SOURCE_TYPE_COMPETITION", sourceId:<competitionId>, mountSlug}`
- **Notebook output:** `{sourceType:"DATA_SOURCE_TYPE_KERNEL_VERSION", sourceId:<kernelVersionId>, mountSlug}`
- **Model:** `{sourceType:"DATA_SOURCE_TYPE_MODEL_INSTANCE_VERSION", sourceId:<modelInstanceId>, modelId, mountSlug}`

### Accelerator enums (verified)
`ACCELERATOR_TYPE_NONE` (CPU), `NVIDIA_TESLA_T4` (T4×2), `NVIDIA_TESLA_P100`, `TPU_V2_8`,
`TPU_V3_8`, `TPU_V5E_8`. Also in schema: `NVIDIA_TESLA_T4_HIGHMEM`, `NVIDIA_TESLA_A100`,
`NVIDIA_H100`, `NVIDIA_L4`.

---

## 4. Provisioning sequence *(captured browser reference — manual-gated in v0.4.0)*
```
GetOrCreateKernelSession(kernelId)         → draft.sequence, status
StartBlobUpload(__notebook__.ipynb)        → sourceToken  (+ PUT to createUrl)
UpdateKernelDraft(sequence, settings, sourceToken)
GetCaptchaConfig(v3)                        → siteKey
grecaptcha.enterprise.execute(siteKey)      → recaptchaV3Token      [in page]
CreateKernelSession(parameters, token)      → {id: runId}
GetFirebaseConfig/AuthToken/UpdateUserKernelFirestoreAuth
loop GetOrCreateKernelSession until sessionStatus == RUNNING   (~20s)
→ proxy URL from Firestore/DOM → InteractiveSession.connect
```

## 5. `v0.4.0` connection & auth ladder
```
rnt auth login:
  explicit visible Chromium -> https://www.kaggle.com/account/login -> harvest scoped
  cookies + UA -> verify ControlPlane.get_current_user() -> save private_state.json.

rnt up (zero setup code by default):
  1. Cached bound route alive on GET /api/kernels? -> attach passively (bootstrap=False).
     (`--wait N` polls bounded /api/kernels while starting, or awaiting idle for `--setup`.)
  2. Route missing/expired? -> read-only ListKernelSessions reconciliation
     (proxy_recovery_required -> user runs `rnt connect --url-stdin`; or `inactive`).
  3. `--start` -> capacity/quota preflight, then manual Kaggle UI start guidance until
     live CreateKernelSession/Firestore provisioning correlation is qualified end-to-end.
```

## 6. `rnt down`
`cancel_session(runId)` → `CancelKernelSession {kernelSessionId}`. `--all` reaps orphans via
`ListKernelSessions`. Quota-positive; the opposite of abuse.

## 7. Keep-alive
`UpdateKernelSessionKeepalive {kernelSessionId}` resets the idle timer (Kaggle calls it on a
`SEND_KEEPALIVE` cadence + the timeout modal). `rnt keepalive` loops it — **conservative**
interval only; aggressive pinging is itself a fingerprint.

## 8. Secrets
`~/.config/rnt/browser/` (Playwright profile), `~/.config/rnt/private_state.json` (version 2
private store with generation, scoped cookies/XSRF/UA, project bindings, and proxy routes under
`0700`/`0600` POSIX modes or strict Windows ACLs), and `.rnt/` sync state. Never commit/log; `scratch/` gitignored.

## 9. ToS & risk
Own session, own quota, UI-equivalent calls. Risk = account suspension → disposable account,
no rotation/evasion, reCAPTCHA minted by the real page only, fail loud on drift. `down`
returns quota.

## 10. Open captures & live notes (updated 2026-12-22)
- `GetDatasetByUrl` (`owner/slug` -> IDs) and `SearchDatasets` (`"search"` field, 20 items/page) are live-verified.
- `ListDockerImages` returns pinning metadata (`originalDockerImageId`, `dockerImagePinningType`) without selectable `versionId` entries; `--docker-image` stays gated behind `--experimental`.
- `ComputeKernelDiff` and `GetKernelSessionLog` return `HTTP 403 PERMISSION_DENIED` on public web auth and are marked `RESTRICTED` in `registry.py`.
- `rnt up --start` (`CreateKernelSession` + Firestore proxy correlation) remains manually gated until live start correlation is validated end-to-end.

## 11. Gotchas (verified)
- **ID equivalence:** `kernelSessionId == sessionId == kernelRunId == run_id` (e.g. `370459408`).
  NOT `kernelId` (parent notebook, e.g. `145494757`). Cancel/keepalive/update-session take the
  session id; get_session/resolve take the notebook id.
- **Concurrency:** `gpuInteractive: 1` — one interactive GPU session at a time. `rnt up` must
  preflight `ListKernelSessions` and reconnect/teardown the orphan first, or create conflicts.
  Batch ("Save & Run All", `versionType != INTERACTIVE`) uses a separate pool, `gpuBatch: 2`.
- **Two timeouts:** 12h hard (`sessionTimeoutSeconds: 43200`) + ~40–60m idle (reset via
  `UpdateKernelSessionKeepalive`). `rnt keepalive` addresses the idle one only.
- **Status enum:** `QUEUED`/`KERNEL_RUN_QUEUED`, `RUNNING`/`KERNEL_RUN_RUNNING`,
  `CANCEL_REQUESTED`, `CANCEL_ACKNOWLEDGED`, `STOPPED`/`KERNEL_RUN_CANCELLED`/`KERNEL_RUN_KILLED`,
  failures `KERNEL_RUN_OUT_OF_MEMORY`/`OUT_OF_DISK`/`TIMEOUT`.

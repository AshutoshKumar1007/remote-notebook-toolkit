# rnt — CLI Command Reference (`v0.4.0`, `schema_version: 1`)

`rnt [-v | -vv] [--json] <command>`. Verbosity defaults to `WARNING` on stderr
(`-v` -> `INFO`, `-vv` -> `DEBUG`). `--json` may appear before the command, at
subgroups (`rnt auth --json status`), or after the leaf (`rnt status --json`),
while literal arguments after `--` and option values (`--name --json`) never
activate machine mode.

Only `repl` is interactive and rejects `--json` (`EXIT.USAGE`). Pre-callback
parse failures, bare group invocations, `--version`, and `--help` follow the
same single-envelope JSON contract when machine mode is active.

## Authentication & Project Lifecycle

| Command | Description | Key options |
|---|---|---|
| `rnt auth login` | Explicit interactive browser login (`GetCurrentUser`-verified) | `--timeout` (>0), `--channel` |
| `rnt auth status` | Inspect web authentication readiness (never opens browser) | `--local-only` |
| `rnt auth logout` | Clear local credentials, routes, and legacy stores | `--purge-profile`, `-y/--yes` |
| `rnt init` | Initialize local project (`rnt.toml` + `.rnt/`) cleanly | `--name`, `--notebook-url` |
| `rnt up` | Reconnect passively to the bound project run (`bootstrap=False`) | `--notebook-url`, `--rebind`, `--unbind`, `--start`, `--setup`, `--wait` (>=0), `--accelerator`, `--project-dir` |
| `rnt connect` | Attach manually via bound cached route or VS Code proxy URL | `--cached`, `--url-stdin`, `--setup`, `--project-dir`, *(deprecated: `--url`)* |
| `rnt url` | Print route metadata (`--reveal` emits raw `data.url` explicitly) | `--reveal`, `--project-dir` |
| `rnt status` | Non-interrupting 4-fact report (`local`, `web`, `target`, `setup`) | `--local-only`, `--project-dir` |
| `rnt session show` | Read bound notebook metadata + active sessions *(read-only; `--draft` opts into `GetOrCreateKernelSession`)* | `--kernel-id`, `--run-id`, `--draft` |
| `rnt session set` | Change draft compute settings *(standalone `--persist` cannot mix with draft flags; `--docker-image` requires `--experimental`)* | `--accelerator`, `--internet/--no-internet`, `--persist/--no-persist`, `--docker-image`, `--experimental` |
| `rnt disconnect` | Close local WebSocket (container keeps running) | `--forget`, `--project-dir` |

Notes on `rnt up`:
- `--wait N` polls `/api/kernels` (bounded by `N` seconds) when a cached kernel reports `starting` (or `busy` while awaiting `idle` for `--setup`); it does not poll unreachable routes or confirmed `inactive` sessions.
- Automated start (`--start`) checks capacity limits cleanly and currently directs manual session start in Kaggle Web until live provisioning correlation is verified.
- Legacy flags `--force-new`, `--teardown-orphans`, and `--headful` are retired/deprecated and return explicit migration instructions (`EXIT.USAGE`).
- `--accelerator` validates strictly against: `gpu`/`t4`, `gpu_t4`, `t4_highmem`, `p100`, `a100`, `h100`, `l4`, `tpu`/`tpu_v2`/`tpu_v3`/`tpu_v5e`, `cpu`/`none`.

## Development Loop

| Command | Description | Key options |
|---|---|---|
| `rnt sync` | Verified one-way source sync to kernel (zero bootstrap side effects) | `--full`, `--dry-run`, `--verify-only`, `--wait` (>=0), `--reload` |
| `rnt sync-status` | Non-interrupting read-only sync/kernel status | `--local-only` |
| `rnt snapshot` | Inspect legacy local RNT snapshots *(read-only, resolves project root)* | `list` (`--limit >= 1`, `--project-dir`), `show` (`--project-dir`), `diff` (`--project-dir`) |
| `rnt exec "<code>"` | Execute Python on the kernel (streams + `execute_result`/`display_data` + `ok=false` JSON on cell error) | `--sync`, `--call`, `--wait` (>=0), `--reload`, `--timeout` (>0) |
| `rnt interrupt` | Interrupt active execution out-of-band (REST `204`, preserves runtime memory) | `--no-wait`, `--timeout` (>0), `--project-dir` |
| `rnt pull [pattern]` | Safe artifact retrieval (prefers out-of-band proxy HTTP up to 30 MiB; framed WS fallback 25 MiB; protects existing local files) | `-o/--output-dir`, `--dry-run`, `--allow-partial`, `--overwrite`/`--skip-existing`, `--max-bytes` (>=1), `--include-synced`, `--wait` (>=0), `--transport`, `--project-dir` |
| `rnt restart` | Destructive REST kernel restart (`header.session`-verified -> full sync -> bootstrap) | `--timeout` (>0), `--project-dir` |
| `rnt repl` | Interactive `codeop` multiline REPL (`Ctrl+C` clears buffer, `--json` rejected with exit `2`) | — |

## Control Plane (Headless)

| Command | Description | Key options |
|---|---|---|
| `rnt top` / `ps` | Quota + active sessions / session list (reports `complete` and `incomplete_reason`) | — |
| `rnt down` | Explicitly stop bound run (cached route + inventory check), `--run-id`, or `--all` | `--all`, `--run-id`, `-y/--yes` |
| `rnt keepalive` | Reset idle timer (`--interval > 0` finite; `--once` required in `--json`; `Ctrl+C` exits `130`) | `--run-id`, `--interval`, `--once` |
| `rnt input add/rm/list` | Attach (atomic batch, preserves live `isInternetEnabled`) / detach / list data sources | `--run-id` |
| `rnt input add-competition` | Attach competition data (non-destructive, positive int `--competition-id`) | `--competition-id`, `--mount-slug`, `--run-id` |
| `rnt input search <query>` | Search the dataset catalog (`--limit >= 1`, `--page >= 1`) | `--limit`, `--page`, `--sort` |
| `rnt versions` | Version history *(works on bound stopped notebooks)* | `--kernel-id`, `--run-id` |
| `rnt diff --version N` | Diff draft vs a version *(returns `EXIT.REMOTE` `restricted_endpoint`; Kaggle 403)* | `--kernel-id`, `--run-id`, `--version` (>=1) |
| `rnt logs` | Batch-run console logs *(returns `EXIT.REMOTE` `restricted_endpoint`; Kaggle 403)* | `--run-id` |
| `rnt commit --quick` | Save a version (`QUICK` default, `--run-all` -> disabled in CLI) | `--run-id`, `--quick/--run-all` |
| `rnt output ls [--tree]` | List persisted session outputs (`--live` queries live workspace via proxy) | `--run-id`, `--live`, `--include-synced`, `--project-dir` |
| `rnt rules status/accept` | Competition rules (per notebook; `status` works when stopped) | `--kernel-id`/`--run-id`, `--competition-id` |

## `--json` Machine-Readable Contract (`schema_version: 1`)

- **stdout carries one strict JSON line (`allow_nan=False`), nothing else.** Diagnostics and progress go to **stderr**.
  - success:
    `{"schema_version": 1, "ok": true, "command": "<leaf>", "command_path": "<path>", "data": {...}}`
  - error / partial failure:
    `{"schema_version": 1, "ok": false, "command": "<leaf>", "command_path": "<path>", "error": {"type": "...", "reason": "...", "message": "...", "code": N[, "remediation": "..."]}[, "data": {...}]}`
  - `error.reason` is guaranteed present on every JSON error envelope (`CliError` / `fail()` defaults omitted `reason` to `error.type` when no finer sub-reason applies).
  - Closed stdout pipe consumers are neutralized cleanly on shutdown so Windows and POSIX processes exit cleanly without shutdown exceptions or exit code `120`.
- `rnt pull` rejects symlinks and Windows junctions anywhere at or above `-o/--output-dir` (`unsafe_destination`, `EXIT.ERROR`), leaving destination files and directories untouched.
- **`command` vs `command_path`:** `command` keeps the leaf token (`"status"`, `"list"`, `"show"`, `"diff"`); `command_path` gives the unambiguous space-separated command path (`"auth status"`, `"rules status"`, `"input list"`, `"snapshot list"`, `"version"`, `"auth status help"`). Unresolved pre-parse errors leave `command` and `command_path` empty (`""`) without echoing invalid user tokens.
- **Stable exit codes (`error.code == process exit code`):** `0` ok · `1` error/internal/local state · `2` usage · `3` not-connected · `4` auth · `5` not-found · `6` conflict · `7` remote/protocol/cell/partial failure · `130` local Ctrl+C (`cancelled`).
- **Multi-component status severity precedence:** `local > conflict > auth > remote > missing/not_found > not_connected`. Partial failures (`status`, `auth status`, `exec`, `down --all`) preserve `"data"` alongside `"ok": false` and `"error"`.
- **Sensitive fields & redaction:** `rnt url` omits capability tokens; only explicit `rnt url --reveal` returns `data.url`. Rejected CLI values for secrets/paths/options and nested dataclass internals are redacted across stdout, stderr, and logs.
- **IDE Extension Compatibility:** Older extension builds predating `v0.4.0` (`schema_version: 1`) are **incompatible** until migrated to single-envelope parsing (`stdout.trim()`), `command_path`, `ProjectStatusReport`, `--url-stdin`, `rnt interrupt`, and explicit `url --reveal` only on Jupyter handoff (never polled into webview state).

```bash
rnt auth login
rnt --json auth status
rnt status --local-only --json
echo "$PROXY_URL" | rnt --json connect --url-stdin
rnt --json down --run-id 370 --yes ; echo $?
```

## Public Field Inventory & Downstream Extension Contract (`v0.4.0`)

Existing Stage 1–5 field casings are preserved in `schema_version: 1`:
- **`status`:** `local`, `web`, `target`, `setup`, `failures` (precedence: `local > conflict > auth > remote > not_connected`)
- **`auth status`:** `checked`, `ready`, `reason`, `account`, `quota_gpu_remaining_h`, `quota_gpu_total_h`, `refresh_time`, `observation_source`, `observed_at`
- **`top`:** `quota`, `sessions` (`kernel_id`, `run_id`, `type`, `title`), `limits`, `complete`, optional `incomplete_reason`
- **`ps`:** `sessions` (`kernel_id`, `run_id`, `type`, `title`), `complete`, optional `incomplete_reason`
- **`down --all`:** `cancelled`, `failed`, `unattempted`, `reconciled`, `cleanup_failures`, `auth_lost`, `outcome_unknown` (same schema on empty and non-empty sweeps)
- **`input search`:** `query`, `page`, `totalResults`, `hasMore`, `clientTruncated`, `results` (`ref`, `title`, `owner`, `total_bytes`, `file_count`, `dataset_id`, `version_id`)
- **`versions`:** `kernelId`, `versions` (`version_number`, `version_name`, `version_type`, `status`, `run_seconds`)
- **`output ls`:** `run_id`, `source` (`live_http` | `live_ws` | `control_plane_persisted`), `complete`, `files` (`path`, `size`, `url`, `file_type`, `last_modified`)
- **`session show`:** `kernelId`, `slug`, `mostRecentRunId`, `dockerImagePinningType`, `originalDockerImageId`, `activeRuns`, `inventoryComplete`, `draftIncluded`, `accelerator`, `isGpuEnabled`, `isInternetEnabled`, `dockerImageVersionId`, `language`
- **`sync`:** `ok`, `summary`, `revision`, `sync_id`, `remote_epoch`, `files_synced`, `files_deleted`, `bytes_sent`, `publication`, `activation` (`--dry-run` returns `SyncPlan`: `revision`, `remote_root`, `target_run_id`, `baseline_run_id`, `baseline_epoch`, `summary`, `added`, `modified`, `deleted`, `estimated_bytes`, `will_chunk`, `skipped_oversized`, `skipped_symlinks`, `warnings`)
- **`sync-status`:** `target_run_id`, `kernel_id`, `remote_root`, `execution_state`, `observed_at`, `observation_source`, `local_rev`, `local_dirty`, `local_summary`, `added`, `modified`, `deleted`, `last_synced_rev`, `last_sync_id`, `remote_epoch`, `baseline_run_id`, `target_mismatch`, `journal_pending`, `skipped_oversized`, `observation_error`
- **`exec`:** `success`, `status`, `complete`, `execution_count`, `stdout`, `stderr`, `outputs`, `error`, `truncated`, `dropped_events`, `dropped_bytes` (plus `sync` under `--sync`)
- **`pull`:** `files`, `count`, `source`, `run_id`, `remote_root`, `dest_dir`, `matched`, `written`, `unchanged`, `skipped`, `excluded`, `failures`, `warnings`, `total_bytes`, `bytes_received`, `bytes_published`, `verification`, `symlink_visibility`, `complete`, `partial`, `dry_run`, `phase`, `reason`
- **`url`:** metadata `{host, run_id, kernel_id, bound_mode, proxy_configured}` (`--reveal` emits `url` deliberately)

**Stable `error.reason` codes:** `missing_command`, `unknown_command`, `unknown_option`, `missing_parameter`, `invalid_parameter`, `unexpected_arguments`, `invalid_option`, `invalid_id`, `not_connected`, `unbound_project`, `proxy_recovery_required`, `runtime_changed`, `auth_required`, `interaction_required`, `identity_unknown`, `auth_lost`, `restricted_endpoint`, `cell_error`, `kernel_busy`, `sync_lock_busy`, `stale_module`, `sync_ack_failed`, `reload_failed`, `interrupt_failed`, `transfer_too_large`, `datasource_schema_error`, `bulk_cancel_failed`, `local_cleanup_failed`, `outcome_unknown`, `serialization_failed`, `unexpected_exception`, `cancelled`.

**Migration guide for `vscode-rnt` (kept separate from `rnt-v0.4.0`):**
1. Parse `stdout.trim()` strictly with `JSON.parse()` on every exit code, check `schema_version === 1` and `command_path`, and read `error.reason` / `error.remediation` + nonzero `data`.
2. Replace `rnt.url()` polling and webview `proxyUrl` forwarding with `rnt --json status` / `status --local-only` (`target.bound && target.run_id`); invoke `rnt --json url --reveal` only inside deliberate Jupyter handoff or copy actions.
3. Pass manual URLs over stdin (`rnt --json connect --url-stdin`), replace inline `SIGINT` exec with `rnt --json interrupt`, drop unsupported `commit --message` & auto-watch loops, and align TypeScript models to `path`, `version_name`, `pending`, `SyncResult`, `ProjectStatusReport`, `PullResult`, and `session show --draft`.


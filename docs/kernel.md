# rnt — Stage 3 Kernel Wire Protocol & Execution Bridge (`v0.4.0`)

Reference architecture for the WebSocket data plane (`rnt/kernel/`), session execution
serialization (`rnt/session.py`), private transfer isolation (`rnt/artifacts/pull.py`),
and CLI/REPL execution parity (`rnt/cli/`).

---

## 1. Architecture & Threading Invariants

```text
  Caller thread(s)                       Background ws-reader-<gen> thread
  ─────────────────                      ──────────────────────────────────
  1. Register collector under gen        ws.recv() under fixed 5s I/O timeout
  2. Write shell frame under _send_lock  parse_message() -> drop bad non-dict frames (<=32)
  3. Wait on Condition / monotonic       _handle_frame(msg, gen):
     deadline without blocking reader      - ignore retired generations (gen != _generation)
  4. drain_events(cursor) -> run user      - track header.session (kernel identity)
     on_output / on_event callbacks         - abort all collectors on dead/restarting broadcast
     outside ALL locks!                    - route by parent_header.msg_id -> collector.feed(msg)
```

### Core Guarantees (`rnt/kernel/connection.py`, `execution.py`, `messages.py`)

1. **Generation-Isolated Reader Threads:**
   Each `connect()` increments `_generation` and spawns one `rnt-ws-reader-<gen>` thread.
   `disconnect()` sets `ConnState.CLOSING`, advances `_generation`, sets the generation's
   `stop_ev`, wakes blocked reads via `ws.abort()` (`shutdown(SHUT_RDWR)`), joins the
   reader outside locks, and finishes with `ws.shutdown()`. Intentional teardown never
   emits false `"connection lost"` warnings, and a delayed old reader can never corrupt a
   replacement connection.
2. **No Shared Socket Timeout Manipulation:**
   The WebSocket uses a fixed `5.0s` read timeout (`_SOCKET_IO_TIMEOUT`). Per-request
   deadlines are enforced solely in `_send_and_wait()` via monotonic time comparisons so
   concurrent requests and the reader never race on `ws.settimeout()`.
3. **Callback Isolation & Recursive Guard:**
   The WebSocket reader thread validates and appends frames under each collector's lock
   and never runs user callbacks. Caller threads drain buffered `OutputRecord` batches via
   cursor (`drain_events(cursor)`) outside locks. If a user callback raises, the remote
   result is preserved on `DeliveryError.result` and recursive `execute()` calls from
   inside an active callback raise `RuntimeError` immediately.
4. **Dual-Flag Completion & Wire Validation:**
   Completion requires both a validated shell `execute_reply` (`status` in `ok`, `error`,
   `abort`, `aborted`) and matching IOPub `status` (`execution_state == "idle"`) with non-empty,
   exact expected channels (`EXPECTED_MSG_CHANNEL`) enforced identically across reader framing,
   `kernel_info`, dead-state detection, and `ExecutionCollector`. Frames with missing or mismatched
   `"channel"` fields are ignored safely rather than forging completion or session identity.
   `silent=True` unconditionally enforces `store_history=False` per Jupyter v5.3. Bounded non-object
   frames (e.g. `[1, 2, 3]`) are logged and skipped rather than killing an active connection.
5. **Bounded Retention & Private Transfer Separation:**
   User executions cap retained output at `4 MiB` UTF-8 / `4096` events (`USER_MAX_BYTES`,
   `USER_MAX_EVENTS`, `CONN_MAX_RETAINED_BYTES = 16 MiB`), coalescing consecutive
   `stdout`/`stderr` chunks cleanly and marking `truncated=True` / `dropped_bytes` while
   draining to protocol completion. Internal helpers (`sync` and `ArtifactPuller`) use
   `execute_internal()` (`silent=False`, `store_history=False`, `40 MiB` private budget,
   `on_output=None`) so artifact pulls up to 25 MiB are never clipped by user limits.

---

## 2. Proxy HTTP Client & Live-Qualified Control (`interrupt` / `restart`)

`_ProxyHttpClient` executes `/api/kernels` discovery, `health()`, `interrupt()`, and
`restart()` using `httpx.Client(follow_redirects=False, verify=True)`:
- Accepts `https://` proxy URLs strictly (allowing `http://` only for loopback hosts),
  rejecting userinfo, queries, fragments, and `3xx` redirects.
- Fast-fails `401`/`403` (`proxy_unauthorized`), `404`/`410` (`proxy_not_found`), and
  ambiguous multi-kernel responses without silent retries or fallback selection.

### Live Qualification Evidence (`2026-12-22`, Kaggle session `386308209`)

Tested directly against a disposable live Kaggle kernel (`notebook8e4972390b`,
`kernel_id=5e37e760-7c84-4008-ade5-2b19cbcd65fc`):
- **Non-blocking `health()`:** `GET /api/kernels` returned `execution_state='busy'`
  while a sleep cell ran over WebSocket, issuing zero shell frames.
- **Interrupt (`POST /api/kernels/{id}/interrupt`):** Returned `HTTP 204`, raised
  `KeyboardInterrupt` inside active Python execution, kept WebSocket and variables intact.
  *(WebSocket `control` `interrupt_request` also returned `interrupt_reply`, though REST
  `POST` was chosen because it operates out-of-band without contending for shell send locks.)*
- **Restart (`POST /api/kernels/{id}/restart`):** Returned `HTTP 200` kernel metadata JSON,
  cleared runtime globals, and rotated `header.session` across `kernel_info_request` checks.
  Controlled restart clears stale cached `header.session`, disconnects the prior WebSocket so
  IOPub `restarting` broadcasts cannot poison the replacement generation, waits for REST `idle`,
  reconnects, queries `kernel_info_request`, and requires both non-empty old and new
  `header.session` identities with positive inequality — raising `restart_unverified` (with
  `outcome_unknown=True` after POST dispatch, skipping `full_sync()` and bootstrap) whenever
  either identity is absent or unchanged.

---

## 3. Session Serialization, Failure Taxonomy & CLI/REPL Parity

- **Outcome Uncertainty (`OutcomeDetails`):** Local timeouts (`KernelTimeoutError`), local
  `Ctrl+C` (`KeyboardInterrupt`), dropped sockets (`KernelConnectionLost`), and dead
  broadcasts (`KernelDiedError`) record structured `phase`, `dispatched` state, and
  `outcome_unknown=True` so callers know work may still be running remotely and never
  blindly replay submitted cells.
- **Execution Lock vs. Out-of-Band Interrupt:** `InteractiveSession._exec_lock` serializes
  `execute`, `execute_synced`, and `restart`, while `health()` and `interrupt()` bypass
  `_exec_lock` so blocked in-process executions remain observable and interruptible.
- **Explicit `BootstrapError`:** `run_bootstrap()` validates configured `bootstrap.script`
  paths upfront and raises `BootstrapError` (`EXIT.REMOTE`) when setup steps fail.
- **Rendering & REPL Parity (`rnt/cli/main.py`):**
  - `exec`, `exec --sync`, and `repl` render streams, errors, `execute_result`, and
    `display_data` (`text/plain` or `[display_data: mime]`) in arrival order.
  - Failed cells under `--json exec` emit one JSON envelope (`"ok": false`,
    `"error": {"type": "cell_error", "code": 7}`, `"data": ...`) and exit `7`.
  - `_get_session` propagates corrupt private state, unauthorized proxies, and bootstrap
    failures through `guard()` instead of collapsing them to `"not_connected"`.
  - `rnt repl` uses `codeop.compile_command` for multiline blocks, clears buffers cleanly on
    `Ctrl+C`, exits on `EOFError`, and rejects `--json` (`EXIT.USAGE`).

# rnt — Master Tracker (repo mirror)

**v0.4.0 — Standalone Production SDK + CLI Architecture Complete (Stages 1–6).**

- **M1–M3 (v0.3.0 baseline):** Audit & stabilize transfer safeguards, single-reader WS demux,
  25-endpoint RPC registry (`registry.py`), `rnt.Rnt` facade, CLI `--json` envelope.
- **Stage 1 — Frozen Sync V2 (`docs/sync.md`):** OS-locked one-way sync engine, 20 MiB tree cap,
  chunked staging, tracked-only cleanup, `/api/kernels` probe gating, and `files`/`check`/`reload`
  runtime activation policies.
- **Stage 2 — Auth, Lifecycle, Transport & Logging (`docs/auth.md`):** Unified atomic
  `private_state.json`, bidirectional project-to-notebook bindings, separated 4-fact status model,
  single-snapshot `KaggleRPC` classifier + `GetCurrentUser`, explicit Chromium auth + OWASP redaction,
  and live Kaggle validation (`kumarshutosh`, `notebook8e4972390b`).
- **Stage 3 — Kernel Wire Protocol & Execution Bridge (`docs/kernel.md`):** Generation-isolated
  WebSocket reader + `ws.abort()` teardown, monotonic waits, outside-lock cursor callbacks,
  dual `4 MiB`/`40 MiB` retention caps, explicit `BootstrapError`, ordered scalar/`display_data`
  rendering, `codeop` REPL, and live-qualified REST `interrupt` / `restart` with `header.session`
  process verification.
- **Stage 4 — Control Plane, Models, Registry, Facade & Headless CLI (`docs/cli.md`, `docs/sdk.md`):**
  Strict ID/envelope parsing and `SessionList.is_complete`, availability-classified 27-endpoint
  registry, single retry authority (`KaggleRPC`), shared `_target.py` project/run resolution for
  bound stopped & active notebooks, atomic locked data-source mutations preserving pins and live
  `isInternetEnabled`, read-only `session show`, live-verified `SearchDatasets` (`search` key), and
  restricted `diff`/`logs` reporting.
- **Stage 5 — Artifact Retrieval, Output Inspection & Pull Budgets (`rnt/artifacts/`, `docs/cli.md`):**
  Conflict protection, qualified out-of-band proxy HTTP `/api/contents` & streaming `/files/` (`30 MiB`, busy-cell verified), isolated `_RNT_PULL_V2` WS fallback (`25 MiB`, no tar/leaked globals), and paginated `output ls` vs `--live` (`kumarshutosh`, `notebook8e4972390b`).
- **Stage 6 — Frozen CLI JSON Contract, Serialization Hardening & Packaging (`docs/cli.md`, `rnt/cli/_io.py`):**
  Uniform `schema_version: 1` JSON envelope (`command` + `command_path`), parser-aware `--json` placement, JSON `--version` / `--help` / pre-parse errors, deterministic `status` precedence (`local > conflict > auth > remote > missing > not_connected`), strict `jsonable()` nested `to_public_dict()` projection & secret stripping, cross-OS/interpreter CI matrix (Python 3.9–3.12 + minimum dependency floor), and decoupled IDE extension contract.

See `audit/` and `docs/` for architecture specs and `rnt/kaggle/registry.py` for the canonical
endpoint registry. Verify locally with `python -B -m pytest -v -rs -p no:cacheprovider`,
`python -B -m tools.qualify_loopback`, and `python -B -m tools.smoke_local_kernel`.

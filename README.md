# rnt — Remote Notebook Toolkit for Kaggle (`0.4.0b1` / `v0.4.0` Beta)

[![Offline Test & Packaging Matrix](https://github.com/AshutoshKumar1007/remote-notebook-toolkit/actions/workflows/ci.yml/badge.svg)](https://github.com/AshutoshKumar1007/remote-notebook-toolkit/actions/workflows/ci.yml)
[![Python >=3.9](https://img.shields.io/badge/python-%3E%3D3.9-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A standalone, local-first Python **SDK and CLI toolkit** for developing ML/research projects locally while executing remotely against Kaggle interactive kernels.

> [!NOTE]
> `rnt` (`v0.4.0`) ships as an independent standalone CLI & SDK toolkit exposing a frozen `--json` contract (`schema_version: 1`). Editor UI extensions are maintained separately and must target the frozen `v0.4.0` `--json` schema cleanly (older pre-`v0.4.0` extension prototypes are incompatible).

## Core Principles

- **Local files remain authoritative:** Source code stays cleanly in your local project tree (tracked/versioned by your own VCS). Sync (`rnt/sync/`) is verified, one-way, OS-locked, and never executes user code on reconnect.
- **Persistent project-to-notebook binding:** Each local project directory binds explicitly to one Kaggle notebook (`canonical_root <-> (account_id, notebook_id)`). Multiple projects (`cv/`, `nlp/`) stay strictly isolated and never steal routes or cancel each other's containers.
- **Zero-code reconnect:** `rnt up` and `rnt connect` default to `bootstrap=False` so reattaching after an editor restart never disturbs loaded datasets, preprocessing cells, or in-memory models. Explicit setup uses `rnt up --setup` or `rnt restart`.
- **Separated status & fail-closed transport:** Local credentials, HTTP web readiness (`GetCurrentUser`), proxy kernel reachability (`/api/kernels`), and setup state are reported independently. Capability tokens (`proxy_url`, `JWE`, `XSRF-TOKEN`, cookies) are redacted across logs, exceptions, `repr()`, `asdict()`, and default CLI output (`rnt url` returns metadata unless `--reveal` is passed deliberately).

## Installation

```bash
pip install .               # core SDK + CLI from local clone (sync, exec, pull, headless control plane)
pip install -e .            # or editable install for local development
pip install -e ".[browser]" # optional: explicit browser sign-in (`rnt auth login`)
playwright install chromium # one-time browser binary if using [browser]
```

## Quickstart Workflow

```bash
# 1. Authenticate explicitly once in a visible browser window
rnt auth login

# 2. Initialize your local project and bind to an existing Kaggle notebook
cd my-project
rnt init
# First bind returns exit 3 if the notebook is currently inactive on Kaggle; start it in Kaggle Web first
rnt up --notebook-url https://www.kaggle.com/code/<owner>/<slug>

# 3. Attach with the VS Code Compatible proxy URL (after starting session in Kaggle UI)
rnt connect --url-stdin

# 4. Daily local-first dev loop (subsequent reconnects run zero setup code)
rnt up                                  # reconnect passively to your project's active session
rnt sync --dry-run                      # preview files under the 20 MiB source tree cap
rnt exec --sync "print(1 + 1)"          # publish, verify runtime, execute once (or `--call pkg.mod:fn`)
rnt status                              # non-interrupting status (local, web, target, setup)
rnt output ls --live                    # list live /kaggle/working artifacts (out-of-band HTTP)
rnt pull "*.pt" --dry-run               # preview artifact plan, budgets, and conflicts
rnt pull "*.csv"                        # verified pull (HTTP proxy streaming or framed WS fallback)
rnt disconnect                          # close local socket (keeps remote kernel running)
rnt down                                # explicitly terminate this project's bound container
```

## Architecture

| Subsystem | Package | Responsibility |
|---|---|---|
| **Auth & Lifecycle** | `rnt/auth/` | Private atomic state (`private_state.json`), Windows/POSIX permission checks, `rnt auth` browser flow, bidirectional project binding, zero-code reconnect |
| **Control Plane** | `rnt/kaggle/` | `KaggleRPC` sole retry authority (`8 MiB` response cap), classifier matrix, verified `ControlPlane` RPCs, `_target.py` & `_sources.py`, strict models & availability registry |
| **Sync Engine (V2)** | `rnt/sync/` | Verified one-way replication under 20 MiB cap, chunked staging, tracked-only cleanup, `/api/kernels` out-of-band gate, `files`\|`check`\|`reload` runtime policies |
| **Data Plane & Artifacts** | `rnt/kernel/`, `rnt/artifacts/` | Single-reader Jupyter WS demux, qualified proxy HTTP artifact streaming (`30 MiB`), isolated framed WS pulls (`_RNT_PULL_V2`), atomic destination writer |
| **Logging & Public CLI/SDK** | `rnt/logging.py`, `rnt/client.py`, `rnt/cli/` | Secret-redacting CLI stderr logging (`NullHandler` in SDK), `Rnt` facade, uniform `--json` CLI envelope |

## Documentation

- [`docs/README.md`](docs/README.md) — Documentation index
- [`docs/auth.md`](docs/auth.md) — Stage 2 Auth, Private State, Project Binding, Classifier & Logging specification
- [`docs/sync.md`](docs/sync.md) — Frozen Sync V2 specification
- [`docs/cli.md`](docs/cli.md) — CLI command & `--json` envelope reference
- [`docs/sdk.md`](docs/sdk.md) — Python SDK facade (`rnt.Rnt`) and exception taxonomy (`rnt.errors`)
- [`docs/architecture.md`](docs/architecture.md) — Overall three-plane toolkit architecture

## Private State & Security

- User credentials, verified account identity, project bindings, and proxy routes live in `~/.config/rnt/private_state.json` alongside sibling `.private_state.lock` under atomic temp-file replacement (`0700`/`0600` on POSIX; private user + `SYSTEM`/`Administrators` protected DACLs verified on Windows). Symlinks and reparse points are rejected.
- `auth.json` and `session.json` from older versions are never silently promoted into active project state; run `rnt auth login` cleanly (or `rnt auth logout` to wipe both active and legacy stores).
- `scratch/` (live traffic captures) and `.rnt/` (per-project sync journal/state) are gitignored. Never commit credentials or capability URLs.
- **Automated container start gate:** Automated provisioning (`rnt up --start`) performs capacity preflight and currently directs manual session startup in Kaggle Web until live end-to-end start/identity/proxy correlation is validated on an authorized test notebook.

## License

MIT License — see [LICENSE](LICENSE) (`Copyright (c) 2026 Ashutosh Kumar`).

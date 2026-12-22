# rnt docs

Documentation for the standalone `rnt` (`v0.4.0` Beta) SDK and CLI toolkit:

- `auth.md` — **Stage 2 architecture:** separated 4-fact auth/status model, atomic private state (`private_state.json`), bidirectional project binding, zero-code reconnect, `KaggleRPC` response classifier, explicit `rnt auth`, and OWASP logging/redaction
- `kernel.md` — **Stage 3 kernel bridge:** generation-isolated WebSocket demultiplexer, monotonic waits, callback cursor isolation, dual output budgets (`4 MiB`/`40 MiB`), live-qualified `interrupt`/`restart`, and CLI/REPL parity
- `sync.md` — **Frozen Sync V2:** scoped tree caps, chunked staging, tracked-only cleanup, `/api/kernels` readiness gate, `files`\|`check`\|`reload` runtime policies, and guarantees
- `architecture.md` — Overall toolkit planes, private state boundaries, SDK facade, and CLI architecture
- `sdk.md` — Python SDK API (`rnt.Rnt`, `rnt.connect`, `rnt.errors`, low-level `ControlPlane` & `InteractiveSession`)
- `cli.md` — Complete CLI command reference + uniform `--json` envelope and exit codes
- `automation.md` — Reverse-engineered Kaggle RPC design & invariants
- `datasource-schema.md` — `GetKernelSessionDataSources` -> `UpdateKernelSession` schema mapping
- `master.md` — Milestone tracker

The machine-readable endpoint registry lives in code:
`rnt/kaggle/registry.py` (`from rnt.kaggle import registry`).

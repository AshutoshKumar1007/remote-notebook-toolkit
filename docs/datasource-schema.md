# Kaggle data-source schema (GetKernelSessionDataSources → UpdateKernelSession)

Status: **verified** — field mappings taken from Kaggle Web's own client-side
serializer (`A(e)` / `R(e)` in `app.js`, extracted via Playwright) and live
Stage 4 session checks (`2026-12-22`). Implemented in
`rnt/kaggle/_sources.py` (`convert_one_source`, `decode_remote_sources`,
`plan_add_sources`, `plan_remove_source`) and `rnt/kaggle/control.py`.

`UpdateKernelSession` REPLACES the whole `dataSources[]` array (and resets an
omitted `isInternetEnabled` to `false` on Kaggle proto3), so `ControlPlane` must
read authoritative live `GetKernelSessionDataSources` + live `ListKernelSessions`
(`isInternetEnabled`) under an OS target lock before mutating, then read back to
confirm the update.

| Raw `sourceType` | → mutation `sourceType` | `sourceId` | extra |
|---|---|---|---|
| `DATASET` | `DATA_SOURCE_TYPE_DATASET_VERSION` | `databundleVersion.datasetVersionInfo.datasetVersionId` → `databundleVersion.legacyEntityId` → `databundle.databundleInfo.currentDatabundleVersionId` → `sourceId` | `datasetId` = `databundle.datasetInfo.datasetId` |
| `COMPETITION` | `DATA_SOURCE_TYPE_COMPETITION` | `databundle.competitionInfo.competitionId` → `sourceId` | — |
| `MODEL_INSTANCE_VERSION` | `DATA_SOURCE_TYPE_MODEL_INSTANCE_VERSION` | `databundle.modelInstanceInfo.modelInstanceId` → `sourceId` | `modelId` = `databundle.modelInstanceInfo.modelId` |
| `NOTEBOOK` / `NOTEBOOK_OUTPUT` / `UTILITY_SCRIPT` | `DATA_SOURCE_TYPE_KERNEL_VERSION` | `sourceId` | — |

Common to all: `mountSlug` = `mountSlug || slug` (mounted at
`/kaggle/input/{mountSlug}`); `isSourceIdPinned` = `bool(isPinned)`.

**Safety:** if an entry cannot be converted or the inventory is incomplete,
`decode_remote_sources` / `_live_sources_and_meta_for_session` raise `DataSourceSeedError`
fail-closed rather than submitting an `UpdateKernelSession` payload that would
silently drop attached inputs or competition/model sources.

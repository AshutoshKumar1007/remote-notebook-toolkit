"""ControlPlane — headless operations over the Kaggle internal API.

Powers `rnt top`, `rnt ps`, `rnt down`, `rnt input`, `rnt keepalive`, quota in `rnt status`,
and the launcher's concurrency preflight. Shapes verified from live capture. Uses ResilientRPC
by default (httpx first, browser fallback for Cloudflare).

ID NOMENCLATURE:
    kernelSessionId == sessionId == kernelRunId == run_id   (the SESSION)
    kernelId                                                (the parent NOTEBOOK)
cancel/keepalive/update-session take the SESSION id; get_session/resolve take the NOTEBOOK id.
"""

from __future__ import annotations

import logging
from typing import Any

from rnt.kaggle.models import (
    DatasetHit,
    DatasetInfo,
    DockerImageInfo,
    KernelVersion,
    OutputFile,
    OutputListPage,
    QuotaStats,
    SearchPage,
    SessionList,
    UserProfile,
    _as_int,
    flatten_output_tree,
    parse_dataset_hits,
    parse_docker_images,
    parse_output_files,
    parse_output_page,
    parse_search_page,
    parse_versions,
)
from rnt.kaggle.rpc import AuthExpired, CloudflareChallenge, ProtocolError, RpcError
from rnt.kaggle.state import DataSourceStore
from rnt.kaggle.transport import ResilientRPC

logger = logging.getLogger(__name__)

_KS = "kernels.KernelsService"
_DS = "datasets.DatasetService"
_RV = "users.RecentlyViewedService"
_US = "users.UsersService"

# SearchDatasets sort options
DATASET_SORTS = ("RELEVANCE", "VOTES", "UPDATED", "CREATED", "HOTTEST")


from rnt.kaggle._sources import (
    DataSourceSeedError,
    SourceMutationOutcome,
    convert_one_source,
    decode_remote_sources,
    normalize_dataset_ref,
    plan_add_sources,
    plan_remove_source,
    source_identity,
    source_operation_lock,
)

# Verified accelerator enum strings.
ACCELERATORS = {
    "none": "ACCELERATOR_TYPE_NONE", "cpu": "ACCELERATOR_TYPE_NONE",
    "gpu": "NVIDIA_TESLA_T4", "t4": "NVIDIA_TESLA_T4", "gpu_t4": "NVIDIA_TESLA_T4",
    "t4_highmem": "NVIDIA_TESLA_T4_HIGHMEM", "p100": "NVIDIA_TESLA_P100",
    "a100": "NVIDIA_TESLA_A100", "h100": "NVIDIA_H100", "l4": "NVIDIA_L4",
    "tpu": "TPU_V3_8", "tpu_v2": "TPU_V2_8", "tpu_v3": "TPU_V3_8", "tpu_v5e": "TPU_V5E_8",
}
RUNNING = "RUNNING"
DEFAULT_ACCEL = "NVIDIA_TESLA_T4"


def competition_source(competition_id: int, mount_slug: str) -> dict:
    return {"sourceType": "DATA_SOURCE_TYPE_COMPETITION", "sourceId": competition_id,
            "mountSlug": mount_slug}


def kernel_output_source(kernel_version_id: int, mount_slug: str) -> dict:
    return {"sourceType": "DATA_SOURCE_TYPE_KERNEL_VERSION", "sourceId": kernel_version_id,
            "mountSlug": mount_slug}


def model_source(model_instance_id: int, model_id: int, mount_slug: str) -> dict:
    return {"sourceType": "DATA_SOURCE_TYPE_MODEL_INSTANCE_VERSION", "sourceId": model_instance_id,
            "modelId": model_id, "mountSlug": mount_slug}


def _first_list(raw: object) -> list:
    """Pull the data-source list out of a GetKernelSessionDataSources response."""
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        for key in ("dataSources", "sources", "items", "dataSourceList"):
            v = raw.get(key)
            if isinstance(v, list):
                return v
    return []


def _convert_one_source(it: dict) -> dict | None:
    return convert_one_source(it)


def transform_raw_sources(raw: object) -> tuple[list[dict], int]:
    """Validate envelope strictly and map GetKernelSessionDataSources entries.

    Raises DataSourceSeedError on malformed envelopes. Counts unsupported items in `unknown`.
    """
    if not isinstance(raw, dict):
        raise DataSourceSeedError("Unexpected GetKernelSessionDataSources response type.")
    if raw == {}:
        return [], 0
    arr = None
    for key in ("dataSources", "sources", "items", "dataSourceList"):
        if key in raw:
            val = raw[key]
            if val is None:
                arr = []
            elif isinstance(val, list):
                arr = val
            else:
                raise DataSourceSeedError(f"GetKernelSessionDataSources field {key!r} is not a list.")
            break
    if arr is None:
        raise DataSourceSeedError("Unrecognized GetKernelSessionDataSources envelope structure.")

    sources: list[dict] = []
    unknown = 0
    for it in arr:
        conv = convert_one_source(it)
        if conv is not None:
            sources.append(conv)
        else:
            unknown += 1
    return sources, unknown


class BulkCancellationError(RpcError):
    """Bulk session cancellation stopped or completed with partial failures."""

    def __init__(self, message: str, *, summary: dict[str, Any]) -> None:
        super().__init__("kernels.KernelsService/CancelKernelSession", 200, message, error_code="partial_failure")
        self.summary = summary


def build_draft_settings(
    existing: dict | None,
    accelerator: str | None = None,
    internet: bool | None = None,
    *,
    docker_image_version_id: int | None = None,
) -> dict:
    """Merge requested draft settings while preserving unrelated keys.

    An internet-only edit leaves accelerator/GPU/sourceType/language untouched cleanly.
    """
    settings = dict(existing or {})
    if accelerator is not None:
        if accelerator not in ACCELERATORS.values():
            raise ValueError(f"Unsupported Kaggle accelerator enum: {accelerator!r}")
        settings["accelerator"] = accelerator
        settings["isGpuEnabled"] = accelerator.startswith("NVIDIA")
        settings.setdefault("sourceType", "EDITOR_TYPE_NOTEBOOK")
        settings.setdefault("language", "LANGUAGE_PYTHON")
    if internet is not None:
        settings["isInternetEnabled"] = bool(internet)
    if docker_image_version_id is not None:
        settings["dockerImageVersionId"] = int(docker_image_version_id)
    return settings


class ControlPlane:
    """High-level client for Kaggle's management-plane RPCs."""

    def __init__(self, rpc=None, state: DataSourceStore | None = None) -> None:
        self.rpc = rpc or ResilientRPC()
        self.state = state or DataSourceStore()

    # ---- identity / quota / telemetry ----------------------------------
    def get_current_user(self) -> UserProfile:
        """Verify active web identity via `users.UsersService/GetCurrentUser`."""
        raw = self.rpc.call(
            f"{_US}/GetCurrentUser",
            {
                "includeGroups": False,
                "includeLogins": False,
                "includeVerificationStatus": False,
                "groupTypes": [],
            },
        )
        try:
            return UserProfile.from_api(raw)
        except ValueError as exc:
            raise ProtocolError(f"{_US}/GetCurrentUser", 200, str(exc)) from None

    def get_quota(self) -> QuotaStats:
        try:
            return QuotaStats.from_api(self.rpc.call(f"{_KS}/GetAcceleratorQuotaStatistics"))
        except ValueError as exc:
            raise ProtocolError(f"{_KS}/GetAcceleratorQuotaStatistics", 200, str(exc)) from None

    def list_sessions(self) -> SessionList:
        try:
            return SessionList.from_api(self.rpc.call(f"{_KS}/ListKernelSessions"))
        except ValueError as exc:
            raise ProtocolError(f"{_KS}/ListKernelSessions", 200, str(exc)) from None

    # ---- lookup / status -----------------------------------------------
    def resolve_kernel(self, username: str, slug: str) -> dict:
        return self.rpc.call(f"{_KS}/GetKernel", {"username": username, "slug": slug})

    def resolve_kernel_by_id(self, kernel_id: int) -> dict:
        """Read-only notebook metadata fetch via GetKernel (never creates drafts)."""
        return self.rpc.call(f"{_KS}/GetKernel", {"kernelId": int(kernel_id)})

    def get_session(self, kernel_id: int) -> dict:
        """Takes the NOTEBOOK id; calls GetOrCreateKernelSession (draft read/init)."""
        return self.rpc.call(f"{_KS}/GetOrCreateKernelSession", {"kernelId": kernel_id})

    def session_status_readonly(self, kernel_id: int) -> str:
        """Read-only active session check projected over ListKernelSessions (never mutates drafts)."""
        sl = self.list_sessions()
        if not sl.is_complete:
            return "unknown"
        matches = [s for s in sl.sessions if s.kernel_id == kernel_id]
        if matches:
            return "running"
        return "inactive"

    def session_status(self, kernel_id: int) -> str | None:
        return self.get_session(kernel_id).get("sessionStatus")

    def data_sources(self, kernel_id: int) -> dict:
        return self.rpc.call(f"{_KS}/GetKernelSessionDataSources",
                             {"kernelId": kernel_id, "includeOutputFiles": False,
                              "hierarchicalOutputFiles": False})

    # ---- termination (verified) ----------------------------------------
    def cancel_session(self, session_id: int) -> None:
        """CancelKernelSession → {}. Non-owned id → 403 PERMISSION_DENIED."""
        self.rpc.call(f"{_KS}/CancelKernelSession", {"kernelSessionId": session_id})

    def cancel_all(self) -> list[int]:
        sl = self.list_sessions()
        if not sl.is_complete:
            raise ProtocolError(f"{_KS}/ListKernelSessions", 200, "incomplete_session_inventory")
        targets = [s.run_id for s in sl.sessions if s.run_id is not None]
        if not targets:
            return []
        summary = self.cancel_sessions_checked(targets)
        if summary.get("auth_lost"):
            raise AuthExpired(f"{_KS}/CancelKernelSession", 401, "auth_required")
        if summary["failed"] or summary["unattempted"]:
            raise BulkCancellationError(
                f"Cancelled {len(summary['succeeded'])}/{len(targets)} session(s); partial failures occurred.",
                summary=summary,
            )
        return summary["succeeded"]

    def cancel_sessions_checked(self, session_ids: list[int]) -> dict[str, Any]:
        """Cancel a deduplicated list of verified run IDs, recording exact attempted vs unattempted."""
        from rnt.kaggle.rpc import OutcomeUnknownError, RateLimitError

        unique_ids: list[int] = []
        seen: set[int] = set()
        for raw_id in session_ids:
            sid = int(raw_id)
            if sid <= 0:
                raise ValueError(f"Session ID must be positive, got {raw_id!r}")
            if sid not in seen:
                seen.add(sid)
                unique_ids.append(sid)

        succeeded: list[int] = []
        failed: dict[int, str] = {}
        unattempted: list[int] = []
        auth_lost = False
        outcome_unknown = False

        for idx, sid in enumerate(unique_ids):
            try:
                self.cancel_session(sid)
                succeeded.append(sid)
            except (AuthExpired, CloudflareChallenge) as exc:
                failed[sid] = exc.error_code
                unattempted.extend(unique_ids[idx + 1:])
                auth_lost = True
                break
            except OutcomeUnknownError as exc:
                failed[sid] = exc.error_code
                unattempted.extend(unique_ids[idx + 1:])
                outcome_unknown = True
                break
            except RateLimitError as exc:
                failed[sid] = exc.error_code
                unattempted.extend(unique_ids[idx + 1:])
                break
            except RpcError as exc:
                failed[sid] = exc.error_code

        reconciled = None
        if succeeded:
            try:
                sl_after = self.list_sessions()
                if sl_after.is_complete:
                    still_active = {s.run_id for s in sl_after.sessions if s.run_id is not None}
                    reconciled = {
                        "confirmed": [sid for sid in succeeded if sid not in still_active],
                        "pending": [sid for sid in succeeded if sid in still_active],
                    }
            except Exception:
                reconciled = None

        return {
            "succeeded": succeeded,
            "failed": failed,
            "unattempted": unattempted,
            "auth_lost": auth_lost,
            "outcome_unknown": outcome_unknown,
            "reconciled": reconciled,
        }

    # ---- keep-alive (verified) -----------------------------------------
    def keepalive(self, session_id: int) -> None:
        """Reset the ~40–60 min idle timer. Conservative cadence only (fingerprint risk)."""
        self.rpc.call(f"{_KS}/UpdateKernelSessionKeepalive", {"kernelSessionId": session_id})

    # ---- inputs (authoritative remote baseline, fail-closed) -----------
    def resolve_dataset(self, url_or_slug: str) -> DatasetInfo:
        """owner/slug or verified Kaggle dataset URL -> DatasetInfo(dataset_id, version_id, mount_slug)."""
        url = normalize_dataset_ref(url_or_slug)
        try:
            return DatasetInfo.from_api(self.rpc.call(f"{_DS}/GetDatasetByUrl", {"url": url}))
        except ValueError as exc:
            raise ProtocolError(f"{_DS}/GetDatasetByUrl", 200, str(exc)) from None

    def set_datasources(self, session_id: int, sources: list[dict],
                        accelerator: str | None = None, internet: bool | None = None) -> None:
        """Low-level: REPLACE the data-source set on a RUNNING session.

        `accelerator` and `internet` default to None and are omitted at this low-level
        primitive unless supplied (note: Kaggle proto3 UpdateKernelSession treats an
        omitted `isInternetEnabled` as false, so `_mutate_sources_locked` preserves the
        live session's active `isInternetEnabled` value when `internet is None`).
        """
        payload: dict = {
            "kernelSessionId": session_id,
            "dataSources": sources,
        }
        if internet is not None:
            payload["isInternetEnabled"] = bool(internet)
        if accelerator is not None:
            payload["accelerator"] = accelerator
        self.rpc.call(f"{_KS}/UpdateKernelSession", payload)

    def _session_for_run(self, session_id: int) -> SessionInfo | None:
        """Return the matching active SessionInfo for *session_id* via complete inventory."""
        sid = _as_int(session_id)
        if sid is None or sid <= 0:
            return None
        sl = self.list_sessions()
        if not sl.is_complete:
            raise DataSourceSeedError(
                f"Cannot verify parent notebook for session {sid}: inventory incomplete ({sl.incomplete_reason or 'truncated'})."
            )
        matches = [s for s in sl.sessions if s.run_id is not None and s.run_id == sid]
        if len(matches) == 1:
            return matches[0]
        return None

    def _kernel_id_for_session(self, session_id: int) -> int | None:
        """Map an active session id (run_id) back to its parent notebook id via complete inventory."""
        sess = self._session_for_run(session_id)
        return sess.kernel_id if sess is not None else None

    def _live_sources_and_meta_for_session(self, session_id: int) -> tuple[int, list[dict], bool | None]:
        """Read authoritative remote sources plus live session `isInternetEnabled` flag."""
        sess = self._session_for_run(session_id)
        kernel_id = sess.kernel_id if sess is not None else None
        if kernel_id is None or sess is None:
            raise DataSourceSeedError(
                f"Session {session_id} is not mapped to an active bound notebook in inventory; "
                "refusing blind UpdateKernelSession that could wipe existing inputs."
            )
        raw = self.data_sources(kernel_id)
        sources = decode_remote_sources(raw)
        raw_internet = sess.raw.get("isInternetEnabled") if isinstance(sess.raw, dict) else None
        live_internet = raw_internet if isinstance(raw_internet, bool) else None
        return kernel_id, sources, live_internet

    def _live_sources_for_session(self, session_id: int) -> tuple[int, list[dict]]:
        """Read authoritative remote data sources cleanly; NEVER trusts stale local cache."""
        kernel_id, sources, _ = self._live_sources_and_meta_for_session(session_id)
        return kernel_id, sources

    def _record_observed_cache(self, session_id: int, sources: list[dict]) -> None:
        """Best-effort advisory update of DataSourceStore scoped to active auth state."""
        try:
            acct_key = None
            gen = None
            try:
                from rnt.auth._private_store import PrivateStateStore
                from rnt.auth.lifecycle import resolve_config_dir

                ps = PrivateStateStore(resolve_config_dir())
                acct = ps.get_verified_account()
                acct_key = str(acct.user_id) if acct is not None else None
                gen = ps.get_generation() if acct is not None else None
            except Exception:
                pass
            self.state.set(session_id, sources, account_key=acct_key, generation=gen)
        except Exception as exc:
            logger.warning("Non-fatal advisory cache write failed for session %s: %s", session_id, type(exc).__name__)

    def _mutate_sources_locked(
        self,
        session_id: int,
        *,
        add_sources: list[dict] | None = None,
        remove_slug: str | None = None,
        accelerator: str | None = None,
        internet: bool | None = None,
    ) -> SourceMutationOutcome:
        """Single authoritative read -> plan -> pre-write verify -> UpdateKernelSession -> read-back."""
        from pathlib import Path

        sid = _as_int(session_id)
        if sid is None or sid <= 0:
            raise ValueError(f"session_id must be a positive integer, got {session_id!r}")

        kernel_id, baseline1, _ = self._live_sources_and_meta_for_session(sid)
        added_slugs: list[str] = []
        removed_slugs: list[str] = []
        warnings_list: list[str] = []

        if add_sources is not None:
            planned, added_slugs = plan_add_sources(baseline1, add_sources)
        elif remove_slug is not None:
            planned, removed_slugs = plan_remove_source(baseline1, remove_slug)
        else:
            planned = list(baseline1)

        if [source_identity(s) for s in planned] == [source_identity(s) for s in baseline1]:
            return SourceMutationOutcome(
                run_id=sid,
                kernel_id=kernel_id,
                status="unchanged",
                sources=baseline1,
                warnings=warnings_list,
            )

        if remove_slug is not None and not planned:
            warnings_list.append("Removed last remaining data source (remote dataSources is now empty).")

        lock_dir = Path(getattr(self.state, "path", Path.home() / ".config" / "rnt" / "datasources.json")).parent
        with source_operation_lock(lock_dir, None, kernel_id):
            _, baseline2, live_internet2 = self._live_sources_and_meta_for_session(sid)
            if [source_identity(s) for s in baseline2] != [source_identity(s) for s in baseline1]:
                if add_sources is not None:
                    planned, added_slugs = plan_add_sources(baseline2, add_sources)
                elif remove_slug is not None:
                    planned, removed_slugs = plan_remove_source(baseline2, remove_slug)
                if [source_identity(s) for s in planned] == [source_identity(s) for s in baseline2]:
                    return SourceMutationOutcome(
                        run_id=sid,
                        kernel_id=kernel_id,
                        status="unchanged",
                        sources=baseline2,
                        warnings=warnings_list,
                    )

            effective_internet = internet if internet is not None else live_internet2
            try:
                self.set_datasources(sid, planned, accelerator=accelerator, internet=effective_internet)
            except OutcomeUnknownError:
                try:
                    self.state.clear(sid)
                except Exception:
                    pass
                raise

        status = "confirmed"
        final_sources = planned
        try:
            verified_raw = self.data_sources(kernel_id)
            verified = decode_remote_sources(verified_raw)
            final_sources = verified
            if {source_identity(s) for s in planned} != {source_identity(s) for s in verified}:
                status = "unverified"
                warnings_list.append("Post-write verification did not yet reflect exact planned set.")
        except Exception:
            status = "unverified"

        self._record_observed_cache(sid, final_sources)
        return SourceMutationOutcome(
            run_id=sid,
            kernel_id=kernel_id,
            status=status,
            sources=final_sources,
            added_slugs=added_slugs,
            removed_slugs=removed_slugs,
            warnings=warnings_list,
        )

    def _seed_data_sources_if_empty(self, session_id: int) -> list[dict]:
        """Authoritative remote read wrapper kept for compatibility; fails closed when unmapped."""
        _, sources = self._live_sources_for_session(session_id)
        return sources

    def list_sources(self, session_id: int) -> list[dict]:
        """Current live remote data sources for an active session (never serves stale local cache)."""
        _, sources = self._live_sources_for_session(session_id)
        self._record_observed_cache(session_id, sources)
        return sources

    def attach_datasets(
        self,
        session_id: int,
        urls_or_slugs: list[str] | tuple[str, ...],
        accelerator: str | None = None,
        internet: bool | None = None,
    ) -> tuple[list[DatasetInfo], SourceMutationOutcome]:
        """Resolve all dataset references first, then apply in a single UpdateKernelSession."""
        infos: list[DatasetInfo] = []
        to_add: list[dict] = []
        for ref in urls_or_slugs:
            info = self.resolve_dataset(ref)
            if not info.version_id or not info.dataset_id or not info.mount_slug:
                raise ValueError(f"could not resolve dataset: {ref}")
            infos.append(info)
            to_add.append(info.to_source())
        outcome = self._mutate_sources_locked(
            session_id,
            add_sources=to_add,
            accelerator=accelerator,
            internet=internet,
        )
        return infos, outcome

    def attach_dataset(self, session_id: int, url_or_slug: str,
                       accelerator: str | None = None, internet: bool | None = None) -> DatasetInfo:
        """Resolve slug -> ids -> safely attach against authoritative live sources."""
        infos, _ = self.attach_datasets(session_id, [url_or_slug], accelerator=accelerator, internet=internet)
        return infos[0]

    def detach_dataset(self, session_id: int, mount_slug: str,
                       accelerator: str | None = None, internet: bool | None = None) -> SourceMutationOutcome:
        """Remove an existing mounted source by exact slug (fails if absent; never wipes blindly)."""
        return self._mutate_sources_locked(
            session_id,
            remove_slug=mount_slug,
            accelerator=accelerator,
            internet=internet,
        )

    # ---- draft compute (pre-create, atomic merge) ----------------------
    def update_draft_settings(
        self,
        kernel_id: int,
        *,
        accelerator: str | None = None,
        internet: bool | None = None,
        docker_image_version_id: int | None = None,
        source_token: str | None = None,
    ) -> dict:
        """Read current draft sequence/settings once and submit one merged UpdateKernelDraft."""
        if accelerator is None and internet is None and docker_image_version_id is None:
            raise ValueError("Specify at least one draft setting to update.")
        sess = self.get_session(int(kernel_id))
        if not isinstance(sess, dict):
            raise ProtocolError(f"{_KS}/GetOrCreateKernelSession", 200, "invalid_draft_envelope")
        draft = sess.get("draft")
        if not isinstance(draft, dict) or draft.get("sequence") is None:
            raise ProtocolError(f"{_KS}/GetOrCreateKernelSession", 200, "missing_draft_sequence")
        seq = draft["sequence"]
        existing = ((draft.get("blob") or {}).get("settings"))
        if existing is None:
            existing = {}
        elif not isinstance(existing, dict):
            raise ProtocolError(f"{_KS}/GetOrCreateKernelSession", 200, "invalid_draft_settings")
        settings = build_draft_settings(
            existing,
            accelerator,
            internet,
            docker_image_version_id=docker_image_version_id,
        )
        payload: dict = {"kernelId": int(kernel_id), "sequence": seq, "settings": settings}
        if source_token is not None:
            payload["sourceToken"] = source_token
        return self.rpc.call(f"{_KS}/UpdateKernelDraft", payload)

    def set_draft_accelerator(self, kernel_id: int, accelerator: str, *,
                              internet: bool | None = None,
                              source_token: str | None = None) -> dict:
        """Set the accelerator (and optionally internet) on the notebook DRAFT atomically."""
        return self.update_draft_settings(
            kernel_id,
            accelerator=accelerator,
            internet=internet,
            source_token=source_token,
        )

    # ---- generic source attach (authoritative, non-destructive) ---------
    def attach_source(self, session_id: int, source: dict,
                      accelerator: str | None = None, internet: bool | None = None) -> list[dict]:
        """Add any validated dataSources[] element via the single authoritative pipeline."""
        conv = convert_one_source(source)
        if conv is None:
            raise DataSourceSeedError("Unsupported or incomplete source payload.")
        outcome = self._mutate_sources_locked(
            session_id,
            add_sources=[conv],
            accelerator=accelerator,
            internet=internet,
        )
        return outcome.sources

    def attach_competition(self, session_id: int, competition_id: int, mount_slug: str,
                           **kw) -> list[dict]:
        return self.attach_source(session_id, competition_source(competition_id, mount_slug), **kw)

    def attach_model(self, session_id: int, model_instance_id: int, model_id: int,
                     mount_slug: str, **kw) -> list[dict]:
        return self.attach_source(
            session_id, model_source(model_instance_id, model_id, mount_slug), **kw)

    def attach_kernel_output(self, session_id: int, kernel_version_id: int, mount_slug: str,
                             **kw) -> list[dict]:
        return self.attach_source(
            session_id, kernel_output_source(kernel_version_id, mount_slug), **kw)

    # ---- dataset catalog (search / suggest / recent) -------------------
    def search_datasets_page(
        self,
        query: str,
        *,
        page: int = 1,
        page_size: int = 20,
        sort_by: str = "RELEVANCE",
    ) -> SearchPage:
        """Fetch one validated server page from SearchDatasets using the live `search` key."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query must be a non-empty string.")
        if sort_by not in DATASET_SORTS:
            raise ValueError(f"Unsupported sort_by {sort_by!r}; choose one of {DATASET_SORTS}.")
        if not isinstance(page, int) or isinstance(page, bool) or page < 1:
            raise ValueError("page must be an integer >= 1.")
        if not isinstance(page_size, int) or isinstance(page_size, bool) or page_size < 0:
            raise ValueError("page_size must be a non-negative integer.")
        if page_size == 0:
            return SearchPage(items=[], page=page, total_results=None, has_more=False)
        raw = self.rpc.call(f"{_DS}/SearchDatasets", {
            "search": query.strip(),
            "page": page,
            "pageSize": min(page_size, 50),
            "sortBy": sort_by,
        })
        try:
            return parse_search_page(raw, page=page)
        except ValueError as exc:
            raise ProtocolError(f"{_DS}/SearchDatasets", 200, str(exc)) from None

    def search_datasets(self, query: str, *, page: int = 1, page_size: int = 20,
                        sort_by: str = "RELEVANCE") -> list[DatasetHit]:
        """SearchDatasets — catalog search capped cleanly at `page_size`."""
        page_obj = self.search_datasets_page(query, page=page, page_size=page_size, sort_by=sort_by)
        return page_obj.items[:page_size]

    def dataset_suggestions(self, query: str, *, limit: int = 5) -> list[DatasetHit]:
        """GetDatasetSuggestions — autocomplete as the user types.

        Kaggle's GetDatasetSuggestions endpoint returns HTTP 403 for standard user tokens
        (permission 'datasets.get' is denied). The official Kaggle Web application routes
        autocomplete through SearchDatasets with pageSize=5, which we use directly here.
        """
        return self.search_datasets(query, page_size=limit)

    def recently_viewed(self, user_id: int, *, item_count: int = 5,
                        returned_type: str = "VIEWED") -> list[dict]:
        """RecentlyViewedService/GetRecentlyViewedItems (captured)."""
        d = self.rpc.call(f"{_RV}/GetRecentlyViewedItems", {
            "userId": user_id, "itemCount": item_count, "returnedType": returned_type})
        return d.get("recentlyViewedItems", [])

    _COMMIT_ALLOWED_EXTRAS = frozenset({
        "scriptLanguageName",
        "editorType",
        "versionName",
        "versionType",
        "isLanguageTemplate",
    })

    # ---- versions & commits --------------------------------------------
    def commit(self, script_id: int, new_text: str, new_title: str, sequence: int, *,
               data_sources: list[dict] | None = None, compute: dict | None = None,
               **extra) -> dict:
        """CommitAndRun — 'Save & Run All' experimental cloud BATCH runner (allowlisted fields)."""
        if not isinstance(script_id, int) or isinstance(script_id, bool) or script_id <= 0:
            raise ValueError("script_id must be a positive integer.")
        if not isinstance(new_text, str) or not new_text:
            raise ValueError("new_text must be a non-empty script/notebook payload.")
        if not isinstance(new_title, str) or not new_title.strip():
            raise ValueError("new_title must be non-empty.")
        if not isinstance(sequence, int) or isinstance(sequence, bool) or sequence < 0:
            raise ValueError("sequence must be a non-negative integer.")
        unknown_keys = set(extra.keys()) - self._COMMIT_ALLOWED_EXTRAS
        if unknown_keys:
            raise ValueError(f"Unsupported CommitAndRun field(s): {sorted(unknown_keys)}")

        if compute is None:
            raise ValueError("Pass explicit compute configuration dict (e.g. {'accelerator': ..., 'internet': {'isEnabled': ...}}).")
        if not isinstance(compute, dict):
            raise ValueError("compute must be a mapping.")
        accel = compute.get("accelerator")
        if accel is not None and accel not in ACCELERATORS.values():
            raise ValueError(f"Unsupported commit compute accelerator: {accel!r}")

        payload: dict = {
            "scriptId": script_id,
            "newText": new_text,
            "newTitle": new_title,
            "sequence": sequence,
            "scriptLanguageName": extra.get("scriptLanguageName", "LANGUAGE_PYTHON"),
            "editorType": extra.get("editorType", "EDITOR_TYPE_NOTEBOOK"),
            "versionName": extra.get("versionName", "Version 1"),
            "versionType": extra.get("versionType", "BATCH"),
            "isLanguageTemplate": bool(extra.get("isLanguageTemplate", False)),
            "dataSources": list(data_sources or []),
            "compute": dict(compute),
        }
        return self.rpc.call(f"{_KS}/CommitAndRun", payload)

    def quick_save(self, session_id: int) -> dict:
        """CompleteQuickSession — 'Quick Save' frozen snapshot (no re-exec).
        Live/bundle shape takes only {kernelSessionId}."""
        return self.rpc.call(f"{_KS}/CompleteQuickSession", {"kernelSessionId": session_id})

    def list_versions(self, kernel_id: int) -> list[KernelVersion]:
        """ListKernelVersions — version history."""
        try:
            return parse_versions(self.rpc.call(f"{_KS}/ListKernelVersions", {"kernelId": kernel_id}))
        except ValueError as exc:
            raise ProtocolError(f"{_KS}/ListKernelVersions", 200, str(exc)) from None

    def compute_diff(self, kernel_id: int, version_number: int) -> dict:
        """ComputeKernelDiff — draft vs a previous version (UNVERIFIED shape)."""
        return self.rpc.call(f"{_KS}/ComputeKernelDiff",
                             {"kernelId": kernel_id, "versionNumber": version_number})

    def get_session_log(self, session_id: int) -> dict:
        """GetKernelSessionLog — batch run console logs (UNVERIFIED shape)."""
        return self.rpc.call(f"{_KS}/GetKernelSessionLog", {"kernelSessionId": session_id})

    # ---- outputs -------------------------------------------------------
    # NB: outputs are keyed by the SESSION id (kernelSessionId), NOT the
    # notebook id — passing kernelId returns HTTP 403 'kernelSessions.get
    # denied' (live-verified).
    def list_session_output_page(
        self,
        session_id: int,
        *,
        page_size: int = 50,
        page_token: str | None = None,
    ) -> OutputListPage:
        """Single page of ListKernelSessionOutput with continuation & malformed metadata."""
        payload: dict[str, Any] = {"kernelSessionId": session_id, "pageSize": page_size}
        if page_token:
            payload["pageToken"] = page_token
        try:
            return parse_output_page(self.rpc.call(f"{_KS}/ListKernelSessionOutput", payload))
        except ValueError as exc:
            raise ProtocolError(f"{_KS}/ListKernelSessionOutput", 200, str(exc)) from None

    def list_session_output_checked(
        self,
        session_id: int,
        *,
        page_size: int = 50,
        max_pages: int = 20,
    ) -> OutputListPage:
        """Paginate ListKernelSessionOutput boundedly, flagging incomplete/looping continuation."""
        all_files: list[OutputFile] = []
        seen_paths: set[str] = set()
        seen_tokens: set[str] = set()
        token: str | None = None
        last_total: int | None = None
        inc_reason: str | None = None

        for _ in range(max(1, max_pages)):
            page = self.list_session_output_page(session_id, page_size=page_size, page_token=token)
            if page.total_count is not None:
                last_total = page.total_count
            for f in page.files:
                if f.path:
                    if f.path in seen_paths:
                        inc_reason = inc_reason or "duplicate_output_entry"
                        continue
                    seen_paths.add(f.path)
                all_files.append(f)

            if page.incomplete_reason and not page.has_more:
                inc_reason = inc_reason or page.incomplete_reason
                break
            if not page.has_more or not page.next_page_token:
                if last_total is not None and last_total != len(all_files):
                    inc_reason = inc_reason or "total_count_mismatch"
                break
            if page.next_page_token in seen_tokens:
                inc_reason = "repeated_page_token"
                break
            seen_tokens.add(page.next_page_token)
            token = page.next_page_token
        else:
            inc_reason = "max_pages_exceeded"

        return OutputListPage(
            files=all_files,
            next_page_token=token if inc_reason else None,
            has_more=bool(inc_reason in ("continuation_pending", "max_pages_exceeded", "repeated_page_token")),
            total_count=last_total,
            complete=(inc_reason is None),
            incomplete_reason=inc_reason,
        )

    def list_session_output(self, session_id: int, *, page_size: int = 50) -> list[OutputFile]:
        """ListKernelSessionOutput — flat list of /kaggle/working files.
        Live: {kernelSessionId,pageSize} -> {items:[{fullPath,fileType}]}."""
        return self.list_session_output_page(session_id, page_size=page_size).files

    def list_output_tree(self, session_id: int) -> list[OutputFile]:
        """ListKernelSessionOutputFilesHierarchical — flattened nested tree.
        Live: {kernelSessionId} -> {directories:[...],files:[...]} at the root."""
        d = self.rpc.call(f"{_KS}/ListKernelSessionOutputFilesHierarchical",
                         {"kernelSessionId": session_id})
        if not isinstance(d, dict):
            raise ProtocolError(f"{_KS}/ListKernelSessionOutputFilesHierarchical", 200, "invalid_envelope")
        root = d.get("tree") or d.get("root") or d
        try:
            return flatten_output_tree(root)
        except ValueError as exc:
            raise ProtocolError(f"{_KS}/ListKernelSessionOutputFilesHierarchical", 200, str(exc)) from None

    # ---- settings / environment ----------------------------------------
    def set_persistence(self, kernel_id: int, *, files_and_variables: bool = True) -> dict:
        """UpdateKernelPersistence — toggle draft persistence.
        Live ground truth: {kernelId, enablePersistence: bool} -> {}."""
        return self.rpc.call(f"{_KS}/UpdateKernelPersistence",
                             {"kernelId": kernel_id, "enablePersistence": bool(files_and_variables)})

    def list_docker_images(self, kernel_id: int) -> list[DockerImageInfo]:
        """ListDockerImages — official CPU/GPU image pinning modes + creation dates."""
        try:
            return parse_docker_images(
                self.rpc.call(f"{_KS}/ListDockerImages", {"kernelId": kernel_id}))
        except ValueError as exc:
            raise ProtocolError(f"{_KS}/ListDockerImages", 200, str(exc)) from None

    def set_docker_image(self, kernel_id: int, docker_image_version_id: int) -> dict:
        """UpdateDockerImageVersion — pin a docker image version.

        Kaggle's standalone UpdateDockerImageVersion returns HTTP 403 (kernels.update denied)
        for user accounts. The active frontend bundles dockerImageVersionId inside
        UpdateKernelDraft, mutating the draft settings directly.
        """
        sess = self.get_session(kernel_id)
        draft = sess.get("draft", {}) or {}
        seq = draft.get("sequence")
        existing = (draft.get("blob", {}) or {}).get("settings", {}) or {}
        settings = dict(existing)
        settings["dockerImageVersionId"] = int(docker_image_version_id)
        payload: dict = {"kernelId": kernel_id, "sequence": seq, "settings": settings}
        return self.rpc.call(f"{_KS}/UpdateKernelDraft", payload)

    # ---- competition rules ---------------------------------------------
    def competitions_requiring_acceptance(self, *, kernel_id: int | None = None,
                                          session_id: int | None = None) -> list[dict]:
        """HasAcceptedKernelCompetitionRules — competitions on THIS notebook
        whose rules still need accepting.

        Live ground truth: the request target is the notebook/session, not an
        arbitrary competition id — {kernelId} or {kernelSessionId} (a bare
        competitionId returns HTTP 400 'target is required'). The response is
        {competitionsRequiringAcceptance: [...]}; empty/absent ⇒ all accepted.
        """
        if session_id is not None:
            target = {"kernelSessionId": session_id}
        elif kernel_id is not None:
            target = {"kernelId": kernel_id}
        else:
            raise ValueError("pass kernel_id or session_id")
        d = self.rpc.call(f"{_KS}/HasAcceptedKernelCompetitionRules", target)
        return d.get("competitionsRequiringAcceptance") or []

    def has_accepted_rules(self, *, kernel_id: int | None = None,
                           session_id: int | None = None) -> bool:
        """True if the notebook has no competition rules left to accept."""
        return not self.competitions_requiring_acceptance(
            kernel_id=kernel_id, session_id=session_id)

    def accept_rules(self, competition_id: int, *, kernel_id: int | None = None,
                     session_id: int | None = None) -> dict:
        """AcceptKernelCompetitionRules. Sends the competition id plus the
        notebook/session target when provided (shape UNVERIFIED — accept was
        not live-probed in the M2 audit; confirm before relying on it)."""
        payload: dict = {"competitionId": competition_id}
        if session_id is not None:
            payload["kernelSessionId"] = session_id
        elif kernel_id is not None:
            payload["kernelId"] = kernel_id
        return self.rpc.call(f"{_KS}/AcceptKernelCompetitionRules", payload)

    # ---- concurrency preflight -----------------------------------------
    def concurrency_preflight(self, target_kernel_id: int | None = None) -> dict:
        """For `rnt up`: active sessions + limits, split into own (target notebook) vs orphans."""
        sl = self.list_sessions()
        own = [s for s in sl.sessions if s.kernel_id == target_kernel_id] if target_kernel_id else []
        return {"sessions": sl.sessions, "limits": sl.limits, "own": own,
                "orphans": [s for s in sl.sessions if s not in own]}

    def close(self) -> None:
        self.rpc.close()

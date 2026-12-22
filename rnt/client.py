"""rnt — unified public SDK facade.

`Rnt` is the single entry point for programmatic use. It groups the Kaggle
control plane into coherent namespaces (``sessions``, ``inputs``, ``versions``,
``outputs``, ``compute``, ``rules``) that return typed models and never ask the
caller to hand-build Kaggle's internal JSON payloads, and it hands back the data
plane (``InteractiveSession``) via :meth:`Rnt.connect`.

    from rnt import Rnt

    with Rnt() as rnt:
        print(rnt.quota().gpu.remaining_h)
        for s in rnt.sessions.active():
            print(s.run_id, s.title)
        hits = rnt.inputs.search("titanic", limit=5)
        rnt.inputs.attach(run_id, "owner/slug")          # non-destructive
        rnt.compute.set_accelerator(kernel_id, "gpu")    # name, not enum string

        dev = rnt.connect(proxy_url)                      # data plane
        dev.sync(); dev.execute("print(1)"); dev.pull("*.csv")

The low-level escape hatch stays available as ``rnt.control`` (a
:class:`~rnt.kaggle.control.ControlPlane`) for anything the facade doesn't wrap.
Read-only calls are retried on transient transport faults; mutations never are.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Callable, TypeVar

from rnt.kaggle.control import ACCELERATORS, BulkCancellationError, ControlPlane
from rnt.kaggle.models import (
    DatasetHit,
    DatasetInfo,
    DockerImageInfo,
    KernelVersion,
    OutputFile,
    OutputListPage,
    QuotaStats,
    SearchPage,
    SessionInfo,
    SessionList,
    UserProfile,
)
from rnt.kaggle.rpc import (
    AuthExpired,
    CloudflareChallenge,
    ForbiddenError,
    OutcomeUnknownError,
    ProtocolError,
    RpcError,
)
from rnt.kaggle.transport import ResilientRPC

logger = logging.getLogger(__name__)

_T = TypeVar("_T")


def resolve_accelerator(name: str) -> str:
    """Map a friendly accelerator name ('gpu', 'p100', 'tpu_v3', 'cpu') to the
    Kaggle enum. Raises ValueError on an unknown name."""
    key = (name or "").lower()
    if key not in ACCELERATORS:
        raise ValueError(
            f"unknown accelerator {name!r}; choose one of {sorted(ACCELERATORS)}")
    return ACCELERATORS[key]


class Rnt:
    """Facade over the Kaggle control plane + data-plane factory."""

    def __init__(self, *, rpc=None, timeout: float = 30.0, retries: int | None = None,
                 control: ControlPlane | None = None) -> None:
        max_retries = 1
        if retries is not None:
            if not isinstance(retries, int) or isinstance(retries, bool) or retries < 0:
                raise ValueError("retries must be a non-negative int")
            warnings.warn(
                "Rnt(retries=...) is deprecated; KaggleRPC owns bounded safe-read retries.",
                DeprecationWarning,
                stacklevel=2,
            )
            max_retries = min(1, retries)
            if control is not None or rpc is not None:
                target_rpc = getattr(control, "rpc", rpc)
                inner_http = getattr(target_rpc, "http", target_rpc)
                if hasattr(inner_http, "_max_retries"):
                    inner_http._max_retries = max_retries
        self.control = control or ControlPlane(
            rpc=rpc or ResilientRPC(timeout=timeout, max_retries=max_retries)
        )
        self.sessions = _Sessions(self)
        self.inputs = _Inputs(self)
        self.versions = _Versions(self)
        self.outputs = _Outputs(self)
        self.compute = _Compute(self)
        self.rules = _Rules(self)

    # ── thin dispatch helper (KaggleRPC owns safe-read retries) ──
    def _safe(self, fn: Callable[[], _T]) -> _T:
        return fn()

    # ── top-level conveniences ───────────────────────────────
    def whoami(self) -> UserProfile:
        return self._safe(self.control.get_current_user)

    def auth_status(self, *, local_only: bool = False):
        """Report web authentication readiness cleanly without browser side effects."""
        from rnt.auth.lifecycle import check_web_auth

        return check_web_auth(local_only=local_only, rpc=self.control.rpc)

    def status(self, *, project_dir: Path | str | None = None, local_only: bool = False):
        """Return separated local, web, target, and setup status facts."""
        from rnt.auth.lifecycle import status_report

        return status_report(project_dir=project_dir, local_only=local_only, rpc=self.control.rpc)

    def bind_project(
        self,
        notebook_url: str,
        *,
        project_dir: Path | str | None = None,
        rebind: bool = False,
        accelerator: str | None = None,
    ):
        """Bind a project directory persistently to an existing Kaggle notebook."""
        from rnt.auth.lifecycle import bind_project_notebook

        return bind_project_notebook(
            project_dir=project_dir,
            notebook_url=notebook_url,
            rebind=rebind,
            accelerator=accelerator,
            rpc=self.control.rpc,
        )

    def quota(self) -> QuotaStats:
        return self._safe(self.control.get_quota)

    def kernel_id_for(self, run_id: int) -> int | None:
        """Resolve a session id (run_id) to its parent notebook id."""
        return self._safe(lambda: self.control._kernel_id_for_session(run_id))

    def resolve_kernel(self, username: str, slug: str) -> dict:
        return self._safe(lambda: self.control.resolve_kernel(username, slug))

    # ── data plane ───────────────────────────────────────────
    def connect(self, url: str, *, project_dir: Path | str | None = None,
                on_output: Callable[[str, str], None] | None = None,
                bootstrap: bool = False):
        """Attach to a running kernel's WebSocket and return an
        InteractiveSession for execute/sync/pull."""
        from rnt.session import InteractiveSession  # lazy: avoids WS deps for control-only use
        return InteractiveSession.connect(
            url, project_dir=project_dir, on_output=on_output, bootstrap=bootstrap)

    # ── lifecycle ────────────────────────────────────────────
    def close(self) -> None:
        self.control.close()

    def __enter__(self) -> "Rnt":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class _Namespace:
    def __init__(self, rnt: Rnt) -> None:
        self._rnt = rnt
        self._c = rnt.control


class _Sessions(_Namespace):
    def list(self) -> SessionList:
        return self._rnt._safe(self._c.list_sessions)

    def active(self) -> list[SessionInfo]:
        return self.list().sessions

    def limits(self):
        return self.list().limits

    def status(self, kernel_id: int) -> str:
        """Read-only active session status ('running', 'inactive', or 'unknown')."""
        return self._c.session_status_readonly(kernel_id)

    def get(self, kernel_id: int) -> dict:
        """Deprecated: calls GetOrCreateKernelSession (draft initialization/mutation risk)."""
        warnings.warn(
            "sessions.get() calls GetOrCreateKernelSession (a draft-mutating endpoint); prefer sessions.status() or resolve_kernel().",
            DeprecationWarning,
            stacklevel=2,
        )
        return self._c.get_session(kernel_id)

    def cancel(self, run_id: int) -> None:
        self._c.cancel_session(run_id)

    def cancel_all(self) -> list[int]:
        return self._c.cancel_all()

    def cancel_all_checked(self) -> dict:
        sl = self.list()
        if not sl.is_complete:
            raise ProtocolError(
                "kernels.KernelsService/ListKernelSessions",
                200,
                "incomplete_session_inventory",
            )
        targets = [s.run_id for s in sl.sessions if s.run_id is not None]
        if not targets:
            return {"succeeded": [], "failed": {}, "unattempted": [], "auth_lost": False, "outcome_unknown": False, "reconciled": None}
        return self._c.cancel_sessions_checked(targets)

    def keepalive(self, run_id: int) -> None:
        self._c.keepalive(run_id)


class _Inputs(_Namespace):
    def search_page(self, query: str, *, page: int = 1, page_size: int = 20,
                    sort: str = "RELEVANCE") -> SearchPage:
        return self._c.search_datasets_page(query, page=page, page_size=page_size, sort_by=sort)

    def search(self, query: str, *, limit: int = 20, page: int = 1,
               sort: str = "RELEVANCE") -> list[DatasetHit]:
        return self._c.search_datasets(query, page=page, page_size=limit, sort_by=sort)

    def search_all(self, query: str, *, max_results: int = 100,
                   page_size: int = 20, sort: str = "RELEVANCE") -> list[DatasetHit]:
        """Consume complete SearchDatasets pages via hasMore without skipping items."""
        if not isinstance(max_results, int) or isinstance(max_results, bool) or max_results < 0:
            raise ValueError("max_results must be a non-negative integer.")
        if max_results == 0:
            return []
        fetch_hint = max(page_size, 20)
        out: list[DatasetHit] = []
        seen_keys: set[tuple[str, object]] = set()
        page = 1
        max_pages = 50

        while len(out) < max_results and page <= max_pages:
            page_obj = self._c.search_datasets_page(
                query, page=page, page_size=fetch_hint, sort_by=sort
            )
            items = page_obj.items
            if not items:
                if page_obj.has_more:
                    raise ProtocolError("datasets.DatasetService/SearchDatasets", 200, "empty_page_with_has_more")
                break
            added_here = 0
            for hit in items:
                key: tuple[str, object] = (
                    ("id", hit.dataset_id)
                    if hit.dataset_id is not None
                    else ("ref", (hit.ref or f"{hit.owner}/{hit.title}").lower())
                )
                if key not in seen_keys:
                    seen_keys.add(key)
                    out.append(hit)
                    added_here += 1
                    if len(out) >= max_results:
                        break
            if added_here == 0 and page > 1:
                raise ProtocolError("datasets.DatasetService/SearchDatasets", 200, "repeated_search_page")
            if not page_obj.has_more or len(out) >= max_results:
                break
            page += 1
        return out[:max_results]

    def suggestions(self, query: str, limit: int = 5) -> list[DatasetHit]:
        return self._rnt._safe(lambda: self._c.dataset_suggestions(query, limit=limit))

    def recent(self, user_id: int, *, limit: int = 5, returned_type: str = "VIEWED") -> list[dict]:
        return self._rnt._safe(
            lambda: self._c.recently_viewed(user_id, item_count=limit, returned_type=returned_type))

    def resolve(self, url_or_slug: str) -> DatasetInfo:
        return self._rnt._safe(lambda: self._c.resolve_dataset(url_or_slug))

    def list(self, run_id: int) -> list[dict]:
        return self._rnt._safe(lambda: self._c.list_sources(run_id))

    def attach(self, run_id: int, url_or_slug: str, *,
               accelerator: str | None = None) -> DatasetInfo:
        accel = resolve_accelerator(accelerator) if accelerator else None
        return self._c.attach_dataset(run_id, url_or_slug, accelerator=accel)

    def attach_batch(self, run_id: int, url_or_slugs: list[str], *,
                     accelerator: str | None = None) -> tuple[list[DatasetInfo], object]:
        accel = resolve_accelerator(accelerator) if accelerator else None
        return self._c.attach_datasets(run_id, url_or_slugs, accelerator=accel)

    def attach_competition(self, run_id: int, competition_id: int, mount_slug: str,
                           *, accelerator: str | None = None) -> list[dict]:
        accel = resolve_accelerator(accelerator) if accelerator else None
        return self._c.attach_competition(run_id, competition_id, mount_slug, accelerator=accel)

    def attach_model(self, run_id: int, model_instance_id: int, model_id: int,
                     mount_slug: str, *, accelerator: str | None = None) -> list[dict]:
        accel = resolve_accelerator(accelerator) if accelerator else None
        return self._c.attach_model(run_id, model_instance_id, model_id, mount_slug,
                                    accelerator=accel)

    def attach_kernel_output(self, run_id: int, kernel_version_id: int, mount_slug: str,
                             *, accelerator: str | None = None) -> list[dict]:
        accel = resolve_accelerator(accelerator) if accelerator else None
        return self._c.attach_kernel_output(run_id, kernel_version_id, mount_slug,
                                            accelerator=accel)

    def detach(self, run_id: int, mount_slug: str) -> None:
        self._c.detach_dataset(run_id, mount_slug)


class _Versions(_Namespace):
    def list(self, kernel_id: int) -> list[KernelVersion]:
        return self._rnt._safe(lambda: self._c.list_versions(kernel_id))

    def quick_save(self, run_id: int) -> dict:
        return self._c.quick_save(run_id)

    def commit(self, script_id: int, new_text: str, new_title: str, sequence: int,
               **kw) -> dict:
        return self._c.commit(script_id, new_text, new_title, sequence, **kw)

    def diff(self, kernel_id: int, version_number: int) -> dict:
        return self._rnt._safe(lambda: self._c.compute_diff(kernel_id, version_number))

    def logs(self, run_id: int) -> dict:
        return self._rnt._safe(lambda: self._c.get_session_log(run_id))


class _Outputs(_Namespace):
    def list(self, run_id: int, *, page_size: int = 50) -> list[OutputFile]:
        return self._rnt._safe(lambda: self._c.list_session_output(run_id, page_size=page_size))

    def list_checked(self, run_id: int, *, page_size: int = 50, max_pages: int = 20) -> OutputListPage:
        return self._rnt._safe(lambda: self._c.list_session_output_checked(run_id, page_size=page_size, max_pages=max_pages))

    def tree(self, run_id: int) -> list[OutputFile]:
        return self._rnt._safe(lambda: self._c.list_output_tree(run_id))


class _Compute(_Namespace):
    def set_accelerator(self, kernel_id: int, accelerator: str, *,
                        internet: bool | None = None) -> dict:
        return self._c.set_draft_accelerator(
            kernel_id, resolve_accelerator(accelerator), internet=internet)

    def set_draft(self, kernel_id: int, *, accelerator: str | None = None,
                  internet: bool | None = None) -> dict:
        accel = resolve_accelerator(accelerator) if accelerator is not None else None
        return self._c.update_draft_settings(kernel_id, accelerator=accel, internet=internet)

    def docker_images(self, kernel_id: int) -> list[DockerImageInfo]:
        return self._rnt._safe(lambda: self._c.list_docker_images(kernel_id))

    def set_docker_image(self, kernel_id: int, docker_image_version_id: int) -> dict:
        return self._c.set_docker_image(kernel_id, docker_image_version_id)

    def set_persistence(self, kernel_id: int, enabled: bool = True) -> dict:
        return self._c.set_persistence(kernel_id, files_and_variables=enabled)


class _Rules(_Namespace):
    def pending(self, *, kernel_id: int | None = None,
                run_id: int | None = None) -> list[dict]:
        return self._rnt._safe(lambda: self._c.competitions_requiring_acceptance(
            kernel_id=kernel_id, session_id=run_id))

    def accepted(self, *, kernel_id: int | None = None, run_id: int | None = None) -> bool:
        return not self.pending(kernel_id=kernel_id, run_id=run_id)

    def accept(self, competition_id: int, *, kernel_id: int | None = None,
               run_id: int | None = None) -> dict:
        return self._c.accept_rules(competition_id, kernel_id=kernel_id, session_id=run_id)

"""ResilientRPC — explicit compatibility adapter forwarding directly to KaggleRPC.

Per Audit 06 / Plan 07 §4C, automatic hidden Playwright replay inside RPC calls is
retired: AuthExpired and CloudflareChallenge propagate directly to callers so
explicit ``rnt auth login`` refreshes browser verification intentionally without
tearing cookie generations or masking interactive blocks.
"""

from __future__ import annotations

from pathlib import Path

import httpx

from rnt.auth._private_store import WebAuthSnapshot
from rnt.auth.session_store import SessionStore
from rnt.kaggle.rpc import KaggleRPC


class ResilientRPC:
    """Thin compatibility facade over :class:`~rnt.kaggle.rpc.KaggleRPC`."""

    def __init__(
        self,
        store: SessionStore | None = None,
        profile_dir: Path | None = None,
        timeout: float = 30.0,
        *,
        max_retries: int = 1,
        snapshot: WebAuthSnapshot | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.store = store or SessionStore()
        self.profile_dir = profile_dir
        self.http = KaggleRPC(
            self.store,
            timeout=timeout,
            max_retries=max_retries,
            snapshot=snapshot,
            transport=transport,
        )

    def call(self, method: str, payload: dict | None = None) -> dict:
        return self.http.call(method, payload)

    def close(self) -> None:
        self.http.close()

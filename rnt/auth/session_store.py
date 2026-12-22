"""Headless web-session store backed by PrivateStateStore (`private_state.json`).

Design contract (Audit 06 / Plan 07 §4A–B):
  * Preserves scoped cookie attributes (domain, path, secure, httpOnly, expiry, sameSite)
    instead of flat name/value pairs so endpoint matching respects cookie scope and expiry.
  * Exposes immutable ``WebAuthSnapshot`` instances so a single HTTP operation never mixes
    cookies from generation A with an XSRF token from generation B.
  * Rejects implicit promotion of legacy ``auth.json`` (whose cookie scope was lost); an
    explicit ``rnt auth login`` validates and commits a fresh scoped snapshot under atomic
    lock and generation CAS.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from rnt.auth._private_store import (
    PrivateStateStore,
    ScopedCookie,
    StateStoreError,
    VerifiedAccount,
    WebAuthSnapshot,
    is_kaggle_cookie_domain,
)

logger = logging.getLogger(__name__)

_IMPORT_DEFAULT_CONFIG_DIR = Path.home() / ".config" / "rnt"
_CONFIG_DIR = _IMPORT_DEFAULT_CONFIG_DIR
_AUTH_FILE = _CONFIG_DIR / "auth.json"
_DEFAULT_RPC_URL = "https://www.kaggle.com/api/i/users.UsersService/GetCurrentUser"


def build_snapshot_from_playwright_context(
    context,
    user_agent: str,
    *,
    generation: str = "candidate",
) -> WebAuthSnapshot:
    """Harvest scoped Kaggle cookies + UA from Playwright WITHOUT persisting unverified data."""
    if not user_agent or not user_agent.strip():
        raise ValueError("Browser user agent could not be observed.")
    raw_cookies = context.cookies()
    scoped: list[ScopedCookie] = []
    for raw in raw_cookies:
        domain = str(raw.get("domain") or "")
        if not is_kaggle_cookie_domain(domain):
            continue
        name = str(raw.get("name") or "")
        value = str(raw.get("value") or "")
        if not name:
            continue
        expires_raw = raw.get("expires")
        expires = float(expires_raw) if isinstance(expires_raw, (int, float)) and expires_raw > 0 else None
        scoped.append(
            ScopedCookie(
                name=name,
                value=value,
                domain=domain.lower(),
                path=str(raw.get("path") or "/"),
                secure=bool(raw.get("secure", False)),
                http_only=bool(raw.get("httpOnly", False)),
                expires=expires,
                same_site=raw.get("sameSite") if isinstance(raw.get("sameSite"), str) else None,
            )
        )
    if not scoped:
        raise ValueError("No Kaggle cookies present in browser context.")
    snap = WebAuthSnapshot(
        generation=generation,
        cookies=tuple(scoped),
        user_agent=user_agent.strip(),
        harvested_at=time.time(),
    )
    # Fail fast on missing or ambiguous XSRF tokens before returning candidate.
    xsrf = snap.xsrf_for_url(_DEFAULT_RPC_URL)
    if not xsrf:
        raise ValueError("Missing XSRF-TOKEN cookie for Kaggle endpoint.")
    return snap


class SessionStore:
    """Compatibility facade delegating web credentials to PrivateStateStore."""

    def __init__(self, path: Path | None = None, *, config_dir: Path | None = None) -> None:
        from rnt.auth.credentials import default_config_dir

        if config_dir is not None:
            resolved_dir = Path(config_dir)
        elif path is not None:
            p = Path(path)
            resolved_dir = p if p.suffix == "" and p.name != "auth.json" else p.parent
        elif _CONFIG_DIR != _IMPORT_DEFAULT_CONFIG_DIR:
            resolved_dir = Path(_CONFIG_DIR)
        else:
            resolved_dir = default_config_dir()
        self.path = Path(path or (resolved_dir / "auth.json"))
        self.config_dir = resolved_dir
        self._state = PrivateStateStore(resolved_dir)

    def is_present(self) -> bool:
        try:
            snap = self._state.get_web_snapshot()
        except StateStoreError:
            return False
        except OSError:
            return False
        return snap is not None and bool(snap.xsrf_for_url(_DEFAULT_RPC_URL))

    def snapshot(self) -> WebAuthSnapshot | None:
        return self._state.get_web_snapshot()

    def generation(self) -> str:
        return self._state.get_generation()

    def account(self) -> VerifiedAccount | None:
        return self._state.get_verified_account()

    def save_verified_candidate(
        self,
        candidate: WebAuthSnapshot,
        account: VerifiedAccount,
        *,
        expected_generation: str | None = None,
        allow_account_switch: bool = False,
    ) -> dict[str, Any]:
        return self._state.commit_verified_login(
            snapshot=candidate,
            account=account,
            expected_generation=expected_generation,
            allow_account_switch=allow_account_switch,
        )

    def save_from_playwright_context(self, context, user_agent: str | None = None) -> WebAuthSnapshot:
        """Harvest an in-memory candidate (deprecated direct call does NOT persist unverified cookies)."""
        if not user_agent:
            raise ValueError("Explicit browser User-Agent is required.")
        return build_snapshot_from_playwright_context(context, user_agent)

    @property
    def xsrf_token(self) -> str | None:
        snap = self.snapshot()
        if snap is None:
            return None
        try:
            return snap.xsrf_for_url(_DEFAULT_RPC_URL)
        except ValueError:
            return None

    @property
    def user_agent(self) -> str | None:
        snap = self.snapshot()
        return snap.user_agent if snap else None

    def cookie_jar(self, url: str = _DEFAULT_RPC_URL) -> dict[str, str]:
        snap = self.snapshot()
        if snap is None:
            return {}
        return snap.cookies_for_url(url)

    def legacy_auth_present(self) -> bool:
        return self._state.legacy_status()["legacy_auth_present"]

    def clear(self, *, remove_legacy: bool = True) -> dict[str, Any]:
        state = self._state.clear_logout()
        legacy_removed = False
        if remove_legacy:
            for legacy_name in ("auth.json", "session.json"):
                lp = self.config_dir / legacy_name
                if lp.is_file():
                    try:
                        lp.unlink()
                        legacy_removed = True
                    except OSError:
                        pass
            if self.path.is_file() and self.path.parent != self.config_dir:
                try:
                    self.path.unlink()
                    legacy_removed = True
                except OSError:
                    pass
        return {
            "generation": state["generation"],
            "logged_out": True,
            "legacy_removed": legacy_removed,
        }

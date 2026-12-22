"""Credential storage and URL management.

Caches the VS Code Compatible URL (which carries run_id + JWE) for reconnection across CLI
invocations. Written 0600 — the proxy_url embeds the JWE bearer capability for the kernel.
"""

from __future__ import annotations

import hmac
import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from rnt.auth._private_store import PrivateStateStore

logger = logging.getLogger(__name__)

_IMPORT_DEFAULT_CONFIG_DIR = Path.home() / ".config" / "rnt"
_CONFIG_DIR = _IMPORT_DEFAULT_CONFIG_DIR
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_OPAQUE_JWE_RE = re.compile(r"^[A-Za-z0-9._~+/=-]{1,4096}$")


def default_config_dir() -> Path:
    """Resolve the user config directory at call time while honoring `_CONFIG_DIR` test patches."""
    if _CONFIG_DIR != _IMPORT_DEFAULT_CONFIG_DIR:
        return Path(_CONFIG_DIR)
    override = os.environ.get("RNT_CONFIG_DIR", "").strip()
    if override:
        return Path(override)
    return Path.home() / ".config" / "rnt"


def is_approved_proxy_host(hostname: str | None) -> bool:
    """Verify the Kaggle Jupyter proxy origin strictly (07 §4D)."""
    if not hostname:
        return False
    host = hostname.lower().rstrip(".")
    return host == "jupyter-proxy.kaggle.net" or host.endswith(".jupyter-proxy.kaggle.net")


@dataclass(init=False, repr=False)
class KaggleSession:
    """Parsed connection details from a VS Code Compatible proxy URL.

    ``proxy_url`` and ``jwe_token`` are intentionally stored outside public dataclass
    fields so ``repr()``, ``str()``, and ``dataclasses.asdict()`` cannot leak the bearer token.
    """

    host: str
    run_id: str

    def __init__(
        self,
        proxy_url: str,
        host: str,
        run_id: str,
        jwe_token: str,
    ) -> None:
        self.host = host
        self.run_id = run_id
        object.__setattr__(self, "_proxy_url", proxy_url)
        object.__setattr__(self, "_jwe_token", jwe_token)

    @property
    def proxy_url(self) -> str:
        return object.__getattribute__(self, "_proxy_url")

    @property
    def jwe_token(self) -> str:
        return object.__getattribute__(self, "_jwe_token")

    def __repr__(self) -> str:
        return f"KaggleSession(host={self.host!r}, run_id={self.run_id!r}, jwe_token='[REDACTED]')"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, KaggleSession):
            return NotImplemented
        return (
            self.host == other.host
            and self.run_id == other.run_id
            and hmac.compare_digest(self.proxy_url, other.proxy_url)
            and hmac.compare_digest(self.jwe_token, other.jwe_token)
        )

    def to_public_dict(self) -> dict[str, object]:
        return {
            "host": self.host,
            "run_id": self.run_id,
            "proxy_configured": bool(self.proxy_url),
        }

    def to_reveal_dict(self) -> dict[str, str]:
        return {
            "proxy_url": self.proxy_url,
            "host": self.host,
            "run_id": self.run_id,
        }

    @classmethod
    def from_url(cls, url: str) -> "KaggleSession":
        raw = url.strip().rstrip("/")
        if not raw:
            raise ValueError("Proxy URL cannot be empty.")
        if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw):
            raise ValueError("Proxy URL contains invalid control characters.")
        parsed = urlparse(raw)
        if parsed.scheme.lower() != "https" or not parsed.netloc:
            raise ValueError("Proxy URL must use https with an approved Kaggle proxy host.")
        if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
            raise ValueError("Proxy URL must not contain userinfo.")
        if parsed.query or parsed.fragment or parsed.params:
            raise ValueError("Proxy URL must not contain query parameters or fragments.")
        if parsed.port not in (None, 443):
            raise ValueError("Proxy URL uses an unapproved port.")
        if not is_approved_proxy_host(parsed.hostname):
            raise ValueError("Proxy URL host is not an approved Kaggle proxy domain.")

        # Exact normalized /k/{runId}/{opaque}/proxy path only (4 segments).
        if not parsed.path.startswith("/"):
            raise ValueError("Proxy URL path must start with /k/.")
        parts = parsed.path.strip("/").split("/")
        if len(parts) != 4 or parts[0] != "k" or parts[3] != "proxy":
            raise ValueError("Proxy URL path must match /k/<runId>/<token>/proxy.")
        run_id, jwe_token = parts[1], parts[2]
        if not _RUN_ID_RE.match(run_id) or not _OPAQUE_JWE_RE.match(jwe_token):
            raise ValueError("Proxy URL contains malformed run or capability segment.")

        host = (parsed.hostname or "").lower()
        normalized_url = f"https://{host}/k/{run_id}/{jwe_token}/proxy"
        return cls(proxy_url=normalized_url, host=host, run_id=run_id, jwe_token=jwe_token)


class CredentialStore:
    """Project-aware proxy route cache backed by PrivateStateStore (`private_state.json`).

    Routes are stored per canonical project root inside the user-owned private store.
    Legacy ``session.json`` files without trusted project correlation are never
    promoted automatically across projects.
    """

    def __init__(self, config_dir: Path | None = None) -> None:
        self.config_dir = Path(config_dir or default_config_dir())
        self._cred_file = self.config_dir / "session.json"
        self._state = PrivateStateStore(self.config_dir)

    def _scope_root(self, project_root: Path | None) -> Path:
        if project_root is not None:
            return Path(project_root)
        # Find nearest rnt.toml up from cwd; fallback to cwd so independent directories stay isolated.
        cur = Path.cwd().resolve()
        for candidate in (cur, *cur.parents):
            if (candidate / "rnt.toml").is_file():
                return candidate
        return cur

    def save_session(
        self,
        session: KaggleSession,
        *,
        project_root: Path | None = None,
        account_key: str | None = None,
        notebook_id: int | None = None,
        kernel_id: str | None = None,
        bound_mode: str = "manual_unbound",
        expected_generation: str | None = None,
    ) -> None:
        root = self._scope_root(project_root)
        # Preserve existing verified bound correlation when refreshing an active bound run_id.
        if account_key is None and notebook_id is None:
            existing = self._state.get_route(root, allow_unbound=False)
            if existing is not None and str(existing.run_id) == str(session.run_id):
                account_key = existing.account_key
                notebook_id = existing.notebook_id
                bound_mode = "bound"
        mode = "bound" if (account_key is not None and notebook_id is not None and bound_mode == "bound") else "manual_unbound"
        self._state.save_route(
            project_root=root,
            account_key=account_key,
            notebook_id=notebook_id,
            run_id=session.run_id,
            host=session.host,
            proxy_url=session.proxy_url,
            kernel_id=kernel_id,
            bound_mode=mode,
            expected_generation=expected_generation,
        )
        logger.debug("Route cached for run_id=%s", session.run_id)

    def load_session(
        self,
        *,
        project_root: Path | None = None,
        allow_unbound: bool = True,
        expected_account_key: str | None = None,
        expected_notebook_id: int | None = None,
    ) -> KaggleSession | None:
        root = self._scope_root(project_root)
        route = self._state.get_route(
            root,
            allow_unbound=allow_unbound,
            expected_account_key=expected_account_key,
            expected_notebook_id=expected_notebook_id,
        )
        if route is None:
            return None
        try:
            return KaggleSession.from_url(route.proxy_url)
        except ValueError as exc:
            logger.debug("Stored route rejected by validator: %s", exc)
            return None

    def load_route(
        self,
        *,
        project_root: Path | None = None,
        allow_unbound: bool = True,
        expected_account_key: str | None = None,
        expected_notebook_id: int | None = None,
    ):
        root = self._scope_root(project_root)
        return self._state.get_route(
            root,
            allow_unbound=allow_unbound,
            expected_account_key=expected_account_key,
            expected_notebook_id=expected_notebook_id,
        )

    def clear(self, *, project_root: Path | None = None, expected_run_id: str | None = None) -> bool:
        root = self._scope_root(project_root)
        removed = self._state.clear_route(root, expected_run_id=expected_run_id, include_unbound=True)
        if self._cred_file.is_file():
            try:
                self._cred_file.unlink()
            except OSError:
                pass
        return removed

    def import_legacy_session(self) -> KaggleSession | None:
        """Read legacy ``session.json`` ONLY when explicitly requested by migration."""
        if not self._cred_file.is_file():
            return None
        try:
            data = json.loads(self._cred_file.read_text(encoding="utf-8"))
            return KaggleSession.from_url(str(data["proxy_url"]))
        except (json.JSONDecodeError, KeyError, OSError, ValueError):
            return None

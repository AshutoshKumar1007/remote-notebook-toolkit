"""Explicit browser authentication (`rnt auth login`), logout, and URL validation.

Design contract (Audit 06 / Plan 07 §4B & §4D / Doc 08):
  * ``auth_login`` is the sole interactive Chromium flow. Never runs recursively, never
    launches inside an existing asyncio event loop, never routes to ``/code/new``, and
    always closes the persistent browser context in ``finally``.
  * Cookies and User-Agent are captured into an in-memory ``WebAuthSnapshot`` candidate,
    validated over the exact ``KaggleRPC`` HTTP path via ``GetCurrentUser``, and only
    then committed atomically against the starting generation (protecting concurrent logout
    and refusing silent account switches).
  * Persistent browser access is serialized by a sibling ``.browser.lock`` file without
    ever touching Chromium's internal SingletonLock files.
  * Automated notebook container provisioning (`--start` / ``Run All``) remains gated
    until live evidence validates identity, inventory, start, and proxy correlation.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import shutil
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator
from urllib.parse import urlparse

import httpx

from rnt.auth import credentials as _creds_mod
from rnt.auth._private_store import (
    GenerationConflictError,
    PrivateStateStore,
    VerifiedAccount,
    check_no_symlink_or_reparse,
    harden_private_path,
)
from rnt.auth.session_store import SessionStore, build_snapshot_from_playwright_context
from rnt.client import resolve_accelerator
from rnt.kaggle.control import RUNNING, ControlPlane
from rnt.kaggle.rpc import AuthExpired, CloudflareChallenge, KaggleRPC, ProtocolError
from rnt.logging import sanitize_text

logger = logging.getLogger(__name__)

DEFAULT_PROFILE = Path.home() / ".config" / "rnt" / "browser"
DEFAULT_LOGIN_URL = "https://www.kaggle.com/account/login"

_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_RESERVED_CODE_ROOTS = frozenset({
    "new",
    "account",
    "login",
    "signin",
    "competitions",
    "datasets",
    "models",
    "code",
    "docs",
    "api",
})

_TERMINAL_STATES = frozenset({
    "CANCEL_ACKNOWLEDGED",
    "STOPPED",
    "ERROR",
    "TIMEOUT",
    "KERNEL_RUN_OUT_OF_MEMORY",
    "KERNEL_RUN_OUT_OF_DISK",
    "OUT_OF_DISK",
    "KERNEL_RUN_CANCELLED",
    "KERNEL_RUN_KILLED",
})


class KernelProvisionError(Exception):
    """Error during browser auth, profile locking, or notebook provisioning."""

    def __init__(
        self,
        message: str,
        *,
        reason: str = "provision_failed",
        remediation: str | None = None,
    ) -> None:
        super().__init__(sanitize_text(message, max_len=280))
        self.reason = reason
        self.remediation = sanitize_text(remediation, max_len=240) if remediation else None


class AuthFlowError(KernelProvisionError):
    """Typed failure during explicit browser authentication or profile locking."""


class BrowserProfileBusyError(AuthFlowError):
    """Persistent browser profile is currently locked by another RNT process."""


@dataclass(frozen=True)
class NotebookRef:
    """Validated canonical Kaggle notebook reference."""

    owner: str
    slug: str
    canonical_url: str
    edit_url: str


def parse_notebook_url(url: str) -> NotebookRef:
    """Validate and normalize ``https://www.kaggle.com/code/<owner>/<slug>[/edit]``.

    Rejects synthetic ``/code/new`` / ``/code/new/edit`` routes, alternate hosts,
    userinfo, queries, fragments, and malformed segments without echoing untrusted input.
    """
    raw = (url or "").strip()
    if not raw:
        raise ValueError("Notebook URL cannot be empty.")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw):
        raise ValueError("Notebook URL contains invalid control characters.")

    parsed = urlparse(raw)
    host = (parsed.hostname or "").lower().rstrip(".")
    if parsed.scheme.lower() != "https" or host not in ("www.kaggle.com", "kaggle.com"):
        raise ValueError("Notebook URL must use https://www.kaggle.com/code/<owner>/<slug>.")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError("Notebook URL must not contain userinfo.")
    if parsed.port not in (None, 443):
        raise ValueError("Notebook URL uses an unsupported port.")
    if parsed.query or parsed.params or parsed.fragment:
        raise ValueError("Notebook URL must not contain query parameters or fragments.")

    parts = [p for p in parsed.path.strip("/").split("/") if p]
    if len(parts) not in (3, 4) or parts[0] != "code":
        raise ValueError("Notebook URL path must match /code/<owner>/<slug>.")
    if len(parts) == 4 and parts[3] != "edit":
        raise ValueError("Notebook URL path may only include an optional trailing /edit.")

    owner, slug = parts[1], parts[2]
    if owner.lower() in _RESERVED_CODE_ROOTS or slug.lower() in ("edit", "new"):
        raise ValueError("Synthetic or reserved notebook path is not a valid persistent notebook.")
    if not _SEGMENT_RE.match(owner) or not _SEGMENT_RE.match(slug):
        raise ValueError("Notebook owner or slug contains unsupported characters.")

    canonical = f"https://www.kaggle.com/code/{owner}/{slug}"
    return NotebookRef(owner=owner, slug=slug, canonical_url=canonical, edit_url=f"{canonical}/edit")


def is_terminal_status(status: str | None) -> bool:
    """True if a session status is a terminal/failure state."""
    return bool(status) and status in _TERMINAL_STATES


def _parse_kernel_ref(url: str) -> tuple[str, str] | None:
    try:
        ref = parse_notebook_url(url)
    except ValueError:
        return None
    return (ref.owner, ref.slug)


def _accel_enum(accelerator: str) -> str:
    """Strict accelerator resolution rejecting unknown names cleanly."""
    return resolve_accelerator(accelerator)


@contextmanager
def _browser_profile_lock(profile_dir: Path) -> Iterator[None]:
    """Acquire non-blocking exclusive lock via sibling `.browser.lock` without touching Chromium locks."""
    parent = profile_dir.parent
    created_parent = not parent.exists()
    parent.mkdir(parents=True, exist_ok=True)
    if created_parent:
        harden_private_path(parent, is_dir=True)
    check_no_symlink_or_reparse(parent)
    if profile_dir.exists():
        check_no_symlink_or_reparse(profile_dir)
    lock_path = parent / f".{profile_dir.name}.lock"
    check_no_symlink_or_reparse(lock_path)

    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    locked = False
    try:
        try:
            if sys.platform == "win32":
                import msvcrt

                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
        except OSError:
            raise BrowserProfileBusyError(
                "The RNT browser profile is already in use by another process.",
                reason="profile_busy",
                remediation="Close the other RNT browser window or wait for it to finish, then retry.",
            ) from None
        yield
    finally:
        if locked:
            try:
                if sys.platform == "win32":
                    import msvcrt

                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        try:
            os.close(fd)
        except OSError:
            pass


def _is_login_or_challenge_url(url: str) -> bool:
    parsed = urlparse(url or "")
    host = (parsed.hostname or "").lower()
    if host not in ("www.kaggle.com", "kaggle.com"):
        return True
    path = (parsed.path or "").lower()
    return path.startswith("/account/")


def auth_login(
    *,
    config_dir: Path | None = None,
    profile_dir: Path | None = None,
    timeout: float = 180.0,
    channel: str | None = None,
    progress: Callable[[str], None] | None = None,
    playwright_factory: Callable[[], Any] | None = None,
    http_transport: httpx.BaseTransport | None = None,
) -> VerifiedAccount:
    """Explicit interactive browser sign-in flow (`rnt auth login`).

    Launches visible Chromium once, waits for Kaggle sign-in completion within one
    monotonic deadline, builds an in-memory ``WebAuthSnapshot``, verifies account
    identity over ``KaggleRPC`` (`GetCurrentUser`), and commits only if the starting
    generation has not changed concurrently.
    """

    def log(msg: str) -> None:
        logger.debug("%s", sanitize_text(msg, max_len=200))
        if progress:
            progress(sanitize_text(msg, max_len=200))

    try:
        asyncio.get_running_loop()
        in_loop = True
    except RuntimeError:
        in_loop = False
    if in_loop:
        raise AuthFlowError(
            "Cannot launch interactive browser login from inside a running asyncio event loop.",
            reason="event_loop_running",
            remediation="Run `rnt auth login` directly in a terminal outside the event loop.",
        )

    if playwright_factory is None:
        try:
            from playwright.sync_api import sync_playwright as playwright_factory
        except ImportError as exc:
            raise AuthFlowError(
                "Playwright is required for interactive login.",
                reason="missing_playwright",
                remediation=(
                    'Run `python -m pip install "playwright>=1.40.0"` in the RNT environment, '
                    "then `python -m playwright install chromium`."
                ),
            ) from exc

    cfg_dir = Path(config_dir or _creds_mod.default_config_dir())
    prof = Path(profile_dir or (cfg_dir / "browser")).resolve(strict=False)
    created_cfg = not cfg_dir.exists()
    cfg_dir.mkdir(parents=True, exist_ok=True)
    if created_cfg:
        harden_private_path(cfg_dir, is_dir=True)
    store = SessionStore(config_dir=cfg_dir)
    starting_gen = store.generation()

    with _browser_profile_lock(prof):
        created_prof = not prof.exists()
        prof.mkdir(parents=True, exist_ok=True)
        if created_prof:
            harden_private_path(prof, is_dir=True)
        deadline = time.monotonic() + max(5.0, float(timeout))
        log("Opening browser for Kaggle authentication...")

        candidate = None
        ua = ""
        try:
            with playwright_factory() as p:
                launch_kwargs: dict[str, Any] = {
                    "user_data_dir": str(prof),
                    "headless": False,
                    "viewport": {"width": 1280, "height": 900},
                }
                if channel:
                    launch_kwargs["channel"] = channel
                try:
                    ctx = p.chromium.launch_persistent_context(**launch_kwargs)
                except Exception as exc:
                    raise AuthFlowError(
                        f"Failed to launch Chromium browser ({type(exc).__name__}).",
                        reason="browser_launch_failed",
                        remediation="Run `playwright install chromium` and ensure no external browser locks the RNT profile.",
                    ) from None

                close_error: Exception | None = None
                try:
                    page = ctx.pages[0] if ctx.pages else ctx.new_page()
                    page.goto(DEFAULT_LOGIN_URL, wait_until="domcontentloaded", timeout=45000)
                    log("Complete Kaggle sign-in in the browser window...")

                    while True:
                        if time.monotonic() >= deadline:
                            raise AuthFlowError(
                                "Timed out waiting for interactive Kaggle sign-in.",
                                reason="login_timeout",
                                remediation="Re-run `rnt auth login` and finish sign-in before timeout.",
                            )
                        try:
                            if page.is_closed():
                                raise AuthFlowError(
                                    "Browser window closed before sign-in completed.",
                                    reason="login_cancelled",
                                )
                            current_url = page.url or ""
                            title = (
                                str(page.title() or "").lower()
                                if callable(getattr(page, "title", None))
                                else ""
                            )
                            cf_pending = ("just a moment" in title) or ("attention required" in title)
                            if not cf_pending and not _is_login_or_challenge_url(current_url):
                                ua = str(page.evaluate("() => navigator.userAgent") or "")
                                try:
                                    candidate = build_snapshot_from_playwright_context(
                                        ctx,
                                        ua,
                                        generation=starting_gen,
                                    )
                                    break
                                except ValueError:
                                    pass
                        except AuthFlowError:
                            raise
                        except Exception as exc:
                            # Page reload/navigation race during login submit is transient while deadline remains.
                            if "Target" in type(exc).__name__ or "Closed" in type(exc).__name__:
                                raise AuthFlowError(
                                    "Browser page closed before sign-in completed.",
                                    reason="login_cancelled",
                                ) from None
                        time.sleep(0.4)
                finally:
                    try:
                        ctx.close()
                    except Exception as c_exc:
                        close_error = c_exc

                if candidate is None and close_error is not None:
                    raise AuthFlowError(
                        f"Browser cleanup failed ({type(close_error).__name__}).",
                        reason="browser_close_failed",
                    ) from None
                if close_error is not None:
                    logger.warning("Browser context close reported non-fatal error: %s", type(close_error).__name__)
        except AuthFlowError:
            raise
        except Exception as exc:
            raise AuthFlowError(
                f"Browser engine error ({type(exc).__name__}).",
                reason="browser_error",
            ) from None

    assert candidate is not None
    log("Verifying signed-in Kaggle identity via HTTP...")
    rpc = KaggleRPC(store=store, snapshot=candidate, transport=http_transport)
    cp = ControlPlane(rpc=rpc)
    try:
        profile = cp.get_current_user()
    except CloudflareChallenge as exc:
        raise AuthFlowError(
            "Cloudflare challenge prevented session verification.",
            reason="interaction_required",
            remediation="Re-run `rnt auth login` and wait until your Kaggle home page finishes loading.",
        ) from exc
    except (AuthExpired, ProtocolError) as exc:
        raise AuthFlowError(
            "Could not verify an authenticated Kaggle account from harvested cookies (guest or stale session).",
            reason="identity_unknown",
            remediation="Sign in fully inside the opened browser window and avoid guest pages.",
        ) from exc

    account = VerifiedAccount(
        user_id=profile.user_id,
        username=profile.username,
        display_name=profile.display_name,
        verified_at=time.time(),
    )
    try:
        store.save_verified_candidate(
            candidate,
            account,
            expected_generation=starting_gen,
            allow_account_switch=False,
        )
    except GenerationConflictError as exc:
        raise AuthFlowError(
            "Credentials were cleared or replaced concurrently during login; candidate discarded.",
            reason="generation_conflict",
            remediation="Re-run `rnt auth login` to start a clean login.",
        ) from exc

    logger.info("Authenticated as %s (id=%s).", account.username, account.user_id)
    return account


def auth_logout(
    *,
    config_dir: Path | None = None,
    profile_dir: Path | None = None,
    purge_profile: bool = False,
    yes: bool = False,
) -> dict[str, Any]:
    """Invalidate local web credentials and routes immediately; optionally purge RNT browser profile."""
    if purge_profile and not yes:
        raise ValueError("Purging the browser profile requires explicit `yes=True` confirmation.")

    cfg_dir = Path(config_dir or _creds_mod.default_config_dir())
    store = SessionStore(config_dir=cfg_dir)
    cleared = store.clear(remove_legacy=True)

    profile_purged = False
    profile_warning: str | None = None
    expected_prof = (cfg_dir / "browser").resolve(strict=False)
    prof = Path(profile_dir or expected_prof).resolve(strict=False)

    if purge_profile:
        if prof != expected_prof or prof.name != "browser":
            raise ValueError("Refusing to purge a directory that is not RNT's dedicated browser profile.")
        try:
            with _browser_profile_lock(prof):
                if prof.exists():
                    shutil.rmtree(prof)
                    profile_purged = True
        except BrowserProfileBusyError:
            profile_warning = "Browser profile is currently open elsewhere; local credentials cleared, profile retained."
        except OSError as exc:
            profile_warning = f"Local credentials cleared, but profile purge failed ({type(exc).__name__})."

    return {
        "logged_out": True,
        "generation": cleared["generation"],
        "legacy_removed": cleared["legacy_removed"],
        "profile_retained": not profile_purged,
        "profile_purged": profile_purged,
        "note": profile_warning
        or (
            "Local RNT credentials cleared. Browser session cookies (if retained) and server tokens "
            "are unaffected until signed out in Kaggle."
        ),
    }


def _wait_running(
    control: ControlPlane,
    kernel_id: int,
    timeout: int,
    log: Callable[[str], None],
    *,
    grace_seconds: float = 0.0,
) -> int | None:
    """Poll GetOrCreateKernelSession until RUNNING or terminal failure."""
    start_time = time.time()
    deadline = start_time + timeout
    last = None
    terminal_count = 0
    while time.time() < deadline:
        try:
            s = control.get_session(kernel_id)
        except Exception as exc:
            log(f"status poll error: {type(exc).__name__}")
            time.sleep(2)
            continue
        status = s.get("sessionStatus")
        if status != last:
            log(f"session status: {status}")
            last = status
        if status == RUNNING:
            return s.get("sessionId")

        if is_terminal_status(status):
            if grace_seconds <= 0:
                raise KernelProvisionError(
                    f"session entered terminal state {status!r} before RUNNING (kernel {kernel_id})",
                    reason="terminal_state",
                )
            if (time.time() - start_time) > grace_seconds:
                terminal_count += 1
                if terminal_count >= 3:
                    raise KernelProvisionError(
                        f"session entered terminal state {status!r} before RUNNING (kernel {kernel_id})",
                        reason="terminal_state",
                    )
        else:
            terminal_count = 0
        time.sleep(2)
    return None


def bootstrap_session(*args, **kwargs) -> str:
    """Contained legacy entrypoint: automated browser session creation is disabled until Step 6 live proof."""
    raise KernelProvisionError(
        "Automated browser provisioning is disabled until live Kaggle start/identity correlation is validated.",
        reason="provisioning_manual_only",
        remediation="Start the bound notebook manually in Kaggle Web, then run `rnt connect --url-stdin` (after `rnt auth login`).",
    )

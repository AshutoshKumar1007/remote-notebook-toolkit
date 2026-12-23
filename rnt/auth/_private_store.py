"""Single authoritative repository for private RNT state (`private_state.json`).

Design contract (Audit 06 / Plan 07 §4A / Doc 08):
  * One versioned private JSON document (``version: 2``) under the user config dir
    holds active web auth snapshots, opaque ``generation``, explicit ``logged_out``
    marker, verified ``account`` identity, bidirectional project-to-notebook bindings,
    and per-project proxy routes.
  * Reads inspect size bounds, schema version, symlinks/reparse points, POSIX mode or
    Windows DACL permissions, and parse errors distinctly; corrupt or newer records are
    never silently overwritten.
  * Mutations serialize through an OS-backed sibling file lock (``.private_state.lock``)
    across read-modify-replace ONLY — never across network calls, prompts, or browsers.
  * Writes use a private temporary file in the same directory, flush + ``os.fsync``, close,
    ``os.replace``, and parent directory sync where supported.
  * Credential/logout changes rotate ``generation`` so stale concurrent logins or route
    saves cannot resurrect cleared credentials or tear active web cookies vs XSRF.
"""

from __future__ import annotations

import copy
import hmac
import json
import logging
import os
import secrets
import stat
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator
from urllib.parse import unquote, urlparse

from rnt.logging import sanitize_text

logger = logging.getLogger(__name__)

STATE_VERSION = 2
STATE_FILENAME = "private_state.json"
LOCK_FILENAME = ".private_state.lock"
MAX_STATE_BYTES = 2 * 1024 * 1024
DEFAULT_LOCK_TIMEOUT = 5.0

_XSRF_COOKIE_NAMES = ("XSRF-TOKEN",)
_KAGGLE_DOMAIN_SUFFIX = "kaggle.com"


# ---------------------------------------------------------------------------
# Typed state errors
# ---------------------------------------------------------------------------

class StateStoreError(RuntimeError):
    """Base error for private state storage failures."""

    def __init__(self, reason: str, message: str, *, remediation: str | None = None) -> None:
        super().__init__(sanitize_text(message, max_len=280))
        self.reason = reason
        self.remediation = sanitize_text(remediation, max_len=240) if remediation else None


class StatePermissionError(PermissionError):
    """Private directory/file has overly broad permissions, wrong owner, or symlink/reparse point."""

    def __init__(self, reason: str, message: str, *, remediation: str | None = None) -> None:
        super().__init__(sanitize_text(message, max_len=280))
        self.reason = reason
        self.remediation = sanitize_text(remediation, max_len=240) if remediation else None


class StateCorruptError(StateStoreError):
    """Private state file exists but cannot be parsed or fails schema validation."""

    def __init__(self, message: str) -> None:
        super().__init__(
            "state_corrupt",
            message,
            remediation="Inspect or remove the corrupt private_state.json file and re-run `rnt auth login`.",
        )


class StateVersionError(StateStoreError):
    """Private state file was written by an incompatible newer version of RNT."""

    def __init__(self, version: Any) -> None:
        super().__init__(
            "unsupported_state_version",
            f"Unsupported private state version {version!r}; upgrade RNT before modifying state.",
            remediation="Upgrade the `rnt` package to a compatible version.",
        )


class StateLockTimeoutError(TimeoutError):
    """Timed out waiting for the private state file lock."""

    def __init__(self, message: str = "Timed out acquiring private state lock.") -> None:
        super().__init__(message)
        self.reason = "state_busy"


class GenerationConflictError(StateStoreError):
    """Concurrent state generation change invalidated this update before commit."""

    def __init__(self, message: str = "State changed concurrently; stale update discarded.") -> None:
        super().__init__("generation_conflict", message)


class BindingConflictError(StateStoreError):
    """Bidirectional project-to-notebook uniqueness or rebind check rejected this operation."""

    def __init__(self, message: str, *, remediation: str | None = None) -> None:
        super().__init__("binding_conflict", message, remediation=remediation)


# ---------------------------------------------------------------------------
# Immutable typed models used across transport, auth, and CLI/SDK
# ---------------------------------------------------------------------------

@dataclass(frozen=True, init=False, repr=False)
class ScopedCookie:
    """Single browser cookie retaining domain, path, transport flags, and expiry.

    ``value`` is stored outside dataclass fields so ``repr()``, ``str()``,
    and ``dataclasses.asdict()`` cannot expose cookie secrets.
    """

    name: str
    domain: str
    path: str = "/"
    secure: bool = True
    http_only: bool = False
    expires: float | None = None
    same_site: str | None = None

    def __init__(
        self,
        name: str,
        value: str,
        domain: str,
        path: str = "/",
        secure: bool = True,
        http_only: bool = False,
        expires: float | None = None,
        same_site: str | None = None,
    ) -> None:
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "_value", value)
        object.__setattr__(self, "domain", domain)
        object.__setattr__(self, "path", path)
        object.__setattr__(self, "secure", secure)
        object.__setattr__(self, "http_only", http_only)
        object.__setattr__(self, "expires", expires)
        object.__setattr__(self, "same_site", same_site)

    @property
    def value(self) -> str:
        return object.__getattribute__(self, "_value")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ScopedCookie):
            return NotImplemented
        return (
            self.name == other.name
            and hmac.compare_digest(self.value, other.value)
            and self.domain == other.domain
            and self.path == other.path
            and self.secure == other.secure
            and self.http_only == other.http_only
            and self.expires == other.expires
            and self.same_site == other.same_site
        )

    def __hash__(self) -> int:
        return hash((
            self.name,
            self.value,
            self.domain,
            self.path,
            self.secure,
            self.http_only,
            self.expires,
            self.same_site,
        ))

    def __repr__(self) -> str:
        return (
            f"ScopedCookie(name={self.name!r}, domain={self.domain!r}, "
            f"path={self.path!r}, secure={self.secure!r}, value='[REDACTED]')"
        )

    def to_storage_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "domain": self.domain,
            "path": self.path,
            "secure": self.secure,
            "httpOnly": self.http_only,
            "expires": self.expires,
            "sameSite": self.same_site,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ScopedCookie":
        if not isinstance(raw, dict):
            raise StateCorruptError("Malformed cookie entry in private state.")
        name = raw.get("name")
        value = raw.get("value")
        domain = raw.get("domain")
        if not isinstance(name, str) or not name or not isinstance(value, str):
            raise StateCorruptError("Cookie entry missing valid name/value.")
        if not isinstance(domain, str) or not domain:
            raise StateCorruptError("Cookie entry missing domain scope.")
        path = raw.get("path") or "/"
        if not isinstance(path, str):
            raise StateCorruptError("Cookie entry path must be a string.")
        expires_raw = raw.get("expires")
        expires: float | None
        if expires_raw is None or expires_raw == -1:
            expires = None
        elif isinstance(expires_raw, (int, float)) and not isinstance(expires_raw, bool):
            expires = float(expires_raw)
        else:
            raise StateCorruptError("Cookie expiry has invalid type.")
        return cls(
            name=name,
            value=value,
            domain=domain.lower(),
            path=path,
            secure=bool(raw.get("secure", False)),
            http_only=bool(raw.get("httpOnly", False)),
            expires=expires,
            same_site=raw.get("sameSite") if isinstance(raw.get("sameSite"), str) else None,
        )


@dataclass(frozen=True, init=False, repr=False)
class WebAuthSnapshot:
    """Immutable point-in-time snapshot for one HTTP client or validation candidate.

    ``explicit_xsrf`` stays outside dataclass fields and nested ``cookies`` redact
    ``value``, so ``dataclasses.asdict()`` leaks neither cookie nor XSRF secrets.
    """

    generation: str
    cookies: tuple[ScopedCookie, ...]
    user_agent: str
    harvested_at: float

    def __init__(
        self,
        generation: str,
        cookies: tuple[ScopedCookie, ...],
        user_agent: str,
        harvested_at: float,
        explicit_xsrf: str | None = None,
    ) -> None:
        object.__setattr__(self, "generation", generation)
        object.__setattr__(self, "cookies", tuple(cookies))
        object.__setattr__(self, "user_agent", user_agent)
        object.__setattr__(self, "harvested_at", harvested_at)
        object.__setattr__(self, "_explicit_xsrf", explicit_xsrf)

    @property
    def explicit_xsrf(self) -> str | None:
        return object.__getattribute__(self, "_explicit_xsrf")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, WebAuthSnapshot):
            return NotImplemented
        a_xsrf = self.explicit_xsrf
        b_xsrf = other.explicit_xsrf
        if isinstance(a_xsrf, str) and isinstance(b_xsrf, str):
            xsrf_eq = hmac.compare_digest(a_xsrf, b_xsrf)
        else:
            xsrf_eq = a_xsrf == b_xsrf
        return (
            self.generation == other.generation
            and self.cookies == other.cookies
            and self.user_agent == other.user_agent
            and self.harvested_at == other.harvested_at
            and xsrf_eq
        )

    def __hash__(self) -> int:
        return hash((self.generation, self.cookies, self.user_agent, self.harvested_at, self.explicit_xsrf))

    def __repr__(self) -> str:
        return (
            f"WebAuthSnapshot(generation={self.generation!r}, "
            f"cookies={len(self.cookies)}, harvested_at={self.harvested_at!r})"
        )

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "generation": self.generation,
            "cookie_count": len(self.cookies),
            "harvested_at": self.harvested_at,
        }

    def cookies_for_url(self, url: str, *, now: float | None = None) -> dict[str, str]:
        """Select cookies applicable to *url* respecting domain, path, secure, and expiry."""
        current = time.time() if now is None else now
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        scheme = parsed.scheme.lower()
        req_path = parsed.path or "/"
        if not host:
            return {}

        # Sort least-specific -> most-specific so more specific path/domain wins cleanly,
        # while catching duplicate conflicting XSRF-TOKEN cookies separately.
        matched: list[tuple[int, int, ScopedCookie]] = []
        for ck in self.cookies:
            if ck.expires is not None and ck.expires > 0 and ck.expires <= current:
                continue
            if ck.secure and scheme != "https":
                continue
            if not _domain_matches(host, ck.domain):
                continue
            if not _path_matches(req_path, ck.path):
                continue
            dom_len = len(ck.domain.lstrip("."))
            matched.append((len(ck.path), dom_len, ck))

        matched.sort(key=lambda item: (item[0], item[1]))
        jar: dict[str, str] = {}
        xsrf_candidates: dict[tuple[str, str], str] = {}
        for _, _, ck in matched:
            jar[ck.name] = ck.value
            if ck.name in _XSRF_COOKIE_NAMES:
                xsrf_candidates[(ck.domain, ck.path)] = ck.value

        decoded_xsrf = {unquote(v) for v in xsrf_candidates.values()}
        if len(decoded_xsrf) > 1:
            raise ValueError("Ambiguous conflicting XSRF-TOKEN cookies matched endpoint.")
        return jar

    def xsrf_for_url(self, url: str, *, now: float | None = None) -> str | None:
        jar = self.cookies_for_url(url, now=now)
        raw = jar.get("XSRF-TOKEN")
        if raw:
            return unquote(raw)
        return self.explicit_xsrf


@dataclass(frozen=True)
class VerifiedAccount:
    user_id: int
    username: str
    display_name: str
    verified_at: float

    @property
    def account_key(self) -> str:
        return str(self.user_id)

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "user_id": self.user_id,
            "username": self.username,
            "display_name": self.display_name,
            "verified_at": self.verified_at,
        }


@dataclass(frozen=True)
class ProjectBinding:
    project_root: str
    account_key: str
    notebook_id: int
    owner: str
    slug: str
    notebook_url: str
    preferred_accelerator: str | None
    binding_version: int
    created_at: float
    updated_at: float

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "project_root": self.project_root,
            "account_key": self.account_key,
            "notebook_id": self.notebook_id,
            "owner": self.owner,
            "slug": self.slug,
            "notebook_url": self.notebook_url,
            "preferred_accelerator": self.preferred_accelerator,
            "binding_version": self.binding_version,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True, repr=False)
class CachedRoute:
    project_root: str
    account_key: str | None
    notebook_id: int | None
    run_id: str
    host: str
    kernel_id: str | None
    cached_at: float
    bound_mode: str  # "bound" | "manual_unbound"

    def __init__(
        self,
        *,
        project_root: str,
        account_key: str | None,
        notebook_id: int | None,
        run_id: str,
        host: str,
        proxy_url: str,
        kernel_id: str | None = None,
        cached_at: float = 0.0,
        bound_mode: str = "bound",
    ) -> None:
        object.__setattr__(self, "project_root", project_root)
        object.__setattr__(self, "account_key", account_key)
        object.__setattr__(self, "notebook_id", notebook_id)
        object.__setattr__(self, "run_id", run_id)
        object.__setattr__(self, "host", host)
        object.__setattr__(self, "kernel_id", kernel_id)
        object.__setattr__(self, "cached_at", cached_at)
        object.__setattr__(self, "bound_mode", bound_mode)
        object.__setattr__(self, "_proxy_url", proxy_url)

    @property
    def proxy_url(self) -> str:
        return object.__getattribute__(self, "_proxy_url")

    def __repr__(self) -> str:
        return (
            f"CachedRoute(project_root={self.project_root!r}, run_id={self.run_id!r}, "
            f"host={self.host!r}, bound_mode={self.bound_mode!r}, proxy_url='[REDACTED]')"
        )

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "project_root": self.project_root,
            "account_key": self.account_key,
            "notebook_id": self.notebook_id,
            "run_id": self.run_id,
            "host": self.host,
            "kernel_id": self.kernel_id,
            "cached_at": self.cached_at,
            "bound_mode": self.bound_mode,
        }


# ---------------------------------------------------------------------------
# Path, cookie matching, symlink/reparse, and ACL utilities
# ---------------------------------------------------------------------------

def canonical_project_root(path: Path | str) -> str:
    """Resolve and canonicalize a project root consistently per OS."""
    resolved = Path(path).resolve(strict=False)
    text = str(resolved)
    if sys.platform == "win32":
        return os.path.normcase(text)
    return text


def _domain_matches(host: str, cookie_domain: str) -> bool:
    dom = cookie_domain.lower().lstrip(".")
    if not dom:
        return False
    if cookie_domain.startswith("."):
        return host == dom or host.endswith("." + dom)
    return host == dom


def _path_matches(request_path: str, cookie_path: str) -> bool:
    if not cookie_path or cookie_path == "/":
        return True
    if request_path == cookie_path:
        return True
    if request_path.startswith(cookie_path):
        return cookie_path.endswith("/") or request_path[len(cookie_path) :].startswith("/")
    return False


def is_kaggle_cookie_domain(domain: str | None) -> bool:
    if not domain:
        return False
    clean = domain.lower().lstrip(".")
    return clean == _KAGGLE_DOMAIN_SUFFIX or clean.endswith("." + _KAGGLE_DOMAIN_SUFFIX)


def _win32_apis():
    """Return initialized 64-bit-safe ctypes handles to advapi32/kernel32."""
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)

    kernel32.GetCurrentProcess.argtypes = []
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p
    kernel32.GetFileAttributesW.argtypes = [wintypes.LPCWSTR]
    kernel32.GetFileAttributesW.restype = wintypes.DWORD

    advapi32.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    advapi32.OpenProcessToken.restype = wintypes.BOOL
    advapi32.GetTokenInformation.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    advapi32.GetTokenInformation.restype = wintypes.BOOL
    advapi32.GetLengthSid.argtypes = [ctypes.c_void_p]
    advapi32.GetLengthSid.restype = wintypes.DWORD
    advapi32.ConvertSidToStringSidW.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.LPWSTR)]
    advapi32.ConvertSidToStringSidW.restype = wintypes.BOOL
    advapi32.GetNamedSecurityInfoW.argtypes = [
        wintypes.LPCWSTR,
        ctypes.c_int,
        wintypes.DWORD,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    advapi32.GetNamedSecurityInfoW.restype = wintypes.DWORD
    advapi32.SetNamedSecurityInfoW.argtypes = [
        wintypes.LPCWSTR,
        ctypes.c_int,
        wintypes.DWORD,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    advapi32.SetNamedSecurityInfoW.restype = wintypes.DWORD
    advapi32.GetAclInformation.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.c_int,
    ]
    advapi32.GetAclInformation.restype = wintypes.BOOL
    advapi32.GetAce.argtypes = [ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p)]
    advapi32.GetAce.restype = wintypes.BOOL
    advapi32.CreateWellKnownSid.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(wintypes.DWORD),
    ]
    advapi32.CreateWellKnownSid.restype = wintypes.BOOL
    advapi32.InitializeAcl.argtypes = [ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD]
    advapi32.InitializeAcl.restype = wintypes.BOOL
    advapi32.AddAccessAllowedAceEx.argtypes = [
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
    ]
    advapi32.AddAccessAllowedAceEx.restype = wintypes.BOOL
    return kernel32, advapi32


def check_no_symlink_or_reparse(path: Path) -> None:
    """Reject symlinks (all OS) and Windows junctions/reparse points (including dangling links)."""
    if not os.path.lexists(path):
        return
    if path.is_symlink():
        raise StatePermissionError(
            "symlink_rejected",
            f"Refusing symlinked private state path: {path.name}",
            remediation="Replace the symlink with a private directory owned by the current user.",
        )
    if sys.platform == "win32":
        FILE_ATTRIBUTE_REPARSE_POINT = 0x0400
        INVALID_FILE_ATTRIBUTES = 0xFFFFFFFF
        kernel32, _ = _win32_apis()
        attrs = kernel32.GetFileAttributesW(str(path))
        if attrs != INVALID_FILE_ATTRIBUTES and (attrs & FILE_ATTRIBUTE_REPARSE_POINT):
            raise StatePermissionError(
                "reparse_point_rejected",
                f"Refusing Windows reparse point for private state path: {path.name}",
                remediation="Use a standard local directory without junctions or reparse points.",
            )


def _win32_current_user_sid() -> tuple[str, bytes]:
    import ctypes
    from ctypes import wintypes

    kernel32, advapi32 = _win32_apis()
    TOKEN_QUERY = 0x0008
    TokenUser = 1

    class SID_AND_ATTRIBUTES(ctypes.Structure):
        _fields_ = [("Sid", ctypes.c_void_p), ("Attributes", wintypes.DWORD)]

    class TOKEN_USER(ctypes.Structure):
        _fields_ = [("User", SID_AND_ATTRIBUTES)]

    token = wintypes.HANDLE()
    if not advapi32.OpenProcessToken(kernel32.GetCurrentProcess(), TOKEN_QUERY, ctypes.byref(token)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        needed = wintypes.DWORD(0)
        advapi32.GetTokenInformation(token, TokenUser, None, 0, ctypes.byref(needed))
        buf = (ctypes.c_ubyte * needed.value)()
        if not advapi32.GetTokenInformation(token, TokenUser, buf, needed.value, ctypes.byref(needed)):
            raise ctypes.WinError(ctypes.get_last_error())
        tu = ctypes.cast(buf, ctypes.POINTER(TOKEN_USER)).contents
        sid_ptr = ctypes.c_void_p(tu.User.Sid)
        sid_len = advapi32.GetLengthSid(sid_ptr)
        sid_bytes = bytes((ctypes.c_ubyte * sid_len).from_address(sid_ptr.value))

        str_ptr = wintypes.LPWSTR()
        if not advapi32.ConvertSidToStringSidW(sid_ptr, ctypes.byref(str_ptr)):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            return str(str_ptr.value), sid_bytes
        finally:
            kernel32.LocalFree(ctypes.cast(str_ptr, ctypes.c_void_p))
    finally:
        kernel32.CloseHandle(token)


def verify_private_permissions(path: Path, *, is_dir: bool) -> None:
    """Validate private directory/file ACLs fail-closed on Windows and POSIX."""
    if not path.exists():
        return
    check_no_symlink_or_reparse(path)

    if sys.platform != "win32":
        st = os.lstat(path)
        mode = stat.S_IMODE(st.st_mode)
        uid = os.getuid() if hasattr(os, "getuid") else st.st_uid
        if st.st_uid != uid:
            raise StatePermissionError(
                "wrong_owner",
                f"Private state path {path.name!r} is owned by another user.",
                remediation="Use a config directory owned by the current OS account.",
            )
        if mode & 0o077:
            raise StatePermissionError(
                "broad_permissions",
                f"Private state {'directory' if is_dir else 'file'} {path.name!r} has insecure mode {oct(mode)}.",
                remediation=f"Restrict permissions cleanly (chmod {'700' if is_dir else '600'}).",
            )
        return

    import ctypes
    from ctypes import wintypes

    kernel32, advapi32 = _win32_apis()
    SE_FILE_OBJECT = 1
    DACL_SECURITY_INFORMATION = 0x00000004
    ACCESS_ALLOWED_ACE_TYPE = 0
    ACCESS_ALLOWED_OBJECT_ACE_TYPE = 5

    class ACL_SIZE_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("AceCount", wintypes.DWORD),
            ("AclBytesInUse", wintypes.DWORD),
            ("AclBytesFree", wintypes.DWORD),
        ]

    class ACE_HEADER(ctypes.Structure):
        _fields_ = [
            ("AceType", ctypes.c_ubyte),
            ("AceFlags", ctypes.c_ubyte),
            ("AceSize", wintypes.WORD),
        ]

    user_sid, _ = _win32_current_user_sid()
    allowed_sids = {
        user_sid,
        "S-1-5-18",      # NT AUTHORITY\SYSTEM
        "S-1-5-32-544",  # BUILTIN\Administrators
        "S-1-3-0",       # CREATOR OWNER
        "S-1-3-4",       # OWNER RIGHTS
    }

    p_dacl = ctypes.c_void_p()
    p_sd = ctypes.c_void_p()
    rc = advapi32.GetNamedSecurityInfoW(
        str(path),
        SE_FILE_OBJECT,
        DACL_SECURITY_INFORMATION,
        None,
        None,
        ctypes.byref(p_dacl),
        None,
        ctypes.byref(p_sd),
    )
    if rc != 0:
        raise StatePermissionError(
            "acl_unreadable",
            f"Unable to verify Windows ACL on {path.name!r} (WinError {rc}).",
            remediation="Ensure the current user can inspect private state directory ACLs.",
        )
    try:
        if not p_dacl.value:
            raise StatePermissionError(
                "null_dacl",
                f"Private state path {path.name!r} has an unprotected NULL DACL.",
                remediation="Grant access solely to the current user and built-in SYSTEM/Administrators.",
            )
        size_info = ACL_SIZE_INFORMATION()
        if not advapi32.GetAclInformation(
            p_dacl, ctypes.byref(size_info), ctypes.sizeof(size_info), 2
        ):
            raise StatePermissionError(
                "acl_unreadable",
                f"Unable to inspect Windows ACE entries on {path.name!r}.",
            )
        for idx in range(size_info.AceCount):
            p_ace = ctypes.c_void_p()
            if not advapi32.GetAce(p_dacl, idx, ctypes.byref(p_ace)):
                raise StatePermissionError(
                    "acl_unreadable",
                    f"Unable to read Windows ACE #{idx} on {path.name!r}.",
                )
            hdr = ACE_HEADER.from_address(p_ace.value)
            if hdr.AceType not in (ACCESS_ALLOWED_ACE_TYPE, ACCESS_ALLOWED_OBJECT_ACE_TYPE):
                continue
            if hdr.AceType == ACCESS_ALLOWED_OBJECT_ACE_TYPE:
                raise StatePermissionError(
                    "broad_acl",
                    f"Unsupported object allow ACE detected on private state path {path.name!r}.",
                    remediation="Restrict ACL to the current user, SYSTEM, and Administrators.",
                )
            sid_ptr = ctypes.c_void_p(p_ace.value + 8)
            str_ptr = wintypes.LPWSTR()
            if not advapi32.ConvertSidToStringSidW(sid_ptr, ctypes.byref(str_ptr)):
                raise StatePermissionError(
                    "acl_unreadable",
                    f"Unparseable trustee SID on private state path {path.name!r}.",
                )
            try:
                sid_str = str(str_ptr.value)
            finally:
                kernel32.LocalFree(ctypes.cast(str_ptr, ctypes.c_void_p))
            if sid_str not in allowed_sids:
                raise StatePermissionError(
                    "broad_acl",
                    f"Private state path {path.name!r} allows access to broader principal {sid_str}.",
                    remediation="Remove Users/Everyone/foreign ACEs from the RNT config directory and files.",
                )
    finally:
        if p_sd.value:
            kernel32.LocalFree(p_sd)


def harden_private_path(path: Path, *, is_dir: bool) -> None:
    """Apply user-private permissions to a newly created RNT directory or file."""
    if sys.platform != "win32":
        os.chmod(path, 0o700 if is_dir else 0o600)
        return

    import ctypes
    from ctypes import wintypes

    _, advapi32 = _win32_apis()
    SE_FILE_OBJECT = 1
    DACL_SECURITY_INFORMATION = 0x00000004
    PROTECTED_DACL_SECURITY_INFORMATION = 0x80000000
    ACL_REVISION = 2
    FILE_ALL_ACCESS = 0x001F01FF
    INHERIT_FLAGS = 0x03 if is_dir else 0x00

    _, user_sid_bytes = _win32_current_user_sid()
    user_buf = (ctypes.c_ubyte * len(user_sid_bytes))(*user_sid_bytes)

    def _well_known(well_known_type: int) -> Any:
        sz = wintypes.DWORD(68)
        buf = (ctypes.c_ubyte * sz.value)()
        if not advapi32.CreateWellKnownSid(well_known_type, None, buf, ctypes.byref(sz)):
            raise ctypes.WinError(ctypes.get_last_error())
        return buf

    sys_buf = _well_known(22)    # WinLocalSystemSid (S-1-5-18)
    admin_buf = _well_known(26)  # WinBuiltinAdministratorsSid (S-1-5-32-544)

    acl_size = 512
    acl_buf = (ctypes.c_ubyte * acl_size)()
    if not advapi32.InitializeAcl(acl_buf, acl_size, ACL_REVISION):
        raise ctypes.WinError(ctypes.get_last_error())
    for sid_buf in (user_buf, sys_buf, admin_buf):
        if not advapi32.AddAccessAllowedAceEx(
            acl_buf, ACL_REVISION, INHERIT_FLAGS, FILE_ALL_ACCESS, sid_buf
        ):
            raise ctypes.WinError(ctypes.get_last_error())

    rc = advapi32.SetNamedSecurityInfoW(
        str(path),
        SE_FILE_OBJECT,
        DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION,
        None,
        None,
        acl_buf,
        None,
    )
    if rc != 0:
        raise StatePermissionError(
            "acl_harden_failed",
            f"Unable to set private Windows DACL on {path.name!r} (WinError {rc}).",
        )


def atomic_write_private_text(path: Path, text: str) -> None:
    """Create private temporary file -> write -> flush+fsync -> os.replace atomically."""
    parent = path.parent
    parent_existed = parent.exists()
    parent.mkdir(parents=True, exist_ok=True)
    if not parent_existed:
        harden_private_path(parent, is_dir=True)
    check_no_symlink_or_reparse(parent)
    check_no_symlink_or_reparse(path)

    tmp_path = parent / f".{path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd: int | None = None
    try:
        fd = os.open(tmp_path, flags, 0o600)
        data = text.encode("utf-8")
        view = memoryview(data)
        written = 0
        while written < len(view):
            written += os.write(fd, view[written:])
        os.fsync(fd)
        os.close(fd)
        fd = None
        if sys.platform == "win32":
            harden_private_path(tmp_path, is_dir=False)
        else:
            os.chmod(tmp_path, 0o600)
        from rnt.sync.manifest import _replace_atomic
        _replace_atomic(tmp_path, path)
        if sys.platform != "win32" and hasattr(os, "O_RDONLY"):
            try:
                dir_fd = os.open(parent, os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
            except OSError:
                pass
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Private state repository
# ---------------------------------------------------------------------------

def _empty_state_dict() -> dict[str, Any]:
    return {
        "version": STATE_VERSION,
        "generation": secrets.token_hex(16),
        "state_revision": 0,
        "logged_out": False,
        "account": None,
        "web": None,
        "bindings": {},
        "routes": {},
        "unbound_routes": {},
        "legacy_migrated": {
            "auth_json_ignored": False,
            "session_json_ignored": False,
        },
    }


def _validate_state_dict(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise StateCorruptError("Private state root must be a JSON object.")
    version = raw.get("version")
    if version != STATE_VERSION:
        raise StateVersionError(version)
    gen = raw.get("generation")
    if not isinstance(gen, str) or not gen:
        raise StateCorruptError("Private state missing valid generation token.")
    rev = raw.get("state_revision")
    if not isinstance(rev, int) or isinstance(rev, bool) or rev < 0:
        raise StateCorruptError("Private state has invalid revision counter.")
    for dict_key in ("bindings", "routes", "unbound_routes", "legacy_migrated"):
        val = raw.get(dict_key)
        if val is None:
            raw[dict_key] = {}
        elif not isinstance(val, dict):
            raise StateCorruptError(f"Private state field {dict_key!r} must be an object.")
    return raw


class PrivateStateStore:
    """Authoritative transactional manager for private auth, bindings, and routes."""

    def __init__(self, config_dir: Path | None = None, *, lock_timeout: float = DEFAULT_LOCK_TIMEOUT) -> None:
        default_dir = Path.home() / ".config" / "rnt"
        self.config_dir = Path(config_dir or default_dir)
        self.state_file = self.config_dir / STATE_FILENAME
        self.lock_file = self.config_dir / LOCK_FILENAME
        self.lock_timeout = lock_timeout

    def _ensure_dir_safe(self, *, create: bool) -> None:
        if not self.config_dir.exists():
            if not create:
                return
            self.config_dir.mkdir(parents=True, exist_ok=True)
            harden_private_path(self.config_dir, is_dir=True)
        check_no_symlink_or_reparse(self.config_dir)
        # On POSIX pytest tmp_path often inherits 0o755 even when empty; verify directory permissions
        # strictly once RNT manages it or whenever ACL checks apply on Windows.
        if sys.platform == "win32" or self.state_file.exists():
            verify_private_permissions(self.config_dir, is_dir=True)

    @contextmanager
    def _locked(self, *, create: bool) -> Iterator[None]:
        self._ensure_dir_safe(create=create)
        if not self.config_dir.exists():
            yield
            return
        check_no_symlink_or_reparse(self.lock_file)
        fd = os.open(self.lock_file, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            deadline = time.monotonic() + self.lock_timeout
            while True:
                try:
                    if sys.platform == "win32":
                        import msvcrt

                        os.lseek(fd, 0, os.SEEK_SET)
                        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise StateLockTimeoutError()
                    time.sleep(0.02)
            yield
        finally:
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

    def _read_unlocked(self) -> tuple[dict[str, Any], bool]:
        """Load current state without locking; caller holds OS lock when mutating."""
        self._ensure_dir_safe(create=False)
        if not self.state_file.exists():
            return _empty_state_dict(), False
        verify_private_permissions(self.state_file, is_dir=False)
        size = self.state_file.stat().st_size
        if size > MAX_STATE_BYTES:
            raise StateCorruptError(f"Private state exceeds maximum size ({size} bytes).")
        try:
            text = self.state_file.read_text(encoding="utf-8")
            parsed = json.loads(text)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise StateCorruptError(f"Cannot parse private state: {type(exc).__name__}") from exc
        return _validate_state_dict(parsed), True

    def load_state(self) -> tuple[dict[str, Any], bool]:
        """Read once consistently and return `(state_dict, existed_on_disk)`."""
        with self._locked(create=False):
            return self._read_unlocked()

    def mutate(
        self,
        fn: Callable[[dict[str, Any]], Any],
        *,
        expected_generation: str | None = None,
    ) -> tuple[dict[str, Any], Any]:
        """Run an atomic read-modify-replace under the OS state lock."""
        with self._locked(create=True):
            state, existed = self._read_unlocked()
            if expected_generation is not None and existed:
                if state.get("generation") != expected_generation:
                    raise GenerationConflictError()
            working = copy.deepcopy(state)
            result = fn(working)
            working["state_revision"] = int(state.get("state_revision", 0)) + 1
            _validate_state_dict(working)
            atomic_write_private_text(
                self.state_file,
                json.dumps(working, indent=2, sort_keys=True),
            )
            return working, result

    # ---- structured accessors -----------------------------------------

    def get_generation(self) -> str:
        state, _ = self.load_state()
        return str(state["generation"])

    def get_web_snapshot(self) -> WebAuthSnapshot | None:
        state, existed = self.load_state()
        if not existed or state.get("logged_out"):
            return None
        web = state.get("web")
        if not isinstance(web, dict):
            return None
        raw_cookies = web.get("cookies")
        if not isinstance(raw_cookies, list) or not raw_cookies:
            return None
        cookies = tuple(ScopedCookie.from_dict(c) for c in raw_cookies)
        return WebAuthSnapshot(
            generation=str(state["generation"]),
            cookies=cookies,
            user_agent=str(web.get("user_agent") or ""),
            harvested_at=float(web.get("harvested_at") or 0.0),
            explicit_xsrf=web.get("xsrf_token") if isinstance(web.get("xsrf_token"), str) else None,
        )

    def get_verified_account(self) -> VerifiedAccount | None:
        state, existed = self.load_state()
        if not existed or state.get("logged_out"):
            return None
        acc = state.get("account")
        if not isinstance(acc, dict):
            return None
        try:
            return VerifiedAccount(
                user_id=int(acc["user_id"]),
                username=str(acc["username"]),
                display_name=str(acc.get("display_name") or acc["username"]),
                verified_at=float(acc.get("verified_at") or 0.0),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise StateCorruptError("Corrupt account record in private state.") from exc

    def commit_verified_login(
        self,
        *,
        snapshot: WebAuthSnapshot,
        account: VerifiedAccount,
        expected_generation: str | None = None,
        allow_account_switch: bool = False,
    ) -> dict[str, Any]:
        """Persist a verified login candidate atomically under generation CAS."""

        def _apply(state: dict[str, Any]) -> None:
            existing_acc = state.get("account")
            prev_uid: int | None = None
            if isinstance(existing_acc, dict):
                try:
                    prev_uid = int(existing_acc.get("user_id", -1))
                except (TypeError, ValueError):
                    prev_uid = None

            if (
                not allow_account_switch
                and not state.get("logged_out")
                and prev_uid is not None
                and prev_uid != account.user_id
            ):
                raise BindingConflictError(
                    f"Signed-in browser account ({account.username}) differs from current active account "
                    f"({existing_acc.get('username')}).",
                    remediation="Run `rnt auth logout` explicitly before switching Kaggle accounts.",
                )

            same_active_account = (
                not state.get("logged_out")
                and prev_uid is not None
                and prev_uid == account.user_id
            )
            if not same_active_account:
                # Account switches, post-logout re-logins, and initial logins revoke all prior
                # bound and manual proxy route capabilities so old handles cannot be reused.
                state["routes"] = {}
                state["unbound_routes"] = {}

            new_gen = secrets.token_hex(16)
            state["generation"] = new_gen
            state["logged_out"] = False
            state["account"] = account.to_public_dict()
            state["web"] = {
                "cookies": [c.to_storage_dict() for c in snapshot.cookies],
                "user_agent": snapshot.user_agent,
                "harvested_at": snapshot.harvested_at,
                "xsrf_token": snapshot.explicit_xsrf,
            }
            state["legacy_migrated"]["auth_json_ignored"] = True

        new_state, _ = self.mutate(_apply, expected_generation=expected_generation)
        return new_state

    def clear_logout(self) -> dict[str, Any]:
        """Clear web credentials and routes atomically while recording logged_out marker."""

        def _apply(state: dict[str, Any]) -> None:
            state["generation"] = secrets.token_hex(16)
            state["logged_out"] = True
            state["account"] = None
            state["web"] = None
            state["routes"] = {}
            state["unbound_routes"] = {}
            state["legacy_migrated"] = {
                "auth_json_ignored": True,
                "session_json_ignored": True,
            }

        new_state, _ = self.mutate(_apply)
        return new_state

    # ---- project bindings & routes ------------------------------------

    def get_binding(self, project_root: Path | str, *, account_key: str | None = None) -> ProjectBinding | None:
        state, existed = self.load_state()
        if not existed:
            return None
        canon = canonical_project_root(project_root)
        raw = state.get("bindings", {}).get(canon)
        if not isinstance(raw, dict):
            return None
        if account_key is not None and str(raw.get("account_key")) != str(account_key):
            return None
        return _binding_from_dict(canon, raw)

    def bind_project(
        self,
        *,
        project_root: Path | str,
        account_key: str,
        notebook_id: int,
        owner: str,
        slug: str,
        notebook_url: str,
        preferred_accelerator: str | None = None,
        rebind: bool = False,
        expected_generation: str | None = None,
    ) -> tuple[ProjectBinding, ProjectBinding | None]:
        """Bind *project_root* to (*account_key*, *notebook_id*) enforcing bidirectional uniqueness."""
        canon = canonical_project_root(project_root)
        now = time.time()

        def _apply(state: dict[str, Any]) -> tuple[ProjectBinding, ProjectBinding | None]:
            bindings: dict[str, dict[str, Any]] = state.setdefault("bindings", {})
            previous_raw = bindings.get(canon)
            previous = _binding_from_dict(canon, previous_raw) if isinstance(previous_raw, dict) else None

            if previous is not None:
                same_target = (
                    previous.account_key == str(account_key)
                    and previous.notebook_id == int(notebook_id)
                )
                if not same_target and not rebind:
                    raise BindingConflictError(
                        f"Project is already bound to {previous.owner}/{previous.slug} (notebook {previous.notebook_id}).",
                        remediation="Pass `--rebind` to change the bound notebook, or omit `--notebook-url`.",
                    )

            # Enforce reverse uniqueness: no OTHER project on the same account may own this notebook!
            for other_root, other_raw in bindings.items():
                if other_root == canon or not isinstance(other_raw, dict):
                    continue
                if str(other_raw.get("account_key")) != str(account_key):
                    continue
                same_nb_id = int(other_raw.get("notebook_id", -1)) == int(notebook_id)
                same_slug = (
                    str(other_raw.get("owner", "")).lower() == owner.lower()
                    and str(other_raw.get("slug", "")).lower() == slug.lower()
                )
                if same_nb_id or same_slug:
                    raise BindingConflictError(
                        f"Notebook {owner}/{slug} (id={notebook_id}) is already bound to another project ({other_root}).",
                        remediation="Unbind the other project first with `rnt up --unbind` before binding here.",
                    )

            next_ver = (previous.binding_version + 1) if previous else 1
            created_at = previous.created_at if previous else now
            record = {
                "account_key": str(account_key),
                "notebook_id": int(notebook_id),
                "owner": owner,
                "slug": slug,
                "notebook_url": notebook_url,
                "preferred_accelerator": preferred_accelerator,
                "binding_version": next_ver,
                "created_at": created_at,
                "updated_at": now,
            }
            bindings[canon] = record
            # Rebinding invalidates cached route for this project only (never kills old remote run).
            if previous is not None and previous.notebook_id != int(notebook_id):
                state.get("routes", {}).pop(canon, None)
            return _binding_from_dict(canon, record), previous

        _, result = self.mutate(_apply, expected_generation=expected_generation)
        return result

    def unbind_project(self, project_root: Path | str) -> ProjectBinding | None:
        canon = canonical_project_root(project_root)

        def _apply(state: dict[str, Any]) -> ProjectBinding | None:
            raw = state.get("bindings", {}).pop(canon, None)
            state.get("routes", {}).pop(canon, None)
            return _binding_from_dict(canon, raw) if isinstance(raw, dict) else None

        _, removed = self.mutate(_apply)
        return removed

    def save_route(
        self,
        *,
        project_root: Path | str,
        account_key: str | None,
        notebook_id: int | None,
        run_id: str,
        host: str,
        proxy_url: str,
        kernel_id: str | None = None,
        bound_mode: str = "bound",
        expected_generation: str | None = None,
    ) -> CachedRoute:
        canon = canonical_project_root(project_root)
        now = time.time()

        def _apply(state: dict[str, Any]) -> CachedRoute:
            if bound_mode == "bound" and state.get("logged_out"):
                raise GenerationConflictError("Session logged out before bound route could be saved.")
            # Verify no other project owns this same active run_id when account_key matches.
            if bound_mode == "bound" and account_key is not None:
                for other_root, other_route in state.get("routes", {}).items():
                    if other_root == canon or not isinstance(other_route, dict):
                        continue
                    if (
                        str(other_route.get("account_key")) == str(account_key)
                        and str(other_route.get("run_id")) == str(run_id)
                    ):
                        raise BindingConflictError(
                            f"Active run {run_id} is already associated with another project ({other_root})."
                        )
            bucket = "routes" if bound_mode == "bound" else "unbound_routes"
            if bound_mode == "bound":
                # Promote cleanly out of any prior unbound entry for this project root.
                state.get("unbound_routes", {}).pop(canon, None)
            target_map = state.setdefault(bucket, {})
            target_map[canon] = {
                "account_key": account_key,
                "notebook_id": notebook_id,
                "run_id": str(run_id),
                "host": host,
                "proxy_url": proxy_url,
                "kernel_id": kernel_id,
                "cached_at": now,
                "bound_mode": bound_mode,
            }
            return CachedRoute(
                project_root=canon,
                account_key=account_key,
                notebook_id=notebook_id,
                run_id=str(run_id),
                host=host,
                proxy_url=proxy_url,
                kernel_id=kernel_id,
                cached_at=now,
                bound_mode=bound_mode,
            )

        _, saved = self.mutate(_apply, expected_generation=expected_generation)
        return saved

    def get_route(
        self,
        project_root: Path | str,
        *,
        allow_unbound: bool = False,
        expected_account_key: str | None = None,
        expected_notebook_id: int | None = None,
    ) -> CachedRoute | None:
        state, existed = self.load_state()
        if not existed:
            return None
        canon = canonical_project_root(project_root)
        raw = state.get("routes", {}).get(canon)
        if isinstance(raw, dict):
            if expected_account_key is not None and raw.get("account_key") != expected_account_key:
                return None
            if expected_notebook_id is not None and raw.get("notebook_id") != expected_notebook_id:
                return None
            return _route_from_dict(canon, raw)
        if allow_unbound:
            raw_u = state.get("unbound_routes", {}).get(canon)
            if isinstance(raw_u, dict):
                if expected_account_key is not None and raw_u.get("account_key") is not None:
                    if str(raw_u.get("account_key")) != str(expected_account_key):
                        return None
                return _route_from_dict(canon, raw_u)
        return None

    def clear_route(
        self,
        project_root: Path | str,
        *,
        expected_run_id: str | None = None,
        include_unbound: bool = True,
    ) -> bool:
        canon = canonical_project_root(project_root)

        def _apply(state: dict[str, Any]) -> bool:
            removed = False
            routes = state.get("routes", {})
            cur = routes.get(canon)
            if isinstance(cur, dict):
                if expected_run_id is None or str(cur.get("run_id")) == str(expected_run_id):
                    routes.pop(canon, None)
                    removed = True
            if include_unbound:
                uroutes = state.get("unbound_routes", {})
                ucur = uroutes.get(canon)
                if isinstance(ucur, dict):
                    if expected_run_id is None or str(ucur.get("run_id")) == str(expected_run_id):
                        uroutes.pop(canon, None)
                        removed = True
            return removed

        _, did_remove = self.mutate(_apply)
        return bool(did_remove)

    def clear_routes_for_run(
        self,
        run_id: str | int,
        *,
        expected_account_key: str | None = None,
        expected_generation: str | None = None,
    ) -> int:
        """Atomically clear matching routes across bound/unbound buckets without touching bindings."""
        if not self.state_file.exists():
            return 0
        target_rid = str(run_id)

        def _apply(state: dict[str, Any]) -> int:
            removed = 0
            acct_obj = state.get("account")
            acct_id = (
                str(acct_obj.get("user_id"))
                if isinstance(acct_obj, dict) and acct_obj.get("user_id") is not None
                else None
            )
            if expected_account_key is not None and acct_id != str(expected_account_key):
                return 0
            for bucket_name in ("routes", "unbound_routes"):
                bucket = state.get(bucket_name)
                if not isinstance(bucket, dict):
                    continue
                for p_root, cur in list(bucket.items()):
                    if isinstance(cur, dict) and str(cur.get("run_id")) == target_rid:
                        cur_acct = cur.get("account_key")
                        if (
                            expected_account_key is not None
                            and cur_acct is not None
                            and str(cur_acct) != str(expected_account_key)
                        ):
                            continue
                        bucket.pop(p_root, None)
                        removed += 1
            return removed

        _, count = self.mutate(_apply, expected_generation=expected_generation)
        return int(count)

    def legacy_status(self) -> dict[str, bool]:
        state, existed = self.load_state()
        ignored = state.get("legacy_migrated", {}) if existed else {}
        auth_legacy = (self.config_dir / "auth.json").is_file() and not bool(ignored.get("auth_json_ignored"))
        sess_legacy = (self.config_dir / "session.json").is_file() and not bool(ignored.get("session_json_ignored"))
        return {
            "legacy_auth_present": auth_legacy,
            "legacy_session_present": sess_legacy,
        }


def _binding_from_dict(canon: str, raw: dict[str, Any]) -> ProjectBinding:
    try:
        return ProjectBinding(
            project_root=canon,
            account_key=str(raw["account_key"]),
            notebook_id=int(raw["notebook_id"]),
            owner=str(raw["owner"]),
            slug=str(raw["slug"]),
            notebook_url=str(raw["notebook_url"]),
            preferred_accelerator=raw.get("preferred_accelerator"),
            binding_version=int(raw.get("binding_version", 1)),
            created_at=float(raw.get("created_at", 0.0)),
            updated_at=float(raw.get("updated_at", 0.0)),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise StateCorruptError("Corrupt project binding in private state.") from exc


def _route_from_dict(canon: str, raw: dict[str, Any]) -> CachedRoute:
    try:
        return CachedRoute(
            project_root=canon,
            account_key=raw.get("account_key"),
            notebook_id=int(raw["notebook_id"]) if raw.get("notebook_id") is not None else None,
            run_id=str(raw["run_id"]),
            host=str(raw["host"]),
            proxy_url=str(raw["proxy_url"]),
            kernel_id=raw.get("kernel_id"),
            cached_at=float(raw.get("cached_at", 0.0)),
            bound_mode=str(raw.get("bound_mode") or "bound"),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise StateCorruptError("Corrupt route entry in private state.") from exc

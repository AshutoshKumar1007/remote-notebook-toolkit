"""Local desired-state for a session's data sources.

UpdateKernelSession REPLACES the whole dataSources set, so attach/detach can't be done
blind — the client must own the desired set. Stored atomically in private state keyed by
``(account_key, project_root, run_id)`` (with backwards-compatible ``session_id`` key)
and logically invalidated whenever the auth ``generation`` changes.
"""

from __future__ import annotations

import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from rnt.auth._private_store import (
    StateLockTimeoutError,
    atomic_write_private_text,
    canonical_project_root,
    check_no_symlink_or_reparse,
    harden_private_path,
    verify_private_permissions,
)

_IMPORT_DEFAULT_DATASOURCES = Path.home() / ".config" / "rnt" / "datasources.json"
_DEFAULT = _IMPORT_DEFAULT_DATASOURCES


class DataSourceStore:
    def __init__(self, path: Path | None = None, *, lock_timeout: float = 5.0) -> None:
        if path is not None:
            self.path = Path(path)
        elif _DEFAULT != _IMPORT_DEFAULT_DATASOURCES:
            self.path = Path(_DEFAULT)
        else:
            from rnt.auth.credentials import default_config_dir

            self.path = default_config_dir() / "datasources.json"
        self.lock_file = self.path.parent / f".{self.path.name}.lock"
        self.lock_timeout = lock_timeout

    @staticmethod
    def _entry_key(
        session_id: int,
        *,
        account_key: str | None = None,
        project_root: Path | str | None = None,
    ) -> str:
        if account_key is not None or project_root is not None:
            acct = account_key or "_anon"
            root = canonical_project_root(project_root) if project_root is not None else "_global"
            return f"{acct}|{root}|{int(session_id)}"
        return str(int(session_id))

    @contextmanager
    def _locked(self, *, create: bool) -> Iterator[None]:
        parent = self.path.parent
        if not parent.exists():
            if not create:
                yield
                return
            parent.mkdir(parents=True, exist_ok=True)
            harden_private_path(parent, is_dir=True)
        check_no_symlink_or_reparse(parent)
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
                        raise StateLockTimeoutError("Timed out locking datasources state.")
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

    def _load(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {}
        verify_private_permissions(self.path, is_dir=False)
        try:
            parsed = json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}
        return parsed if isinstance(parsed, dict) else {}

    def _save(self, data: dict[str, Any]) -> None:
        atomic_write_private_text(self.path, json.dumps(data, indent=2, sort_keys=True))

    def get(
        self,
        session_id: int,
        *,
        account_key: str | None = None,
        project_root: Path | str | None = None,
        generation: str | None = None,
    ) -> list[dict]:
        key = self._entry_key(session_id, account_key=account_key, project_root=project_root)
        with self._locked(create=False):
            entry = self._load().get(key)
        if entry is None:
            return []
        if isinstance(entry, list):
            return entry
        if isinstance(entry, dict):
            if generation is not None and entry.get("generation") not in (None, generation):
                return []
            sources = entry.get("sources")
            return sources if isinstance(sources, list) else []
        return []

    def set(
        self,
        session_id: int,
        sources: list[dict],
        *,
        account_key: str | None = None,
        project_root: Path | str | None = None,
        generation: str | None = None,
    ) -> None:
        key = self._entry_key(session_id, account_key=account_key, project_root=project_root)
        with self._locked(create=True):
            data = self._load()
            if generation is not None or account_key is not None or project_root is not None:
                data[key] = {
                    "sources": sources,
                    "generation": generation,
                    "updated_at": time.time(),
                }
            else:
                data[key] = sources
            self._save(data)

    def clear(
        self,
        session_id: int,
        *,
        account_key: str | None = None,
        project_root: Path | str | None = None,
    ) -> None:
        key = self._entry_key(session_id, account_key=account_key, project_root=project_root)
        with self._locked(create=False):
            if not self.path.exists():
                return
            data = self._load()
            if key in data:
                data.pop(key, None)
                self._save(data)

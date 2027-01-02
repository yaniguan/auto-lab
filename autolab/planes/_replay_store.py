"""Crash-safe persistent single-use token store for Governance and Actuation replay protection.

Uses an OS-level exclusive lockfile (``fcntl.flock`` on POSIX, ``msvcrt.locking`` on
Windows) paired with ``os.fsync`` and atomic ``os.replace`` so consumed nonces and
minted proposal IDs survive process restarts and concurrent plane instances.

Standard-library only. The Proposal Plane must never import this module.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import secrets
import tempfile
import time
from typing import Any, Iterator, Mapping

REPLAY_STORE_SCHEMA_VERSION = "autolab.replay_store/v1"


@contextmanager
def _exclusive_lock(lock_path: Path, *, timeout_s: float = 10.0) -> Iterator[None]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(lock_path, "a+b")
    deadline = time.monotonic() + max(0.1, float(timeout_s))
    locked = False
    try:
        if os.name == "nt":
            import msvcrt

            fh.seek(0, os.SEEK_END)
            if fh.tell() == 0:
                fh.write(b"\x00")
                fh.flush()
            while True:
                try:
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    locked = True
                    break
                except OSError as exc:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"timed out acquiring lock {lock_path}") from exc
                    time.sleep(0.005 + (secrets.randbelow(8) * 0.001))
        else:
            import fcntl

            while True:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    locked = True
                    break
                except BlockingIOError as exc:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"timed out acquiring lock {lock_path}") from exc
                    time.sleep(0.005 + (secrets.randbelow(8) * 0.001))
        yield
    finally:
        if locked:
            try:
                if os.name == "nt":
                    import msvcrt

                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        fh.close()


class PersistentTokenStore:
    """Durable, lock-protected, namespace-scoped set of consumed tokens (nonces or IDs)."""

    __slots__ = ("_path", "_lock_path", "_namespace", "_lock_timeout_s")

    def __init__(
        self,
        path: str | Path,
        *,
        namespace: str,
        lock_timeout_s: float = 10.0,
    ) -> None:
        if type(namespace) is not str or not namespace.strip():
            raise ValueError("namespace must be a non-empty string")
        self._path = Path(path).resolve()
        self._lock_path = self._path.parent / f"{self._path.name}.lock"
        self._namespace = namespace
        self._lock_timeout_s = float(lock_timeout_s)
        # Validate existing state file on startup so corruption fails fast.
        if self._path.exists():
            with _exclusive_lock(self._lock_path, timeout_s=self._lock_timeout_s):
                self._read_unlocked()

    @property
    def path(self) -> Path:
        return self._path

    def _read_unlocked(self) -> dict[str, list[str]]:
        if not self._path.exists():
            return {}
        raw_text = self._path.read_text(encoding="utf-8")
        obj = json.loads(raw_text)
        if not isinstance(obj, Mapping):
            raise ValueError(f"corrupt replay store {self._path}: root must be a JSON object")
        if obj.get("schema_version") != REPLAY_STORE_SCHEMA_VERSION:
            raise ValueError(
                f"corrupt replay store {self._path}: unsupported schema_version {obj.get('schema_version')!r}"
            )
        namespaces = obj.get("namespaces")
        if not isinstance(namespaces, Mapping):
            raise ValueError(f"corrupt replay store {self._path}: namespaces must be a JSON object")
        parsed: dict[str, list[str]] = {}
        for ns, tokens in namespaces.items():
            if type(ns) is not str or not isinstance(tokens, list) or not all(type(t) is str for t in tokens):
                raise ValueError(f"corrupt replay store {self._path}: invalid namespace {ns!r}")
            parsed[ns] = list(tokens)
        return parsed

    def _write_unlocked(self, namespaces: Mapping[str, list[str]]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "schema_version": REPLAY_STORE_SCHEMA_VERSION,
            "namespaces": {k: list(v) for k, v in sorted(namespaces.items())},
        }
        encoded = (json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n").encode("utf-8")
        fd, tmp_name = tempfile.mkstemp(prefix=f".{self._path.name}.", suffix=".tmp", dir=str(self._path.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(encoded)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, self._path)
            if os.name != "nt":
                try:
                    dir_fd = os.open(str(self._path.parent), os.O_RDONLY)
                    try:
                        os.fsync(dir_fd)
                    finally:
                        os.close(dir_fd)
                except OSError:
                    pass
        except BaseException:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def contains(self, token: str) -> bool:
        if type(token) is not str or not token:
            raise ValueError("token must be a non-empty string")
        with _exclusive_lock(self._lock_path, timeout_s=self._lock_timeout_s):
            namespaces = self._read_unlocked()
            return token in namespaces.get(self._namespace, ())

    def claim(self, token: str) -> bool:
        """Atomically record ``token`` if unused. Returns True if claimed, False if already present."""
        if type(token) is not str or not token:
            raise ValueError("token must be a non-empty string")
        with _exclusive_lock(self._lock_path, timeout_s=self._lock_timeout_s):
            namespaces = self._read_unlocked()
            tokens = namespaces.setdefault(self._namespace, [])
            if token in tokens:
                return False
            tokens.append(token)
            self._write_unlocked(namespaces)
            return True


__all__ = ["REPLAY_STORE_SCHEMA_VERSION", "PersistentTokenStore"]

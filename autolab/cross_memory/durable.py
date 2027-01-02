"""Durable, hash-chained control journal for the partitioned memory store.

Access-control state that is not itself a memory record -- Tier 1 grants and their
revocations, the differential-privacy budget consumed by promotions, and the registry of
partition keys -- is appended here as hash-chained JSON lines and replayed when the store
opens. The journal is the source of truth across process restarts.

Durability and integrity rules:

* every append is written, flushed, and fsync-ed before it is acknowledged, and the
  directory entry is fsync-ed when the file is created;
* each entry commits to the previous entry hash, so editing, reordering, inserting, or
  deleting an entry is detected on replay and the store refuses to open;
* an unknown entry type is an integrity error, never ignored;
* a torn final line (a crash during append) is detected; the store refuses to open until an
  operator inspects it, rather than silently dropping or accepting it.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import threading
from typing import Any, Mapping

from autolab.cross_memory._canonical import canonical_json, sha256_hex
from autolab.cross_memory.errors import IntegrityError

JOURNAL_TYPES = frozenset({
    "partition_registered",
    "grant_episodic",
    "revoke_episodic",
    "dp_spend",
})

_GENESIS = sha256_hex("autolab-memory/v2|control|genesis")


def _entry_hash(prev: str, seq: int, kind: str, body: Mapping[str, Any]) -> str:
    return sha256_hex(
        "autolab-memory/v2|control|" + canonical_json({"prev": prev, "seq": seq, "type": kind, "body": dict(body)})
    )


def fsync_dir(path: Path) -> None:
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def durable_append_line(path: Path, line: str) -> None:
    """Append one line and force it to stable storage before returning."""
    path.parent.mkdir(parents=True, exist_ok=True)
    created = not path.exists()
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    if created:
        fsync_dir(path.parent)


class ControlJournal:
    """Append-only hash chain of control entries, optionally persisted to a path."""

    def __init__(self, path: str | Path | None = None) -> None:
        self._lock = threading.RLock()
        self._path = Path(path) if path is not None else None
        self._entries: list[dict[str, Any]] = []
        if self._path is not None and self._path.exists():
            self._replay()

    def _replay(self) -> None:
        assert self._path is not None
        try:
            data = self._path.read_bytes()
        except OSError as exc:
            raise IntegrityError(f"control journal unreadable: {exc}") from None
        if data and not data.endswith(b"\n"):
            raise IntegrityError("control journal ends with a torn line; inspect before reopening")
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            raise IntegrityError("control journal is not valid UTF-8") from None
        prev = _GENESIS
        for i, raw in enumerate(text.splitlines()):
            if not raw.strip():
                raise IntegrityError(f"control journal has an empty line at seq {i}")
            try:
                entry = json.loads(raw)
                if not isinstance(entry, dict):
                    raise TypeError("expected JSON object")
                kind, body, seq = entry["type"], entry["body"], entry["seq"]
                if not isinstance(body, Mapping) or isinstance(seq, bool):
                    raise TypeError("malformed control journal entry")
            except Exception:
                raise IntegrityError(f"control journal entry {i} is unreadable") from None
            if kind not in JOURNAL_TYPES:
                raise IntegrityError(f"control journal entry {i} has unknown type {kind!r}")
            if seq != i or entry.get("prev_hash") != prev:
                raise IntegrityError(f"control journal chain broken at seq {i}")
            if _entry_hash(prev, i, kind, body) != entry.get("entry_hash"):
                raise IntegrityError(f"control journal hash mismatch at seq {i}")
            prev = entry["entry_hash"]
            self._entries.append(entry)

    def append(self, kind: str, body: Mapping[str, Any]) -> None:
        if kind not in JOURNAL_TYPES:
            raise ValueError(f"unknown control journal type {kind!r}")
        with self._lock:
            seq = len(self._entries)
            prev = self._entries[-1]["entry_hash"] if self._entries else _GENESIS
            entry = {
                "seq": seq,
                "type": kind,
                "body": json.loads(canonical_json(dict(body))),
                "prev_hash": prev,
                "entry_hash": _entry_hash(prev, seq, kind, body),
            }
            if self._path is not None:
                durable_append_line(self._path, canonical_json(entry))
            self._entries.append(entry)

    def entries(self) -> tuple[dict[str, Any], ...]:
        with self._lock:
            return tuple(json.loads(canonical_json(e)) for e in self._entries)

    def verify(self) -> tuple[bool, str]:
        with self._lock:
            prev = _GENESIS
            for i, e in enumerate(self._entries):
                if e["seq"] != i or e["prev_hash"] != prev or \
                        _entry_hash(prev, i, e["type"], e["body"]) != e["entry_hash"]:
                    return False, f"control journal chain broken at seq {i}"
                prev = e["entry_hash"]
            return True, "ok"


__all__ = ["ControlJournal", "JOURNAL_TYPES", "durable_append_line", "fsync_dir"]

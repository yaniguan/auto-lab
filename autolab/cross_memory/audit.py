"""Hash-chained audit log: every memory access is recorded with its outcome.

Each event records the requesting partition and requester, the action, the tier, the target
partition (when known), the record id (when given), the outcome (``ALLOW`` or ``DENY``), and a
short reason. Events never contain payload content.
"""

from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass
from pathlib import Path

from autolab.cross_memory._canonical import canonical_json, sha256_hex
from autolab.cross_memory.durable import durable_append_line
from autolab.cross_memory.errors import IntegrityError

ALLOW = "ALLOW"
DENY = "DENY"
_GENESIS = sha256_hex("autolab-memory/v2|audit|genesis")


@dataclass(frozen=True)
class AuditEvent:
    seq: int
    requester: str
    requester_partition: str
    action: str
    tier: str
    target_partition: str | None
    record_id: str | None
    outcome: str
    reason: str
    prev_hash: str
    entry_hash: str

    def body(self) -> dict:
        d = asdict(self)
        d.pop("entry_hash")
        return d


def _hash(body: dict) -> str:
    return sha256_hex("autolab-memory/v2|audit|" + canonical_json(body))


class AuditLog:
    def __init__(self, path: str | Path | None = None) -> None:
        self._lock = threading.RLock()
        self._events: list[AuditEvent] = []
        self._path = Path(path) if path is not None else None
        if self._path is not None and self._path.exists():
            try:
                data = self._path.read_bytes()
            except OSError as exc:
                raise IntegrityError(f"audit log unreadable: {exc}") from None
            if data and not data.endswith(b"\n"):
                raise IntegrityError("audit log ends with a torn line; inspect before reopening")
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                raise IntegrityError("audit log is not valid UTF-8") from None
            for i, line in enumerate(text.splitlines()):
                if not line.strip():
                    raise IntegrityError(f"audit log has an empty line at seq {i}")
                try:
                    obj = json.loads(line)
                    if not isinstance(obj, dict):
                        raise TypeError("expected JSON object")
                    self._events.append(AuditEvent(**obj))
                except Exception as exc:
                    raise IntegrityError(f"audit log entry {i} is unreadable: {type(exc).__name__}") from None
            ok, reason = self.verify()
            if not ok:
                raise IntegrityError(f"audit log failed verification: {reason}")

    def __reduce__(self):
        raise TypeError("AuditLog cannot be serialized")

    def append(
        self,
        *,
        requester: str,
        requester_partition: str,
        action: str,
        tier: str,
        target_partition: str | None,
        record_id: str | None,
        outcome: str,
        reason: str,
    ) -> AuditEvent:
        if outcome not in (ALLOW, DENY):
            raise ValueError("outcome must be ALLOW or DENY")
        with self._lock:
            prev = self._events[-1].entry_hash if self._events else _GENESIS
            body = {
                "seq": len(self._events),
                "requester": requester,
                "requester_partition": requester_partition,
                "action": action,
                "tier": tier,
                "target_partition": target_partition,
                "record_id": record_id,
                "outcome": outcome,
                "reason": reason,
                "prev_hash": prev,
            }
            event = AuditEvent(**body, entry_hash=_hash(body))
            if self._path is not None:
                durable_append_line(self._path, canonical_json(asdict(event)))
            self._events.append(event)
            return event

    def events(self) -> tuple[AuditEvent, ...]:
        with self._lock:
            return tuple(self._events)

    def verify(self) -> tuple[bool, str]:
        with self._lock:
            prev = _GENESIS
            for i, e in enumerate(self._events):
                if isinstance(e.seq, bool) or e.seq != i or e.prev_hash != prev or e.outcome not in (ALLOW, DENY):
                    return False, f"audit chain broken at seq {i}"
                try:
                    expected = _hash(e.body())
                except Exception:
                    return False, f"audit chain broken at seq {i}"
                if expected != e.entry_hash:
                    return False, f"audit chain broken at seq {i}"
                prev = e.entry_hash
            return True, "ok"

"""Tier M: instrument physical state that crosses every partition by design.

Machine facts (deck epoch, tip inventory, contamination flags, thermal history, calibration
dates, wear counters) are properties of the instrument, not of any client's science, and
withholding them from the next experiment is a safety regression: tenant B must inherit the
deck epoch and contamination state that tenant A left behind.

What makes that safe is a strict schema: every field is numeric, boolean, a day-resolution
date, or a key from a closed enumeration. There is no free-text field anywhere, so reagent
names, well contents, objectives, or notes cannot be written. Unknown fields are rejected, not
dropped. Entries do not record which partition wrote them (the store's audit log does), so the
Tier M stream does not reveal which tenant used the machine when.
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from autolab.cross_memory._canonical import canonical_json, json_copy, sha256_hex
from autolab.cross_memory.durable import durable_append_line
from autolab.cross_memory.errors import IntegrityError
from autolab.cross_memory.partition import GLOBAL_MACHINE_PARTITION, PartitionKeyError, validate_identifier

SLOTS = tuple(f"slot_{i}" for i in range(1, 13))
PIPETTES = ("pipette_left", "pipette_right")
COMPONENTS = ("deck", *PIPETTES, "thermal_block", "gripper", "plate_reader", "heater_shaker")
CONTAMINATION_LOCATIONS = (*SLOTS, *PIPETTES, "trash", "thermal_block", "gripper")
THERMAL_BLOCKS = ("thermal_block", "heater_shaker", "deck_ambient")

MAX_COUNTER = 10**9
MAX_THERMAL_ENTRIES_PER_UPDATE = 32
THERMAL_BIN_C = 10
_DATE_RE = re.compile(r"\A\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])\Z")

MACHINE_STATE_FIELDS = (
    "deck_epoch",
    "tip_inventory",
    "contamination_flags",
    "thermal_history",
    "calibration_dates",
    "wear_counters",
)


class MachineStateSchemaError(ValueError):
    """Raised when a Tier M write carries anything other than machine-state fields."""


def _int(value: Any, name: str, low: int = 0, high: int = MAX_COUNTER) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not (low <= value <= high):
        raise MachineStateSchemaError(f"{name} must be an integer in [{low}, {high}]")
    return value


def _enum_map(value: Any, name: str, keys: tuple[str, ...], check) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise MachineStateSchemaError(f"{name} must be a mapping")
    out = {}
    for k, v in value.items():
        if k not in keys:
            raise MachineStateSchemaError(f"{name} key is not a known machine location or component")
        out[k] = check(v, f"{name}.{k}")
    return out


def _bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise MachineStateSchemaError(f"{name} must be a boolean")
    return value


def _date(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _DATE_RE.fullmatch(value):
        raise MachineStateSchemaError(f"{name} must be a day-resolution date YYYY-MM-DD")
    return value


def validate_machine_state(update: Any) -> dict[str, Any]:
    """Validate a Tier M update and return a normalized copy; raise on any non-machine content."""
    if not isinstance(update, Mapping) or not update:
        raise MachineStateSchemaError("machine state update must be a non-empty mapping")
    unknown = [k for k in update if k not in MACHINE_STATE_FIELDS]
    if unknown:
        raise MachineStateSchemaError(f"{len(unknown)} field(s) are not machine-state fields")
    out: dict[str, Any] = {}
    if "deck_epoch" in update:
        out["deck_epoch"] = _int(update["deck_epoch"], "deck_epoch")
    if "tip_inventory" in update:
        out["tip_inventory"] = _enum_map(update["tip_inventory"], "tip_inventory", SLOTS, lambda v, n: _int(v, n, 0, 384))
    if "contamination_flags" in update:
        out["contamination_flags"] = _enum_map(
            update["contamination_flags"], "contamination_flags", CONTAMINATION_LOCATIONS, _bool
        )
    if "calibration_dates" in update:
        out["calibration_dates"] = _enum_map(update["calibration_dates"], "calibration_dates", COMPONENTS, _date)
    if "wear_counters" in update:
        out["wear_counters"] = _enum_map(update["wear_counters"], "wear_counters", COMPONENTS, _int)
    if "thermal_history" in update:
        history = update["thermal_history"]
        if not isinstance(history, (list, tuple)) or len(history) > MAX_THERMAL_ENTRIES_PER_UPDATE:
            raise MachineStateSchemaError("thermal_history must be a short list")
        entries = []
        for entry in history:
            if not isinstance(entry, Mapping) or set(entry) != {"block", "max_temp_bin_c", "cycles"}:
                raise MachineStateSchemaError("thermal_history entries are {block, max_temp_bin_c, cycles}")
            if entry["block"] not in THERMAL_BLOCKS:
                raise MachineStateSchemaError("thermal_history.block is not a known block")
            temp = _int(entry["max_temp_bin_c"], "max_temp_bin_c", -100, 300)
            if temp % THERMAL_BIN_C:
                raise MachineStateSchemaError(f"max_temp_bin_c must be a multiple of {THERMAL_BIN_C}")
            entries.append({"block": entry["block"], "max_temp_bin_c": temp, "cycles": _int(entry["cycles"], "cycles")})
        out["thermal_history"] = entries
    return out


@dataclass(frozen=True)
class MachineStateEntry:
    seq: int
    machine_id: str
    fields: Mapping[str, Any]
    prev_hash: str
    entry_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "machine_id": self.machine_id,
            "fields": json_copy(dict(self.fields)),
            "prev_hash": self.prev_hash,
            "entry_hash": self.entry_hash,
        }


def _genesis() -> str:
    return sha256_hex("autolab-memory/v2|genesis|" + GLOBAL_MACHINE_PARTITION.canonical())


def _entry_hash(prev_hash: str, seq: int, machine_id: str, fields: Mapping[str, Any]) -> str:
    body = {"partition": GLOBAL_MACHINE_PARTITION.to_dict(), "seq": seq, "machine_id": machine_id, "fields": fields}
    return sha256_hex(prev_hash + "|" + canonical_json(body))


class MachineStateStore:
    """Append-only, hash-chained Tier M store; optionally persisted as JSON lines."""

    def __init__(self, path: str | Path | None = None) -> None:
        self._lock = threading.RLock()
        self._entries: list[MachineStateEntry] = []
        self._path = Path(path) if path is not None else None
        if self._path is not None and self._path.exists():
            try:
                data = self._path.read_bytes()
            except OSError as exc:
                raise IntegrityError(f"Tier M chain unreadable: {exc}") from None
            if data and not data.endswith(b"\n"):
                raise IntegrityError("Tier M chain ends with a torn line; inspect before reopening")
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                raise IntegrityError("Tier M chain is not valid UTF-8") from None
            expected_keys = {"seq", "machine_id", "fields", "prev_hash", "entry_hash"}
            for i, line in enumerate(text.splitlines()):
                if not line.strip():
                    raise IntegrityError(f"Tier M chain has an empty line at seq {i}")
                try:
                    d = json.loads(line)
                    if not isinstance(d, dict) or set(d) != expected_keys:
                        raise ValueError("unexpected Tier M entry fields")
                    self._entries.append(
                        MachineStateEntry(d["seq"], d["machine_id"], d["fields"], d["prev_hash"], d["entry_hash"])
                    )
                except Exception as exc:
                    raise IntegrityError(f"Tier M entry {i} is unreadable: {type(exc).__name__}") from None
            ok, reason = self.verify()
            if not ok:
                raise IntegrityError(f"Tier M chain failed verification: {reason}")

    def __reduce__(self):  # pragma: no cover - exercised via pickle in tests
        raise TypeError("MachineStateStore cannot be serialized")

    @property
    def head_hash(self) -> str:
        with self._lock:
            return self._entries[-1].entry_hash if self._entries else _genesis()

    def write(self, machine_id: str, update: Mapping[str, Any]) -> str:
        """Validate and append a machine-state update; returns the new entry hash."""
        machine_id = validate_identifier(machine_id, "machine_id")
        fields = validate_machine_state(update)
        with self._lock:
            seq = len(self._entries)
            prev = self.head_hash
            entry = MachineStateEntry(seq, machine_id, fields, prev, _entry_hash(prev, seq, machine_id, fields))
            if self._path is not None:
                durable_append_line(self._path, canonical_json(entry.to_dict()))
            self._entries.append(entry)
            return entry.entry_hash

    def history(self, machine_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return [e.to_dict() for e in self._entries if e.machine_id == machine_id]

    def current(self, machine_id: str) -> dict[str, Any]:
        """Fold every update for ``machine_id`` into the latest known state (a fresh copy)."""
        state: dict[str, Any] = {}
        for entry in self.history(machine_id):
            for key, value in entry["fields"].items():
                if key == "deck_epoch":
                    state[key] = value
                elif key == "thermal_history":
                    state[key] = (state.get(key, []) + value)[-MAX_THERMAL_ENTRIES_PER_UPDATE:]
                else:
                    state.setdefault(key, {}).update(value)
        return state

    def verify(self) -> tuple[bool, str]:
        with self._lock:
            prev = _genesis()
            for i, e in enumerate(self._entries):
                if isinstance(e.seq, bool) or e.seq != i or e.prev_hash != prev:
                    return False, f"broken link at seq {i}"
                try:
                    validate_identifier(e.machine_id, "machine_id")
                    if not isinstance(e.fields, Mapping):
                        return False, f"schema violation at seq {i}"
                    if validate_machine_state(e.fields) != json_copy(dict(e.fields)):
                        return False, f"non-canonical fields at seq {i}"
                except (MachineStateSchemaError, PartitionKeyError, TypeError, ValueError):
                    return False, f"schema violation at seq {i}"
                if _entry_hash(prev, e.seq, e.machine_id, e.fields) != e.entry_hash:
                    return False, f"hash mismatch at seq {i}"
                prev = e.entry_hash
            return True, "ok"

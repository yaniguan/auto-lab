"""Persistent SQLite + append-only JSONL rollout ledger for sim-to-real protocols.

Records every interactive studio rollout, critic revision iteration, and wet-lab
outcome backfill with deterministic step-level diffs so downstream post-training
and residual-calibration pipelines have a complete, auditable history.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Mapping
import uuid

_TRACKED_PROTOCOL_KEYS: tuple[str, ...] = (
    "plate_format",
    "reagent_id",
    "labware_material",
    "tip_material",
    "ambient_rh",
    "wet_floor_mu",
    "domain_gap_scale",
    "kinetic_regime",
)

_TRACKED_STEP_KEYS: tuple[str, ...] = (
    "op",
    "instrument",
    "source",
    "dest",
    "volume_ul",
    "conc_scale",
    "mix_cycles",
    "target_temp_c",
    "temp_c",
    "duration_s",
    "rpm_or_rcf",
    "wavelength_nm",
    "pipette_model",
    "new_tip",
    "sealed",
    "note",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _values_equal(a: Any, b: Any) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return abs(float(a) - float(b)) <= 1e-6
    return a == b


def compute_protocol_diff(
    parent_protocol: Mapping[str, Any] | None,
    child_protocol: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute a concise, deterministic protocol- and step-level diff."""
    if not parent_protocol:
        steps = child_protocol.get("steps") or []
        return {
            "has_parent": False,
            "protocol_changes": {},
            "step_count_delta": len(steps),
            "steps_added": [],
            "steps_removed": [],
            "steps_modified": [],
            "summary": "Initial baseline rollout",
        }

    proto_changes: dict[str, dict[str, Any]] = {}
    for key in _TRACKED_PROTOCOL_KEYS:
        if key in parent_protocol or key in child_protocol:
            old_val = parent_protocol.get(key)
            new_val = child_protocol.get(key)
            if not _values_equal(old_val, new_val):
                proto_changes[key] = {"old": old_val, "new": new_val}

    p_steps = list(parent_protocol.get("steps") or [])
    c_steps = list(child_protocol.get("steps") or [])
    n_common = min(len(p_steps), len(c_steps))

    steps_modified: list[dict[str, Any]] = []
    for idx in range(n_common):
        ps = p_steps[idx] if isinstance(p_steps[idx], Mapping) else {}
        cs = c_steps[idx] if isinstance(c_steps[idx], Mapping) else {}
        changes: dict[str, dict[str, Any]] = {}
        for key in _TRACKED_STEP_KEYS:
            if key in ps or key in cs:
                old_v = ps.get(key)
                new_v = cs.get(key)
                if not _values_equal(old_v, new_v):
                    changes[key] = {"old": old_v, "new": new_v}
        if changes:
            steps_modified.append(
                {
                    "step_index": idx,
                    "op": cs.get("op", ps.get("op", "unknown")),
                    "changes": changes,
                }
            )

    steps_added = [
        {"step_index": idx, "op": (c_steps[idx].get("op") if isinstance(c_steps[idx], Mapping) else "unknown")}
        for idx in range(n_common, len(c_steps))
    ]
    steps_removed = [
        {"step_index": idx, "op": (p_steps[idx].get("op") if isinstance(p_steps[idx], Mapping) else "unknown")}
        for idx in range(n_common, len(p_steps))
    ]

    parts: list[str] = []
    for k, ch in proto_changes.items():
        parts.append(f"{k}: {ch['old']} -> {ch['new']}")
    for mod in steps_modified[:4]:
        fld_txt = ", ".join(f"{fk} {fv['old']}->{fv['new']}" for fk, fv in mod["changes"].items())
        parts.append(f"step {mod['step_index']} ({fld_txt})")
    if len(steps_modified) > 4:
        parts.append(f"+{len(steps_modified) - 4} more step edits")
    if steps_added:
        parts.append(f"+{len(steps_added)} step(s)")
    if steps_removed:
        parts.append(f"-{len(steps_removed)} step(s)")

    summary = "; ".join(parts) if parts else "No parameter changes"
    return {
        "has_parent": True,
        "protocol_changes": proto_changes,
        "step_count_delta": len(c_steps) - len(p_steps),
        "steps_added": steps_added,
        "steps_removed": steps_removed,
        "steps_modified": steps_modified,
        "summary": summary,
    }


@dataclass
class RolloutRecord:
    """Single logged protocol rollout with optional wet-lab outcome backfill."""

    run_id: str
    timestamp: str
    protocol_id: str
    protocol_name: str
    parent_run_id: str | None
    source: str
    protocol_json: dict[str, Any]
    diff_from_parent: dict[str, Any]
    sim_metrics: dict[str, Any]
    world_model_metrics: dict[str, Any] = field(default_factory=dict)
    critic_verdict: dict[str, Any] = field(default_factory=dict)
    real_outcome: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RolloutRecord:
        return cls(
            run_id=str(data["run_id"]),
            timestamp=str(data["timestamp"]),
            protocol_id=str(data["protocol_id"]),
            protocol_name=str(data.get("protocol_name", data["protocol_id"])),
            parent_run_id=data.get("parent_run_id"),
            source=str(data.get("source", "api")),
            protocol_json=dict(data.get("protocol_json") or {}),
            diff_from_parent=dict(data.get("diff_from_parent") or {}),
            sim_metrics=dict(data.get("sim_metrics") or {}),
            world_model_metrics=dict(data.get("world_model_metrics") or {}),
            critic_verdict=dict(data.get("critic_verdict") or {}),
            real_outcome=(dict(data["real_outcome"]) if data.get("real_outcome") is not None else None),
        )


class RolloutLedger:
    """Thread-safe SQLite + append-only JSONL ledger for protocol rollouts."""

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "rollouts.db"
        self.jsonl_path = self.data_dir / "rollouts.jsonl"
        self._lock = threading.RLock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rollouts (
                    run_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    protocol_id TEXT NOT NULL,
                    protocol_name TEXT NOT NULL,
                    parent_run_id TEXT,
                    source TEXT NOT NULL,
                    protocol_json TEXT NOT NULL,
                    diff_from_parent TEXT NOT NULL,
                    sim_metrics TEXT NOT NULL,
                    world_model_metrics TEXT NOT NULL,
                    critic_verdict TEXT NOT NULL,
                    real_outcome TEXT
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_rollouts_proto_ts ON rollouts (protocol_id, timestamp DESC)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_rollouts_ts ON rollouts (timestamp DESC)"
            )
            conn.commit()

    def _append_jsonl_event(self, payload: Mapping[str, Any]) -> None:
        line = json.dumps(payload, sort_keys=True, ensure_ascii=True)
        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> RolloutRecord:
        return RolloutRecord(
            run_id=row["run_id"],
            timestamp=row["timestamp"],
            protocol_id=row["protocol_id"],
            protocol_name=row["protocol_name"],
            parent_run_id=row["parent_run_id"],
            source=row["source"],
            protocol_json=json.loads(row["protocol_json"]),
            diff_from_parent=json.loads(row["diff_from_parent"]),
            sim_metrics=json.loads(row["sim_metrics"]),
            world_model_metrics=json.loads(row["world_model_metrics"]),
            critic_verdict=json.loads(row["critic_verdict"]),
            real_outcome=(json.loads(row["real_outcome"]) if row["real_outcome"] is not None else None),
        )

    def append_rollout(
        self,
        *,
        protocol_id: str,
        protocol_name: str,
        protocol_json: Mapping[str, Any],
        sim_metrics: Mapping[str, Any],
        world_model_metrics: Mapping[str, Any] | None = None,
        critic_verdict: Mapping[str, Any] | None = None,
        parent_run_id: str | None = None,
        diff_from_parent: Mapping[str, Any] | None = None,
        source: str = "api",
        real_outcome: Mapping[str, Any] | None = None,
        run_id: str | None = None,
        timestamp: str | None = None,
    ) -> RolloutRecord:
        """Persist a new rollout record to SQLite and append to JSONL."""
        with self._lock:
            rid = run_id or f"run_{uuid.uuid4().hex[:12]}"
            ts = timestamp or _utc_now_iso()
            proto_dict = dict(protocol_json)
            if diff_from_parent is None:
                parent_proto: dict[str, Any] | None = None
                if parent_run_id:
                    parent_rec = self.get_rollout(parent_run_id)
                    if parent_rec is not None:
                        parent_proto = parent_rec.protocol_json
                diff_dict = compute_protocol_diff(parent_proto, proto_dict)
            else:
                diff_dict = dict(diff_from_parent)

            rec = RolloutRecord(
                run_id=rid,
                timestamp=ts,
                protocol_id=str(protocol_id),
                protocol_name=str(protocol_name or protocol_id),
                parent_run_id=parent_run_id,
                source=str(source),
                protocol_json=proto_dict,
                diff_from_parent=diff_dict,
                sim_metrics=dict(sim_metrics),
                world_model_metrics=dict(world_model_metrics or {}),
                critic_verdict=dict(critic_verdict or {}),
                real_outcome=(dict(real_outcome) if real_outcome is not None else None),
            )

            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO rollouts (
                        run_id, timestamp, protocol_id, protocol_name, parent_run_id, source,
                        protocol_json, diff_from_parent, sim_metrics, world_model_metrics,
                        critic_verdict, real_outcome
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rec.run_id,
                        rec.timestamp,
                        rec.protocol_id,
                        rec.protocol_name,
                        rec.parent_run_id,
                        rec.source,
                        json.dumps(rec.protocol_json, ensure_ascii=True),
                        json.dumps(rec.diff_from_parent, ensure_ascii=True),
                        json.dumps(rec.sim_metrics, ensure_ascii=True),
                        json.dumps(rec.world_model_metrics, ensure_ascii=True),
                        json.dumps(rec.critic_verdict, ensure_ascii=True),
                        (json.dumps(rec.real_outcome, ensure_ascii=True) if rec.real_outcome is not None else None),
                    ),
                )
                conn.commit()

            self._append_jsonl_event({"event": "rollout", **rec.to_dict()})
            return rec

    def get_rollout(self, run_id: str) -> RolloutRecord | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM rollouts WHERE run_id = ?", (run_id,)).fetchone()
            return self._row_to_record(row) if row is not None else None

    def list_rollouts(self, *, protocol_id: str | None = None, limit: int = 100) -> list[RolloutRecord]:
        lim = max(1, min(int(limit), 5000))
        with self._lock, self._connect() as conn:
            if protocol_id:
                rows = conn.execute(
                    "SELECT * FROM rollouts WHERE protocol_id = ? ORDER BY timestamp DESC, rowid DESC LIMIT ?",
                    (protocol_id, lim),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM rollouts ORDER BY timestamp DESC, rowid DESC LIMIT ?",
                    (lim,),
                ).fetchall()
            return [self._row_to_record(r) for r in rows]

    def backfill_real_outcome(self, run_id: str, real_outcome: Mapping[str, Any]) -> RolloutRecord:
        """Attach wet-lab measurement results to an existing rollout record."""
        with self._lock:
            existing = self.get_rollout(run_id)
            if existing is None:
                raise KeyError(f"Unknown run_id: {run_id}")
            merged = dict(existing.real_outcome or {})
            merged.update(dict(real_outcome))
            merged.setdefault("recorded_at", _utc_now_iso())

            with self._connect() as conn:
                conn.execute(
                    "UPDATE rollouts SET real_outcome = ? WHERE run_id = ?",
                    (json.dumps(merged, ensure_ascii=True), run_id),
                )
                conn.commit()

            existing.real_outcome = merged
            self._append_jsonl_event(
                {
                    "event": "real_outcome_backfill",
                    "run_id": run_id,
                    "protocol_id": existing.protocol_id,
                    "timestamp": merged["recorded_at"],
                    "real_outcome": merged,
                }
            )
            return existing

    def count(self) -> int:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM rollouts").fetchone()
            return int(row["n"]) if row is not None else 0

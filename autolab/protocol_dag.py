"""Unified zero-dependency `autolab-protocol-dag/v1` reference compiler, rule engine, and formal verifier.

Compiles all 5 Auto-Lab protocol representations into one canonical, formally verified step DAG:
1. Opentrons JSON protocols (`v6`/`v7`/`v8` command streams) and structured step dicts (`stepbot`/`twinstep`),
2. `AutoLabLean` `REHEARSAL` TSV lines and micro-step tuples (`0.1 uL` fixed-point -> `nL`),
3. Chemical Description Language (`XDL`) XML synthesis procedures (safe stdlib XML parser with `<Repeat>` unrolling),
4. Electronic Lab Notebook (`ELN` / `ORD`-style) reaction action records (including exothermic `QUENCH` deadlines),
5. Non-standard free-text bench notes, Markdown checklists, and messy CSV/TSV tables via `autolab.llm_dag_parser`.

CLI entry point:
    python -m autolab.protocol_dag compile <path-or-text> [--format auto] [--export json|mermaid|dot|lean-tsv]
    python -m autolab.protocol_dag verify <dag.json> [--json]
    python -m autolab.protocol_dag demo [--json]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence
import xml.etree.ElementTree as ET

PROTOCOL_DAG_SCHEMA_VERSION = "autolab-protocol-dag/v1"

STEP_OP_CODES: dict[str, int] = {
    "pick_up_tip": 0,
    "drop_tip": 1,
    "open_cap": 2,
    "close_cap": 3,
    "seal_plate": 4,
    "thaw": 5,
    "aspirate": 6,
    "dispense": 7,
    "transfer": 8,
    "mix": 9,
    "wash": 10,
    "incubate": 11,
    "vortex": 12,
    "centrifuge": 13,
    "thermocycle": 14,
    "measure": 15,
}

LIQUID_OPS: frozenset[str] = frozenset({"aspirate", "dispense", "transfer", "mix", "wash"})
AGITATION_OR_THERMAL_OPS: frozenset[str] = frozenset({"vortex", "centrifuge", "thermocycle"})
ASPIRATE_LIKE_OPS: frozenset[str] = frozenset({"aspirate", "transfer", "mix", "wash"})

DEFAULT_WELL_CAP_NL = 300_000  # 300 uL
DEFAULT_VESSEL_CAP_NL = 50_000_000  # 50 mL synthesis flask/reactor
DEFAULT_RESERVOIR_INIT_NL = 25_000_000  # 25 mL reagent reservoir stock
DEFAULT_RESERVOIR_CAP_NL = 100_000_000  # 100 mL reservoir capacity
DEFAULT_WASTE_CAP_NL = 250_000_000  # 250 mL waste container
DEFAULT_PIP_MIN_NL = 1_000  # 1 uL
DEFAULT_PIP_MAX_NL = 50_000_000  # 50 mL default ceiling across microfluidics + synthesis

MAX_UNROLL_STEPS = 32

_VOL_RE = re.compile(
    r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*(nl|ul|\u03bcl|\u00b5l|ml|l)\s*$",
    re.IGNORECASE,
)
_DUR_RE = re.compile(
    r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*(ms|s|sec|secs|second|seconds|m|min|mins|minute|minutes|h|hr|hrs|hour|hours)\s*$",
    re.IGNORECASE,
)
_TEMP_RE = re.compile(
    r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*\u00b0?\s*([ckf]?)\s*$",
    re.IGNORECASE,
)

VAGUE_QUANTITY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\ba\s+splash(?:\s+of)?\b", re.IGNORECASE),
    re.compile(r"\bsplashes\s+of\b", re.IGNORECASE),
    re.compile(r"\ba\s+pinch(?:\s+of)?\b", re.IGNORECASE),
    re.compile(r"\ba\s+dash(?:\s+of)?\b", re.IGNORECASE),
    re.compile(r"\ba\s+dab(?:\s+of)?\b", re.IGNORECASE),
    re.compile(r"\ba\s+scoop(?:\s+of)?\b", re.IGNORECASE),
    re.compile(r"\ba\s+spatula\s+tip(?:\s+of)?\b", re.IGNORECASE),
    re.compile(r"\ba\s+few\s+drops(?:\s+of)?\b", re.IGNORECASE),
    re.compile(r"\bseveral\s+drops(?:\s+of)?\b", re.IGNORECASE),
    re.compile(r"\b1\s*[-–]\s*2\s+drops(?:\s+of)?\b", re.IGNORECASE),
    re.compile(r"\ba\s+drop\s+or\s+two\b", re.IGNORECASE),
    re.compile(r"\ba\s+drop\s+of\b", re.IGNORECASE),
    re.compile(r"\bgenerous\s+amount(?:\s+of)?\b", re.IGNORECASE),
    re.compile(r"\bliberal\s+amount(?:\s+of)?\b", re.IGNORECASE),
    re.compile(r"\b(?:small|tiny|minimal|trace)\s+amount(?:\s+of)?\b", re.IGNORECASE),
    re.compile(r"\benough\s+to\s+(?:cover|submerge|wet)\b", re.IGNORECASE),
    re.compile(r"\bsufficient\s+to\s+(?:cover|submerge)\b", re.IGNORECASE),
    re.compile(r"\bplenty\s+of\b", re.IGNORECASE),
    re.compile(r"\bunmeasured\b", re.IGNORECASE),
    re.compile(r"\ba\s+bit\s+of\b", re.IGNORECASE),
    re.compile(r"\ba\s+little\s+bit(?:\s+of)?\b", re.IGNORECASE),
    re.compile(
        r"\bsome\s+(?:acid|base|buffer|enzyme|solvent|water|reagent|ethanol|etoh|pbs|dmso|thf|hcl|media|medium|lysate|acetone|liquid|sample|solution)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bto\s+taste\b", re.IGNORECASE),
    re.compile(r"\bas\s+(?:needed|required)\b", re.IGNORECASE),
    re.compile(r"\bq\.?s\.?\b", re.IGNORECASE),
    re.compile(r"(?:\u5c11\u8bb8|\u9002\u91cf|\u4e00\u70b9\u70b9|\u8db3\u91cf|\u4e00\u6ef4|\u51e0\u6ef4|\u6570\u6ef4|\u4e00\u64ae|\u4e00\u4e01\u70b9|\u4e00\u522e\u5319\u5c16|\u914c\u60c5|\u6309\u9700|\u7247\u523b|\u4e00\u4f1a\u513f|\u770b\u7740\u5408\u9002|\u770b\u7740\u52a0)"),
)


# ---------------------------------------------------------------------------
# Canonical Unit & Resource Normalizers
# ---------------------------------------------------------------------------


def detect_vague_quantity(text: str) -> str | None:
    for pat in VAGUE_QUANTITY_PATTERNS:
        m = pat.search(text)
        if m is not None:
            return m.group(0).strip()
    return None


def is_shared_source_name(name: str) -> bool:
    low = name.strip().lower()
    return low.startswith(("res:", "reservoir:", "stock:", "trough:", "reagent:"))


def is_waste_name(name: str) -> bool:
    low = name.strip().lower()
    return low in {"waste", "trash", "trash:1", "sink"} or low.startswith(("waste:", "trash:"))


def is_synthesis_vessel_name(name: str) -> bool:
    low = name.strip().lower()
    return low.startswith("vessel:")


def canonicalize_resource_name(raw: str) -> str:
    s = raw.strip()
    if not s:
        return "plate:A1"
    if ":" in s:
        prefix, rest = s.split(":", 1)
        p_low = prefix.strip().lower()
        r_clean = rest.strip()
        if p_low in {"res", "reservoir", "stock", "trough", "reagent"}:
            return f"{p_low}:{r_clean}"
        if p_low in {"waste", "trash"}:
            return f"{p_low}:{r_clean}"
        if p_low == "vessel":
            return f"vessel:{r_clean.lower()}"
        if re.match(r"^[A-Ha-h](?:1[0-2]|[1-9])$", r_clean):
            return f"{p_low}:{r_clean.upper()}"
        return f"{p_low}:{r_clean}"
    if s.lower() in {"waste", "trash", "sink"}:
        return "waste"
    if re.match(r"^[A-Ha-h](?:1[0-2]|[1-9])$", s):
        return f"plate:{s.upper()}"
    if re.match(r"^(?:reactor|flask|funnel|sep_funnel|filter|rotavap|vial|tube)[A-Za-z0-9_-]*$", s, re.IGNORECASE):
        return f"vessel:{s.lower()}"
    return f"res:{re.sub(r'[^a-zA-Z0-9_]+', '_', s.lower()).strip('_') or 'stock'}"


def parse_volume_to_nl(value: Any, unit: str | None = None) -> tuple[bool, int, str | None]:
    if isinstance(value, bool) or value is None:
        return False, 0, f"invalid volume {value!r}"
    if isinstance(value, (int, float)):
        fval = float(value)
        if not math.isfinite(fval):
            return False, 0, f"non-finite volume {value!r}"
        scale = _vol_scale_nl((unit or "uL").strip().lower())
        if scale is None:
            return False, 0, f"unsupported volume unit {unit!r}"
        nl = int(round(fval * scale))
        if nl == 0 and fval != 0.0:
            nl = 1 if fval > 0.0 else -1
        return True, nl, None
    if isinstance(value, str):
        vague = detect_vague_quantity(value)
        if vague is not None:
            return False, 0, f"vague quantity {vague!r} cannot be converted to volume"
        m = _VOL_RE.match(value)
        if m is not None:
            num = float(m.group(1))
            if not math.isfinite(num):
                return False, 0, f"non-finite volume {value!r}"
            scale = _vol_scale_nl(m.group(2).lower())
            assert scale is not None
            return True, int(round(num * scale)), None
        try:
            num = float(value.strip())
            if not math.isfinite(num):
                return False, 0, f"non-finite volume {value!r}"
            scale = _vol_scale_nl((unit or "uL").strip().lower())
            if scale is None:
                return False, 0, f"unsupported volume unit {unit!r}"
            return True, int(round(num * scale)), None
        except ValueError:
            return False, 0, f"unparseable volume {value!r}"
    return False, 0, f"unsupported volume type {type(value).__name__}"


def _vol_scale_nl(u: str) -> float | None:
    if u == "nl":
        return 1.0
    if u in {"ul", "\u03bcl", "\u00b5l"}:
        return 1_000.0
    if u == "ml":
        return 1_000_000.0
    if u == "l":
        return 1_000_000_000.0
    return None


def parse_duration_to_s(value: Any, unit: str | None = None) -> tuple[bool, int, str | None]:
    if isinstance(value, bool) or value is None:
        return False, 0, f"invalid duration {value!r}"
    if isinstance(value, (int, float)):
        fval = float(value)
        if not math.isfinite(fval) or fval < 0.0:
            return False, 0, f"negative or non-finite duration {value!r}"
        mult = _dur_scale_s((unit or "s").strip().lower())
        if mult is None:
            return False, 0, f"unsupported duration unit {unit!r}"
        return True, max(0, int(round(fval * mult))), None
    if isinstance(value, str):
        low = value.strip().lower()
        if low in {"overnight", "o/n", "on", "o.n."}:
            return True, 57_600, None
        if low in {"immediate", "immediately", "now"}:
            return True, 0, None
        m = _DUR_RE.match(low)
        if m is not None:
            fval = float(m.group(1))
            if not math.isfinite(fval) or fval < 0.0:
                return False, 0, f"negative or non-finite duration {value!r}"
            mult = _dur_scale_s(m.group(2).lower())
            assert mult is not None
            return True, max(0, int(round(fval * mult))), None
        try:
            fval = float(low)
            if not math.isfinite(fval) or fval < 0.0:
                return False, 0, f"negative or non-finite duration {value!r}"
            return True, max(0, int(round(fval))), None
        except ValueError:
            return False, 0, f"unparseable duration {value!r}"
    return False, 0, f"unsupported duration type {type(value).__name__}"


def _dur_scale_s(u: str) -> float | None:
    if u == "ms":
        return 0.001
    if u in {"s", "sec", "secs", "second", "seconds"}:
        return 1.0
    if u in {"m", "min", "mins", "minute", "minutes"}:
        return 60.0
    if u in {"h", "hr", "hrs", "hour", "hours"}:
        return 3600.0
    return None


def parse_temperature_to_milli_c(value: Any) -> tuple[bool, int, str | None]:
    if isinstance(value, bool) or value is None:
        return False, 25_000, f"invalid temperature {value!r}"
    if isinstance(value, (int, float)):
        fval = float(value)
        if not math.isfinite(fval):
            return False, 25_000, f"non-finite temperature {value!r}"
        return True, int(round(fval * 1_000.0)), None
    if isinstance(value, str):
        low = value.strip().lower()
        if low in {"rt", "room temp", "room temperature", "ambient"}:
            return True, 25_000, None
        if low in {"ice", "on ice", "ice bath", "ice-cold", "chilled on ice"}:
            return True, 4_000, None
        if low in {"reflux", "boil", "boiling"}:
            return True, 100_000, None
        m = _TEMP_RE.match(low)
        if m is not None:
            fval = float(m.group(1))
            if not math.isfinite(fval):
                return False, 25_000, f"non-finite temperature {value!r}"
            scale_u = m.group(2).lower() or "c"
            if scale_u == "c":
                return True, int(round(fval * 1_000.0)), None
            if scale_u == "k":
                return True, int(round((fval - 273.15) * 1_000.0)), None
            if scale_u == "f":
                return True, int(round(((fval - 32.0) * 5.0 / 9.0) * 1_000.0)), None
        return False, 25_000, f"unparseable temperature {value!r}"
    return False, 25_000, f"unsupported temperature type {type(value).__name__}"


# ---------------------------------------------------------------------------
# Canonical `autolab-protocol-dag/v1` Data Model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DAGVerdict:
    passed: bool
    rule: str | None
    reason: str
    diagnostics: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "layer": self.rule,
            "rule": self.rule,
            "reason": self.reason,
            "diagnostics": list(self.diagnostics),
        }


@dataclass(frozen=True)
class WellDeltaSpec:
    well: str
    well_id: int
    delta_vol_nl: int

    def to_dict(self) -> dict[str, Any]:
        return {"well": self.well, "well_id": self.well_id, "delta_vol_nl": self.delta_vol_nl}


@dataclass(frozen=True)
class WellDeclaration:
    name: str
    well_id: int
    init_vol_nl: int
    cap_vol_nl: int
    is_shared_source: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "well_id": self.well_id,
            "init_vol_nl": self.init_vol_nl,
            "cap_vol_nl": self.cap_vol_nl,
            "is_shared_source": self.is_shared_source,
        }


@dataclass(frozen=True)
class ProtocolStepNode:
    step_id: int
    op: str
    description: str = ""
    reads: tuple[str, ...] = ()
    writes: tuple[str, ...] = ()
    well_deltas: tuple[WellDeltaSpec, ...] = ()
    volume_nl: int = 0
    duration_s: int = 1
    temp_milli_c: int | None = None
    reagent: str | None = None
    branch_id: str = "main"
    needs_tip: bool = False
    needs_open_cap: bool = False
    needs_sealed: bool = False
    tip_mounted: bool = True
    cap_open: bool = True
    container_sealed: bool = False
    reagent_thawed: bool = True
    vague_quantity: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "step_id": self.step_id,
            "op": self.op,
            "description": self.description,
            "reads": list(self.reads),
            "writes": list(self.writes),
            "well_deltas": [d.to_dict() for d in self.well_deltas],
            "volume_nl": self.volume_nl,
            "duration_s": self.duration_s,
            "temp_milli_c": self.temp_milli_c,
            "reagent": self.reagent,
            "branch_id": self.branch_id,
            "needs_tip": self.needs_tip,
            "needs_open_cap": self.needs_open_cap,
            "needs_sealed": self.needs_sealed,
            "tip_mounted": self.tip_mounted,
            "cap_open": self.cap_open,
            "container_sealed": self.container_sealed,
            "reagent_thawed": self.reagent_thawed,
        }
        if self.vague_quantity is not None:
            out["vague_quantity"] = self.vague_quantity
        if self.metadata:
            out["metadata"] = dict(self.metadata)
        return out


@dataclass(frozen=True)
class DependencyEdge:
    src: int
    dst: int
    hazard: str = "RAW"
    resource: str = ""
    min_lag_s: int = 0
    max_lag_s: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "src": self.src,
            "dst": self.dst,
            "hazard": self.hazard,
            "resource": self.resource,
            "min_lag_s": self.min_lag_s,
            "max_lag_s": self.max_lag_s,
        }


@dataclass(frozen=True)
class DAGAnalysisReport:
    node_count: int
    edge_count: int
    hasse_edge_count: int
    wavefronts: tuple[tuple[int, ...], ...]
    depth: int
    max_parallel_width: int
    serial_duration_s: int
    critical_path_makespan_s: int
    parallel_speedup: float
    critical_path_nodes: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_count": self.node_count,
            "edge_count": self.edge_count,
            "hasse_edge_count": self.hasse_edge_count,
            "wavefronts": [list(w) for w in self.wavefronts],
            "depth": self.depth,
            "max_parallel_width": self.max_parallel_width,
            "serial_duration_s": self.serial_duration_s,
            "critical_path_makespan_s": self.critical_path_makespan_s,
            "parallel_speedup": round(self.parallel_speedup, 6),
            "critical_path_nodes": list(self.critical_path_nodes),
        }


@dataclass(frozen=True)
class ProtocolDAG:
    protocol_id: str
    source_format: str
    nodes: tuple[ProtocolStepNode, ...]
    edges: tuple[DependencyEdge, ...]
    wells: tuple[WellDeclaration, ...]
    rank_map: dict[int, int]
    start_times_s: dict[int, int]
    resource_ids: dict[str, int] = field(default_factory=dict)
    no_unresolved_vague: bool = True
    rules_compliant: bool = True
    rule_violations: tuple[str, ...] = ()
    rule_repairs_applied: tuple[str, ...] = ()
    schema_version: str = PROTOCOL_DAG_SCHEMA_VERSION

    @property
    def shared_source_well_ids(self) -> tuple[int, ...]:
        return tuple(w.well_id for w in self.wells if w.is_shared_source)

    def analyze(self) -> DAGAnalysisReport:
        return analyze_protocol_dag(self)

    def verify(self) -> DAGVerdict:
        return verify_protocol_dag(self)

    def sha256(self) -> str:
        payload = {
            "schema_version": self.schema_version,
            "protocol_id": self.protocol_id,
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "wells": [w.to_dict() for w in self.wells],
            "rank_map": {str(k): int(v) for k, v in sorted(self.rank_map.items())},
            "start_times_s": {str(k): int(v) for k, v in sorted(self.start_times_s.items())},
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "protocol_id": self.protocol_id,
            "source_format": self.source_format,
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "wells": [w.to_dict() for w in self.wells],
            "rank_map": {str(k): int(v) for k, v in sorted(self.rank_map.items())},
            "start_times_s": {str(k): int(v) for k, v in sorted(self.start_times_s.items())},
            "resource_ids": {str(k): int(v) for k, v in sorted(self.resource_ids.items())},
            "no_unresolved_vague": self.no_unresolved_vague,
            "rules_compliant": self.rules_compliant,
            "rule_violations": list(self.rule_violations),
            "rule_repairs_applied": list(self.rule_repairs_applied),
            "analysis": self.analyze().to_dict(),
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ProtocolDAG:
        wells = tuple(
            WellDeclaration(
                name=str(w["name"]),
                well_id=int(w["well_id"]),
                init_vol_nl=int(w["init_vol_nl"]),
                cap_vol_nl=int(w["cap_vol_nl"]),
                is_shared_source=bool(w.get("is_shared_source", False)),
            )
            for w in raw.get("wells", [])
        )
        nodes = tuple(
            ProtocolStepNode(
                step_id=int(n["step_id"]),
                op=str(n["op"]),
                description=str(n.get("description", "")),
                reads=tuple(str(r) for r in n.get("reads", [])),
                writes=tuple(str(w) for w in n.get("writes", [])),
                well_deltas=tuple(
                    WellDeltaSpec(
                        well=str(d["well"]),
                        well_id=int(d["well_id"]),
                        delta_vol_nl=int(d["delta_vol_nl"]),
                    )
                    for d in n.get("well_deltas", [])
                ),
                volume_nl=int(n.get("volume_nl", 0)),
                duration_s=int(n.get("duration_s", 1)),
                temp_milli_c=None if n.get("temp_milli_c") is None else int(n["temp_milli_c"]),
                reagent=None if n.get("reagent") is None else str(n["reagent"]),
                branch_id=str(n.get("branch_id", "main")),
                needs_tip=bool(n.get("needs_tip", False)),
                needs_open_cap=bool(n.get("needs_open_cap", False)),
                needs_sealed=bool(n.get("needs_sealed", False)),
                tip_mounted=bool(n.get("tip_mounted", True)),
                cap_open=bool(n.get("cap_open", True)),
                container_sealed=bool(n.get("container_sealed", False)),
                reagent_thawed=bool(n.get("reagent_thawed", True)),
                vague_quantity=n.get("vague_quantity"),
                metadata=dict(n.get("metadata", {})),
            )
            for n in raw.get("nodes", [])
        )
        edges = tuple(
            DependencyEdge(
                src=int(e["src"]),
                dst=int(e["dst"]),
                hazard=str(e.get("hazard", "RAW")),
                resource=str(e.get("resource", "")),
                min_lag_s=int(e.get("min_lag_s", 0)),
                max_lag_s=None if e.get("max_lag_s") is None else int(e["max_lag_s"]),
            )
            for e in raw.get("edges", [])
        )
        res_ids = {str(k): int(v) for k, v in raw.get("resource_ids", {}).items()}
        if not res_ids:
            res_ids = _build_resource_id_table(wells, nodes)
        return cls(
            protocol_id=str(raw.get("protocol_id", "autolab-dag")),
            source_format=str(raw.get("source_format", "autolab-protocol-dag/v1")),
            nodes=nodes,
            edges=edges,
            wells=wells,
            rank_map={int(k): int(v) for k, v in raw.get("rank_map", {}).items()},
            start_times_s={int(k): int(v) for k, v in raw.get("start_times_s", {}).items()},
            resource_ids=res_ids,
            no_unresolved_vague=bool(raw.get("no_unresolved_vague", True)),
            rules_compliant=bool(raw.get("rules_compliant", True)),
            rule_violations=tuple(str(x) for x in raw.get("rule_violations", [])),
            rule_repairs_applied=tuple(str(x) for x in raw.get("rule_repairs_applied", [])),
            schema_version=str(raw.get("schema_version", PROTOCOL_DAG_SCHEMA_VERSION)),
        )

    def to_mermaid(self) -> str:
        lines = ["flowchart TD"]
        for n in self.nodes:
            vol_txt = f" {n.volume_nl / 1000.0:g} uL" if n.volume_nl > 0 else ""
            t_start = self.start_times_s.get(n.step_id, 0)
            lbl = f"S{n.step_id}: {n.op}{vol_txt} (t={t_start}s, d={n.duration_s}s)".replace('"', "'")
            lines.append(f'  S{n.step_id}["{lbl}"]')
        for e in self.edges:
            parts = [e.hazard]
            if e.min_lag_s > 0:
                parts.append(f"min={e.min_lag_s}s")
            if e.max_lag_s is not None:
                parts.append(f"max={e.max_lag_s}s")
            lines.append(f'  S{e.src} -->|"{" ".join(parts)}"| S{e.dst}')
        return "\n".join(lines)

    def to_dot(self) -> str:
        lines = [f'digraph "{self.protocol_id}" {{', "  rankdir=TB;"]
        for n in self.nodes:
            vol_txt = f" {n.volume_nl / 1000.0:g}uL" if n.volume_nl > 0 else ""
            t_start = self.start_times_s.get(n.step_id, 0)
            lbl = f"S{n.step_id}: {n.op}{vol_txt}\\nt={t_start}s ({n.duration_s}s)"
            lines.append(f'  S{n.step_id} [shape=box, label="{lbl}"];')
        for e in self.edges:
            extra = f", max={e.max_lag_s}s" if e.max_lag_s is not None else ""
            lines.append(f'  S{e.src} -> S{e.dst} [label="{e.hazard} (min={e.min_lag_s}s{extra})"];')
        lines.append("}")
        return "\n".join(lines)

    def to_lean_tsv_line(self) -> str:
        """Emit 9-column `DAG` batch TSV wire line compatible with `lab-verify-lean --batch-tsv`."""
        res_map = dict(self.resource_ids) if self.resource_ids else _build_resource_id_table(self.wells, self.nodes)
        shared_str = ",".join(str(wid) for wid in self.shared_source_well_ids) if self.shared_source_well_ids else "_"
        wells_str = ";".join(f"{w.well_id},{w.init_vol_nl},{w.cap_vol_nl}" for w in self.wells) if self.wells else "_"
        node_items: list[str] = []
        for n in self.nodes:
            op_code = STEP_OP_CODES.get(n.op, 99)
            r_ids = [str(res_map[r]) for r in n.reads if r in res_map]
            w_ids = [str(res_map[w]) for w in n.writes if w in res_map]
            d_items = [f"{d.well_id}:{d.delta_vol_nl}" for d in n.well_deltas]
            node_items.append(
                ",".join(
                    [
                        str(n.step_id),
                        str(op_code),
                        "+".join(r_ids) if r_ids else "_",
                        "+".join(w_ids) if w_ids else "_",
                        "+".join(d_items) if d_items else "_",
                        str(max(0, int(n.duration_s))),
                        "1" if n.needs_tip else "0",
                        "1" if n.needs_open_cap else "0",
                        "1" if n.needs_sealed else "0",
                        "1" if n.tip_mounted else "0",
                        "1" if n.cap_open else "0",
                        "1" if n.container_sealed else "0",
                        "1" if n.reagent_thawed else "0",
                    ]
                )
            )
        edge_items = [
            f"{e.src},{e.dst},{max(0, int(e.min_lag_s))},{'_' if e.max_lag_s is None else e.max_lag_s}"
            for e in self.edges
        ]
        ranks_str = ";".join(f"{k}:{v}" for k, v in sorted(self.rank_map.items())) if self.rank_map else "_"
        starts_str = ";".join(f"{k}:{v}" for k, v in sorted(self.start_times_s.items())) if self.start_times_s else "_"
        return "\t".join(
            [
                "DAG",
                "1" if self.no_unresolved_vague else "0",
                "1" if self.rules_compliant else "0",
                shared_str,
                wells_str,
                ";".join(node_items) if node_items else "_",
                ";".join(edge_items) if edge_items else "_",
                ranks_str,
                starts_str,
            ]
        )


def _build_resource_id_table(
    wells: Sequence[WellDeclaration],
    nodes: Sequence[ProtocolStepNode],
) -> dict[str, int]:
    mapping: dict[str, int] = {}
    max_wid = -1
    for w in wells:
        mapping[w.name] = w.well_id
        if w.well_id > max_wid:
            max_wid = w.well_id
    next_id = max(1000, max_wid + 1)
    for n in nodes:
        for d in n.well_deltas:
            if d.well not in mapping:
                mapping[d.well] = d.well_id
                if d.well_id >= next_id:
                    next_id = d.well_id + 1
        for res in (*n.reads, *n.writes):
            if res not in mapping:
                mapping[res] = next_id
                next_id += 1
    return mapping


# ---------------------------------------------------------------------------
# Deterministic Rule Engine & SSA/Bernstein Graph Builder
# ---------------------------------------------------------------------------


def _canonical_op(op: str) -> str:
    aliases = {
        "pickup_tip": "pick_up_tip",
        "pick": "pick_up_tip",
        "droptip": "drop_tip",
        "drop": "drop_tip",
        "open": "open_cap",
        "uncap": "open_cap",
        "close": "close_cap",
        "cap": "close_cap",
        "seal": "seal_plate",
        "xfer": "transfer",
        "add": "transfer",
        "pipette": "transfer",
        "quench": "transfer",
        "aliquot": "transfer",
        "stir": "mix",
        "inc": "incubate",
        "chill": "incubate",
        "cool": "incubate",
        "heat": "incubate",
        "heat_chill": "incubate",
        "wait": "incubate",
        "hold": "incubate",
        "spin": "centrifuge",
        "pcr": "thermocycle",
        "read": "measure",
        "sample": "measure",
    }
    clean = op.strip().lower()
    # Fail closed: never silently coerce unknown operations into "incubate".
    return aliases.get(clean, clean)


def _default_duration_s(op: str) -> int:
    return {
        "pick_up_tip": 2,
        "drop_tip": 2,
        "open_cap": 2,
        "close_cap": 2,
        "seal_plate": 3,
        "thaw": 120,
        "aspirate": 4,
        "dispense": 4,
        "transfer": 5,
        "mix": 10,
        "wash": 12,
        "incubate": 60,
        "vortex": 15,
        "centrifuge": 60,
        "thermocycle": 1800,
        "measure": 10,
    }.get(op, 5)


def _extract_target_wells(step: Mapping[str, Any]) -> list[str]:
    wells: list[str] = []
    if isinstance(step.get("wells"), Sequence) and not isinstance(step.get("wells"), (str, bytes)):
        for w in step["wells"]:
            cw = canonicalize_resource_name(str(w))
            if cw not in wells and not is_shared_source_name(cw) and not is_waste_name(cw):
                wells.append(cw)
    for k in ("dest", "well", "loc", "vessel", "target"):
        val = step.get(k)
        if isinstance(val, str) and val.strip():
            cw = canonicalize_resource_name(val)
            if cw not in wells and not is_shared_source_name(cw) and not is_waste_name(cw):
                wells.append(cw)
    if not wells and isinstance(step.get("source"), str) and step["source"].strip():
        cw = canonicalize_resource_name(step["source"])
        if not is_shared_source_name(cw) and not is_waste_name(cw):
            wells.append(cw)
    return wells


def _toposort_prereq_steps(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    n = len(steps)
    old_ids = [int(s.get("step_id", i)) for i, s in enumerate(steps)]
    id_to_idx = {oid: i for i, oid in enumerate(old_ids)}
    adj: dict[int, list[int]] = {i: [] for i in range(n)}
    indeg = [0] * n
    for i, s in enumerate(steps):
        for pid in s.get("prereq_step_ids", s.get("after_step_ids", [])):
            p_int = int(pid)
            if p_int in id_to_idx and id_to_idx[p_int] != i:
                adj[id_to_idx[p_int]].append(i)
                indeg[i] += 1
    ready = sorted([i for i in range(n) if indeg[i] == 0])
    order: list[int] = []
    while ready:
        u = ready.pop(0)
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                ready.append(v)
                ready.sort()
    for i in range(n):
        if i not in order:
            order.append(i)
    old_to_new = {old_ids[old_pos]: new_pos for new_pos, old_pos in enumerate(order)}
    reordered: list[dict[str, Any]] = []
    for new_pos, old_pos in enumerate(order):
        cp = dict(steps[old_pos])
        old_p = [int(p) for p in cp.get("prereq_step_ids", cp.get("after_step_ids", []))]
        cp["prereq_step_ids"] = [old_to_new[p] for p in old_p if p in old_to_new]
        cp.pop("after_step_ids", None)
        cp["step_id"] = new_pos
        reordered.append(cp)
    return reordered


def apply_deterministic_rules(
    raw_steps: Sequence[Mapping[str, Any]],
    *,
    pip_min_nl: int = DEFAULT_PIP_MIN_NL,
    pip_max_nl: int = DEFAULT_PIP_MAX_NL,
    auto_repair: bool = True,
    initial_well_states: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], bool, bool, list[str], list[str]]:
    """Run deterministic unit canonicalization, vague-quantity check, retroactive ordering, hygiene, and pipette splitting."""
    violations: list[str] = []
    repairs: list[str] = []
    steps: list[dict[str, Any]] = []

    # 1. Unit canonicalization & 2. Vague quantity detection
    for idx, raw in enumerate(raw_steps):
        s = dict(raw)
        sid = int(s.get("step_id", idx))
        op = _canonical_op(str(s.get("op") or s.get("type") or ""))
        s["op"] = op
        if op not in STEP_OP_CODES:
            violations.append(f"step {sid}: unknown operation {op!r}")

        desc = str(s.get("description", ""))
        vague = s.get("vague_quantity") or detect_vague_quantity(desc)
        if vague:
            s["vague_quantity"] = str(vague)
            s["volume_nl"] = 0
            violations.append(f"step {sid}: unresolved vague quantity {vague!r}")
        elif "volume_nl" in s and s["volume_nl"] is not None and not isinstance(s["volume_nl"], bool):
            vnl = int(s["volume_nl"])
            if vnl < 0:
                violations.append(f"step {sid}: negative volume_nl {vnl}")
            s["volume_nl"] = vnl
        elif any(k in s for k in ("volume", "vol", "volume_ul")):
            rv = s.get("volume", s.get("vol", s.get("volume_ul")))
            unit = s.get("unit") or ("uL" if "volume_ul" in s else None)
            ok, vnl, err = parse_volume_to_nl(rv, unit)
            if not ok:
                if err and "vague quantity" in err:
                    s["vague_quantity"] = detect_vague_quantity(str(rv)) or str(rv)
                violations.append(f"step {sid}: {err}")
                s["volume_nl"] = 0
            else:
                if vnl < 0 or (op in LIQUID_OPS and vnl == 0):
                    violations.append(f"step {sid}: non-positive liquid volume {vnl} nL")
                s["volume_nl"] = vnl
                if isinstance(rv, str):
                    repairs.append(f"step {sid}: canonicalized volume {rv!r} -> {vnl} nL")
        else:
            s["volume_nl"] = int(s.get("volume_nl", 0))
            if op in LIQUID_OPS and not s.get("well_deltas"):
                violations.append(f"step {sid}: missing volume on liquid op {op!r}")

        if "duration_s" in s and isinstance(s["duration_s"], int) and not isinstance(s["duration_s"], bool):
            if s["duration_s"] < 0:
                violations.append(f"step {sid}: negative duration_s {s['duration_s']}")
        elif any(k in s for k in ("duration", "time", "duration_s")):
            rd = s.get("duration", s.get("time", s.get("duration_s")))
            ok_d, ds, err_d = parse_duration_to_s(rd, s.get("duration_unit"))
            if not ok_d:
                violations.append(f"step {sid}: {err_d}")
                s["duration_s"] = 1
            else:
                s["duration_s"] = max(1, ds) if ds > 0 else (0 if op == "incubate" else 1)
                if isinstance(rd, str):
                    repairs.append(f"step {sid}: canonicalized duration {rd!r} -> {s['duration_s']} s")
        else:
            s["duration_s"] = _default_duration_s(op)

        if any(k in s for k in ("temp", "temperature", "temp_c")) and s.get("temp_milli_c") is None:
            rt = s.get("temp", s.get("temperature", s.get("temp_c")))
            if rt is not None:
                ok_t, mc, err_t = parse_temperature_to_milli_c(rt)
                if not ok_t:
                    violations.append(f"step {sid}: {err_t}")
                else:
                    s["temp_milli_c"] = mc
                    if isinstance(rt, str):
                        repairs.append(f"step {sid}: canonicalized temperature {rt!r} -> {mc} mC")

        steps.append(s)

    no_vague = not any(bool(s.get("vague_quantity")) for s in steps)

    # 3. Retroactive clause / prerequisite reordering
    id_pos = {int(s.get("step_id", i)): i for i, s in enumerate(steps)}
    has_inverted_prereq = any(
        id_pos.get(int(p), -1) > i
        for i, s in enumerate(steps)
        for p in s.get("prereq_step_ids", s.get("after_step_ids", []))
    )
    if has_inverted_prereq:
        if auto_repair:
            steps = _toposort_prereq_steps(steps)
            repairs.append("reordered retroactive prerequisite clauses into causal order")
        else:
            violations.append("retroactive prerequisite appears after dependent step")

    # 4. Tip hygiene & 5. Cap/Seal/Thaw interlocks & 6. Pipette stroke capacity
    has_tip_ops = any(s["op"] in {"pick_up_tip", "drop_tip"} for s in steps)
    tip_mounted = not has_tip_ops
    well_sealed: dict[str, bool] = {}
    well_cap_open: dict[str, bool] = {}
    well_thawed: dict[str, bool] = {}
    if initial_well_states:
        for rw, st_cfg in initial_well_states.items():
            cw = canonicalize_resource_name(rw)
            well_sealed[cw] = bool(st_cfg.get("sealed", False))
            well_cap_open[cw] = not well_sealed[cw]
            well_thawed[cw] = not bool(st_cfg.get("frozen", False))

    hygiene_steps: list[dict[str, Any]] = []
    for idx, orig in enumerate(steps):
        s = dict(orig)
        op = s["op"]
        sid = int(s.get("step_id", idx))
        branch = str(s.get("branch_id", "main"))
        targets = _extract_target_wells(s)

        if op == "pick_up_tip":
            if tip_mounted and has_tip_ops:
                if auto_repair:
                    hygiene_steps.append({"op": "drop_tip", "branch_id": branch, "duration_s": 2, "tip_mounted": True, "description": "auto-drop tip"})
                    repairs.append(f"inserted drop_tip before double pick_up_tip at step {sid}")
                else:
                    violations.append(f"step {sid}: double pick_up_tip")
            tip_mounted = True
            s["tip_mounted"] = True
            hygiene_steps.append(s)
            continue

        if op == "drop_tip":
            if not tip_mounted and has_tip_ops:
                if auto_repair:
                    repairs.append(f"removed redundant drop_tip at step {sid}")
                    continue
                violations.append(f"step {sid}: drop_tip without mounted tip")
            s["tip_mounted"] = tip_mounted
            tip_mounted = False
            hygiene_steps.append(s)
            continue

        if op == "open_cap":
            for w in targets:
                well_cap_open[w] = True
                well_sealed[w] = False
            s["cap_open"] = True
            s["container_sealed"] = False
            hygiene_steps.append(s)
            continue

        if op in {"close_cap", "seal_plate"}:
            for w in targets:
                well_cap_open[w] = False
                well_sealed[w] = True
            s["cap_open"] = False
            s["container_sealed"] = True
            hygiene_steps.append(s)
            continue

        if op == "thaw":
            for w in targets:
                well_thawed[w] = True
            if s.get("source"):
                well_thawed[canonicalize_resource_name(str(s["source"]))] = True
            s["reagent_thawed"] = True
            hygiene_steps.append(s)
            continue

        if op in LIQUID_OPS:
            s["needs_tip"] = True
            s["needs_open_cap"] = True
            if s.get("tip_mounted") is False or (has_tip_ops and not tip_mounted):
                if auto_repair:
                    if has_tip_ops and not tip_mounted:
                        hygiene_steps.append({"op": "pick_up_tip", "branch_id": branch, "duration_s": 2, "tip_mounted": False, "description": "auto-pick tip"})
                        tip_mounted = True
                    s["tip_mounted"] = True
                    repairs.append(f"step {sid}: ensured clean tip mounted before {op}")
                else:
                    s["tip_mounted"] = False
                    violations.append(f"step {sid}: {op} without mounted tip")
            else:
                s["tip_mounted"] = True

            src_c = canonicalize_resource_name(str(s.get("source", ""))) if s.get("source") else ""
            is_frozen = (
                s.get("reagent_thawed") is False
                or (src_c and not well_thawed.get(src_c, True))
                or any(not well_thawed.get(w, True) for w in targets)
            )
            if op in ASPIRATE_LIKE_OPS and is_frozen:
                if auto_repair:
                    thaw_w = src_c or (targets[0] if targets else "plate:A1")
                    hygiene_steps.append({"op": "thaw", "well": thaw_w, "branch_id": branch, "duration_s": 120, "reagent_thawed": True, "description": f"auto-thaw {thaw_w}"})
                    well_thawed[thaw_w] = True
                    for w in targets:
                        well_thawed[w] = True
                    s["reagent_thawed"] = True
                    repairs.append(f"step {sid}: inserted thaw before {op}")
                else:
                    s["reagent_thawed"] = False
                    violations.append(f"step {sid}: frozen container during {op}")

            is_sealed_or_closed = (
                s.get("cap_open") is False
                or s.get("container_sealed") is True
                or (src_c and well_sealed.get(src_c, False))
                or any(well_sealed.get(w, False) or not well_cap_open.get(w, True) for w in targets)
            )
            if is_sealed_or_closed:
                if auto_repair:
                    for w in ([src_c] if src_c and well_sealed.get(src_c, False) else []) + targets:
                        if well_sealed.get(w, False) or not well_cap_open.get(w, True):
                            hygiene_steps.append({"op": "open_cap", "well": w, "branch_id": branch, "duration_s": 2, "cap_open": True, "container_sealed": False, "description": f"auto-open {w}"})
                            well_cap_open[w] = True
                            well_sealed[w] = False
                    s["cap_open"] = True
                    s["container_sealed"] = False
                    repairs.append(f"step {sid}: opened sealed container before {op}")
                else:
                    violations.append(f"step {sid}: {op} through sealed/closed cap")
            else:
                s["cap_open"] = True
                s["container_sealed"] = False

            # Pipette stroke range check / multi-stroke splitting
            vnl = int(s.get("volume_nl", 0))
            if no_vague and vnl > 0:
                if vnl < pip_min_nl:
                    violations.append(f"step {sid}: volume {vnl} nL < pip_min {pip_min_nl} nL")
                elif vnl > pip_max_nl:
                    if auto_repair and op in {"transfer", "aspirate", "dispense"}:
                        strokes = math.ceil(vnl / pip_max_nl)
                        base_v = vnl // strokes
                        rem_v = vnl % strokes
                        for k in range(strokes):
                            sub = dict(s)
                            sub["volume_nl"] = base_v + (1 if k < rem_v else 0)
                            sub["description"] = f"{s.get('description', op)} [stroke {k + 1}/{strokes}]".strip()
                            hygiene_steps.append(sub)
                        repairs.append(f"step {sid}: split {vnl} nL into {strokes} strokes <= {pip_max_nl} nL")
                        continue
                    violations.append(f"step {sid}: volume {vnl} nL > pip_max {pip_max_nl} nL")

        elif op in AGITATION_OR_THERMAL_OPS:
            s["needs_sealed"] = True
            explicit_open = (s.get("container_sealed") is False and "container_sealed" in orig) or (
                s.get("cap_open") is True and "cap_open" in orig
            )
            open_vessel = any(not well_sealed.get(w, False) for w in targets)
            if explicit_open or open_vessel:
                if auto_repair:
                    seal_targets = targets or ["plate:A1"]
                    hygiene_steps.append(
                        {
                            "op": "seal_plate",
                            "wells": list(seal_targets),
                            "well": seal_targets[0],
                            "branch_id": branch,
                            "duration_s": 3,
                            "cap_open": False,
                            "container_sealed": True,
                            "description": f"auto-seal before {op}",
                        }
                    )
                    for w in seal_targets:
                        well_sealed[w] = True
                        well_cap_open[w] = False
                    s["cap_open"] = False
                    s["container_sealed"] = True
                    repairs.append(f"step {sid}: inserted seal_plate before {op}")
                else:
                    s["cap_open"] = True
                    s["container_sealed"] = False
                    violations.append(f"step {sid}: unsealed {op}")
            else:
                s["cap_open"] = False
                s["container_sealed"] = True

        elif op == "incubate" and (s.get("temp_milli_c") or 25_000) >= 80_000:
            # High-temperature incubation (>= 80 C) also requires sealed container against evaporation
            if any(not well_sealed.get(w, False) for w in targets):
                if auto_repair:
                    seal_targets = targets or ["plate:A1"]
                    hygiene_steps.append(
                        {
                            "op": "seal_plate",
                            "wells": list(seal_targets),
                            "well": seal_targets[0],
                            "branch_id": branch,
                            "duration_s": 3,
                            "cap_open": False,
                            "container_sealed": True,
                            "description": "auto-seal before high-temp incubation",
                        }
                    )
                    for w in seal_targets:
                        well_sealed[w] = True
                        well_cap_open[w] = False
                    repairs.append(f"step {sid}: sealed vessel before >=80C incubation")
                else:
                    violations.append(f"step {sid}: high-temp incubation >=80C requires sealed container")

        hygiene_steps.append(s)

    for i, st in enumerate(hygiene_steps):
        st["step_id"] = i

    non_vague_violations = [v for v in violations if "vague quantity" not in v]
    rules_ok = len(non_vague_violations) == 0
    return hygiene_steps, no_vague, rules_ok, violations, repairs


def build_protocol_dag(
    steps_or_spec: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    *,
    protocol_id: str = "autolab-dag",
    source_format: str = "steps",
    initial_wells: Mapping[str, Mapping[str, Any] | int] | None = None,
    apply_rules: bool = True,
    auto_repair_rules: bool = True,
    pip_min_nl: int = DEFAULT_PIP_MIN_NL,
    pip_max_nl: int = DEFAULT_PIP_MAX_NL,
    reduce_transitive: bool = True,
    extra_rule_violations: Sequence[str] = (),
) -> ProtocolDAG:
    """Build a canonical `ProtocolDAG` with SSA/Bernstein edges, Hasse reduction, and Bellman-Ford schedule."""
    if isinstance(steps_or_spec, Mapping):
        if steps_or_spec.get("schema_version") == PROTOCOL_DAG_SCHEMA_VERSION and "nodes" in steps_or_spec:
            return ProtocolDAG.from_dict(steps_or_spec)
        raw_steps = list(steps_or_spec.get("steps", []))
        protocol_id = str(steps_or_spec.get("protocol_id", protocol_id))
        source_format = str(steps_or_spec.get("source_format", source_format))
        if initial_wells is None and isinstance(steps_or_spec.get("wells"), Mapping):
            initial_wells = steps_or_spec["wells"]
    else:
        raw_steps = list(steps_or_spec)

    well_states_hint: dict[str, Mapping[str, Any]] = {}
    if initial_wells:
        for k, v in initial_wells.items():
            if isinstance(v, Mapping):
                well_states_hint[k] = v

    if apply_rules:
        proc_steps, no_vague, rules_ok, violations, repairs = apply_deterministic_rules(
            raw_steps,
            pip_min_nl=pip_min_nl,
            pip_max_nl=pip_max_nl,
            auto_repair=auto_repair_rules,
            initial_well_states=well_states_hint,
        )
    else:
        proc_steps = [dict(s, step_id=i) for i, s in enumerate(raw_steps)]
        no_vague = not any(bool(s.get("vague_quantity")) for s in proc_steps)
        rules_ok = True
        violations = []
        repairs = []

    if extra_rule_violations:
        violations = list(extra_rule_violations) + violations
        rules_ok = False

    well_cfgs: dict[str, dict[str, Any]] = {}
    if initial_wells:
        for rname, cfg in initial_wells.items():
            cname = canonicalize_resource_name(rname)
            shared_def = is_shared_source_name(cname)
            default_cap = (
                DEFAULT_RESERVOIR_CAP_NL
                if shared_def
                else (
                    DEFAULT_WASTE_CAP_NL
                    if is_waste_name(cname)
                    else (DEFAULT_VESSEL_CAP_NL if is_synthesis_vessel_name(cname) else DEFAULT_WELL_CAP_NL)
                )
            )
            if isinstance(cfg, int):
                well_cfgs[cname] = {
                    "init_vol_nl": cfg,
                    "cap_vol_nl": max(cfg, default_cap),
                    "is_shared_source": shared_def,
                }
            else:
                init_nl = int(cfg.get("init_vol_nl", int(round(float(cfg.get("init_vol_ul", 0.0)) * 1_000))))
                cap_nl = int(cfg.get("cap_vol_nl", int(round(float(cfg.get("cap_vol_ul", default_cap / 1_000.0)) * 1_000))))
                well_cfgs[cname] = {
                    "init_vol_nl": init_nl,
                    "cap_vol_nl": cap_nl,
                    "is_shared_source": bool(cfg.get("is_shared_source", shared_def)),
                }

    def _ensure_well(wname: str) -> int:
        if wname not in well_cfgs:
            sh = is_shared_source_name(wname)
            wa = is_waste_name(wname)
            ve = is_synthesis_vessel_name(wname)
            well_cfgs[wname] = {
                "init_vol_nl": DEFAULT_RESERVOIR_INIT_NL if sh else 0,
                "cap_vol_nl": DEFAULT_RESERVOIR_CAP_NL if sh else (DEFAULT_WASTE_CAP_NL if wa else (DEFAULT_VESSEL_CAP_NL if ve else DEFAULT_WELL_CAP_NL)),
                "is_shared_source": sh,
            }
        if "well_id" not in well_cfgs[wname]:
            well_cfgs[wname]["well_id"] = sum(1 for v in well_cfgs.values() if "well_id" in v)
        return int(well_cfgs[wname]["well_id"])

    for wname in list(well_cfgs.keys()):
        _ensure_well(wname)

    nodes: list[ProtocolStepNode] = []
    explicit_prereqs: dict[int, list[tuple[int, int, int | None]]] = {}
    has_tip_ops = any(str(s.get("op")) in {"pick_up_tip", "drop_tip"} for s in proc_steps)

    for idx, s in enumerate(proc_steps):
        sid = int(s.get("step_id", idx))
        op = _canonical_op(str(s.get("op", "incubate")))
        vnl = int(s.get("volume_nl", 0))
        dur_s = max(0, int(s.get("duration_s", _default_duration_s(op))))
        branch = str(s.get("branch_id", "main"))

        reads = [str(r) for r in s.get("reads", [])]
        writes = [str(w) for w in s.get("writes", [])]
        deltas: list[WellDeltaSpec] = []

        if s.get("well_deltas"):
            for d in s["well_deltas"]:
                cw = canonicalize_resource_name(str(d["well"]))
                wid = _ensure_well(cw)
                deltas.append(WellDeltaSpec(well=cw, well_id=wid, delta_vol_nl=int(d["delta_vol_nl"])))
        elif op == "transfer":
            src = canonicalize_resource_name(str(s.get("source", s.get("reagent", "res:stock"))))
            dst = canonicalize_resource_name(str(s.get("dest", s.get("well", s.get("vessel", "plate:A1")))))
            src_id = _ensure_well(src)
            dst_id = _ensure_well(dst)
            if vnl != 0:
                deltas.append(WellDeltaSpec(well=src, well_id=src_id, delta_vol_nl=-vnl))
                deltas.append(WellDeltaSpec(well=dst, well_id=dst_id, delta_vol_nl=vnl))
            if src not in reads:
                reads.append(src)
            if not well_cfgs[src]["is_shared_source"] and src not in writes:
                writes.append(src)
            if dst not in writes:
                writes.append(dst)
        elif op == "aspirate":
            loc = canonicalize_resource_name(str(s.get("source", s.get("loc", s.get("well", "res:stock")))))
            lid = _ensure_well(loc)
            if vnl != 0:
                deltas.append(WellDeltaSpec(well=loc, well_id=lid, delta_vol_nl=-vnl))
            if loc not in reads:
                reads.append(loc)
            if not well_cfgs[loc]["is_shared_source"] and loc not in writes:
                writes.append(loc)
            barrel = f"pipette:barrel:{branch}"
            if barrel not in writes:
                writes.append(barrel)
        elif op == "dispense":
            loc = canonicalize_resource_name(str(s.get("dest", s.get("loc", s.get("well", "plate:A1")))))
            lid = _ensure_well(loc)
            if vnl != 0:
                deltas.append(WellDeltaSpec(well=loc, well_id=lid, delta_vol_nl=vnl))
            if loc not in writes:
                writes.append(loc)
            barrel = f"pipette:barrel:{branch}"
            if barrel not in reads:
                reads.append(barrel)
            if barrel not in writes:
                writes.append(barrel)
        elif op == "wash":
            src = canonicalize_resource_name(str(s.get("source", s.get("reagent", "res:wash_solvent"))))
            dst = canonicalize_resource_name(str(s.get("dest", s.get("well", s.get("vessel", "plate:A1")))))
            src_id = _ensure_well(src)
            _ensure_well(dst)
            waste_id = _ensure_well("waste")
            if vnl != 0:
                deltas.append(WellDeltaSpec(well=src, well_id=src_id, delta_vol_nl=-vnl))
                deltas.append(WellDeltaSpec(well="waste", well_id=waste_id, delta_vol_nl=vnl))
            if src not in reads:
                reads.append(src)
            if dst not in reads:
                reads.append(dst)
            if dst not in writes:
                writes.append(dst)
        elif op in {"mix", "incubate", "vortex", "centrifuge", "thermocycle", "open_cap", "close_cap", "seal_plate", "thaw"}:
            targets = _extract_target_wells(s) or ["plate:A1"]
            for tw in targets:
                _ensure_well(tw)
                if tw not in reads:
                    reads.append(tw)
                if tw not in writes:
                    writes.append(tw)
        elif op == "measure":
            targets = _extract_target_wells(s) or ["plate:A1"]
            for tw in targets:
                _ensure_well(tw)
                if tw not in reads:
                    reads.append(tw)
        elif op in {"pick_up_tip", "drop_tip"}:
            tip_r = f"pipette:tip:{branch}"
            if tip_r not in writes:
                writes.append(tip_r)

        if has_tip_ops and op in LIQUID_OPS:
            tip_r = f"pipette:tip:{branch}"
            if tip_r not in reads:
                reads.append(tip_r)

        min_l = int(s.get("min_lag_s", 0))
        max_l = None if s.get("max_lag_s") is None else int(s["max_lag_s"])
        for pid in s.get("prereq_step_ids", []):
            explicit_prereqs.setdefault(sid, []).append((int(pid), min_l, max_l))

        nodes.append(
            ProtocolStepNode(
                step_id=sid,
                op=op,
                description=str(s.get("description", "")),
                reads=tuple(reads),
                writes=tuple(writes),
                well_deltas=tuple(deltas),
                volume_nl=vnl,
                duration_s=dur_s,
                temp_milli_c=None if s.get("temp_milli_c") is None else int(s["temp_milli_c"]),
                reagent=None if s.get("reagent") is None else str(s["reagent"]),
                branch_id=branch,
                needs_tip=bool(s.get("needs_tip", op in LIQUID_OPS)),
                needs_open_cap=bool(s.get("needs_open_cap", op in LIQUID_OPS)),
                needs_sealed=bool(s.get("needs_sealed", op in AGITATION_OR_THERMAL_OPS)),
                tip_mounted=bool(s.get("tip_mounted", True)),
                cap_open=bool(s.get("cap_open", op not in AGITATION_OR_THERMAL_OPS and op not in {"close_cap", "seal_plate"})),
                container_sealed=bool(s.get("container_sealed", op in AGITATION_OR_THERMAL_OPS or op in {"close_cap", "seal_plate"})),
                reagent_thawed=bool(s.get("reagent_thawed", True)),
                vague_quantity=s.get("vague_quantity"),
                metadata={k: v for k, v in s.items() if k in {"min_lag_s", "max_lag_s", "quench_deadline_s"}},
            )
        )

    wells = tuple(
        WellDeclaration(
            name=wname,
            well_id=int(cfg["well_id"]),
            init_vol_nl=int(cfg["init_vol_nl"]),
            cap_vol_nl=int(cfg["cap_vol_nl"]),
            is_shared_source=bool(cfg["is_shared_source"]),
        )
        for wname, cfg in sorted(well_cfgs.items(), key=lambda kv: int(kv[1]["well_id"]))
    )
    res_ids = _build_resource_id_table(wells, nodes)
    shared_names = {w.name for w in wells if w.is_shared_source}
    raw_edges = synthesize_ssa_edges(nodes, shared_source_names=shared_names, explicit_prereqs=explicit_prereqs)
    final_edges = compute_transitive_reduction(nodes, raw_edges) if reduce_transitive else raw_edges
    ranks = compute_topological_ranks(nodes, final_edges)
    _, starts = solve_temporal_schedule(nodes, final_edges)

    return ProtocolDAG(
        protocol_id=protocol_id,
        source_format=source_format,
        nodes=tuple(nodes),
        edges=final_edges,
        wells=wells,
        rank_map=ranks,
        start_times_s=starts,
        resource_ids=res_ids,
        no_unresolved_vague=no_vague,
        rules_compliant=rules_ok,
        rule_violations=tuple(violations),
        rule_repairs_applied=tuple(repairs),
    )


def _is_pure_shared_drain(shared_names: set[str], node: ProtocolStepNode, res: str) -> bool:
    if res not in shared_names or res in node.writes:
        return False
    return all(d.delta_vol_nl <= 0 for d in node.well_deltas if d.well == res)


def _effective_writes(node: ProtocolStepNode) -> list[str]:
    out = list(node.writes)
    for d in node.well_deltas:
        if d.delta_vol_nl != 0 and d.well not in out:
            out.append(d.well)
    return out


def synthesize_ssa_edges(
    nodes: Sequence[ProtocolStepNode],
    *,
    shared_source_names: set[str] | None = None,
    explicit_prereqs: Mapping[int, Sequence[tuple[int, int, int | None]]] | None = None,
) -> tuple[DependencyEdge, ...]:
    shared = shared_source_names or set()
    by_id = {n.step_id: n for n in nodes}
    edge_map: dict[tuple[int, int], DependencyEdge] = {}

    def _put(u: int, v: int, haz: str, res: str, min_l: int = 0, max_l: int | None = None) -> None:
        if u == v:
            return
        cur = edge_map.get((u, v))
        if cur is None:
            edge_map[(u, v)] = DependencyEdge(u, v, haz, res, max(0, min_l), max_l)
        else:
            ml = max(cur.min_lag_s, max(0, min_l))
            xl = max_l if cur.max_lag_s is None else (cur.max_lag_s if max_l is None else min(cur.max_lag_s, max_l))
            edge_map[(u, v)] = DependencyEdge(u, v, cur.hazard, cur.resource or res, ml, xl)

    last_writer: dict[str, int] = {}
    readers_since: dict[str, list[int]] = {}

    for node in nodes:
        sid = node.step_id
        r_set = list(node.reads)
        w_set = _effective_writes(node)
        min_l = int(node.metadata.get("min_lag_s", 0))
        max_l = (
            int(node.metadata["max_lag_s"])
            if node.metadata.get("max_lag_s") is not None
            else (
                int(node.metadata["quench_deadline_s"])
                if node.metadata.get("quench_deadline_s") is not None
                else None
            )
        )

        for res in r_set:
            if res in last_writer:
                pw = last_writer[res]
                if not (_is_pure_shared_drain(shared, by_id[pw], res) and _is_pure_shared_drain(shared, node, res)):
                    _put(pw, sid, "RAW", res, min_l, max_l)

        for res in w_set:
            for pr in readers_since.get(res, []):
                if pr != sid and not (_is_pure_shared_drain(shared, by_id[pr], res) and _is_pure_shared_drain(shared, node, res)):
                    _put(pr, sid, "WAR", res, min_l, max_l)
            if res in last_writer and last_writer[res] != sid:
                pw = last_writer[res]
                if not (_is_pure_shared_drain(shared, by_id[pw], res) and _is_pure_shared_drain(shared, node, res)):
                    _put(pw, sid, "WAW", res, min_l, max_l)

        for res in r_set:
            if not _is_pure_shared_drain(shared, node, res):
                readers_since.setdefault(res, []).append(sid)
        for res in w_set:
            if not _is_pure_shared_drain(shared, node, res):
                last_writer[res] = sid
                readers_since[res] = []

    if explicit_prereqs:
        for dst_id, plist in explicit_prereqs.items():
            for src_id, min_l, max_l in plist:
                _put(src_id, dst_id, "TEMPORAL", "explicit", min_l, max_l)

    return tuple(sorted(edge_map.values(), key=lambda e: (e.src, e.dst)))


def compute_topological_ranks(
    nodes: Sequence[ProtocolStepNode],
    edges: Sequence[DependencyEdge],
) -> dict[int, int]:
    ids = [n.step_id for n in nodes]
    adj: dict[int, list[int]] = {i: [] for i in ids}
    indeg: dict[int, int] = {i: 0 for i in ids}
    for e in edges:
        if e.src in adj and e.dst in adj:
            adj[e.src].append(e.dst)
            indeg[e.dst] += 1
    rank = {i: 0 for i in ids}
    ready = sorted([i for i, d in indeg.items() if d == 0])
    while ready:
        u = ready.pop(0)
        for v in adj[u]:
            if rank[u] + 1 > rank[v]:
                rank[v] = rank[u] + 1
            indeg[v] -= 1
            if indeg[v] == 0:
                ready.append(v)
                ready.sort()
    return rank


def compute_transitive_reduction(
    nodes: Sequence[ProtocolStepNode],
    edges: Sequence[DependencyEdge],
) -> tuple[DependencyEdge, ...]:
    ranks = compute_topological_ranks(nodes, edges)
    if any(ranks.get(e.src, 0) >= ranks.get(e.dst, 0) for e in edges):
        return tuple(edges)
    node_ids = {n.step_id for n in nodes}
    adj: dict[int, set[int]] = {nid: set() for nid in node_ids}
    for e in edges:
        if e.src in adj and e.dst in adj and e.src != e.dst:
            adj[e.src].add(e.dst)
    dur_map = {n.step_id: n.duration_s for n in nodes}
    edge_lookup = {(e.src, e.dst): e for e in edges}
    ordered = sorted(node_ids, key=lambda nid: ranks.get(nid, 0))

    kept: list[DependencyEdge] = []
    for e in edges:
        if e.max_lag_s is not None:
            kept.append(e)
            continue
        reach: dict[int, int] = {}
        for w in adj.get(e.src, ()):
            if w != e.dst:
                ew = edge_lookup[(e.src, w)]
                reach[w] = dur_map.get(e.src, 0) + ew.min_lag_s
        for mid in ordered:
            if mid not in reach:
                continue
            for nxt in adj.get(mid, ()):
                em = edge_lookup[(mid, nxt)]
                cand = reach[mid] + dur_map.get(mid, 0) + em.min_lag_s
                if cand > reach.get(nxt, -1):
                    reach[nxt] = cand
        if e.dst in reach and reach[e.dst] >= dur_map.get(e.src, 0) + e.min_lag_s:
            continue
        kept.append(e)
    return tuple(kept)


def solve_temporal_schedule(
    nodes: Sequence[ProtocolStepNode],
    edges: Sequence[DependencyEdge],
) -> tuple[bool, dict[int, int]]:
    ids = [n.step_id for n in nodes]
    dur = {n.step_id: max(0, int(n.duration_s)) for n in nodes}
    start_s = {i: 0 for i in ids}
    if not ids:
        return True, start_s
    max_iters = len(ids) + 1
    feasible = True
    for it in range(max_iters + 1):
        changed = False
        for e in edges:
            if e.src not in dur or e.dst not in dur:
                continue
            d_src = dur[e.src]
            req_dst = start_s[e.src] + d_src + max(0, int(e.min_lag_s))
            if req_dst > start_s[e.dst]:
                start_s[e.dst] = req_dst
                changed = True
            if e.max_lag_s is not None:
                req_src = start_s[e.dst] - d_src - int(e.max_lag_s)
                if req_src > start_s[e.src]:
                    start_s[e.src] = req_src
                    changed = True
        if not changed:
            break
        if it == max_iters:
            feasible = False
    return feasible, start_s


def analyze_protocol_dag(dag: ProtocolDAG) -> DAGAnalysisReport:
    if not dag.nodes:
        return DAGAnalysisReport(0, 0, 0, (), 0, 0, 0, 0, 1.0, ())
    layers: dict[int, list[int]] = {}
    for n in dag.nodes:
        layers.setdefault(dag.rank_map.get(n.step_id, 0), []).append(n.step_id)
    wavefronts = tuple(tuple(sorted(layers[r])) for r in sorted(layers))
    max_w = max((len(w) for w in wavefronts), default=0)
    serial_s = sum(max(0, n.duration_s) for n in dag.nodes) + sum(max(0, e.min_lag_s) for e in dag.edges)
    makespan = max((dag.start_times_s.get(n.step_id, 0) + max(0, n.duration_s) for n in dag.nodes), default=0)

    dur = {n.step_id: max(0, n.duration_s) for n in dag.nodes}
    pred: dict[int, int] = {}
    for e in dag.edges:
        if (
            e.src in dur
            and e.dst in dur
            and dag.start_times_s.get(e.src, 0) + dur[e.src] + max(0, e.min_lag_s)
            == dag.start_times_s.get(e.dst, 0)
        ):
            pred[e.dst] = e.src
    sink = max(dag.nodes, key=lambda n: (dag.start_times_s.get(n.step_id, 0) + dur[n.step_id], n.step_id)).step_id
    cp_rev = [sink]
    seen = {sink}
    cur = sink
    while cur in pred and pred[cur] not in seen:
        cur = pred[cur]
        seen.add(cur)
        cp_rev.append(cur)
    hasse = compute_transitive_reduction(dag.nodes, dag.edges)
    return DAGAnalysisReport(
        node_count=len(dag.nodes),
        edge_count=len(dag.edges),
        hasse_edge_count=len(hasse),
        wavefronts=wavefronts,
        depth=len(wavefronts),
        max_parallel_width=max_w,
        serial_duration_s=serial_s,
        critical_path_makespan_s=makespan,
        parallel_speedup=float(serial_s) / float(max(1, makespan)) if makespan > 0 else 1.0,
        critical_path_nodes=tuple(reversed(cp_rev)),
    )


# ---------------------------------------------------------------------------
# Formal Verifier Matching `LabVerifyLean.verifyProtocolDAG` Bit-for-Bit
# ---------------------------------------------------------------------------


def verify_protocol_dag(dag_or_dict: ProtocolDAG | Mapping[str, Any]) -> DAGVerdict:
    dag = ProtocolDAG.from_dict(dag_or_dict) if not isinstance(dag_or_dict, ProtocolDAG) else dag_or_dict
    step_ids = [n.step_id for n in dag.nodes]
    step_set = set(step_ids)

    # 1. Structural well-formedness
    if (
        not dag.nodes
        or len(step_ids) != len(step_set)
        or not all(n.op in STEP_OP_CODES for n in dag.nodes)
        or not all(e.src in step_set and e.dst in step_set for e in dag.edges)
    ):
        return DAGVerdict(
            False,
            "dag_well_formed_graph",
            "protocol DAG is empty, has duplicate step IDs, unknown op, or dangling edge endpoints",
            dag.rule_violations,
        )

    # 2. Deterministic rules & no unresolved vague quantities
    if not dag.no_unresolved_vague or any(bool(n.vague_quantity) for n in dag.nodes) or not dag.rules_compliant:
        msg = dag.rule_violations[0] if dag.rule_violations else "deterministic rule or vague-quantity check failed"
        return DAGVerdict(False, "dag_deterministic_rule_violation", msg, dag.rule_violations or (msg,))

    # 3. Topological rank witness (`rank(src) < rank(dst)`)
    for e in dag.edges:
        if not (dag.rank_map.get(e.src, 0) < dag.rank_map.get(e.dst, 0)):
            msg = f"edge {e.src} -> {e.dst} violates strict topological rank ({dag.rank_map.get(e.src, 0)} >= {dag.rank_map.get(e.dst, 0)})"
            return DAGVerdict(False, "dag_topological_cycle_or_rank_fault", msg, (msg,))

    # 4. Bernstein hazard completeness & confluence
    res_map = dict(dag.resource_ids) if dag.resource_ids else _build_resource_id_table(dag.wells, dag.nodes)
    shared_ids = set(dag.shared_source_well_ids)
    fuel = len(dag.nodes) + len(dag.edges)
    adj: dict[int, list[int]] = {}
    for e in dag.edges:
        adj.setdefault(e.src, []).append(e.dst)
    reach: dict[int, set[int]] = {}
    for u_id in step_ids:
        frontier = list(adj.get(u_id, ()))
        seen_r = set(frontier)
        hops = 0
        while frontier and hops < fuel:
            nxt: list[int] = []
            for c in frontier:
                for d in adj.get(c, ()):
                    if d not in seen_r:
                        seen_r.add(d)
                        nxt.append(d)
            frontier = nxt
            hops += 1
        reach[u_id] = seen_r

    def _ew_ids(n: ProtocolStepNode) -> list[int]:
        return [res_map[w] for w in n.writes if w in res_map] + [d.well_id for d in n.well_deltas if d.delta_vol_nl != 0]

    def _r_ids(n: ProtocolStepNode) -> list[int]:
        return [res_map[r] for r in n.reads if r in res_map]

    def _pure_drain(n: ProtocolStepNode, rid: int) -> bool:
        if rid not in shared_ids or any(res_map.get(w) == rid for w in n.writes):
            return False
        return all(d.delta_vol_nl <= 0 for d in n.well_deltas if d.well_id == rid)

    for u in dag.nodes:
        for v in dag.nodes:
            if u.step_id == v.step_id:
                continue
            uw, vw, ur, vr = _ew_ids(u), _ew_ids(v), _r_ids(u), _r_ids(v)
            uws, vws, urs, vrs = set(uw), set(vw), set(ur), set(vr)
            conflict = any(
                ((r in uws and r in vrs) or (r in urs and r in vws) or (r in uws and r in vws))
                and not (_pure_drain(u, r) and _pure_drain(v, r))
                for r in (uw + ur + vw + vr)
            )
            if conflict and not (v.step_id in reach.get(u.step_id, set()) or u.step_id in reach.get(v.step_id, set())):
                msg = f"unscheduled RAW/WAR/WAW hazard race between step {u.step_id} and step {v.step_id}"
                return DAGVerdict(False, "dag_unscheduled_hazard_race", msg, (msg,))

    # 5. Physical hygiene interlocks
    for n in dag.nodes:
        is_liq, is_agit, is_asp = n.op in LIQUID_OPS, n.op in AGITATION_OR_THERMAL_OPS, n.op in ASPIRATE_LIKE_OPS
        tip_ok = n.tip_mounted if (is_liq or n.needs_tip) else True
        cap_ok = (n.cap_open and not n.container_sealed) if (is_liq or n.needs_open_cap) else True
        seal_ok = (n.container_sealed and not n.cap_open) if (is_agit or n.needs_sealed) else True
        thaw_ok = n.reagent_thawed if is_asp else True
        if not (tip_ok and cap_ok and seal_ok and thaw_ok):
            msg = f"step {n.step_id} ({n.op}) failed hygiene interlock"
            return DAGVerdict(False, "dag_hygiene_interlock_fault", msg, (msg,))

    # 6. Integer-nanoliter well bounds & parallel shared-source envelope
    decl_wids = {w.well_id for w in dag.wells}
    for n in dag.nodes:
        for d in n.well_deltas:
            if d.well_id not in decl_wids:
                msg = f"step {n.step_id} references undeclared well_id {d.well_id}"
                return DAGVerdict(False, "dag_volume_bounds_or_shared_source_fault", msg, (msg,))

    def _sdelta(n: ProtocolStepNode, wid: int) -> int:
        return sum(d.delta_vol_nl for d in n.well_deltas if d.well_id == wid)

    for w in dag.wells:
        if not (0 <= w.init_vol_nl <= w.cap_vol_nl):
            msg = f"well {w.name} init_vol_nl={w.init_vol_nl} outside [0, {w.cap_vol_nl}]"
            return DAGVerdict(False, "dag_volume_bounds_or_shared_source_fault", msg, (msg,))
        fin = w.init_vol_nl + sum(_sdelta(n, w.well_id) for n in dag.nodes)
        if not (0 <= fin <= w.cap_vol_nl):
            msg = f"well {w.name} final volume {fin} outside [0, {w.cap_vol_nl}]"
            return DAGVerdict(False, "dag_volume_bounds_or_shared_source_fault", msg, (msg,))
        for s in dag.nodes:
            sd = _sdelta(s, w.well_id)
            if sd == 0:
                continue
            anc = sum(_sdelta(u, w.well_id) for u in dag.nodes if u.step_id != s.step_id and s.step_id in reach.get(u.step_id, set()))
            pars = [
                p
                for p in dag.nodes
                if p.step_id != s.step_id
                and s.step_id not in reach.get(p.step_id, set())
                and p.step_id not in reach.get(s.step_id, set())
            ]
            p_neg = sum(x for x in (_sdelta(p, w.well_id) for p in pars) if x < 0)
            p_pos = sum(x for x in (_sdelta(p, w.well_id) for p in pars) if x > 0)
            lo = w.init_vol_nl + anc + p_neg + sd
            hi = w.init_vol_nl + anc + p_pos + sd
            if lo < 0 or hi > w.cap_vol_nl:
                msg = f"well {w.name} at step {s.step_id} envelope [{lo}, {hi}] outside [0, {w.cap_vol_nl}]"
                return DAGVerdict(False, "dag_volume_bounds_or_shared_source_fault", msg, (msg,))

    # 7. Temporal schedule witness (`min_lag_s` & `max_lag_s`)
    dur_by_id = {n.step_id: n.duration_s for n in dag.nodes}
    for e in dag.edges:
        fin_src = dag.start_times_s.get(e.src, 0) + dur_by_id.get(e.src, 0)
        st_dst = dag.start_times_s.get(e.dst, 0)
        if fin_src + e.min_lag_s > st_dst:
            msg = f"edge {e.src} -> {e.dst} violates min_lag_s={e.min_lag_s}s"
            return DAGVerdict(False, "dag_temporal_schedule_fault", msg, (msg,))
        if e.max_lag_s is not None and st_dst > fin_src + e.max_lag_s:
            msg = f"edge {e.src} -> {e.dst} exceeds max_lag_s={e.max_lag_s}s quench deadline"
            return DAGVerdict(False, "dag_temporal_schedule_fault", msg, (msg,))

    return DAGVerdict(True, None, "match", ())


# ---------------------------------------------------------------------------
# Multi-Format Adapters: Opentrons JSON, REHEARSAL TSV, XDL XML, ELN JSON
# ---------------------------------------------------------------------------


def compile_opentrons_to_dag(
    payload: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    protocol_id: str | None = None,
) -> ProtocolDAG:
    """Compile Opentrons JSON (`commands` v6/v7/v8) or structured step dicts into a `ProtocolDAG`."""
    if isinstance(payload, Sequence):
        return build_protocol_dag(payload, protocol_id=protocol_id or "opentrons-steps", source_format="opentrons")
    if "steps" in payload and "commands" not in payload:
        return build_protocol_dag(
            payload,
            protocol_id=protocol_id or str(payload.get("protocol_id", "opentrons-steps")),
            source_format="opentrons",
        )

    pid = protocol_id or str(payload.get("metadata", {}).get("protocolName", "opentrons-json"))
    labware_roles: dict[str, str] = {}
    for lw_id, lw_info in payload.get("labware", {}).items():
        if isinstance(lw_info, Mapping):
            lname = str(lw_info.get("loadName", lw_info.get("definitionId", lw_id))).lower()
            if "reservoir" in lname or "trough" in lname:
                labware_roles[str(lw_id)] = "res"
            elif "trash" in lname:
                labware_roles[str(lw_id)] = "waste"
            else:
                labware_roles[str(lw_id)] = str(lw_id)

    initial_wells: dict[str, dict[str, Any]] = {}
    steps: list[dict[str, Any]] = []
    pending_aspirate: dict[str, tuple[str, int]] = {}

    for cmd in payload.get("commands", []):
        ctype = str(cmd.get("commandType", cmd.get("command", "")))
        params = dict(cmd.get("params", {}))
        res = dict(cmd.get("result", {}))

        if ctype == "loadLabware":
            lw_id = str(res.get("labwareId") or params.get("labwareId") or params.get("loadName", "plate"))
            lname = str(params.get("loadName", "")).lower()
            if "reservoir" in lname or "trough" in lname:
                labware_roles[lw_id] = "res"
            elif "trash" in lname:
                labware_roles[lw_id] = "waste"
            else:
                labware_roles[lw_id] = lw_id
            continue

        if ctype in {"loadPipette", "loadModule", "loadLiquid", "home"}:
            continue

        pip_id = str(params.get("pipetteId", "p1"))
        lw_id = str(params.get("labwareId", "plate"))
        well_name = str(params.get("wellName", "A1"))
        role = labware_roles.get(lw_id, lw_id)
        loc = (
            f"res:{lw_id}_{well_name}"
            if role == "res"
            else ("waste" if role == "waste" else f"{role}:{well_name}")
        )
        if role == "res":
            initial_wells.setdefault(
                loc,
                {"init_vol_nl": DEFAULT_RESERVOIR_INIT_NL, "cap_vol_nl": DEFAULT_RESERVOIR_CAP_NL, "is_shared_source": True},
            )

        if ctype == "pickUpTip":
            continue
        if ctype == "dropTip":
            pending_aspirate.pop(pip_id, None)
            continue
        if ctype == "aspirate":
            vol_nl = int(round(float(params.get("volume", 50.0)) * 1_000))
            pending_aspirate[pip_id] = (loc, vol_nl)
            continue
        if ctype == "dispense":
            vol_nl = int(round(float(params.get("volume", 50.0)) * 1_000))
            if pip_id in pending_aspirate and pending_aspirate[pip_id][1] == vol_nl:
                src_loc, _ = pending_aspirate.pop(pip_id)
                steps.append(
                    {
                        "op": "transfer",
                        "source": src_loc,
                        "dest": loc,
                        "volume_nl": vol_nl,
                        "branch_id": role,
                        "description": f"Opentrons transfer {vol_nl / 1000.0:g} uL {src_loc} -> {loc}",
                    }
                )
            else:
                steps.append({"op": "dispense", "dest": loc, "volume_nl": vol_nl, "branch_id": role})
            continue
        if ctype == "mix":
            vol_nl = int(round(float(params.get("volume", 50.0)) * 1_000))
            steps.append({"op": "mix", "well": loc, "volume_nl": vol_nl, "branch_id": role})
            continue
        if ctype in {"waitForDuration", "delay"}:
            secs = int(round(float(params.get("seconds", params.get("wait", 10.0)))))
            steps.append({"op": "incubate", "well": loc, "duration_s": max(1, secs), "branch_id": role})
            continue
        if ctype == "thermocycler/closeLid":
            steps.append({"op": "seal_plate", "well": loc, "branch_id": role})
            continue
        if ctype == "thermocycler/openLid":
            steps.append({"op": "open_cap", "well": loc, "branch_id": role})
            continue
        if ctype in {"thermocycler/runProfile", "thermocycler/setTargetBlockTemperature"}:
            steps.append({"op": "thermocycle", "well": loc, "duration_s": 600, "branch_id": role})
            continue
        if "ShakeSpeed" in ctype:
            steps.append({"op": "vortex", "well": loc, "duration_s": 30, "branch_id": role})

    return build_protocol_dag(
        steps,
        protocol_id=pid,
        source_format="opentrons",
        initial_wells=initial_wells,
    )


def compile_rehearsal_to_dag(
    tsv_or_spec: str | Mapping[str, Any],
    *,
    protocol_id: str | None = None,
) -> ProtocolDAG:
    """Compile an `AutoLabLean` `REHEARSAL` TSV line or `(wells, steps)` dict into a `ProtocolDAG`."""
    extra_violations: list[str] = []
    initial_wells: dict[str, dict[str, Any]] = {}
    pip_min_nl = DEFAULT_PIP_MIN_NL
    pip_max_nl = DEFAULT_PIP_MAX_NL

    if isinstance(tsv_or_spec, str):
        parts = tsv_or_spec.strip().split("\t")
        if len(parts) != 7 or parts[0] != "REHEARSAL":
            raise ValueError(f"expected 7-column REHEARSAL TSV line, got {len(parts)} columns")
        pip_min_nl = int(parts[1]) * 100
        pip_max_nl = int(parts[2]) * 100
        proto_hash = int(parts[3])
        failed_hashes = {int(x) for x in parts[4].split(",") if x.strip()}
        if proto_hash in failed_hashes:
            extra_violations.append(f"REHEARSAL protocol hash {proto_hash} is quarantined in failed_hashes")

        well_tokens = [w for w in parts[5].split(";") if w.strip()]
        raw_wells: list[dict[str, Any]] = []
        for wt in well_tokens:
            wf = wt.split(":")
            raw_wells.append(
                {
                    "wellId": int(wf[0]),
                    "vol": int(wf[1]),
                    "cap": int(wf[2]),
                    "deadVol": int(wf[3]),
                    "soluteAmt": int(wf[4]),
                    "hasBuffer": wf[5] == "1",
                    "hasSample": wf[6] == "1",
                    "frozen": wf[7] == "1",
                    "sealed": wf[8] == "1",
                }
            )
        raw_steps: list[tuple[Any, ...]] = []
        for st_tok in parts[6].split(";"):
            if not st_tok.strip():
                continue
            sf = st_tok.split(":")
            raw_steps.append((sf[0], *(int(x) for x in sf[1:])))
        pid = protocol_id or f"rehearsal-{proto_hash}"
    else:
        pip_min_nl = int(tsv_or_spec.get("pip_min", 10)) * 100
        pip_max_nl = int(tsv_or_spec.get("pip_max", 3000)) * 100
        proto_hash = int(tsv_or_spec.get("proto_hash", 1))
        failed_hashes = {int(x) for x in tsv_or_spec.get("failed_hashes", ())}
        if proto_hash in failed_hashes:
            extra_violations.append(f"REHEARSAL protocol hash {proto_hash} is quarantined in failed_hashes")
        raw_wells = list(tsv_or_spec["wells"])
        raw_steps = [tuple(st) for st in tsv_or_spec["steps"]]
        pid = protocol_id or f"rehearsal-{proto_hash}"

    well_names: dict[int, str] = {}
    for w in raw_wells:
        wid = int(w["wellId"])
        is_stock = bool(w.get("hasBuffer")) and not bool(w.get("hasSample")) and int(w["vol"]) > 0
        wname = f"res:w{wid}" if is_stock else f"plate:W{wid}"
        well_names[wid] = wname
        initial_wells[wname] = {
            "init_vol_nl": int(w["vol"]) * 100,
            "cap_vol_nl": int(w["cap"]) * 100,
            "is_shared_source": is_stock,
            "frozen": bool(w.get("frozen", False)),
            "sealed": bool(w.get("sealed", False)),
        }

    # Group clean-tip transfer segments (`pick ... drop`) into distinct branches so independent
    # destination wells expose parallel wavefronts!
    steps: list[dict[str, Any]] = []
    seg_idx = 0
    for st in raw_steps:
        op = str(st[0])
        if op == "pick":
            seg_idx += 1
            continue
        if op == "drop":
            continue
        branch = f"seg_{seg_idx}"
        if op == "xfer":
            _, s_id, d_id, v_tenth = st
            steps.append(
                {
                    "op": "transfer",
                    "source": well_names.get(int(s_id), f"plate:W{s_id}"),
                    "dest": well_names.get(int(d_id), f"plate:W{d_id}"),
                    "volume_nl": int(v_tenth) * 100,
                    "branch_id": branch,
                    "description": f"REHEARSAL xfer {int(v_tenth) / 10.0:g} uL W{s_id} -> W{d_id}",
                }
            )
        elif op == "mix":
            _, w_id, v_tenth, reps = st
            steps.append(
                {
                    "op": "mix",
                    "well": well_names.get(int(w_id), f"plate:W{w_id}"),
                    "volume_nl": int(v_tenth) * 100,
                    "duration_s": max(2, int(reps) * 2),
                    "branch_id": branch,
                }
            )
        elif op == "inc":
            _, w_id, temp_c, dur_s = st
            steps.append(
                {
                    "op": "incubate",
                    "well": well_names.get(int(w_id), f"plate:W{w_id}"),
                    "temp_milli_c": int(temp_c) * 1_000,
                    "duration_s": int(dur_s),
                    "branch_id": branch,
                }
            )
        elif op == "seal":
            _, w_id = st
            steps.append(
                {
                    "op": "seal_plate",
                    "well": well_names.get(int(w_id), f"plate:W{w_id}"),
                    "branch_id": branch,
                }
            )
        elif op == "thaw":
            _, w_id = st
            steps.append(
                {
                    "op": "thaw",
                    "well": well_names.get(int(w_id), f"plate:W{w_id}"),
                    "branch_id": branch,
                }
            )

    return build_protocol_dag(
        steps,
        protocol_id=pid,
        source_format="rehearsal",
        initial_wells=initial_wells,
        pip_min_nl=pip_min_nl,
        pip_max_nl=pip_max_nl,
        extra_rule_violations=extra_violations,
    )


def compile_xdl_to_dag(
    xml_text: str,
    *,
    protocol_id: str | None = None,
) -> ProtocolDAG:
    """Safely parse a Chemical Description Language (`XDL`) XML procedure into a `ProtocolDAG`."""
    if re.search(r"<!(?:DOCTYPE|ENTITY)\b", xml_text, flags=re.IGNORECASE):
        raise ValueError("unsafe XML DOCTYPE/ENTITY declaration rejected in XDL input")

    root = ET.fromstring(xml_text)
    if root.tag.lower().endswith("synthesis"):
        synthesis_node = root
    else:
        found_syn = root.find(".//Synthesis")
        synthesis_node = found_syn if found_syn is not None else root
    pid = protocol_id or str(synthesis_node.attrib.get("id", "xdl-synthesis"))

    initial_wells: dict[str, dict[str, Any]] = {}
    for comp in synthesis_node.findall(".//Hardware/Component"):
        cid = comp.attrib.get("id")
        if cid:
            vname = canonicalize_resource_name(f"vessel:{cid}")
            max_v_str = comp.attrib.get("max_volume", "50 mL")
            ok_c, cap_nl, _ = parse_volume_to_nl(max_v_str)
            initial_wells[vname] = {
                "init_vol_nl": 0,
                "cap_vol_nl": cap_nl if ok_c else DEFAULT_VESSEL_CAP_NL,
                "is_shared_source": False,
            }

    for reag in synthesis_node.findall(".//Reagents/Reagent"):
        rid = reag.attrib.get("id") or reag.attrib.get("name")
        if rid:
            rname = canonicalize_resource_name(f"res:{rid}")
            initial_wells[rname] = {
                "init_vol_nl": DEFAULT_RESERVOIR_INIT_NL,
                "cap_vol_nl": DEFAULT_RESERVOIR_CAP_NL,
                "is_shared_source": True,
            }

    found_proc = synthesis_node.find(".//Procedure")
    proc_el = found_proc if found_proc is not None else synthesis_node
    steps: list[dict[str, Any]] = []

    def _emit_xdl_element(el: ET.Element, branch_prefix: str) -> None:
        tag = el.tag.split("}")[-1]
        tl = tag.lower()
        if tl in {"procedure", "prep", "reaction", "workup"}:
            for child in el:
                _emit_xdl_element(child, tl)
            return
        if tl == "repeat":
            reps = max(1, min(MAX_UNROLL_STEPS, int(el.attrib.get("repeats", el.attrib.get("cycles", "1")))))
            for _ in range(reps):
                for child in el:
                    _emit_xdl_element(child, branch_prefix)
            return

        attr = el.attrib
        vessel_raw = attr.get("vessel") or attr.get("to_vessel") or attr.get("rotavap_name") or "reactor"
        vessel = canonicalize_resource_name(f"vessel:{vessel_raw}")
        branch = f"{branch_prefix}:{vessel}"
        repeats = max(1, min(MAX_UNROLL_STEPS, int(attr.get("repeat", attr.get("repeats", "1")))))

        max_lag_s: int | None = None
        if attr.get("quench_within") or attr.get("max_lag"):
            _, ml_s, _ = parse_duration_to_s(attr.get("quench_within") or attr.get("max_lag"))
            max_lag_s = ml_s

        for _ in range(repeats):
            if tl == "add":
                reag = attr.get("reagent", "reagent")
                vol_str = attr.get("volume", attr.get("amount", "1 mL"))
                vague = detect_vague_quantity(vol_str)
                st: dict[str, Any] = {
                    "op": "transfer",
                    "source": canonicalize_resource_name(f"res:{reag}"),
                    "dest": vessel,
                    "reagent": reag,
                    "branch_id": branch,
                    "description": f"XDL Add {vol_str} {reag} to {vessel}",
                }
                if vague:
                    st["vague_quantity"] = vague
                    st["volume_nl"] = 0
                else:
                    st["volume"] = vol_str
                if attr.get("time"):
                    st["duration"] = attr["time"]
                if max_lag_s is not None:
                    st["max_lag_s"] = max_lag_s
                steps.append(st)
            elif tl == "transfer":
                from_v = canonicalize_resource_name(f"vessel:{attr.get('from_vessel', 'source_flask')}")
                to_v = canonicalize_resource_name(f"vessel:{attr.get('to_vessel', vessel_raw)}")
                steps.append(
                    {
                        "op": "transfer",
                        "source": from_v,
                        "dest": to_v,
                        "volume": attr.get("volume", "5 mL"),
                        "branch_id": branch,
                        "max_lag_s": max_lag_s,
                        "description": f"XDL Transfer {from_v} -> {to_v}",
                    }
                )
            elif tl in {"heatchill", "heatchilltotemp"}:
                steps.append(
                    {
                        "op": "incubate",
                        "vessel": vessel,
                        "temp": attr.get("temp", "25 C"),
                        "duration": attr.get("time", "10 min"),
                        "branch_id": branch,
                        "description": f"XDL HeatChill {vessel} at {attr.get('temp', 'RT')}",
                    }
                )
            elif tl in {"stir", "startstir"}:
                steps.append(
                    {
                        "op": "mix",
                        "vessel": vessel,
                        "volume": attr.get("volume", "1 mL"),
                        "duration": attr.get("time", "5 min"),
                        "branch_id": branch,
                        "description": f"XDL Stir {vessel}",
                    }
                )
            elif tl in {"washsolid", "wash"}:
                solv = attr.get("solvent", attr.get("reagent", "EtOH"))
                steps.append(
                    {
                        "op": "wash",
                        "source": canonicalize_resource_name(f"res:{solv}"),
                        "dest": vessel,
                        "volume": attr.get("volume", "5 mL"),
                        "branch_id": branch,
                        "description": f"XDL WashSolid {vessel} with {solv}",
                    }
                )
            elif tl in {"centrifuge"}:
                steps.append({"op": "centrifuge", "vessel": vessel, "duration": attr.get("time", "2 min"), "branch_id": branch})
            elif tl in {"wait", "evaporate", "filter", "separate"}:
                steps.append({"op": "incubate", "vessel": vessel, "duration": attr.get("time", "5 min"), "branch_id": branch, "description": f"XDL {tag} {vessel}"})

    _emit_xdl_element(proc_el, "proc")
    return build_protocol_dag(
        steps,
        protocol_id=pid,
        source_format="xdl",
        initial_wells=initial_wells,
    )


def compile_eln_to_dag(
    eln_record: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    protocol_id: str | None = None,
) -> ProtocolDAG:
    """Compile structured ELN / ORD-style reaction action lists into a `ProtocolDAG`."""
    if isinstance(eln_record, Sequence):
        actions = list(eln_record)
        pid = protocol_id or "eln-reaction"
        vessels_cfg: Mapping[str, Any] = {}
    else:
        actions = list(eln_record.get("actions", eln_record.get("reaction_steps", [])))
        pid = protocol_id or str(eln_record.get("reaction_id", eln_record.get("id", "eln-reaction")))
        vessels_cfg = eln_record.get("vessels", {})

    initial_wells: dict[str, dict[str, Any]] = {}
    if isinstance(vessels_cfg, Mapping):
        for vname, vinfo in vessels_cfg.items():
            cv = canonicalize_resource_name(f"vessel:{vname}" if ":" not in vname else vname)
            if isinstance(vinfo, Mapping):
                ok_c, cap_nl, _ = parse_volume_to_nl(vinfo.get("capacity", "50 mL"))
                ok_i, init_nl, _ = parse_volume_to_nl(vinfo.get("initial_volume", "0 mL"))
                initial_wells[cv] = {
                    "init_vol_nl": init_nl if ok_i else 0,
                    "cap_vol_nl": cap_nl if ok_c else DEFAULT_VESSEL_CAP_NL,
                    "is_shared_source": False,
                }

    steps: list[dict[str, Any]] = []
    for idx, act in enumerate(actions):
        atype = str(act.get("action_type", act.get("type", act.get("op", "ADD")))).strip().upper()
        vessel_raw = str(act.get("vessel", act.get("well", "reactor_1")))
        vessel = canonicalize_resource_name(vessel_raw if ":" in vessel_raw else f"vessel:{vessel_raw}")
        cond = act.get("conditions", {}) if isinstance(act.get("conditions"), Mapping) else {}
        amt = act.get("amount", {}) if isinstance(act.get("amount"), Mapping) else {}

        vol_val = act.get("volume", amt.get("volume", act.get("amount") if not isinstance(act.get("amount"), Mapping) else None))
        dur_val = act.get("duration", cond.get("duration", act.get("time")))
        temp_val = act.get("temperature", cond.get("temperature", act.get("temp")))
        reag = str(act.get("reagent", act.get("chemical", act.get("material", "reagent"))))
        max_lag_raw = act.get("quench_deadline", act.get("max_lag", cond.get("max_lag")))
        max_lag_s: int | None = None
        if max_lag_raw is not None:
            ok_m, ms, _ = parse_duration_to_s(max_lag_raw)
            if ok_m:
                max_lag_s = ms

        branch = str(act.get("branch_id", vessel))
        if atype in {"ADD", "QUENCH", "TRANSFER", "DISPENSE"}:
            src_raw = act.get("source_vessel")
            src = (
                canonicalize_resource_name(f"vessel:{src_raw}" if ":" not in str(src_raw) else str(src_raw))
                if src_raw
                else canonicalize_resource_name(f"res:{reag}")
            )
            st: dict[str, Any] = {
                "step_id": idx,
                "op": "transfer",
                "source": src,
                "dest": vessel,
                "reagent": reag,
                "branch_id": branch,
                "description": f"ELN {atype} {reag} -> {vessel}",
            }
            if vol_val is not None:
                vague = detect_vague_quantity(str(vol_val))
                if vague:
                    st["vague_quantity"] = vague
                    st["volume_nl"] = 0
                else:
                    st["volume"] = vol_val
            else:
                st["volume"] = "1 mL"
            if dur_val is not None:
                st["duration"] = dur_val
            if temp_val is not None:
                st["temp"] = temp_val
            if max_lag_s is not None:
                st["max_lag_s"] = max_lag_s
            steps.append(st)
        elif atype in {"STIR", "MIX", "AGITATE"}:
            steps.append({"step_id": idx, "op": "mix", "vessel": vessel, "volume": vol_val or "1 mL", "duration": dur_val or "5 min", "temp": temp_val, "branch_id": branch})
        elif atype in {"WASH"}:
            steps.append({"step_id": idx, "op": "wash", "source": canonicalize_resource_name(f"res:{reag}"), "dest": vessel, "volume": vol_val or "5 mL", "branch_id": branch})
        elif atype in {"TEMPERATURE", "HEAT_CHILL", "WAIT", "HOLD", "CONCENTRATE"}:
            steps.append({"step_id": idx, "op": "incubate", "vessel": vessel, "duration": dur_val or "10 min", "temp": temp_val, "branch_id": branch})
        elif atype == "CENTRIFUGE":
            steps.append({"step_id": idx, "op": "centrifuge", "vessel": vessel, "duration": dur_val or "2 min", "branch_id": branch})
        elif atype == "VORTEX":
            steps.append({"step_id": idx, "op": "vortex", "vessel": vessel, "duration": dur_val or "30 s", "branch_id": branch})
        elif atype in {"SAMPLE", "MEASURE", "ANALYZE"}:
            steps.append({"step_id": idx, "op": "measure", "vessel": vessel, "duration": dur_val or "10 s", "branch_id": branch})
        else:
            steps.append({"step_id": idx, "op": "incubate", "vessel": vessel, "duration": dur_val or "1 min", "branch_id": branch})

    return build_protocol_dag(
        steps,
        protocol_id=pid,
        source_format="eln",
        initial_wells=initial_wells,
    )


def detect_protocol_format(raw: str | Mapping[str, Any] | Sequence[Any]) -> str:
    """Auto-detect which of the 5 Auto-Lab protocol formats `raw` belongs to."""
    if isinstance(raw, Mapping):
        if raw.get("schema_version") == PROTOCOL_DAG_SCHEMA_VERSION and "nodes" in raw:
            return "dag"
        if "commands" in raw and ("labware" in raw or "pipettes" in raw or "schemaVersion" in raw):
            return "opentrons"
        if "actions" in raw or "reaction_steps" in raw or "reaction_id" in raw:
            return "eln"
        if "wells" in raw and "steps" in raw and raw["steps"] and isinstance(raw["steps"][0], (list, tuple)):
            return "rehearsal"
        return "opentrons"
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        if raw and isinstance(raw[0], Mapping) and ("action_type" in raw[0] or "vessel" in raw[0]):
            return "eln"
        return "opentrons"

    s = str(raw).strip()
    if s.startswith("REHEARSAL\t"):
        return "rehearsal"
    if s.startswith("<") and ("<Synthesis" in s or "<Procedure" in s or "<XDL" in s):
        return "xdl"
    if s.startswith(("{", "[")):
        try:
            parsed = json.loads(s)
            return detect_protocol_format(parsed)
        except json.JSONDecodeError:
            pass
    return "prose"


def compile_any_protocol(
    source: str | Path | Mapping[str, Any] | Sequence[Any],
    *,
    fmt: str = "auto",
    protocol_id: str | None = None,
    max_repairs: int = 3,
) -> tuple[ProtocolDAG, DAGVerdict]:
    """Universal Auto-Lab protocol compiler routing all 5 protocol families into a verified `ProtocolDAG`."""
    raw_input: str | Mapping[str, Any] | Sequence[Any]
    if isinstance(source, Path):
        raw_input = source.read_text(encoding="utf-8")
    elif isinstance(source, str) and "\n" not in source and not source.strip().startswith(("{", "[", "<", "REHEARSAL\t")):
        cand = Path(source)
        raw_input = cand.read_text(encoding="utf-8") if (cand.exists() and cand.is_file()) else source
    else:
        raw_input = source

    detected = detect_protocol_format(raw_input) if fmt == "auto" else fmt.strip().lower()

    if detected == "dag":
        obj = json.loads(raw_input) if isinstance(raw_input, str) else raw_input
        assert isinstance(obj, Mapping)
        dag = ProtocolDAG.from_dict(obj)
        return dag, verify_protocol_dag(dag)

    if detected == "rehearsal":
        obj_r = json.loads(raw_input) if (isinstance(raw_input, str) and raw_input.lstrip().startswith("{")) else raw_input
        assert isinstance(obj_r, (str, Mapping))
        dag = compile_rehearsal_to_dag(obj_r, protocol_id=protocol_id)
        return dag, verify_protocol_dag(dag)

    if detected == "xdl":
        assert isinstance(raw_input, str)
        dag = compile_xdl_to_dag(raw_input, protocol_id=protocol_id)
        return dag, verify_protocol_dag(dag)

    if detected == "eln":
        obj_e = json.loads(raw_input) if isinstance(raw_input, str) else raw_input
        assert isinstance(obj_e, (Mapping, Sequence))
        dag = compile_eln_to_dag(obj_e, protocol_id=protocol_id)
        return dag, verify_protocol_dag(dag)

    if detected == "opentrons":
        obj_o = json.loads(raw_input) if isinstance(raw_input, str) else raw_input
        assert isinstance(obj_o, (Mapping, Sequence))
        dag = compile_opentrons_to_dag(obj_o, protocol_id=protocol_id)
        return dag, verify_protocol_dag(dag)

    # Non-standard free-text / markdown / messy CSV via LLMProtocolDAGParser + CEGAR self-repair
    from autolab.llm_dag_parser import LLMProtocolDAGParser

    parser = LLMProtocolDAGParser()
    res = parser.parse_and_verify(str(raw_input), max_repairs=max_repairs, protocol_id=protocol_id)
    if res.dag is None:
        empty = ProtocolDAG(
            protocol_id=protocol_id or "failed-prose",
            source_format="prose",
            nodes=(),
            edges=(),
            wells=(),
            rank_map={},
            start_times_s={},
            no_unresolved_vague=not res.abstained_vague,
            rules_compliant=False,
            rule_violations=(res.verdict.reason,),
        )
        return empty, res.verdict
    return res.dag, res.verdict


# ---------------------------------------------------------------------------
# CLI (`python -m autolab.protocol_dag`)
# ---------------------------------------------------------------------------


def _run_demo() -> dict[str, Any]:
    prose = (
        "Add 20 uL enzyme to A1 after chilling A1 on ice for 5 min and adding 80 uL buffer to A1. "
        "Meanwhile, prepare substrate in B1 by adding 50 uL substrate to B1. "
        "Wash B1 3x with 200 uL EtOH. Centrifuge A1 for 1 min."
    )
    dag, verdict = compile_any_protocol(prose, protocol_id="autolab-unified-demo")
    return {
        "schema_version": PROTOCOL_DAG_SCHEMA_VERSION,
        "passed": verdict.passed,
        "verdict": verdict.to_dict(),
        "analysis": dag.analyze().to_dict(),
        "sha256": dag.sha256(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m autolab.protocol_dag",
        description="Unified Auto-Lab multi-format protocol-to-DAG compiler and formal verifier.",
    )
    sub = parser.add_subparsers(dest="command")

    p_comp = sub.add_parser("compile", help="Compile any Auto-Lab protocol format into a verified ProtocolDAG.")
    p_comp.add_argument("target", help="Input file path or inline protocol string.")
    p_comp.add_argument(
        "--format",
        choices=("auto", "opentrons", "rehearsal", "xdl", "eln", "prose", "dag"),
        default="auto",
        help="Input protocol format (default: auto).",
    )
    p_comp.add_argument(
        "--export",
        choices=("json", "mermaid", "dot", "lean-tsv"),
        default="json",
        help="Output serialization format.",
    )
    p_comp.add_argument("--max-repairs", type=int, default=3, help="Max CEGAR self-repair iterations.")
    p_comp.add_argument("-o", "--output", type=Path, default=None, help="Optional output file path.")

    p_ver = sub.add_parser("verify", help="Formally verify an autolab-protocol-dag/v1 JSON file.")
    p_ver.add_argument("dag_file", type=Path, help="Path to ProtocolDAG JSON file.")
    p_ver.add_argument("--json", action="store_true", help="Emit JSON DAGVerdict.")

    p_demo = sub.add_parser("demo", help="Run self-contained multi-branch compilation & verification smoke demo.")
    p_demo.add_argument("--json", action="store_true", help="Emit JSON demo summary.")

    ns = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    if ns.command in (None, "demo"):
        report = _run_demo()
        if getattr(ns, "json", False) or ns.command is None:
            print(json.dumps(report, indent=2))
        else:
            print(f"DEMO PASS={report['passed']} | nodes={report['analysis']['node_count']} | width={report['analysis']['max_parallel_width']}")
        return 0 if report["passed"] else 1

    if ns.command == "verify":
        raw = json.loads(ns.dag_file.read_text(encoding="utf-8"))
        verdict = verify_protocol_dag(raw)
        if ns.json:
            print(json.dumps(verdict.to_dict(), indent=2))
        else:
            print(f"{'PASS' if verdict.passed else f'FAIL ({verdict.rule})'}: {verdict.reason}")
        return 0 if verdict.passed else 1

    if ns.command == "compile":
        dag, verdict = compile_any_protocol(ns.target, fmt=ns.format, max_repairs=ns.max_repairs)
        if ns.export == "mermaid":
            rendered = dag.to_mermaid()
        elif ns.export == "dot":
            rendered = dag.to_dot()
        elif ns.export == "lean-tsv":
            rendered = dag.to_lean_tsv_line()
        else:
            rendered = dag.to_json(indent=2)

        if ns.output is not None:
            ns.output.parent.mkdir(parents=True, exist_ok=True)
            ns.output.write_text(rendered + "\n", encoding="utf-8", newline="\n")
        else:
            print(rendered)
        return 0 if verdict.passed else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Run Auto-Lab's own deterministic protocol parsers on LabAtlas instructions and report coverage.

Auto-Lab plans wet-lab liquid-handling protocols. It has no Isaac Sim robot controller, so this
adapter produces Auto-Lab's structured plan for each instruction and measures how much of it
Auto-Lab understands; it does not execute anything. Two offline parsers are used:

1. ``autolab.protoir_v1.compile_nl_to_protoir_v1`` on each numbered instruction step. A clause
   compiled to ``manualTacit`` is one the compiler could not map to a known operation.
2. ``autolab.llm_dag_parser.LLMProtocolDAGParser`` with the offline ``HybridDiscourseDAGBackend``
   passed explicitly, so no network backend is ever selected. That backend assigns ``incubate``
   to every clause that matches none of its operation patterns, so ``incubate`` nodes are
   counted as defaulted rather than recognized.

Quantities are extracted with ``autolab.protocol.rule_parser.parse_quantities``.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import re
from typing import Any, Iterable, Mapping

PROTOIR_UNPARSED_OPS = frozenset({"manualTacit"})
PROTOIR_OBSERVATION_OPS = frozenset({"observeUntil", "separatePhase"})
DAG_DEFAULT_OPS = frozenset({"incubate"})
DAG_OBSERVATION_OPS = frozenset({"measure"})

# Lexical cue that an instruction step asks for an observation or a reading. This is a
# heuristic over the instruction text, used only to contrast with what the plan contains.
OBSERVATION_CUE_RE = re.compile(
    r"\b(observe\w*|watch\w*|record\w*|read\w*|measur\w*|compar\w*|report\w*|note\w*|time the|count\w*)\b",
    re.IGNORECASE,
)

_STEP_RE = re.compile(r"^\s*(\d+)\.\s+(.*?)(?=^\s*\d+\.\s|\Z)", re.MULTILINE | re.DOTALL)


@dataclass(frozen=True)
class ClausePlan:
    text: str
    op: str
    detail: str
    recognized: bool
    observation: bool
    holes: tuple[str, ...] = ()


@dataclass(frozen=True)
class StepPlan:
    index: int
    text: str
    clauses: tuple[ClausePlan, ...]
    observation_cue: bool
    error: str | None = None

    @property
    def status(self) -> str:
        if self.error or not self.clauses:
            return "unparsed"
        known = sum(c.recognized for c in self.clauses)
        if known == len(self.clauses):
            return "recognized"
        return "partial" if known else "unparsed"


@dataclass(frozen=True)
class DagSummary:
    backend: str
    passed: bool
    abstained_vague: bool
    verdict_rule: str
    verdict_reason: str
    nodes: int
    op_counts: dict[str, int]
    recognized_nodes: int
    defaulted_nodes: int
    observation_nodes: int
    vague_nodes: int


@dataclass(frozen=True)
class PlanReport:
    task_key: str
    steps: tuple[StepPlan, ...]
    dag: DagSummary | None
    quantities: dict[str, int] = field(default_factory=dict)
    requires_observation: bool | None = None

    @property
    def coverage(self) -> dict[str, Any]:
        statuses = Counter(s.status for s in self.steps)
        clauses = [c for s in self.steps for c in s.clauses]
        protoir_obs = any(c.observation for c in clauses)
        dag_obs = bool(self.dag and self.dag.observation_nodes)
        return {
            "instruction_steps": len(self.steps),
            "steps_recognized": statuses.get("recognized", 0),
            "steps_partial": statuses.get("partial", 0),
            "steps_unparsed": statuses.get("unparsed", 0),
            "clauses": len(clauses),
            "clauses_recognized": sum(c.recognized for c in clauses),
            "clauses_unparsed": sum(not c.recognized for c in clauses),
            "protoir_op_counts": dict(Counter(c.op for c in clauses)),
            "instruction_steps_with_observation_cue": sum(s.observation_cue for s in self.steps),
            "plan_has_observation_step": protoir_obs or dag_obs,
            "protoir_observation_ops": sum(c.observation for c in clauses),
            "dag_observation_nodes": self.dag.observation_nodes if self.dag else 0,
            "requires_observation": self.requires_observation,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_key": self.task_key,
            "coverage": self.coverage,
            "steps": [{**asdict(s), "status": s.status} for s in self.steps],
            "dag": asdict(self.dag) if self.dag else None,
            "quantities": dict(self.quantities),
        }


def protocol_section(instruction: str) -> str:
    """Return the instruction text before the first ``## `` heading (the protocol itself)."""
    return re.split(r"^## ", instruction, maxsplit=1, flags=re.MULTILINE)[0]


def numbered_steps(instruction: str) -> list[tuple[int, str]]:
    """Return ``(number, text)`` for each numbered step in the protocol section."""
    out = []
    for m in _STEP_RE.finditer(protocol_section(instruction)):
        text = " ".join(m.group(2).split())
        if text:
            out.append((int(m.group(1)), text))
    return out


def _clause_detail(op: Any) -> str:
    for attr in ("action", "phenom"):
        value = getattr(op, attr, None)
        if value:
            return str(value)
    return ""


def plan_step(text: str) -> tuple[list[ClausePlan], str | None]:
    """Compile one instruction step with ProtoIR v1 and classify each compiled clause."""
    from autolab.protoir_v1 import compile_nl_to_protoir_v1

    try:
        ir = compile_nl_to_protoir_v1(text, name="labatlas_step")
    except Exception as exc:  # the compiler raises ValueError on empty or malformed text
        return [], f"{type(exc).__name__}: {exc}"
    clauses = []
    for st in ir.steps:
        op = st.op.op
        clauses.append(
            ClausePlan(
                text=text[st.src.lo : st.src.hi],
                op=op,
                detail=_clause_detail(st.op),
                recognized=op not in PROTOIR_UNPARSED_OPS,
                observation=op in PROTOIR_OBSERVATION_OPS,
                holes=tuple(h.kind.value for h in st.holes),
            )
        )
    return clauses, None


def plan_dag(steps: Iterable[str]) -> DagSummary:
    """Parse the steps with the offline DAG backend and summarize the verified DAG."""
    from autolab.llm_dag_parser import HybridDiscourseDAGBackend, LLMProtocolDAGParser

    backend = HybridDiscourseDAGBackend()
    result = LLMProtocolDAGParser(backend=backend).parse_and_verify("\n".join(steps))
    nodes = list(result.dag.nodes) if result.dag is not None else []
    ops = Counter(n.op for n in nodes)
    return DagSummary(
        backend=result.backend_name,
        passed=bool(result.passed),
        abstained_vague=bool(result.abstained_vague),
        verdict_rule=str(result.verdict.rule or ""),
        verdict_reason=str(result.verdict.reason or ""),
        nodes=len(nodes),
        op_counts=dict(ops),
        recognized_nodes=sum(v for k, v in ops.items() if k not in DAG_DEFAULT_OPS),
        defaulted_nodes=sum(v for k, v in ops.items() if k in DAG_DEFAULT_OPS),
        observation_nodes=sum(v for k, v in ops.items() if k in DAG_OBSERVATION_OPS),
        vague_nodes=sum(1 for n in nodes if n.vague_quantity),
    )


def plan_instruction(
    instruction: str,
    *,
    task_key: str = "",
    requires_observation: bool | None = None,
    with_dag: bool = True,
) -> PlanReport:
    """Build Auto-Lab's structured plan for one LabAtlas instruction and its coverage report."""
    from autolab.protocol.rule_parser import parse_quantities

    numbered = numbered_steps(instruction)
    plans = []
    for idx, text in numbered:
        clauses, error = plan_step(text)
        plans.append(
            StepPlan(
                index=idx,
                text=text,
                clauses=tuple(clauses),
                observation_cue=bool(OBSERVATION_CUE_RE.search(text)),
                error=error,
            )
        )
    dag = plan_dag(t for _, t in numbered) if (with_dag and numbered) else None
    quantities = Counter(q.label for q in parse_quantities(protocol_section(instruction)))
    return PlanReport(
        task_key=task_key,
        steps=tuple(plans),
        dag=dag,
        quantities=dict(quantities),
        requires_observation=requires_observation,
    )


def summarize_coverage(reports: Iterable[PlanReport]) -> dict[str, Any]:
    """Aggregate coverage across many instructions."""
    reports = list(reports)
    cov = [r.coverage for r in reports]
    need_obs = [r for r in reports if r.requires_observation]
    op_counts: Counter[str] = Counter()
    dag_ops: Counter[str] = Counter()
    for c in cov:
        op_counts.update(c["protoir_op_counts"])
    for r in reports:
        if r.dag:
            dag_ops.update(r.dag.op_counts)
    return {
        "instructions": len(reports),
        "instruction_steps": sum(c["instruction_steps"] for c in cov),
        "steps_recognized": sum(c["steps_recognized"] for c in cov),
        "steps_partial": sum(c["steps_partial"] for c in cov),
        "steps_unparsed": sum(c["steps_unparsed"] for c in cov),
        "clauses": sum(c["clauses"] for c in cov),
        "clauses_recognized": sum(c["clauses_recognized"] for c in cov),
        "clauses_unparsed": sum(c["clauses_unparsed"] for c in cov),
        "protoir_op_counts": dict(sorted(op_counts.items())),
        "instruction_steps_with_observation_cue": sum(c["instruction_steps_with_observation_cue"] for c in cov),
        "tasks_requiring_observation": len(need_obs),
        "tasks_requiring_observation_with_plan_observation_step": sum(
            1 for r in need_obs if r.coverage["plan_has_observation_step"]
        ),
        "tasks_with_plan_observation_step": sum(1 for c in cov if c["plan_has_observation_step"]),
        "dag": {
            "passed": sum(1 for r in reports if r.dag and r.dag.passed),
            "abstained_vague": sum(1 for r in reports if r.dag and r.dag.abstained_vague),
            "nodes": sum(r.dag.nodes for r in reports if r.dag),
            "recognized_nodes": sum(r.dag.recognized_nodes for r in reports if r.dag),
            "defaulted_nodes": sum(r.dag.defaulted_nodes for r in reports if r.dag),
            "observation_nodes": sum(r.dag.observation_nodes for r in reports if r.dag),
            "op_counts": dict(sorted(dag_ops.items())),
        },
    }


def requires_observation(labels: Mapping[str, str]) -> bool:
    from autolab.integrations.labatlas.classification import OBSERVATION_TYPES

    return any(label in OBSERVATION_TYPES for label in labels.values())

"""Execution-versus-evidence scoring of LabAtlas trials.

A trial passes a criterion only when its outcome is ``passed``; ``failed``, ``blocked`` (an
unmeasured or ordered-out step in LabAtlas) and missing criteria count as not met.

Criteria are split with the classification in `autolab.integrations.labatlas.classification`:

- execution: object handling, apparatus control, sample processing
- observation (evidence): process response, quantitative readout

Per trial this module reports complete success, execution success with and without sample
processing ("handling and control" success), observation success, and the gap: execution
success without every required observation. Gap rates follow the two definitions in the
LabAtlas paper and are computed over protocols that contain both execution and observation
criteria.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from autolab.integrations.labatlas.classification import (
    EVIDENCE_TYPES,
    EXECUTION_TYPES,
    HANDLING_AND_CONTROL,
    OBSERVATION_TYPES,
)

PASSED = "passed"
KNOWN_OUTCOMES = frozenset({"passed", "failed", "blocked", "not_evaluated"})


@dataclass(frozen=True)
class TrialRecord:
    """Per-criterion outcomes of one trial, in criterion order."""

    task_key: str
    model: str
    outcomes: tuple[tuple[str, str], ...]  # (criterion_id, outcome)
    task_id: str = ""
    task_name: str = ""
    discipline: str = ""
    reported_success: bool | None = None

    def met(self) -> dict[str, bool]:
        return {cid: outcome == PASSED for cid, outcome in self.outcomes}


@dataclass(frozen=True)
class TrialEvidenceScore:
    task_key: str
    model: str
    discipline: str
    complete_success: bool
    handling_control_success: bool
    execution_success: bool
    observation_success: bool | None  # None when the task has no observation criteria
    has_handling_control: bool
    has_execution: bool
    has_observation: bool
    met_by_type: dict[str, int] = field(default_factory=dict)
    total_by_type: dict[str, int] = field(default_factory=dict)

    @property
    def in_gap_scope(self) -> bool:
        """True for protocols containing both execution and observation criteria."""
        return self.has_execution and self.has_observation

    @property
    def gap_handling_control(self) -> bool:
        return self.in_gap_scope and self.handling_control_success and not self.observation_success

    @property
    def gap_execution(self) -> bool:
        return self.in_gap_scope and self.execution_success and not self.observation_success


def _normalize_outcome(raw: Any) -> str:
    outcome = str(raw).strip().lower()
    if outcome not in KNOWN_OUTCOMES:
        raise ValueError(f"Unknown criterion outcome {raw!r}.")
    return outcome


def parse_trial(doc: Mapping[str, Any], *, task_key: str = "", model: str = "") -> TrialRecord:
    """Parse one trial from any of the LabAtlas result shapes.

    Accepted shapes:
    - published dataset ``result.json``: ``{"task_id", "model", "succeeded", "checkpoints": [{"id", "outcome"}]}``
    - verifier ``scoring_evidence.json``: ``{criterion_id: {"passed": bool, "evidence": {"status": ...}}}``
    - published run ``scoring_evidence.json``: ``{"reward": float, "scoring_checks": {...as above...}}``
    """
    if "checkpoints" in doc:
        outcomes = tuple((str(c["id"]), _normalize_outcome(c["outcome"])) for c in doc["checkpoints"])
        succeeded = doc.get("succeeded")
        return TrialRecord(
            task_key=task_key or str(doc.get("task_id", "")),
            model=model or str(doc.get("model", "")),
            outcomes=outcomes,
            task_id=str(doc.get("task_id", "")),
            task_name=str(doc.get("task_name", "")),
            discipline=str(doc.get("discipline", "")),
            reported_success=bool(succeeded) if isinstance(succeeded, bool) else None,
        )
    checks = doc.get("scoring_checks", doc)
    if not isinstance(checks, Mapping) or not checks:
        raise ValueError("Unrecognized LabAtlas trial result: no checkpoints or scoring checks.")
    rows: list[tuple[str, str]] = []
    for cid, entry in checks.items():
        if not isinstance(entry, Mapping) or not isinstance(entry.get("passed"), bool):
            raise ValueError(f"Scoring check {cid!r} has no boolean 'passed'.")
        if entry["passed"]:
            rows.append((str(cid), PASSED))
        else:
            status = entry.get("evidence", {}).get("status") if isinstance(entry.get("evidence"), Mapping) else None
            rows.append((str(cid), "blocked" if status == "blocked" else "failed"))
    reward = doc.get("reward")
    return TrialRecord(
        task_key=task_key,
        model=model,
        outcomes=tuple(rows),
        reported_success=(reward == 1) if isinstance(reward, (int, float)) else None,
    )


def load_trial_file(path: Path, *, task_key: str = "", model: str = "") -> TrialRecord:
    return parse_trial(json.loads(Path(path).read_text(encoding="utf-8")), task_key=task_key, model=model)


def load_published_runs(runs_dir: Path) -> list[TrialRecord]:
    """Load ``<runs_dir>/<task_key>/<model_dir>/result.json`` files from the published dataset."""
    runs_dir = Path(runs_dir)
    records = []
    for path in sorted(runs_dir.glob("*/*/result.json")):
        records.append(load_trial_file(path, task_key=path.parent.parent.name))
    if not records:
        raise FileNotFoundError(f"No <task>/<model>/result.json files under {runs_dir}.")
    return records


def score_trial(record: TrialRecord, labels: Mapping[str, str]) -> TrialEvidenceScore:
    """Split one trial's criteria by evidence type. ``labels`` maps criterion id to evidence type."""
    met = record.met()
    unknown = sorted(set(met) - set(labels))
    if unknown:
        raise ValueError(f"{record.task_key}: criteria without a label: {unknown}")
    met_by: dict[str, int] = {t: 0 for t in EVIDENCE_TYPES}
    tot_by: dict[str, int] = {t: 0 for t in EVIDENCE_TYPES}
    for cid, label in labels.items():
        tot_by[label] += 1
        met_by[label] += int(met.get(cid, False))

    def all_met(types: Iterable[str]) -> bool:
        return all(met.get(cid, False) for cid, label in labels.items() if label in types)

    def present(types: Iterable[str]) -> bool:
        return any(tot_by[t] for t in types)

    has_obs = present(OBSERVATION_TYPES)
    return TrialEvidenceScore(
        task_key=record.task_key,
        model=record.model,
        discipline=record.discipline,
        complete_success=all(met.get(cid, False) for cid in labels),
        handling_control_success=all_met(HANDLING_AND_CONTROL),
        execution_success=all_met(EXECUTION_TYPES),
        observation_success=all_met(OBSERVATION_TYPES) if has_obs else None,
        has_handling_control=present(HANDLING_AND_CONTROL),
        has_execution=present(EXECUTION_TYPES),
        has_observation=has_obs,
        met_by_type=met_by,
        total_by_type=tot_by,
    )


def _rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def aggregate(scores: Sequence[TrialEvidenceScore]) -> dict[str, Any]:
    """Aggregate trial scores: success counts, criterion fractions per group, and both gap rates."""
    n = len(scores)
    with_obs = [s for s in scores if s.has_observation]
    scope = [s for s in scores if s.in_gap_scope]
    hc = [s for s in scope if s.handling_control_success]
    ex = [s for s in scope if s.execution_success]
    # Sensitivity: exclude protocols whose handling-and-control set is empty (vacuously met).
    hc_nonempty = [s for s in hc if s.has_handling_control]

    met_by = {t: sum(s.met_by_type.get(t, 0) for s in scores) for t in EVIDENCE_TYPES}
    tot_by = {t: sum(s.total_by_type.get(t, 0) for s in scores) for t in EVIDENCE_TYPES}

    def group_fraction(types: Iterable[str]) -> dict[str, Any]:
        types = list(types)
        met = sum(met_by[t] for t in types)
        tot = sum(tot_by[t] for t in types)
        return {"met": met, "total": tot, "fraction": _rate(met, tot)}

    return {
        "trials": n,
        "complete_success": {"count": sum(s.complete_success for s in scores), "rate": _rate(sum(s.complete_success for s in scores), n)},
        "handling_control_success": {"count": sum(s.handling_control_success for s in scores), "rate": _rate(sum(s.handling_control_success for s in scores), n)},
        "execution_success": {"count": sum(s.execution_success for s in scores), "rate": _rate(sum(s.execution_success for s in scores), n)},
        "observation_success": {
            "count": sum(bool(s.observation_success) for s in with_obs),
            "trials_with_observation_criteria": len(with_obs),
            "rate": _rate(sum(bool(s.observation_success) for s in with_obs), len(with_obs)),
        },
        "criteria_fraction": {
            "by_type": {t: {"met": met_by[t], "total": tot_by[t], "fraction": _rate(met_by[t], tot_by[t])} for t in EVIDENCE_TYPES},
            "execution": group_fraction(sorted(EXECUTION_TYPES)),
            "observation": group_fraction(sorted(OBSERVATION_TYPES)),
            "all": group_fraction(EVIDENCE_TYPES),
        },
        "gap": {
            "scope_trials": len(scope),
            "scope_protocols": len({s.task_key for s in scope}),
            "handling_control": {
                "met": len(hc),
                "missing_observation": sum(s.gap_handling_control for s in hc),
                "rate": _rate(sum(s.gap_handling_control for s in hc), len(hc)),
            },
            "handling_control_sample_processing": {
                "met": len(ex),
                "missing_observation": sum(s.gap_execution for s in ex),
                "rate": _rate(sum(s.gap_execution for s in ex), len(ex)),
            },
            "handling_control_nonvacuous": {
                "met": len(hc_nonempty),
                "missing_observation": sum(s.gap_handling_control for s in hc_nonempty),
                "rate": _rate(sum(s.gap_handling_control for s in hc_nonempty), len(hc_nonempty)),
            },
        },
    }


def score_records(
    records: Sequence[TrialRecord],
    labels_by_task: Mapping[str, Mapping[str, str]],
) -> dict[str, Any]:
    """Score every record and aggregate overall, per model and per discipline."""
    scores: list[TrialEvidenceScore] = []
    for rec in records:
        if rec.task_key not in labels_by_task:
            raise ValueError(f"No classification for task {rec.task_key!r}.")
        scores.append(score_trial(rec, labels_by_task[rec.task_key]))

    by_model: dict[str, list[TrialEvidenceScore]] = defaultdict(list)
    by_disc: dict[str, list[TrialEvidenceScore]] = defaultdict(list)
    for s in scores:
        by_model[s.model].append(s)
        by_disc[s.discipline or "unknown"].append(s)

    reported = [r for r in records if r.reported_success is not None]
    consistent = sum(
        r.reported_success == s.complete_success for r, s in zip(records, scores) if r.reported_success is not None
    )
    return {
        "overall": aggregate(scores),
        "by_model": {m: aggregate(v) for m, v in sorted(by_model.items())},
        "by_discipline": {d: aggregate(v) for d, v in sorted(by_disc.items())},
        "reported_success_consistency": {"checked": len(reported), "consistent": consistent},
        "trials": [
            {**{k: v for k, v in asdict(s).items() if k not in ("met_by_type", "total_by_type")},
             "gap_handling_control": s.gap_handling_control, "gap_execution": s.gap_execution}
            for s in scores
        ],
    }

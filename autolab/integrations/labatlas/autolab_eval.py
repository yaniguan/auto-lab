"""Execution-versus-evidence scoring applied to Auto-Lab's own protocol evaluations.

Auto-Lab's step-level evaluators report one verdict per protocol step. `score_step_outcomes`
splits those verdicts the same way the LabAtlas scoring splits criteria: operation steps
(transfer, mix, wash, incubate, seal, thaw, pipetting micro-steps) are execution evidence and
``read`` / ``measure`` steps are observation evidence. A step outcome of ``None`` means the
evaluator produced no verdict for that step; it never counts as met.

Two committed example sets are measured by `evaluate_committed_examples`:

- ``examples/twins/*.json`` (24 protocols, every one ends in a plate ``read``) with the
  error-twin baseline verifier ``autolab.rehearsal.twins.baseline.predict_multi_errors``. Each
  protocol is scored clean and under every single-step deletion (the exhaustive form of the
  ``missing_step`` error twin). Ground truth marks the deleted step as not met, so deleting a
  ``read`` step yields a protocol with execution success and missing evidence; the result
  reports how often the verifier flags those compared with deleted operation steps.
- ``examples/rehearsal/*.json`` (6 micro-step protocols) with the deck-state rehearsal gate
  ``autolab.rehearsal.core.rehearse`` / ``verify``. These protocols contain no observation step,
  and the twinstep-to-rehearsal adapter drops ``read`` steps, so rehearsal yields execution
  evidence only.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

OBSERVATION_STEP_TYPES = frozenset({"read", "measure", "observe", "image"})


@dataclass(frozen=True)
class StepEvidenceScore:
    execution_steps: int
    execution_met: int
    observation_steps: int
    observation_met: int
    observation_not_evaluated: int
    execution_success: bool
    observation_success: bool | None  # None when the protocol has no observation step
    complete_success: bool

    @property
    def gap(self) -> bool:
        """Every operation step met while at least one required observation is missing."""
        return self.execution_success and self.observation_success is False


def step_type(step: Mapping[str, Any]) -> str:
    return str(step.get("type") or step.get("op") or "").strip().lower()


def score_step_outcomes(steps: Sequence[Mapping[str, Any]], step_ok: Sequence[bool | None]) -> StepEvidenceScore:
    """Split per-step verdicts into execution and observation success for one protocol."""
    if len(steps) != len(step_ok):
        raise ValueError(f"{len(steps)} steps but {len(step_ok)} outcomes.")
    exe = [ok for st, ok in zip(steps, step_ok) if step_type(st) not in OBSERVATION_STEP_TYPES]
    obs = [ok for st, ok in zip(steps, step_ok) if step_type(st) in OBSERVATION_STEP_TYPES]
    exe_success = all(ok is True for ok in exe)
    obs_success = all(ok is True for ok in obs) if obs else None
    return StepEvidenceScore(
        execution_steps=len(exe),
        execution_met=sum(ok is True for ok in exe),
        observation_steps=len(obs),
        observation_met=sum(ok is True for ok in obs),
        observation_not_evaluated=sum(ok is None for ok in obs),
        execution_success=exe_success,
        observation_success=obs_success,
        complete_success=exe_success and obs_success is not False,
    )


def _repo_root() -> Path:
    from autolab.catalog import REPO_ROOT

    return Path(REPO_ROOT)


def evaluate_twins(examples_dir: Path) -> dict[str, Any]:
    """Clean and leave-one-step-out variants of each twin protocol, scored two ways."""
    from autolab.rehearsal.twins.baseline import predict_multi_errors

    files = sorted(Path(examples_dir).glob("*.json"))
    clean = {"protocols": 0, "execution_success": 0, "observation_success": 0, "verifier_flagged": 0}
    deleted: dict[str, dict[str, int]] = {
        "observation_step": {"variants": 0, "gap": 0, "verifier_flagged": 0},
        "operation_step": {"variants": 0, "gap": 0, "verifier_flagged": 0},
    }
    missed: list[dict[str, Any]] = []
    for path in files:
        steps = json.loads(path.read_text(encoding="utf-8"))
        clean_score = score_step_outcomes(steps, [True] * len(steps))
        clean["protocols"] += 1
        clean["execution_success"] += clean_score.execution_success
        clean["observation_success"] += bool(clean_score.observation_success)
        clean["verifier_flagged"] += bool(predict_multi_errors(steps)["labels"])
        for idx, st in enumerate(steps):
            variant = steps[:idx] + steps[idx + 1 :]
            truth = score_step_outcomes(steps, [i != idx for i in range(len(steps))])
            flagged = bool(predict_multi_errors(variant)["labels"])
            bucket = deleted["observation_step" if step_type(st) in OBSERVATION_STEP_TYPES else "operation_step"]
            bucket["variants"] += 1
            bucket["gap"] += truth.gap
            bucket["verifier_flagged"] += flagged
            if truth.gap and not flagged:
                missed.append({"protocol": path.stem, "deleted_step": idx, "type": step_type(st)})
    for bucket in deleted.values():
        bucket["verifier_detection_rate"] = round(bucket["verifier_flagged"] / bucket["variants"], 4) if bucket["variants"] else None
    return {
        "source": "examples/twins/*.json",
        "evaluator": "autolab.rehearsal.twins.baseline.predict_multi_errors",
        "clean": clean,
        "single_step_deletions": deleted,
        "observation_deletions_not_flagged": missed,
    }


def evaluate_rehearsal_examples(examples_dir: Path) -> dict[str, Any]:
    """Score the rehearsal examples with the deck-state gate, one verdict per micro-step."""
    from autolab.rehearsal.core import rehearse, verify

    rows = []
    for path in sorted(Path(examples_dir).glob("*.json")):
        steps = json.loads(path.read_text(encoding="utf-8"))
        trace, end = rehearse(steps)
        approved, violations = verify(trace, end)
        if any(int(v["step"]) == 0 for v in violations):
            ok: list[bool | None] = [False] * len(steps)
        else:
            bad = {int(v["step"]) for v in violations}
            ok = [(i + 1) not in bad for i in range(len(steps))]
        score = score_step_outcomes(steps, ok)
        rows.append({"protocol": path.stem, "approved": bool(approved), "violations": len(violations), **asdict(score)})
    return {
        "source": "examples/rehearsal/*.json",
        "evaluator": "autolab.rehearsal.core.rehearse + verify",
        "protocols": len(rows),
        "approved": sum(r["approved"] for r in rows),
        "execution_success": sum(r["execution_success"] for r in rows),
        "protocols_with_observation_steps": sum(r["observation_steps"] > 0 for r in rows),
        "rows": rows,
    }


def evaluate_committed_examples(repo_root: Path | None = None) -> dict[str, Any]:
    root = Path(repo_root) if repo_root else _repo_root()
    return {
        "twins": evaluate_twins(root / "examples" / "twins"),
        "rehearsal": evaluate_rehearsal_examples(root / "examples" / "rehearsal"),
    }

"""Auto-Lab's evidence-type classification of the 353 LabAtlas criteria.

The LabAtlas paper groups criteria into five evidence types but does not publish the
per-criterion labels. ``data/criterion_classification.json`` holds one label per criterion,
derived in this repository from the public criterion descriptions; it is not the official
labelling. `compare_with_paper` reports how its totals differ from the paper's counts.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from autolab.integrations.labatlas.pin import PAPER_EVIDENCE_TYPE_COUNTS

CLASSIFICATION_PATH = Path(__file__).resolve().parent / "data" / "criterion_classification.json"

OBJECT_HANDLING = "object_handling"
APPARATUS_CONTROL = "apparatus_control"
SAMPLE_PROCESSING = "sample_processing"
PROCESS_RESPONSE = "process_response"
QUANTITATIVE_READOUT = "quantitative_readout"

EVIDENCE_TYPES: tuple[str, ...] = (
    OBJECT_HANDLING,
    APPARATUS_CONTROL,
    SAMPLE_PROCESSING,
    PROCESS_RESPONSE,
    QUANTITATIVE_READOUT,
)
HANDLING_AND_CONTROL: frozenset[str] = frozenset({OBJECT_HANDLING, APPARATUS_CONTROL})
EXECUTION_TYPES: frozenset[str] = frozenset({OBJECT_HANDLING, APPARATUS_CONTROL, SAMPLE_PROCESSING})
OBSERVATION_TYPES: frozenset[str] = frozenset({PROCESS_RESPONSE, QUANTITATIVE_READOUT})


@dataclass(frozen=True)
class LabelledCriterion:
    task_key: str
    id: str
    label: str
    rationale: str


@lru_cache(maxsize=4)
def _load_raw(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_classification(path: Path | None = None) -> dict[str, Any]:
    """Return the classification document (schema, status, labels, groups, tasks)."""
    doc = _load_raw(str(path or CLASSIFICATION_PATH))
    labels = set(doc["labels"])
    if labels != set(EVIDENCE_TYPES):
        raise ValueError(f"Classification labels {sorted(labels)} do not match {list(EVIDENCE_TYPES)}.")
    return doc


def criterion_labels(path: Path | None = None) -> dict[str, dict[str, str]]:
    """Return ``{task_key: {criterion_id: label}}`` preserving criterion order."""
    doc = load_classification(path)
    return {task: {c["id"]: c["label"] for c in entries} for task, entries in doc["tasks"].items()}


def iter_labelled(path: Path | None = None) -> Iterable[LabelledCriterion]:
    doc = load_classification(path)
    for task, entries in doc["tasks"].items():
        for c in entries:
            yield LabelledCriterion(task, c["id"], c["label"], c["rationale"])


def label_totals(path: Path | None = None) -> dict[str, int]:
    counts = Counter(c.label for c in iter_labelled(path))
    return {t: counts.get(t, 0) for t in EVIDENCE_TYPES}


def compare_with_paper(path: Path | None = None) -> dict[str, Any]:
    """Compare this repository's label totals with the counts reported in the LabAtlas paper."""
    ours = label_totals(path)
    rows = {
        t: {"autolab": ours[t], "paper": PAPER_EVIDENCE_TYPE_COUNTS[t], "difference": ours[t] - PAPER_EVIDENCE_TYPE_COUNTS[t]}
        for t in EVIDENCE_TYPES
    }
    ours_obs = sum(ours[t] for t in OBSERVATION_TYPES)
    paper_obs = sum(PAPER_EVIDENCE_TYPE_COUNTS[t] for t in OBSERVATION_TYPES)
    return {
        "by_type": rows,
        "observation_total": {"autolab": ours_obs, "paper": paper_obs, "difference": ours_obs - paper_obs},
        "execution_total": {
            "autolab": sum(ours[t] for t in EXECUTION_TYPES),
            "paper": sum(PAPER_EVIDENCE_TYPE_COUNTS[t] for t in EXECUTION_TYPES),
        },
        "exact_match": all(r["difference"] == 0 for r in rows.values()),
        # Upper bound on per-criterion agreement implied by the totals alone; the true agreement
        # cannot be measured until the official labels are published.
        "max_possible_agreement": sum(min(ours[t], PAPER_EVIDENCE_TYPE_COUNTS[t]) for t in EVIDENCE_TYPES),
    }


def check_against_tasks(task_criteria: Mapping[str, Iterable[str]], path: Path | None = None) -> list[str]:
    """Return problems found when matching the classification to ``{task_key: ordered criterion ids}``.

    An empty list means every criterion of every task has exactly one label, in the same order.
    """
    labels = criterion_labels(path)
    problems: list[str] = []
    for task, ids in task_criteria.items():
        ids = list(ids)
        if task not in labels:
            problems.append(f"{task}: task not classified")
            continue
        ours = list(labels[task])
        if ours != ids:
            missing = sorted(set(ids) - set(ours))
            extra = sorted(set(ours) - set(ids))
            problems.append(f"{task}: criterion ids differ (missing {missing}, extra {extra}, order {ours == ids})")
    for task in labels:
        if task not in task_criteria:
            problems.append(f"{task}: classified but absent from the checkout")
    return problems

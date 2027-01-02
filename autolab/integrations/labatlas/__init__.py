"""LabAtlas integration: task loading, Auto-Lab planning coverage, execution-vs-evidence scoring.

LabAtlas (https://github.com/CSU-JPG/LabAtlas, Apache-2.0) is used from an external checkout
pinned in `autolab.integrations.labatlas.pin`; nothing from it is vendored. Submodules import
their dependencies lazily, so this package import is cheap. Command line::

    python -m autolab.integrations.labatlas {list,plan,classify,score,run,autolab-eval,report}
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "LABATLAS_COMMIT": "pin",
    "LABATLAS_TAG": "pin",
    "LabAtlasCheckoutError": "checkout",
    "LabAtlasTask": "checkout",
    "load_tasks": "checkout",
    "locate_checkout": "checkout",
    "verify_pin": "checkout",
    "EVIDENCE_TYPES": "classification",
    "compare_with_paper": "classification",
    "criterion_labels": "classification",
    "load_classification": "classification",
    "TrialRecord": "scoring",
    "aggregate": "scoring",
    "parse_trial": "scoring",
    "score_records": "scoring",
    "score_trial": "scoring",
    "plan_instruction": "planner",
    "build_concurrent_replay_plan": "harness",
    "build_run_command": "harness",
    "check_prerequisites": "harness",
    "run_trial": "harness",
    "analyze_results_dir": "profiling",
    "analyze_trial_evidence": "profiling",
    "score_step_outcomes": "autolab_eval",
    "evaluate_committed_examples": "autolab_eval",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(f"{__name__}.{module}"), name)

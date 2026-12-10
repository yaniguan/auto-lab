"""Map of the consolidated package: layers, modules, and the standalone repos they replace."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = REPO_ROOT / "catalog" / "repos.json"
ISSUES_INDEX_PATH = REPO_ROOT / "catalog" / "issues_index.json"


@dataclass(frozen=True)
class Module:
    package: str
    layer: str
    replaces: str
    role: str


LAYERS: tuple[str, ...] = ("protocol", "rehearsal", "schedule", "hardware", "decision")

MODULES: tuple[Module, ...] = (
    Module("autolab.protocol", "protocol", "assayfold, lab-ears (protocol)",
           "Protocol schema, unit normalization, density/cleaning, rule and learned taggers, run-log import."),
    Module("autolab.rehearsal", "rehearsal", "lab-rehearsal",
           "Deck-state digital twin: volumes, tips, contamination, thermal state, episodic memory."),
    Module("autolab.rehearsal.gate", "rehearsal", "lab-verify",
           "Default-deny gates: protocol checks, Lean proofs, signed Lean-MCP capability envelopes."),
    Module("autolab.rehearsal.twins", "rehearsal", "twinstep",
           "Seeded protocol error twins, dependency ordering, baseline verifier, co-execution."),
    Module("autolab.schedule", "schedule", "labshift",
           "Instrument scheduling (greedy, LNS, CP-SAT), time padding, duty cycle, trajectories."),
    Module("autolab.hardware.opentrons", "hardware", "stepbot",
           "YAML protocol compiler, Opentrons codegen and simulation checks, robot HTTP runtime."),
    Module("autolab.hardware.hal", "hardware", "auto-lab",
           "Hardware abstraction layer with pre-execution safety gate, watchdog and dry-run ledger."),
    Module("autolab.hardware.motion", "hardware", "lab-hands",
           "Kinematics, collision, motion planning, time-optimal trajectories, slosh, tactile insertion."),
    Module("autolab.hardware.acoustic", "hardware", "lab-ears (acoustic)",
           "Acoustic feature extraction and anomaly detection for instrument monitoring."),
    Module("autolab.hardware.edge", "hardware", "lab-feet",
           "Distillation, int8/int4 quantization, C99 export and runtime for edge controllers."),
    Module("autolab.decision.design", "decision", "lab-decide",
           "Conformal trust regions and acquisition functions for experiment design."),
    Module("autolab.decision.why", "decision", "lab-ask-why",
           "Epistemic probes: BM25 retrieval, Socratic why-questions, abstention metrics."),
    Module("autolab.decision.sourcing", "decision", "buy-or-make",
           "Make-vs-buy triage: stock lookup, retrosynthesis routes, cost bounds."),
    Module("autolab.decision.attrib", "decision", "lab-attrib",
           "Post-run attribution: spectral/XRD deconvolution, blame and certified negative ledger."),
    Module("autolab.decision.atlas", "decision", "lab-automation-atlas",
           "Curated lab-automation atlas with SPDX license and link checks."),
)

# Standalone repositories whose code now lives in this package.
CONSOLIDATED_REPOS: tuple[str, ...] = (
    "lab-ask-why", "lab-decide", "buy-or-make", "lab-automation-atlas", "lab-verify",
    "lab-attrib", "labfill", "lab-ears", "lab-hands", "lab-feet", "lab-rehearsal",
    "labshift", "assayfold", "twinstep", "stepbot",
)

# Separate projects that stay in their own repositories.
COMPANION_REPOS: tuple[dict[str, str], ...] = (
    {"repo": "labbench-posttrain", "role": "Post-training data, packing and RL recipes."},
    {"repo": "YLM", "role": "Geometry-aware language model and LabLean protocol specification."},
    {"repo": "WignerFlow", "role": "Equivariant molecular-dynamics world model."},
    {"repo": "ouroboros-ocsr", "role": "Chemical structure recognition from images."},
)


# Historical 15-repository L6 -> L0 audit & log-routing order preserved for reflection/routing tools.
CORE_REPO_NAMES: tuple[str, ...] = (
    "lab-ask-why",
    "lab-decide",
    "buy-or-make",
    "labshift",
    "lab-automation-atlas",
    "lab-rehearsal",
    "lab-verify",
    "lab-attrib",
    "labbench-posttrain",
    "twinstep",
    "labfill",
    "lab-ears",
    "stepbot",
    "lab-hands",
    "lab-feet",
)


def modules_for_layer(layer: str) -> list[Module]:
    if layer not in LAYERS:
        raise KeyError(f"unknown layer {layer!r}; expected one of {LAYERS}")
    return [m for m in MODULES if m.layer == layer]


def load_catalog(path: Path | None = None) -> list[dict[str, Any]]:
    target = path or CATALOG_PATH
    if not target.exists():
        return []
    with target.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, dict) and "repos" in data:
        return list(data["repos"])
    return list(data)


def load_issues_index(path: Path | None = None) -> dict[str, Any]:
    target = path or ISSUES_INDEX_PATH
    if not target.exists():
        return {"total_issues": 0, "repos": {}}
    with target.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def get_repo(name: str, path: Path | None = None) -> dict[str, Any]:
    norm = name.strip().lower()
    for item in load_catalog(path):
        if item.get("repo", "").lower() == norm:
            return item
    raise KeyError(f"Unknown Auto-Lab repository: {name!r}")

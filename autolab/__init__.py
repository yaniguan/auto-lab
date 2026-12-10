"""Auto-Lab: protocol structuring, rehearsal, scheduling, hardware control and decision support
for autonomous wet laboratories, in one package.

Layers (each importable on its own):

- ``autolab.protocol``   parse and structure natural-language protocols, density/cleaning
- ``autolab.rehearsal``  digital-twin rehearsal, default-deny gates, error twins
- ``autolab.schedule``   DAG interleaving, time padding, co-execution, CP-SAT/LNS solvers
- ``autolab.hardware``   Opentrons compiler/codegen, HAL, motion, acoustic and edge runtime
- ``autolab.decision``   experiment design, epistemic probes, sourcing and attribution
- ``autolab.core``       shared labware/pipette catalog used by every layer
"""

from __future__ import annotations

from autolab.catalog import (
    COMPANION_REPOS,
    CONSOLIDATED_REPOS,
    CORE_REPO_NAMES,
    LAYERS,
    MODULES,
    Module,
    get_repo,
    load_catalog,
    load_issues_index,
    modules_for_layer,
)
from autolab.hardware.hal import (
    DryRunRecorderTransport,
    HalCommand,
    HalOpcode,
    HalTransportError,
    HardwareSafetyError,
    HardwareState,
    HeartbeatWatchdog,
    LedgerTamperError,
    OpentronsHttpHalTransport,
    PipetteSpec,
    PreExecutionSafetyGate,
    RobotHalController,
    SimHalTransport,
    WellSpec,
    WorkspaceBounds,
    build_standard_96well_deck,
    verify_dryrun_ledger,
)
from autolab.loop import SCENARIOS, run_closed_loop_scenario

__all__ = [
    "COMPANION_REPOS",
    "CONSOLIDATED_REPOS",
    "CORE_REPO_NAMES",
    "DryRunRecorderTransport",
    "HalCommand",
    "HalOpcode",
    "HalTransportError",
    "HardwareSafetyError",
    "HardwareState",
    "HeartbeatWatchdog",
    "LAYERS",
    "LedgerTamperError",
    "MODULES",
    "Module",
    "OpentronsHttpHalTransport",
    "PipetteSpec",
    "PreExecutionSafetyGate",
    "RobotHalController",
    "SCENARIOS",
    "SimHalTransport",
    "WellSpec",
    "WorkspaceBounds",
    "build_standard_96well_deck",
    "get_repo",
    "load_catalog",
    "load_issues_index",
    "modules_for_layer",
    "run_closed_loop_scenario",
    "verify_dryrun_ledger",
]

__version__ = "0.2.0"

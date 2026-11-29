"""Auto-Lab Hub: 7-Layer Embodied Co-Scientist Infrastructure & Post-Training Stack."""

from autolab.catalog import (
    COMPANION_REPOS,
    CORE_REPO_NAMES,
    LAYERS,
    get_repo,
    load_catalog,
    load_issues_index,
)
from autolab.hal import (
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
from autolab.loop_demo import SCENARIOS, run_closed_loop_scenario

__all__ = [
    "COMPANION_REPOS",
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
    "run_closed_loop_scenario",
    "verify_dryrun_ledger",
]

__version__ = "0.1.0"

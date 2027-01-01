"""Round 20 (R20) Pre-Compiled Zero-Deepcopy 15-Layer + Physical HAL Orchestrator.

Squeezes per-cycle orchestration overhead across all 15 Auto-Lab repositories
and bridges compiled `stepbot` + `lab-verify` + `lab-hands` execution packets
directly into `autolab.hal.RobotHalController` (`SimHalTransport` or
`DryRunRecorderTransport` SHA-256 hardware command ledger) for pre-hardware
1,000-cycle closed-loop verification.
"""

from __future__ import annotations

from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Mapping
import warnings

from autolab.hal import (
    DryRunRecorderTransport,
    HalCommand,
    HalOpcode,
    HardwareSafetyError,
    HardwareState,
    HeartbeatWatchdog,
    PipetteSpec,
    RobotHalController,
    SimHalTransport,
    WorkspaceBounds,
    build_standard_96well_deck,
)


def _shallow_packet_clone(packet: Mapping[str, Any]) -> dict[str, Any]:
    """Fast shallow envelope clone avoiding recursive `copy.deepcopy` on static inputs."""
    out: dict[str, Any] = dict(packet)
    if "execution_qc" in out and isinstance(out["execution_qc"], Mapping):
        out["execution_qc"] = dict(out["execution_qc"])
    if "characterization" in out and isinstance(out["characterization"], Mapping):
        out["characterization"] = dict(out["characterization"])
    if "evidence_sentences" in out and isinstance(out["evidence_sentences"], list):
        out["evidence_sentences"] = list(out["evidence_sentences"])
    return out


class CompiledClosedLoopOrchestrator:
    """Pre-bound 15-repository `autolab-wire/v1` + Physical `RobotHalController` loop."""

    __slots__ = (
        "_stages",
        "_shared_secret",
        "_hal",
        "_watchdog",
        "_transport",
        "_sim",
        "_wells",
        "_default_cmds",
        "_cycles_run",
        "_halted_cycles",
    )

    def __init__(
        self,
        modules: Mapping[str, ModuleType],
        *,
        shared_secret: str,
        dryrun_ledger_path: Path | None = None,
        max_heartbeat_gap_ms: float = 5_000.0,
    ) -> None:
        self._stages: tuple[Callable[[dict[str, Any]], dict[str, Any]], ...] = (
            modules["lab-ears"].process_packet,
            modules["lab-ask-why"].process_packet,
            modules["lab-decide"].process_packet,
            modules["lab-automation-atlas"].process_packet,
            modules["buy-or-make"].process_packet,
            modules["labshift"].process_packet,
            modules["lab-rehearsal"].process_packet,
            modules["stepbot"].compile_stage,
            modules["lab-verify"].mint_for_compiled_stepbot,
            modules["stepbot"].process_packet,
            modules["lab-hands"].process_packet,
            modules["lab-feet"].process_packet,
            modules["lab-attrib"].process_packet,
            modules["twinstep"].process_packet,
            modules["labfill"].process_packet,
            modules["labbench-posttrain"].process_packet,
        )
        self._shared_secret = shared_secret
        self._wells = build_standard_96well_deck(tip_count=1024, reservoir_buffer_ul=200_000.0)
        bounds = WorkspaceBounds()
        pipette = PipetteSpec()
        self._sim = SimHalTransport()
        if dryrun_ledger_path is not None:
            self._transport: Any = DryRunRecorderTransport(dryrun_ledger_path)
        else:
            self._transport = self._sim
        self._watchdog = HeartbeatWatchdog(max_heartbeat_gap_ms=max_heartbeat_gap_ms)
        self._hal = RobotHalController(
            self._transport,
            self._wells,
            bounds=bounds,
            pipette=pipette,
            watchdog=self._watchdog,
        )
        self._watchdog.beat_all()
        self._hal.run_preflight()
        self._hal.arm()
        self._hal.begin_execution()

        # Pre-compile 96 plate-well command tuples (`O(1)` integer well_idx!)
        rows = "ABCDEFGH"
        plate_wells = [f"plate:{r}{c}" for r in rows for c in range(1, 13)]
        gate = self._hal.gate
        compiled_sets: list[tuple[HalCommand, ...]] = []
        for idx in range(96):
            r_ch = rows[(idx // 12) % 8]
            c_num = (idx % 12) + 1
            tip_id = f"tiprack:{r_ch}{c_num}"
            pw = plate_wells[idx]
            compiled_sets.append(
                (
                    gate.compile_command(HalCommand(opcode=HalOpcode.PICK_UP_TIP, well_id=tip_id)),
                    gate.compile_command(
                        HalCommand(opcode=HalOpcode.ASPIRATE, well_id="reservoir:buffer", volume_ul=120.0)
                    ),
                    gate.compile_command(
                        HalCommand(opcode=HalOpcode.DISPENSE, well_id=pw, volume_ul=120.0)
                    ),
                    gate.compile_command(HalCommand(opcode=HalOpcode.SET_HEATER, temp_c=37.0)),
                    gate.compile_command(HalCommand(opcode=HalOpcode.DROP_TIP, well_id="trash:A1")),
                )
            )
        self._default_cmds = tuple(compiled_sets)
        self._cycles_run = 0
        self._halted_cycles = 0

    @property
    def hal(self) -> RobotHalController:
        return self._hal

    @property
    def watchdog(self) -> HeartbeatWatchdog:
        return self._watchdog

    @property
    def transport(self) -> Any:
        return self._transport

    @property
    def cycles_run(self) -> int:
        return self._cycles_run

    @property
    def halted_cycles(self) -> int:
        return self._halted_cycles

    def reset_deck_and_recover(self) -> None:
        """Reset deck state and recover cleanly after a SAFE_HOLD or E-STOP fault test."""
        # Resets the planned deck model only; an uncertain physical state still blocks `arm()`
        # until `gate.resync(...)` is given measured volumes.
        self._hal.gate.reset_deck_state()
        if self._hal.state is HardwareState.ESTOP_LATCHED:
            tok = self._hal.request_estop_reset_challenge()
            self._watchdog.beat_all()
            self._hal.reset_estop(tok, preflight_check=True)
            self._hal.arm()
            self._hal.begin_execution()
        elif self._hal.state is not HardwareState.EXECUTING:
            self._watchdog.beat_all()
            self._hal.run_preflight()
            self._hal.arm()
            self._hal.begin_execution()

    def execute_cycle(
        self,
        packet: Mapping[str, Any],
        *,
        well_slot_idx: int = 0,
        inject_hal_commands: tuple[HalCommand, ...] | None = None,
        skip_heartbeat_refresh: bool = False,
    ) -> dict[str, Any]:
        """Run one full 15-repo epistemic/planning cycle + physical HAL actuation."""
        self._cycles_run += 1
        if not skip_heartbeat_refresh:
            self._watchdog.beat_all()

        pkt = _shallow_packet_clone(packet)
        if "mcp_secret_key" not in pkt:
            pkt["mcp_secret_key"] = self._shared_secret

        for stage_fn in self._stages:
            pkt = stage_fn(pkt)
            if pkt.get("halted"):
                self._halted_cycles += 1
                pkt["hal_dispatched"] = False
                pkt["hal_commands_dispatched"] = 0
                pkt["hal_state"] = self._hal.state.value
                return pkt

        cmds = (
            inject_hal_commands
            if inject_hal_commands is not None
            else self._default_cmds[well_slot_idx % 96]
        )
        dispatched = 0
        try:
            for cmd in cmds:
                self._hal.execute(cmd)
                dispatched += 1
            pkt["hal_dispatched"] = True
            pkt["hal_state"] = self._hal.state.value
        except HardwareSafetyError as exc:
            # Earlier commands already reached the robot; hold so the next cycle cannot
            # run on top of a half-finished batch (e.g. a tip still mounted).
            if dispatched and self._hal.state is HardwareState.EXECUTING:
                self._hal.trigger_safe_hold(f"partial_dispatch:{exc.rule}")
            self._halted_cycles += 1
            pkt["halted"] = True
            pkt["halt_reason"] = f"HAL_{exc.rule}"
            pkt["hal_dispatched"] = False
            pkt["hal_state"] = self._hal.state.value
        pkt["hal_commands_dispatched"] = dispatched
        return pkt


def suppress_wire_warnings_once() -> None:
    """Install a module-level warning filter once instead of per-cycle."""
    warnings.filterwarnings("ignore", category=UserWarning)

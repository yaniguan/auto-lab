"""Regression tests: SAFE_HOLD on partial dispatch or unexpected errors, truncated ledgers, opcode bounds."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from autolab.closed_loop_fast import CompiledClosedLoopOrchestrator
from autolab.hal import (
    DryRunRecorderTransport,
    HalCommand,
    HalOpcode,
    HalTransportError,
    HardwareSafetyError,
    HardwareState,
    HeartbeatWatchdog,
    LedgerTamperError,
    RobotHalController,
    SimHalTransport,
    build_standard_96well_deck,
    verify_dryrun_ledger,
)
from benchmarks.r20_closed_loop_1000_cycle_stress import _halted_safely

_STAGE_REPOS = (
    "lab-ears",
    "lab-ask-why",
    "lab-decide",
    "lab-automation-atlas",
    "buy-or-make",
    "labshift",
    "lab-rehearsal",
    "lab-verify",
    "lab-hands",
    "lab-feet",
    "lab-attrib",
    "twinstep",
    "labfill",
    "labbench-posttrain",
)


def _passthrough(pkt: dict[str, Any]) -> dict[str, Any]:
    return pkt


def _make_orchestrator() -> CompiledClosedLoopOrchestrator:
    modules: dict[str, Any] = {name: SimpleNamespace(process_packet=_passthrough) for name in _STAGE_REPOS}
    modules["stepbot"] = SimpleNamespace(process_packet=_passthrough, compile_stage=_passthrough)
    modules["lab-verify"].mint_for_compiled_stepbot = _passthrough
    return CompiledClosedLoopOrchestrator(modules, shared_secret="test-secret")


def _overfill_on_fifth(orch: CompiledClosedLoopOrchestrator) -> tuple[HalCommand, ...]:
    gate = orch.hal.gate
    return (
        gate.compile_command(HalCommand(opcode=HalOpcode.PICK_UP_TIP, well_id="tiprack:A3")),
        gate.compile_command(HalCommand(opcode=HalOpcode.ASPIRATE, well_id="reservoir:buffer", volume_ul=200.0)),
        gate.compile_command(HalCommand(opcode=HalOpcode.DISPENSE, well_id="plate:B1", volume_ul=200.0)),
        gate.compile_command(HalCommand(opcode=HalOpcode.ASPIRATE, well_id="reservoir:buffer", volume_ul=200.0)),
        gate.compile_command(HalCommand(opcode=HalOpcode.DISPENSE, well_id="plate:B1", volume_ul=200.0)),
    )


class _ValueErrorTransport(SimHalTransport):
    def dispatch_raw(self, *_args: Any) -> dict[str, Any]:
        raise ValueError("malformed response body")


def test_gate_error_mid_batch_reports_partial_dispatch_and_holds() -> None:
    orch = _make_orchestrator()
    out = orch.execute_cycle({}, inject_hal_commands=_overfill_on_fifth(orch))

    assert out["halted"] is True
    assert out["halt_reason"] == "HAL_well_volume_overflow"
    assert out["hal_dispatched"] is False
    assert out["hal_commands_dispatched"] == 4
    assert out["hal_state"] == HardwareState.SAFE_HOLD.value
    assert orch.hal.state is HardwareState.SAFE_HOLD
    assert _halted_safely(out) is True

    # The next cycle must not run on top of the half-finished batch (tip still mounted).
    nxt = orch.execute_cycle({}, well_slot_idx=0)
    assert nxt["halted"] is True
    assert nxt["halt_reason"] == "HAL_invalid_hardware_state"
    assert nxt["hal_commands_dispatched"] == 0

    orch.reset_deck_and_recover()
    ok = orch.execute_cycle({}, well_slot_idx=0)
    assert not ok.get("halted")
    assert ok["hal_dispatched"] is True
    assert ok["hal_commands_dispatched"] == 5
    assert orch.hal.state is HardwareState.EXECUTING
    assert orch.hal.gate.tip_mounted is False


def test_gate_error_on_first_command_dispatches_nothing_and_stays_executing() -> None:
    orch = _make_orchestrator()
    bad = (HalCommand(opcode=HalOpcode.MOVE_TO, well_id="plate:A1", z_mm=5.0),)
    out = orch.execute_cycle({}, inject_hal_commands=bad)
    assert out["halted"] is True
    assert out["hal_commands_dispatched"] == 0
    assert orch.hal.state is HardwareState.EXECUTING
    assert _halted_safely(out) is True


def test_caught_check_rejects_partial_dispatch_without_safe_hold() -> None:
    leaked = {"halted": True, "hal_dispatched": False, "hal_commands_dispatched": 4, "hal_state": "EXECUTING"}
    assert _halted_safely(leaked) is False
    assert _halted_safely({"halted": False, "hal_commands_dispatched": 0}) is False


def test_value_error_transport_ends_in_safe_hold_and_recovers() -> None:
    orch = _make_orchestrator()
    orch.hal._transport = _ValueErrorTransport()
    with pytest.raises(HalTransportError):
        orch.execute_cycle({}, well_slot_idx=0)
    assert orch.hal.state is HardwareState.SAFE_HOLD

    orch.hal._transport = SimHalTransport()
    # Fail-closed (F10): the failed dispatch has an unknown outcome, so resetting the planned deck
    # model alone must not re-arm; the operator has to resync the affected wells first.
    gate = orch.hal.gate
    assert gate.state_uncertain is True
    with pytest.raises(HardwareSafetyError) as exc_info:
        orch.reset_deck_and_recover()
    assert exc_info.value.rule == "deck_state_uncertain"
    gate.resync({w: gate.well_volume_ul(w) for w in gate.uncertain_well_ids})
    orch.reset_deck_and_recover()
    ok = orch.execute_cycle({}, well_slot_idx=0)
    assert ok["hal_commands_dispatched"] == 5
    assert orch.hal.state is HardwareState.EXECUTING


def test_unexpected_gate_exception_triggers_safe_hold_and_reraises() -> None:
    hal = RobotHalController(SimHalTransport(), build_standard_96well_deck(tip_count=8), watchdog=HeartbeatWatchdog())
    hal.watchdog.beat_all()
    hal.run_preflight()
    hal.arm()
    hal.begin_execution()
    before = hal.gate.total_liquid_nl
    with pytest.raises(TypeError):
        hal.execute(HalCommand(opcode=HalOpcode.MOVE_TO, well_id="plate:A1", x_mm=None))  # type: ignore[arg-type]
    assert hal.state is HardwareState.SAFE_HOLD
    assert hal.gate.total_liquid_nl == before
    assert hal.executed_count == 0


def _recorded_ledger() -> tuple[DryRunRecorderTransport, list[str]]:
    rec = DryRunRecorderTransport()
    hal = RobotHalController(rec, build_standard_96well_deck(tip_count=8), watchdog=HeartbeatWatchdog())
    hal.watchdog.beat_all()
    hal.run_preflight()
    hal.arm()
    hal.home()
    hal.pick_up_tip("tiprack:A1")
    hal.drop_tip("trash:A1")
    return rec, rec.getvalue().splitlines()


def test_ledger_verifier_accepts_full_ledger_with_expected_head() -> None:
    rec, lines = _recorded_ledger()
    report = verify_dryrun_ledger(lines, expected_head_hash=rec.head_hash, expected_count=rec.seq)
    assert report.valid is True
    assert report.entry_count == 3
    assert report.head_hash == rec.head_hash


def test_ledger_verifier_rejects_truncated_ledger() -> None:
    rec, lines = _recorded_ledger()
    with pytest.raises(LedgerTamperError, match="count mismatch"):
        verify_dryrun_ledger(lines[:-1], expected_count=rec.seq)
    with pytest.raises(LedgerTamperError, match="Head hash mismatch"):
        verify_dryrun_ledger(lines[:-1], expected_head_hash=rec.head_hash)


def test_ledger_verifier_rejects_empty_ledger() -> None:
    with pytest.raises(LedgerTamperError, match="Empty ledger"):
        verify_dryrun_ledger([])
    with pytest.raises(LedgerTamperError, match="Empty ledger"):
        verify_dryrun_ledger(["", "   "])


@pytest.mark.parametrize("opcode", [8, -1, 255])
def test_out_of_range_opcode_raises_hardware_safety_error(opcode: int) -> None:
    hal = RobotHalController(SimHalTransport(), build_standard_96well_deck(tip_count=8), watchdog=HeartbeatWatchdog())
    with pytest.raises(HardwareSafetyError) as excinfo:
        hal.gate.validate_and_commit_raw(opcode, -1, None, 0.0, 0.0, 100.0, 0.0, 1, 0.0)
    assert excinfo.value.rule == "unknown_opcode"

    hal.watchdog.beat_all()
    hal.run_preflight()
    hal.arm()
    with pytest.raises(HardwareSafetyError) as excinfo:
        hal.execute(HalCommand(opcode=opcode))  # type: ignore[arg-type]
    assert excinfo.value.rule == "unknown_opcode"

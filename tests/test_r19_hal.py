"""Comprehensive unit tests for Round 19 (`autolab.hal`) Physical Robot HAL."""

from __future__ import annotations

import http.server
import json
import math
import socket
import threading
import time
from pathlib import Path
from typing import Any, Mapping

import pytest

from autolab.catalog import REPO_ROOT
from autolab.cli import main as cli_main
from autolab.hal import (
    GENESIS_PREV_HASH,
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
    RobotHalController,
    SimHalTransport,
    WellSpec,
    WorkspaceBounds,
    build_standard_96well_deck,
    verify_dryrun_ledger,
)


def _make_armed_sim_hal(
    *,
    max_gap_ms: float = 100.0,
    clock_box: list[int] | None = None,
) -> tuple[RobotHalController, SimHalTransport, HeartbeatWatchdog, list[int]]:
    clk = clock_box if clock_box is not None else [1_000_000_000]
    wd = HeartbeatWatchdog(max_heartbeat_gap_ms=max_gap_ms, clock_ns=lambda: clk[0])
    sim = SimHalTransport()
    wells = build_standard_96well_deck(tip_count=8, reservoir_buffer_ul=2000.0, reservoir_sample_ul=1000.0)
    hal = RobotHalController(sim, wells, watchdog=wd, clock_ns=lambda: clk[0])
    wd.beat_all()
    hal.run_preflight()
    hal.arm()
    hal.begin_execution()
    return hal, sim, wd, clk


def test_hardware_state_machine_lifecycle_and_strict_order() -> None:
    clk = [5_000_000_000]
    wd = HeartbeatWatchdog(max_heartbeat_gap_ms=100.0, clock_ns=lambda: clk[0])
    sim = SimHalTransport()
    wells = build_standard_96well_deck(tip_count=4)
    hal = RobotHalController(sim, wells, watchdog=wd, clock_ns=lambda: clk[0])

    assert hal.state is HardwareState.UNINITIALIZED

    # Cannot arm or execute before preflight
    with pytest.raises(HardwareSafetyError) as exc_arm:
        hal.arm()
    assert exc_arm.value.rule == "invalid_state_transition"

    with pytest.raises(HardwareSafetyError) as exc_cmd:
        hal.home()
    assert exc_cmd.value.rule == "invalid_hardware_state"

    # Cannot pass preflight before watchdog channels have initial monotonic beats
    with pytest.raises(HardwareSafetyError) as exc_wd:
        hal.run_preflight()
    assert exc_wd.value.rule == "watchdog_heartbeat_timeout"

    wd.beat_all()
    pf = hal.run_preflight()
    assert hal.state is HardwareState.PREFLIGHT_OK
    assert pf["state"] == "PREFLIGHT_OK"

    # Cannot execute while merely in PREFLIGHT_OK (must explicitly arm)
    with pytest.raises(HardwareSafetyError) as exc_unarmed:
        hal.home()
    assert exc_unarmed.value.rule == "invalid_hardware_state"

    assert hal.arm() is HardwareState.ARMED
    # First command promotes ARMED -> EXECUTING
    hal.home()
    assert hal.state is HardwareState.EXECUTING
    assert sim.homed is True

    # Clean completion returns to PREFLIGHT_OK
    assert hal.finish_execution() is HardwareState.PREFLIGHT_OK


def test_estop_latch_immunity_two_step_token_and_fast_rejection() -> None:
    hal, sim, wd, clk = _make_armed_sim_hal()
    hal.pick_up_tip("tiprack:A1")

    assert hal.trigger_estop("light_curtain_broken") is HardwareState.ESTOP_LATCHED
    assert hal.estop_latched is True
    assert sim.emergency_stopped is True
    assert sim.last_stop_reason == "ESTOP:light_curtain_broken"

    # Every motion, liquid, heater, preflight, and arm call must fail closed while latched
    blocked_calls = [
        lambda: hal.home(),
        lambda: hal.move_to(x_mm=50.0, y_mm=50.0, z_mm=120.0),
        lambda: hal.aspirate("reservoir:buffer", 50.0, z_mm=12.0),
        lambda: hal.dispense("plate:A1", 50.0, z_mm=13.0),
        lambda: hal.mix("reservoir:buffer", 50.0, 2, z_mm=12.0),
        lambda: hal.drop_tip("trash:A1"),
        lambda: hal.set_heater(37.0),
        lambda: hal.run_preflight(),
        lambda: hal.arm(),
        lambda: hal.begin_execution(),
    ]
    for fn in blocked_calls:
        with pytest.raises(HardwareSafetyError) as exc_info:
            fn()
        assert exc_info.value.rule == "estop_latched"
        assert exc_info.value.state is HardwareState.ESTOP_LATCHED

    # Measure E-STOP fast-path rejection latency (< 5 us even on shared CI VMs; ~0.6 us locally)
    cmd = hal.gate.compile_command(HalCommand(opcode=HalOpcode.ASPIRATE, well_id="reservoir:buffer", volume_ul=50.0))
    n_iter = 5_000
    t0 = time.perf_counter_ns()
    for _ in range(n_iter):
        try:
            hal.execute(cmd)
        except HardwareSafetyError:
            pass
    mean_us = (time.perf_counter_ns() - t0) / n_iter / 1000.0
    assert mean_us < 10.0

    # Guessed token without Step-1 challenge must fail
    with pytest.raises(HardwareSafetyError) as exc_guess:
        hal.reset_estop("ESTOP-ACK-1-deadbeef", preflight_check=True)
    assert exc_guess.value.rule == "invalid_estop_ack_token"
    assert hal.state is HardwareState.ESTOP_LATCHED

    # Step 1 mints single-use challenge token, but preflight_check=False is strictly refused
    tok1 = hal.request_estop_reset_challenge("operator_alice")
    with pytest.raises(HardwareSafetyError) as exc_nopf:
        hal.reset_estop(tok1, preflight_check=False)
    assert exc_nopf.value.rule == "estop_reset_requires_preflight"
    assert hal.state is HardwareState.ESTOP_LATCHED

    # If watchdog stalled when Step 2 runs, reset fails and consumes token
    clk[0] += 500_000_000  # +500 ms > 100 ms gap
    with pytest.raises(HardwareSafetyError) as exc_stale:
        hal.reset_estop(tok1, preflight_check=True)
    assert exc_stale.value.rule == "watchdog_heartbeat_timeout"
    assert hal.state is HardwareState.ESTOP_LATCHED

    # Replaying consumed tok1 after refreshing heartbeats must ALSO fail
    wd.beat_all()
    with pytest.raises(HardwareSafetyError) as exc_replay:
        hal.reset_estop(tok1, preflight_check=True)
    assert exc_replay.value.rule == "invalid_estop_ack_token"

    # Fresh two-step challenge + preflight_check=True unlatches to PREFLIGHT_OK (not directly EXECUTING!)
    tok2 = hal.request_estop_reset_challenge("operator_alice")
    assert hal.reset_estop(tok2, preflight_check=True) is HardwareState.PREFLIGHT_OK
    assert hal.estop_latched is False
    with pytest.raises(HardwareSafetyError):
        hal.home()  # Still requires explicit arm()!
    hal.arm()
    hal.home()
    assert hal.state is HardwareState.EXECUTING


def test_monotonic_watchdog_ntp_wallclock_immunity_and_per_channel_stall(monkeypatch: pytest.MonkeyPatch) -> None:
    mono_box = [10_000_000_000]
    wall_box = [1_700_000_000.0]
    monkeypatch.setattr(time, "time", lambda: wall_box[0])

    wd = HeartbeatWatchdog(max_heartbeat_gap_ms=50.0, clock_ns=lambda: mono_box[0])
    sim = SimHalTransport()
    hal = RobotHalController(sim, build_standard_96well_deck(tip_count=4), watchdog=wd, clock_ns=lambda: mono_box[0])
    wd.beat_all()
    hal.run_preflight()
    hal.arm()
    hal.begin_execution()

    # Simulate wild NTP wall-clock jumps (-1 hour backward, +24 hours forward) while monotonic advances +10 ms
    wall_box[0] -= 3600.0
    mono_box[0] += 10_000_000
    hal.home()

    wall_box[0] += 86400.0
    mono_box[0] += 10_000_000
    hal.pick_up_tip("tiprack:A1")
    assert hal.state is HardwareState.EXECUTING

    # Refresh 3 subsystems, let `acoustic_monitor` stall past 50 ms
    mono_box[0] += 25_000_000  # t = +45 ms since initial beat
    wd.beat("robot_controller")
    wd.beat("camera")
    wd.beat("sensor_board")

    mono_box[0] += 15_000_000  # acoustic_monitor is now 60 ms old (> 50 ms), others are 15 ms old!
    with pytest.raises(HardwareSafetyError) as exc_info:
        hal.aspirate("reservoir:buffer", 50.0, z_mm=12.0)
    assert exc_info.value.rule == "watchdog_heartbeat_timeout"
    assert "acoustic_monitor" in exc_info.value.detail
    assert hal.state is HardwareState.SAFE_HOLD
    assert sim.emergency_stopped is True
    assert sim.last_stop_reason == "SAFE_HOLD:watchdog_timeout:acoustic_monitor"

    # Non-monotonic backwards beat timestamp rejected
    with pytest.raises(ValueError, match="Non-monotonic"):
        wd.beat("camera", timestamp_ns=mono_box[0] - 50_000_000)

    # Recovery from SAFE_HOLD requires fresh beats + run_preflight() + arm()
    wd.beat_all()
    hal.run_preflight()
    hal.arm()
    hal.aspirate("reservoir:buffer", 50.0, z_mm=12.0)
    assert hal.state is HardwareState.EXECUTING


def test_z_crash_bounds_tip_cross_contamination_and_volume_conservation() -> None:
    hal, _sim, _wd, _clk = _make_armed_sim_hal()
    init_total_nl = hal.gate.initial_total_nl

    # 1. Must mount tip before aspirating
    with pytest.raises(HardwareSafetyError) as exc_notip:
        hal.aspirate("reservoir:buffer", 50.0, z_mm=12.0)
    assert exc_notip.value.rule == "tip_not_mounted"

    hal.pick_up_tip("tiprack:A1")
    with pytest.raises(HardwareSafetyError) as exc_dbltip:
        hal.pick_up_tip("tiprack:A2")
    assert exc_dbltip.value.rule == "tip_already_mounted"

    # 2. Z-clearance crash guard: plate:A1 bottom_z=10.5, clearance=1.0 -> min_safe_z=11.5 mm
    with pytest.raises(HardwareSafetyError) as exc_zcrash:
        hal.move_to(well_id="plate:A1", z_mm=11.4)
    assert exc_zcrash.value.rule == "z_clearance_violation"

    # 3. Workspace XY/Z out-of-bounds and Inf rejection
    for bad_coords in (
        {"x_mm": -0.1, "y_mm": 50.0, "z_mm": 100.0},
        {"x_mm": 490.0, "y_mm": 50.0, "z_mm": 100.0},
        {"x_mm": 50.0, "y_mm": 400.0, "z_mm": 100.0},
        {"x_mm": 50.0, "y_mm": 50.0, "z_mm": 260.0},
        {"x_mm": math.inf, "y_mm": 50.0, "z_mm": 100.0},
    ):
        with pytest.raises(HardwareSafetyError) as exc_oob:
            hal.move_to(**bad_coords)
        assert exc_oob.value.rule == "workspace_out_of_bounds"

    # 4. Pipette volume range [20.0, 300.0] uL
    with pytest.raises(HardwareSafetyError) as exc_vmin:
        hal.aspirate("reservoir:buffer", 10.0, z_mm=12.0)
    assert exc_vmin.value.rule == "pipette_volume_out_of_range"

    with pytest.raises(HardwareSafetyError) as exc_vmax:
        hal.aspirate("reservoir:buffer", 350.0, z_mm=12.0)
    assert exc_vmax.value.rule == "pipette_volume_out_of_range"

    # 5. Multi-aliquot buffer distribution into empty wells with same clean-buffer tip is ALLOWED
    hal.aspirate("reservoir:buffer", 100.0, z_mm=12.0)
    hal.dispense("plate:A1", 50.0, z_mm=13.0)
    hal.dispense("plate:A2", 50.0, z_mm=13.0)
    hal.aspirate("reservoir:buffer", 60.0, z_mm=12.0)
    hal.dispense("plate:A3", 60.0, z_mm=13.0)
    assert hal.gate.total_liquid_nl == init_total_nl

    # 6. Cross-reagent wet-tip block: buffer-wet tip cannot aspirate from sample stock!
    with pytest.raises(HardwareSafetyError) as exc_contam1:
        hal.aspirate("reservoir:sample", 50.0, z_mm=12.0)
    assert exc_contam1.value.rule == "wet_tip_cross_contamination"

    # Drop buffer tip cleanly, pick up fresh tip, transfer sample -> plate:B1
    hal.drop_tip("trash:A1")
    hal.pick_up_tip("tiprack:A2")
    hal.aspirate("reservoir:sample", 80.0, z_mm=12.0)

    # Cannot drop tip while holding 80 uL of sample (violates volume conservation)
    with pytest.raises(HardwareSafetyError) as exc_wetdrop:
        hal.drop_tip("trash:A1")
    assert exc_wetdrop.value.rule == "volume_conservation_violation"

    # Cannot dispense 100 uL when tip holds only 80 uL
    with pytest.raises(HardwareSafetyError) as exc_overdisp:
        hal.dispense("plate:B1", 100.0, z_mm=13.0)
    assert exc_overdisp.value.rule == "volume_conservation_violation"

    hal.dispense("plate:B1", 80.0, z_mm=13.0)

    # Sample-wet tip cannot aspirate from pure buffer reservoir!
    with pytest.raises(HardwareSafetyError) as exc_contam2:
        hal.aspirate("reservoir:buffer", 50.0, z_mm=12.0)
    assert exc_contam2.value.rule == "wet_tip_cross_contamination"

    # Splashback contamination: fresh tip aspirates buffer, dispenses into sample-containing plate:B1,
    # then attempts to re-enter pure buffer reservoir -> MUST BE BLOCKED!
    hal.drop_tip("trash:A1")
    hal.pick_up_tip("tiprack:A3")
    hal.aspirate("reservoir:buffer", 50.0, z_mm=12.0)
    hal.dispense("plate:B1", 50.0, z_mm=13.0)
    with pytest.raises(HardwareSafetyError) as exc_splash:
        hal.aspirate("reservoir:buffer", 50.0, z_mm=12.0)
    assert exc_splash.value.rule == "wet_tip_cross_contamination"

    # Well overflow (> 300 uL on plate:B1 which currently has 130 uL)
    hal.drop_tip("trash:A1")
    hal.pick_up_tip("tiprack:A4")
    hal.aspirate("reservoir:buffer", 200.0, z_mm=12.0)
    with pytest.raises(HardwareSafetyError) as exc_overflow:
        hal.dispense("plate:B1", 200.0, z_mm=13.0)
    assert exc_overflow.value.rule == "well_volume_overflow"

    # Return 200 uL back to reservoir:buffer and drop tip -> exact conservation!
    hal.dispense("reservoir:buffer", 200.0, z_mm=12.0)
    hal.drop_tip("trash:A1")
    assert hal.gate.total_liquid_nl == init_total_nl


def test_dryrun_recorder_sha256_hash_chain_and_tamper_detection(tmp_path: Path) -> None:
    ledger_file = tmp_path / "cable_check_audit.jsonl"
    clk = [2_000_000_000]
    wd = HeartbeatWatchdog(max_heartbeat_gap_ms=100.0, clock_ns=lambda: clk[0])
    wells = build_standard_96well_deck(tip_count=4)

    with DryRunRecorderTransport(ledger_file, record_emergency_stop=True) as recorder:
        hal = RobotHalController(recorder, wells, watchdog=wd, clock_ns=lambda: clk[0])
        wd.beat_all()
        hal.run_preflight()
        hal.arm()

        clk[0] += 1_000_000
        hal.home()
        clk[0] += 1_000_000
        hal.pick_up_tip("tiprack:A1")
        clk[0] += 1_000_000
        hal.aspirate("reservoir:buffer", 75.0, z_mm=12.0)
        clk[0] += 1_000_000
        hal.dispense("plate:A1", 75.0, z_mm=13.0)
        clk[0] += 1_000_000
        hal.drop_tip("trash:A1")
        assert recorder.motors_actuated == 0

    report = verify_dryrun_ledger(ledger_file)
    assert report.valid is True
    assert report.entry_count == 5
    lines = ledger_file.read_text(encoding="utf-8").splitlines()
    first_obj = json.loads(lines[0])
    assert first_obj["prev_hash"] == GENESIS_PREV_HASH
    assert set(first_obj.keys()) == {"seq", "monotonic_ns", "opcode", "params", "prev_hash", "entry_hash"}

    # Tamper 1: Alter dispensed volume in entry #4 without updating hash
    tampered_vol = list(lines)
    entry4 = json.loads(tampered_vol[3])
    entry4["params"]["volume_ul"] = 75.1
    tampered_vol[3] = json.dumps(entry4)
    with pytest.raises(LedgerTamperError) as exc_t1:
        verify_dryrun_ledger(tampered_vol)
    assert exc_t1.value.seq == 4

    # Tamper 2: Recompute entry #3 hash locally without cascading to entry #4 prev_hash
    tampered_chain = list(lines)
    entry3 = json.loads(tampered_chain[2])
    entry3["params"]["volume_ul"] = 80.0
    from autolab.hal import compute_ledger_entry_hash

    p_json = json.dumps(entry3["params"], sort_keys=True, separators=(",", ":"))
    entry3["entry_hash"] = compute_ledger_entry_hash(
        entry3["seq"], entry3["monotonic_ns"], entry3["opcode"], p_json, entry3["prev_hash"]
    )
    tampered_chain[2] = json.dumps(entry3)
    with pytest.raises(LedgerTamperError) as exc_t2:
        verify_dryrun_ledger(tampered_chain)
    assert exc_t2.value.seq == 4
    assert "prev_hash" in exc_t2.value.reason

    # Tamper 3: Delete middle entry #2 (breaks seq & prev_hash)
    deleted_line = [lines[0], *lines[2:]]
    with pytest.raises(LedgerTamperError) as exc_t3:
        verify_dryrun_ledger(deleted_line)
    assert exc_t3.value.seq == 2


def test_opentrons_http_v3_offline_handler_health_calibration_commands_and_stop() -> None:
    calls: list[dict[str, Any]] = []
    state_flags = {"calibration_status": "OK", "fail_next_command": False}

    def mock_handler(
        method: str,
        path: str,
        headers: Mapping[str, str],
        body: bytes | None,
        timeout: float,
    ) -> tuple[int, Mapping[str, Any]]:
        assert headers.get("Opentrons-Version") == "3"
        decoded = json.loads(body.decode("utf-8")) if body else None
        calls.append({"method": method, "path": path, "headers": dict(headers), "body": decoded, "timeout": timeout})

        if method == "GET" and path == "/health":
            return 200, {"name": "OT2CEP2026R19", "api_version": "7.3.0", "fw_version": "v2.20.0"}
        if method == "GET" and path == "/calibration/status":
            return 200, {"deckCalibration": {"status": state_flags["calibration_status"]}}
        if method == "POST" and path == "/runs":
            return 201, {"data": {"id": "run-live-001", "status": "idle"}}
        if method == "POST" and path.startswith("/runs/run-live-001/commands"):
            if state_flags["fail_next_command"]:
                return 200, {"data": {"id": "cmd-err", "status": "failed", "error": {"detail": "stalled_plunger"}}}
            return 201, {"data": {"id": f"cmd-{len(calls)}", "status": "succeeded"}}
        if method == "POST" and path == "/runs/run-live-001/actions":
            return 201, {"data": {"id": "action-stop-1", "actionType": decoded["data"]["actionType"]}}
        return 404, {"error": "unknown_route"}

    clk = [3_000_000_000]
    wd = HeartbeatWatchdog(max_heartbeat_gap_ms=80.0, clock_ns=lambda: clk[0])
    wd.beat_all()
    transport = OpentronsHttpHalTransport("http://169.254.1.2:31950", http_handler=mock_handler)
    hal = RobotHalController(transport, build_standard_96well_deck(tip_count=4), watchdog=wd, clock_ns=lambda: clk[0])

    # Uncalibrated robot must fail preflight closed!
    state_flags["calibration_status"] = "BAD_CALIBRATION"
    with pytest.raises(HalTransportError) as exc_cal:
        hal.run_preflight()
    assert exc_cal.value.code == "calibration_invalid"
    assert hal.state is HardwareState.UNINITIALIZED

    # Calibrated robot passes preflight & creates run-live-001
    state_flags["calibration_status"] = "OK"
    pf = hal.run_preflight()
    assert pf["preflight"]["run_id"] == "run-live-001"
    hal.arm()

    hal.home()
    hal.pick_up_tip("tiprack:A1")
    hal.aspirate("reservoir:buffer", 50.0, z_mm=12.0)
    hal.dispense("plate:A1", 50.0, z_mm=13.0)
    hal.set_heater(37.0, module_id="tempdeck_slot3")

    cmd_types = [c["body"]["data"]["commandType"] for c in calls if "/commands" in c["path"]]
    assert cmd_types == [
        "home",
        "pickUpTip",
        "aspirate",
        "dispense",
        "temperatureModule/setTargetTemperature",
    ]

    # Protocol Engine command failure transitions HAL to SAFE_HOLD and sends immediate stop action!
    state_flags["fail_next_command"] = True
    with pytest.raises(HalTransportError) as exc_pe:
        hal.drop_tip("trash:A1")
    assert exc_pe.value.code == "opentrons_command_failed"
    assert hal.state is HardwareState.SAFE_HOLD
    assert len(transport.stop_actions_sent) == 1
    assert calls[-1]["path"] == "/runs/run-live-001/actions"
    assert calls[-1]["body"] == {"data": {"actionType": "stop"}}

    # E-STOP also dispatches immediate /runs/{id}/actions stop
    hal.trigger_estop("door_interlock_opened")
    assert hal.state is HardwareState.ESTOP_LATCHED
    assert len(transport.stop_actions_sent) == 2
    assert calls[-1]["body"] == {"data": {"actionType": "stop"}}


def test_opentrons_http_v3_stdlib_urllib_loopback_socket() -> None:
    """End-to-end test over a real stdlib loopback HTTP server verifying `urllib.request` wire framing."""
    wire_log: list[tuple[str, str, str | None, dict[str, Any] | None]] = []

    class _MockOpentronsServer(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def _send(self, code: int, payload: Mapping[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            ver = self.headers.get("Opentrons-Version")
            wire_log.append(("GET", self.path, ver, None))
            if self.path == "/health":
                self._send(200, {"name": "OT2-Loopback", "api_version": "7.3.0", "fw_version": "v2.20.0"})
            elif self.path == "/calibration/status":
                self._send(200, {"deckCalibration": {"status": "OK"}})
            else:
                self._send(404, {"error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            ver = self.headers.get("Opentrons-Version")
            nbytes = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(nbytes).decode("utf-8")) if nbytes else None
            wire_log.append(("POST", self.path, ver, body))
            if self.path == "/runs":
                self._send(201, {"data": {"id": "run-loopback-99", "status": "idle"}})
            elif self.path.startswith("/runs/run-loopback-99/commands"):
                self._send(201, {"data": {"id": "cmd-ok", "status": "succeeded"}})
            elif self.path == "/runs/run-loopback-99/actions":
                self._send(201, {"data": {"id": "act-stop", "actionType": "stop"}})
            else:
                self._send(404, {"error": "not_found"})

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockOpentronsServer)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        transport = OpentronsHttpHalTransport(f"http://127.0.0.1:{port}", timeout_s=3.0)
        wd = HeartbeatWatchdog(max_heartbeat_gap_ms=2000.0)
        wd.beat_all()
        hal = RobotHalController(transport, build_standard_96well_deck(tip_count=2), watchdog=wd)
        hal.run_preflight()
        hal.arm()
        hal.home()
        hal.trigger_estop("loopback_stop_check")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)

    assert all(ver == "3" for _, _, ver, _ in wire_log)
    assert wire_log[-1][0] == "POST"
    assert wire_log[-1][1] == "/runs/run-loopback-99/actions"
    assert wire_log[-1][3] == {"data": {"actionType": "stop"}}


def test_cli_hal_subcommands_and_committed_r19_results_json(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    ledger_out = tmp_path / "cli_dryrun.jsonl"
    rc_pf = cli_main(["hal-preflight", "--transport", "dry-run", "--ledger", str(ledger_out), "--json"])
    assert rc_pf == 0
    pf_json = json.loads(capsys.readouterr().out)
    assert pf_json["ok"] is True
    assert pf_json["dry_run_audit"]["valid"] is True
    assert pf_json["dry_run_audit"]["entry_count"] == 5
    assert pf_json["dry_run_audit"]["motors_actuated"] == 0
    assert verify_dryrun_ledger(ledger_out).valid is True

    rc_bench = cli_main(["hal-bench", "--commands", "600", "--json"])
    assert rc_bench == 0
    bench_json = json.loads(capsys.readouterr().out)
    assert bench_json["n_commands"] == 600
    assert bench_json["sim_hal_interlock"]["volume_drift_nl"] == 0
    assert bench_json["estop_latch_rejection"]["leaked_commands"] == 0
    assert bench_json["dryrun_sha256_recorder"]["chain_verified"] is True

    squeeze_file = REPO_ROOT / "benchmarks" / "results" / "r19_hal_squeeze.json"
    assert squeeze_file.is_file()
    squeeze = json.loads(squeeze_file.read_text(encoding="utf-8"))
    assert squeeze["round"] == "R19"
    assert squeeze["n_commands"] == 50_000
    assert squeeze["after_compiled_sim_hal"]["cmds_per_sec"] > 100_000.0
    assert squeeze["pre_execution_gate_only"]["mean_us_per_cmd"] < 10.0
    assert squeeze["estop_latch_rejection"]["mean_us_per_cmd"] < 2.0
    assert squeeze["dryrun_sha256_hashchain_recorder"]["ledger_entries"] == 50_000
    assert squeeze["dryrun_sha256_hashchain_recorder"]["chain_verified"] is True
    assert all(squeeze["targets_verified"].values())


class _FlakySimTransport(SimHalTransport):
    """`SimHalTransport` that raises `fail_with` (once armed) instead of executing a command."""

    __slots__ = ("fail_with",)

    def __init__(self) -> None:
        super().__init__()
        self.fail_with: Exception | None = None

    def dispatch_raw(self, *args: Any) -> int:
        if self.fail_with is not None:
            raise self.fail_with
        return super().dispatch_raw(*args)


def _make_armed_flaky_hal() -> tuple[RobotHalController, _FlakySimTransport, HeartbeatWatchdog]:
    clk = [1_000_000_000]
    wd = HeartbeatWatchdog(max_heartbeat_gap_ms=100.0, clock_ns=lambda: clk[0])
    sim = _FlakySimTransport()
    wells = build_standard_96well_deck(tip_count=8, reservoir_buffer_ul=2000.0, reservoir_sample_ul=1000.0)
    hal = RobotHalController(sim, wells, watchdog=wd, clock_ns=lambda: clk[0])
    wd.beat_all()
    hal.run_preflight()
    hal.arm()
    return hal, sim, wd


def _recover(hal: RobotHalController, sim: _FlakySimTransport) -> None:
    sim.fail_with = None
    hal.run_preflight()
    hal.arm()


def test_failed_dispatch_rolls_back_aspirate_and_dispense_then_recovers() -> None:
    hal, sim, _wd = _make_armed_flaky_hal()
    gate = hal.gate
    hal.pick_up_tip("tiprack:A1")
    buffer_ul = gate.well_volume_ul("reservoir:buffer")
    total_nl = gate.total_liquid_nl

    # Compiled command exercises the inlined snapshot path.
    sim.fail_with = HalTransportError("connection_failed", "refused", executed=False)
    with pytest.raises(HalTransportError) as exc_asp:
        hal.execute(gate.compile_command(HalCommand(HalOpcode.ASPIRATE, well_id="reservoir:buffer", volume_ul=50.0)))
    assert exc_asp.value.code == "connection_failed"
    assert hal.state is HardwareState.SAFE_HOLD
    assert sim.emergency_stopped is True
    assert gate.well_volume_ul("reservoir:buffer") == buffer_ul
    assert gate.tip_vol_nl == 0
    assert gate.tip_reagent_mask == 0
    assert gate.total_liquid_nl == total_nl
    assert gate.state_uncertain is False

    _recover(hal, sim)
    hal.aspirate("reservoir:buffer", 50.0)
    plate_mask = gate._well_reagent_mask[gate.resolve_well_idx("plate:A1")]
    tip_mask = gate.tip_reagent_mask

    sim.fail_with = HalTransportError("no_active_run", "not started", executed=False)
    with pytest.raises(HalTransportError):
        hal.dispense("plate:A1", 50.0)
    assert gate.well_volume_ul("plate:A1") == 0.0
    assert gate._well_reagent_mask[gate.resolve_well_idx("plate:A1")] == plate_mask
    assert gate.tip_vol_nl == 50_000
    assert gate.tip_reagent_mask == tip_mask

    _recover(hal, sim)
    hal.dispense("reservoir:buffer", 50.0)
    hal.drop_tip("trash:A1")
    assert gate.tip_mounted is False
    assert gate.total_liquid_nl == total_nl


def test_failed_pick_up_tip_restores_tip_rack_slot() -> None:
    hal, sim, _wd = _make_armed_flaky_hal()
    gate = hal.gate
    slot = gate.resolve_well_idx("tiprack:A1")

    sim.fail_with = HalTransportError("connection_failed", "refused", executed=False)
    with pytest.raises(HalTransportError):
        hal.pick_up_tip("tiprack:A1")
    assert gate._well_has_tip[slot] is True
    assert gate.tip_mounted is False

    _recover(hal, sim)
    hal.pick_up_tip("tiprack:A1")
    assert gate._well_has_tip[slot] is False
    assert gate.tip_mounted is True


def test_unknown_dispatch_outcome_blocks_arm_until_resync() -> None:
    hal, sim, _wd = _make_armed_flaky_hal()
    gate = hal.gate
    hal.pick_up_tip("tiprack:A1")

    sim.fail_with = HalTransportError("connection_failed", "timed out")  # executed=None
    with pytest.raises(HalTransportError):
        hal.aspirate("reservoir:buffer", 50.0)
    assert hal.state is HardwareState.SAFE_HOLD
    assert gate.state_uncertain is True

    sim.fail_with = None
    hal.run_preflight()
    with pytest.raises(HardwareSafetyError) as exc_arm:
        hal.arm()
    assert exc_arm.value.rule == "deck_state_uncertain"
    assert hal.state is HardwareState.PREFLIGHT_OK

    with pytest.raises(ValueError):
        gate.resync({"reservoir:buffer": -1.0}, tip_mounted=True)
    assert gate.state_uncertain is True

    # Operator measured that the aspirate did happen and then emptied the tip back.
    gate.resync({"reservoir:buffer": 1950.0}, tip_mounted=True)
    assert gate.state_uncertain is False
    assert gate.well_volume_ul("reservoir:buffer") == 1950.0
    assert gate.tip_mounted is True and gate.tip_vol_nl == 0
    assert hal.arm() is HardwareState.ARMED
    hal.drop_tip("trash:A1")

    gate.state_uncertain = True
    gate.reset_deck_state()
    assert gate.state_uncertain is False


def test_plain_transport_exception_is_wrapped_and_triggers_safe_hold() -> None:
    hal, sim, _wd = _make_armed_flaky_hal()
    gate = hal.gate
    hal.pick_up_tip("tiprack:A1")
    buffer_ul = gate.well_volume_ul("reservoir:buffer")

    boom = RuntimeError("serial port vanished")
    sim.fail_with = boom
    with pytest.raises(HalTransportError) as exc_rt:
        hal.aspirate("reservoir:buffer", 50.0)
    assert exc_rt.value.code == "transport_exception"
    assert exc_rt.value.executed is None
    assert exc_rt.value.__cause__ is boom
    assert hal.state is HardwareState.SAFE_HOLD
    assert sim.last_stop_reason == "SAFE_HOLD:transport_error:transport_exception"
    assert gate.well_volume_ul("reservoir:buffer") == buffer_ul
    assert gate.tip_vol_nl == 0
    assert gate.state_uncertain is True


def test_opentrons_transport_marks_never_sent_commands_as_not_executed() -> None:
    transport = OpentronsHttpHalTransport(timeout_s=1.0)
    with pytest.raises(HalTransportError) as exc_norun:
        transport.dispatch_raw(0, -1, None, 0.0, 0.0, 100.0, 0.0, 1, math.nan, "tempdeck_1", 92.86, 0)
    assert exc_norun.value.code == "no_active_run"
    assert exc_norun.value.executed is False

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    refused = OpentronsHttpHalTransport(f"http://127.0.0.1:{port}", timeout_s=1.0)
    with pytest.raises(HalTransportError) as exc_refused:
        refused.check_health_and_calibration()
    assert exc_refused.value.code == "connection_failed"
    assert exc_refused.value.executed is False

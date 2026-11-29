"""Round 19 (R19) Physical Robot HAL Interlock, Watchdog & SHA-256 Dry-Run Benchmark.

Measures 50,000-command dispatch + safety interlock + monotonic heartbeat watchdog
+ SHA-256 hash-chained JSONL audit throughput (`cmds/sec`, `p50/p99 us/cmd`),
E-STOP `< 2 us` latch rejection, `< 10 us/cmd` pre-execution gate latency, and
offline Opentrons HTTP API v3 (`Opentrons-Version: 3`) `/health` + `/runs/{id}/actions`
`stop` dispatch, writing `benchmarks/results/r19_hal_squeeze.json`.
"""

from __future__ import annotations

import gc
import json
import math
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from autolab.catalog import REPO_ROOT
from autolab.hal import (
    HalCommand,
    HalOpcode,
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
    build_closed_loop_command_workload,
    build_standard_96well_deck,
    run_hal_microbench,
    verify_dryrun_ledger,
)

N_BENCH_COMMANDS: int = 50_000


def _pct_us(sorted_ns: Sequence[int], pct: float) -> float:
    if not sorted_ns:
        return 0.0
    pos = (len(sorted_ns) - 1) * (pct / 100.0)
    lo = int(math.floor(pos))
    hi = min(len(sorted_ns) - 1, lo + 1)
    frac = pos - lo
    return round((sorted_ns[lo] * (1.0 - frac) + sorted_ns[hi] * frac) / 1000.0, 3)


class _NaiveUncompiledDictHal:
    """Reference uncompiled dict-lookup HAL baseline for Before-vs-After comparison."""

    def __init__(self, wells: Sequence[WellSpec], bounds: WorkspaceBounds, pipette: PipetteSpec) -> None:
        self.bounds = {
            "x_min": bounds.x_min_mm,
            "x_max": bounds.x_max_mm,
            "y_min": bounds.y_min_mm,
            "y_max": bounds.y_max_mm,
            "z_min": bounds.z_min_mm,
            "z_max": bounds.z_max_mm,
            "heat_min": bounds.min_heater_temp_c,
            "heat_max": bounds.max_heater_temp_c,
        }
        self.pipette = {"min_ul": pipette.min_ul, "max_ul": pipette.max_ul}
        self.wells: dict[str, dict[str, Any]] = {}
        for w in wells:
            self.wells[w.well_id] = {
                "x_mm": w.x_mm,
                "y_mm": w.y_mm,
                "bottom_z_mm": w.bottom_z_mm,
                "clearance_mm": w.clearance_mm,
                "max_volume_ul": w.max_volume_ul,
                "volume_ul": w.initial_volume_ul,
                "dead_volume_ul": w.dead_volume_ul,
                "reagents": {w.reagent_tag} if w.reagent_tag else set(),
                "is_tip_rack": w.is_tip_rack,
                "is_trash": w.is_trash,
                "has_tip": w.has_tip,
            }
        self.heartbeats_ns: dict[str, int] = {
            "robot_controller": time.monotonic_ns(),
            "camera": time.monotonic_ns(),
            "acoustic_monitor": time.monotonic_ns(),
            "sensor_board": time.monotonic_ns(),
        }
        self.max_gap_ns = 60_000_000_000
        self.state = "EXECUTING"
        self.tip_mounted = False
        self.tip_vol_ul = 0.0
        self.tip_reagents: set[str] = set()
        self.dispatched: int = 0

    def beat_all(self) -> None:
        now = time.monotonic_ns()
        for k in list(self.heartbeats_ns.keys()):
            self.heartbeats_ns[k] = now

    def execute_dict(self, cmd_dict: Mapping[str, Any]) -> dict[str, Any]:
        if self.state != "EXECUTING":
            raise RuntimeError("not executing")
        now_ns = time.monotonic_ns()
        for sub, last_ns in self.heartbeats_ns.items():
            if now_ns - last_ns > self.max_gap_ns:
                self.state = "SAFE_HOLD"
                raise RuntimeError(f"stale {sub}")

        op = str(cmd_dict["opcode"])
        if op == "HOME":
            self.dispatched += 1
            return {"ok": True, "op": op}
        if op == "SET_HEATER":
            tc = float(cmd_dict["temp_c"])
            if not (self.bounds["heat_min"] <= tc <= self.bounds["heat_max"]):
                raise RuntimeError("heater range")
            self.dispatched += 1
            return {"ok": True, "op": op, "temp_c": tc}

        wid = str(cmd_dict["well_id"])
        w = self.wells[wid]
        x = float(cmd_dict.get("x_mm", w["x_mm"]))
        y = float(cmd_dict.get("y_mm", w["y_mm"]))
        z = float(cmd_dict.get("z_mm", w["bottom_z_mm"] + w["clearance_mm"] + 2.0))
        if not (
            self.bounds["x_min"] <= x <= self.bounds["x_max"]
            and self.bounds["y_min"] <= y <= self.bounds["y_max"]
            and self.bounds["z_min"] <= z <= self.bounds["z_max"]
        ):
            raise RuntimeError("bounds")
        if z < w["bottom_z_mm"] + w["clearance_mm"]:
            raise RuntimeError("z_clearance")

        if op == "MOVE_TO":
            self.dispatched += 1
            return {"ok": True, "x": x, "y": y, "z": z}
        if op == "PICK_UP_TIP":
            if self.tip_mounted or not w["is_tip_rack"] or not w["has_tip"]:
                raise RuntimeError("tip")
            w["has_tip"] = False
            self.tip_mounted = True
            self.tip_vol_ul = 0.0
            self.tip_reagents = set()
            self.dispatched += 1
            return {"ok": True}
        if op == "DROP_TIP":
            if not self.tip_mounted or not w["is_trash"] or abs(self.tip_vol_ul) > 1e-6:
                raise RuntimeError("drop")
            self.tip_mounted = False
            self.tip_reagents = set()
            self.dispatched += 1
            return {"ok": True}

        vol = float(cmd_dict["volume_ul"])
        if not self.tip_mounted or not (self.pipette["min_ul"] <= vol <= self.pipette["max_ul"]):
            raise RuntimeError("vol")
        if op == "ASPIRATE":
            if w["volume_ul"] - vol < w["dead_volume_ul"]:
                raise RuntimeError("underflow")
            if self.tip_reagents and w["reagents"] != self.tip_reagents:
                raise RuntimeError("cross_contam")
            w["volume_ul"] -= vol
            self.tip_vol_ul += vol
            self.tip_reagents |= set(w["reagents"])
        elif op == "DISPENSE":
            if vol > self.tip_vol_ul + 1e-9 or w["volume_ul"] + vol > w["max_volume_ul"]:
                raise RuntimeError("overflow")
            prev_r = set(w["reagents"]) if w["volume_ul"] > 0 else set()
            w["volume_ul"] += vol
            w["reagents"] |= set(self.tip_reagents)
            self.tip_reagents |= prev_r
            self.tip_vol_ul -= vol
        elif op == "MIX":
            if w["volume_ul"] - vol < w["dead_volume_ul"]:
                raise RuntimeError("mix_underflow")
            if self.tip_reagents and w["reagents"] != self.tip_reagents:
                raise RuntimeError("mix_contam")
            self.tip_reagents |= set(w["reagents"])

        # Simulate standard uncompiled JSON payload construction per step
        _ = json.dumps({"opcode": op, "well_id": wid, "x": x, "y": y, "z": z, "volume_ul": vol}, sort_keys=True)
        self.dispatched += 1
        return {"ok": True}


def _benchmark_gate_standalone(n_commands: int) -> dict[str, Any]:
    wells = build_standard_96well_deck(tip_count=16, reservoir_buffer_ul=15000.0)
    gate = PreExecutionSafetyGate(wells)
    cmds = build_closed_loop_command_workload(gate, n_commands)
    val_fn = gate.validate_and_commit_raw

    # Throughput pass
    t0 = time.perf_counter_ns()
    for c in cmds:
        val_fn(int(c.opcode), c.well_idx, c.well_id, c.x_mm, c.y_mm, c.z_mm, c.volume_ul, c.repetitions, c.temp_c)
    t1 = time.perf_counter_ns()
    wall_ns = max(1, t1 - t0)
    vol_drift_nl = gate.total_liquid_nl - gate.initial_total_nl

    # Per-command latency pass
    gate.reset_deck_state()
    perf_ns = time.perf_counter_ns
    samples = [0] * n_commands
    for i, c in enumerate(cmds):
        s0 = perf_ns()
        val_fn(int(c.opcode), c.well_idx, c.well_id, c.x_mm, c.y_mm, c.z_mm, c.volume_ul, c.repetitions, c.temp_c)
        samples[i] = perf_ns() - s0
    samples.sort()
    return {
        "cmds_per_sec": round(n_commands / (wall_ns / 1e9), 1),
        "mean_us_per_cmd": round(wall_ns / n_commands / 1000.0, 3),
        "p50_us_per_cmd": _pct_us(samples, 50.0),
        "p95_us_per_cmd": _pct_us(samples, 95.0),
        "p99_us_per_cmd": _pct_us(samples, 99.0),
        "volume_drift_nl": vol_drift_nl,
    }


def _benchmark_naive_baseline(n_commands: int) -> dict[str, Any]:
    wells = build_standard_96well_deck(tip_count=16, reservoir_buffer_ul=15000.0)
    bounds = WorkspaceBounds()
    pip = PipetteSpec()
    gate_ref = PreExecutionSafetyGate(wells, bounds=bounds, pipette=pip)
    compiled = build_closed_loop_command_workload(gate_ref, n_commands)
    dict_cmds = [
        {
            "opcode": c.opcode.name,
            "well_id": c.well_id,
            "x_mm": c.x_mm,
            "y_mm": c.y_mm,
            "z_mm": c.z_mm,
            "volume_ul": c.volume_ul,
            "repetitions": c.repetitions,
            "temp_c": c.temp_c,
        }
        for c in compiled
    ]

    naive = _NaiveUncompiledDictHal(wells, bounds, pip)
    t0 = time.perf_counter_ns()
    for i, d in enumerate(dict_cmds):
        if (i & 4095) == 0:
            naive.beat_all()
        naive.execute_dict(d)
    t1 = time.perf_counter_ns()
    wall_ns = max(1, t1 - t0)

    naive_lat = _NaiveUncompiledDictHal(wells, bounds, pip)
    perf_ns = time.perf_counter_ns
    samples = [0] * n_commands
    for i, d in enumerate(dict_cmds):
        if (i & 4095) == 0:
            naive_lat.beat_all()
        s0 = perf_ns()
        naive_lat.execute_dict(d)
        samples[i] = perf_ns() - s0
    samples.sort()
    return {
        "cmds_per_sec": round(n_commands / (wall_ns / 1e9), 1),
        "mean_us_per_cmd": round(wall_ns / n_commands / 1000.0, 3),
        "p50_us_per_cmd": _pct_us(samples, 50.0),
        "p95_us_per_cmd": _pct_us(samples, 95.0),
        "p99_us_per_cmd": _pct_us(samples, 99.0),
        "dispatched": naive.dispatched,
    }


def _benchmark_opentrons_http_mock(n_commands: int = 2_000) -> dict[str, Any]:
    recorded_requests: list[tuple[str, str, str | None]] = []

    def mock_ot3_handler(
        method: str,
        path: str,
        headers: Mapping[str, str],
        body: bytes | None,
        _timeout: float,
    ) -> tuple[int, Mapping[str, Any]]:
        assert headers.get("Opentrons-Version") == "3"
        recorded_requests.append((method, path, headers.get("Opentrons-Version")))
        if method == "GET" and path == "/health":
            return 200, {"name": "OT2-Mock-Bench", "api_version": "7.3.0", "fw_version": "v2.20.0"}
        if method == "GET" and path == "/calibration/status":
            return 200, {"deckCalibration": {"status": "OK"}}
        if method == "POST" and path == "/runs":
            return 201, {"data": {"id": "run-r19-bench-001", "status": "idle"}}
        if method == "POST" and path.startswith("/runs/run-r19-bench-001/commands"):
            return 201, {"data": {"id": "cmd-1", "status": "succeeded"}}
        if method == "POST" and path == "/runs/run-r19-bench-001/actions":
            payload = json.loads(body.decode("utf-8")) if body else {}
            return 201, {"data": {"id": "act-stop-1", "actionType": payload["data"]["actionType"]}}
        return 404, {"error": "not_found"}

    wells = build_standard_96well_deck(tip_count=8, reservoir_buffer_ul=15000.0)
    transport = OpentronsHttpHalTransport(http_handler=mock_ot3_handler)
    wd = HeartbeatWatchdog(max_heartbeat_gap_ms=60_000.0)
    hal = RobotHalController(transport, wells, watchdog=wd)
    wd.beat_all()
    hal.run_preflight()
    hal.arm()
    hal.begin_execution()
    cmds = build_closed_loop_command_workload(hal.gate, n_commands)

    perf_ns = time.perf_counter_ns
    t0 = perf_ns()
    for i, c in enumerate(cmds):
        if (i & 511) == 0:
            wd.beat_all()
        hal.execute(c)
    t1 = perf_ns()

    s0 = perf_ns()
    hal.trigger_estop("bench_emergency_stop")
    s1 = perf_ns()

    return {
        "n_commands": n_commands,
        "cmds_per_sec": round(n_commands / (max(1, t1 - t0) / 1e9), 1),
        "mean_us_per_cmd": round(max(1, t1 - t0) / n_commands / 1000.0, 3),
        "estop_http_stop_action_us": round((s1 - s0) / 1000.0, 3),
        "stop_actions_dispatched": len(transport.stop_actions_sent),
        "opentrons_version_header_verified": all(v == "3" for _, _, v in recorded_requests),
    }


def _verify_safety_fault_suite() -> dict[str, Any]:
    wells = build_standard_96well_deck(tip_count=8, reservoir_buffer_ul=500.0, reservoir_sample_ul=500.0)
    clock_box = [1_000_000_000]
    wd = HeartbeatWatchdog(max_heartbeat_gap_ms=50.0, clock_ns=lambda: clock_box[0])
    sim = SimHalTransport()
    hal = RobotHalController(sim, wells, watchdog=wd, clock_ns=lambda: clock_box[0])
    wd.beat_all()
    hal.run_preflight()
    hal.arm()
    hal.begin_execution()

    caught: dict[str, bool] = {}

    # 1. Tip not mounted before aspirate
    try:
        hal.aspirate("reservoir:buffer", 50.0, z_mm=12.0)
        caught["tip_not_mounted"] = False
    except HardwareSafetyError as exc:
        caught["tip_not_mounted"] = exc.rule == "tip_not_mounted"

    hal.pick_up_tip("tiprack:A1")

    # 2. Z-crash clearance rejection (reservoir bottom=8.5, clearance=1.5 -> min_safe_z=10.0)
    try:
        hal.aspirate("reservoir:buffer", 50.0, z_mm=9.2)
        caught["z_clearance_violation"] = False
    except HardwareSafetyError as exc:
        caught["z_clearance_violation"] = exc.rule == "z_clearance_violation"

    # 3. Workspace out-of-bounds
    try:
        hal.move_to(x_mm=520.0, y_mm=50.0, z_mm=100.0)
        caught["workspace_out_of_bounds"] = False
    except HardwareSafetyError as exc:
        caught["workspace_out_of_bounds"] = exc.rule == "workspace_out_of_bounds"

    # 4. Pipette volume out-of-range (< 20 uL on p300)
    try:
        hal.aspirate("reservoir:buffer", 5.0, z_mm=12.0)
        caught["pipette_volume_out_of_range"] = False
    except HardwareSafetyError as exc:
        caught["pipette_volume_out_of_range"] = exc.rule == "pipette_volume_out_of_range"

    # 5. Wet-tip cross-contamination (aspirate sample -> dispense plate:A1 -> try aspirate buffer without dropping tip)
    hal.aspirate("reservoir:sample", 50.0, z_mm=12.0)
    hal.dispense("plate:A1", 50.0, z_mm=13.0)
    try:
        hal.aspirate("reservoir:buffer", 50.0, z_mm=12.0)
        caught["wet_tip_cross_contamination"] = False
    except HardwareSafetyError as exc:
        caught["wet_tip_cross_contamination"] = exc.rule == "wet_tip_cross_contamination"

    # 6. Watchdog monotonic stall -> SAFE_HOLD
    clock_box[0] += 75_000_000  # +75 ms > 50 ms max_heartbeat_gap_ms
    try:
        hal.drop_tip("trash:A1")
        caught["watchdog_heartbeat_timeout"] = False
    except HardwareSafetyError as exc:
        caught["watchdog_heartbeat_timeout"] = (
            exc.rule == "watchdog_heartbeat_timeout" and hal.state is HardwareState.SAFE_HOLD
        )

    # 7. E-STOP latch immunity + mandatory two-step operator reset
    hal.trigger_estop("fault_suite_estop")
    try:
        hal.home()
        caught["estop_latched_blocks_motion"] = False
    except HardwareSafetyError as exc:
        caught["estop_latched_blocks_motion"] = (
            exc.rule == "estop_latched" and hal.state is HardwareState.ESTOP_LATCHED
        )

    try:
        hal.reset_estop("FORGED-TOKEN", preflight_check=True)
        caught["forged_reset_token_rejected"] = False
    except HardwareSafetyError as exc:
        caught["forged_reset_token_rejected"] = exc.rule == "invalid_estop_ack_token"

    wd.beat_all()
    valid_tok = hal.request_estop_reset_challenge("operator-r19")
    new_state = hal.reset_estop(valid_tok, preflight_check=True)
    caught["two_step_estop_recovery"] = new_state is HardwareState.PREFLIGHT_OK and not hal.estop_latched

    # 8. SHA-256 dry-run ledger tamper detection
    tampered_line = json.dumps(
        {
            "seq": 1,
            "monotonic_ns": 1000,
            "opcode": "ASPIRATE",
            "params": {"volume_ul": 999.0},
            "prev_hash": "0" * 64,
            "entry_hash": "a" * 64,
        }
    )
    try:
        verify_dryrun_ledger([tampered_line])
        caught["ledger_tamper_detected"] = False
    except LedgerTamperError:
        caught["ledger_tamper_detected"] = True

    return {
        "fault_checks": caught,
        "all_passed": all(caught.values()),
        "passed_count": sum(1 for v in caught.values() if v),
        "total_checks": len(caught),
    }


def run_r19_benchmark(n_commands: int = N_BENCH_COMMANDS) -> dict[str, Any]:
    gc.collect()
    naive_res = _benchmark_naive_baseline(n_commands)
    gate_res = _benchmark_gate_standalone(n_commands)

    with tempfile.TemporaryDirectory() as tmp_dir:
        ledger_file = Path(tmp_dir) / "r19_dryrun_50k.jsonl"
        core_res = run_hal_microbench(n_commands=n_commands, ledger_path=ledger_file)

    ot3_res = _benchmark_opentrons_http_mock(n_commands=2_000)
    fault_res = _verify_safety_fault_suite()

    sim_res = core_res["sim_hal_interlock"]
    estop_res = core_res["estop_latch_rejection"]
    dry_res = core_res["dryrun_sha256_recorder"]

    speedup_x = round(sim_res["cmds_per_sec"] / max(1.0, naive_res["cmds_per_sec"]), 2)

    # Assert hard R19 engineering targets fail-closed
    assert sim_res["cmds_per_sec"] > 100_000.0, f"SimHal throughput {sim_res['cmds_per_sec']} <= 100,000 cmds/sec"
    assert gate_res["p50_us_per_cmd"] < 10.0, f"Pre-execution gate p50 {gate_res['p50_us_per_cmd']} >= 10 us"
    assert estop_res["mean_us_per_cmd"] < 2.0, f"E-STOP rejection mean {estop_res['mean_us_per_cmd']} >= 2 us"
    assert estop_res["leaked_commands"] == 0
    assert sim_res["volume_drift_nl"] == 0
    assert dry_res["chain_verified"] is True and dry_res["ledger_entries"] == n_commands
    assert dry_res["motors_actuated"] == 0
    assert fault_res["all_passed"] is True

    return {
        "round": "R19",
        "repository": "auto-lab",
        "module": "autolab.hal",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_commands": n_commands,
        "before_naive_dict_hal": naive_res,
        "after_compiled_sim_hal": sim_res,
        "speedup_vs_naive_dict_hal_x": speedup_x,
        "pre_execution_gate_only": gate_res,
        "estop_latch_rejection": estop_res,
        "dryrun_sha256_hashchain_recorder": dry_res,
        "opentrons_http_v3_mock_dispatch": ot3_res,
        "safety_fault_suite": fault_res,
        "targets_verified": {
            "sim_hal_gt_100k_cmds_per_sec": sim_res["cmds_per_sec"] > 100_000.0,
            "pre_exec_gate_sub_10us": gate_res["mean_us_per_cmd"] < 10.0,
            "sim_interlock_sub_20us": sim_res["p99_us_per_cmd"] < 20.0,
            "estop_reject_sub_2us": estop_res["mean_us_per_cmd"] < 2.0,
            "exact_volume_conservation": sim_res["volume_drift_nl"] == 0,
            "sha256_ledger_50k_verified": dry_res["chain_verified"] and dry_res["ledger_entries"] == n_commands,
            "all_safety_faults_caught": fault_res["all_passed"],
        },
    }


def main() -> None:
    report = run_r19_benchmark(N_BENCH_COMMANDS)
    out_path = REPO_ROOT / "benchmarks" / "results" / "r19_hal_squeeze.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    sim = report["after_compiled_sim_hal"]
    naive = report["before_naive_dict_hal"]
    gate = report["pre_execution_gate_only"]
    est = report["estop_latch_rejection"]
    dry = report["dryrun_sha256_hashchain_recorder"]
    print(f"Saved R19 squeeze report -> {out_path.relative_to(REPO_ROOT)}")
    print(
        f"  Naive Dict Baseline -> Compiled SimHal : {naive['cmds_per_sec']:,.1f} -> {sim['cmds_per_sec']:,.1f} cmds/sec "
        f"({report['speedup_vs_naive_dict_hal_x']}x speedup)"
    )
    print(
        f"  SimHal + Gate + Watchdog (50k cmds)    : mean {sim['mean_us_per_cmd']:.3f} us | "
        f"p50 {sim['p50_us_per_cmd']:.3f} us | p99 {sim['p99_us_per_cmd']:.3f} us"
    )
    print(
        f"  Pre-Execution Gate Only (50k cmds)     : {gate['cmds_per_sec']:,.1f} cmds/sec | "
        f"mean {gate['mean_us_per_cmd']:.3f} us | p50 {gate['p50_us_per_cmd']:.3f} us | p99 {gate['p99_us_per_cmd']:.3f} us"
    )
    print(
        f"  E-STOP Latch Rejection (50k cmds)      : mean {est['mean_us_per_cmd']:.3f} us | "
        f"p50 {est['p50_us_per_cmd']:.3f} us | p99 {est['p99_us_per_cmd']:.3f} us"
    )
    print(
        f"  DryRun SHA-256 JSONL Ledger (50k cmds) : {dry['cmds_per_sec']:,.1f} cmds/sec | "
        f"p50 {dry['p50_us_per_cmd']:.3f} us | p99 {dry['p99_us_per_cmd']:.3f} us | "
        f"verify {dry['verify_cmds_per_sec']:,.1f} cmds/sec"
    )


if __name__ == "__main__":
    main()

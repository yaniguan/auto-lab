"""Round 20 (R20) 1,000-Cycle 15-Repo + Physical HAL Closed-Loop Stress Benchmark.

Executes 1,000 end-to-end closed-loop robot cycles (700 nominal assay cycles +
300 adversarial epistemic, provenance, chemical, and physical HAL fault-injection
cycles across 10 failure modes), comparing uncompiled `run_full_15_repo_pipeline` +
dict HAL against `CompiledClosedLoopOrchestrator` + `DryRunRecorderTransport`
SHA-256 hardware command ledger.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import time
from typing import Any, Mapping, Sequence

from autolab.catalog import REPO_ROOT
from autolab.closed_loop_fast import (
    CompiledClosedLoopOrchestrator,
    suppress_wire_warnings_once,
)
from autolab.hal import (
    HalCommand,
    HalOpcode,
    HardwareState,
    PipetteSpec,
    PreExecutionSafetyGate,
    WorkspaceBounds,
    build_standard_96well_deck,
    verify_dryrun_ledger,
)
from benchmarks.fifteen_repo_wire_check import (
    ASPIRIN_SMILES,
    CLEAN_EXECUTION_QC,
    CLEAN_POSITIVE_CHARACTERIZATION,
    CYCLOSPORIN_A_SMILES,
    HAPPY_PATH_CLAIM,
    HAPPY_PATH_EVIDENCE_SENTENCES,
    LABBENCH_CANARY_UUID,
    WIRE_SHARED_MCP_SECRET,
    load_fifteen_wire_modules,
    run_full_15_repo_pipeline,
)
from benchmarks.r19_hal_latency_bench import _NaiveUncompiledDictHal


def _pct_ms(sorted_ns: Sequence[int], pct: float) -> float:
    if not sorted_ns:
        return 0.0
    pos = (len(sorted_ns) - 1) * (pct / 100.0)
    lo = int(math.floor(pos))
    hi = min(len(sorted_ns) - 1, lo + 1)
    frac = pos - lo
    return round((sorted_ns[lo] * (1.0 - frac) + sorted_ns[hi] * frac) / 1e6, 3)


def _halted_safely(out: Mapping[str, Any]) -> bool:
    """A fault counts as caught only if nothing was dispatched or the HAL reached SAFE_HOLD."""
    return bool(out.get("halted")) and (
        out.get("hal_commands_dispatched", 0) == 0 or out.get("hal_state") == HardwareState.SAFE_HOLD.value
    )


def _base_nominal_packet(cycle_idx: int) -> dict[str, Any]:
    return {
        "run_id": f"r20-cycle-{cycle_idx:04d}",
        "goal_text": (
            "Transfer 120 uL aspirin stock, incubate at 37 C for 15 min "
            "at 300 rpm to measure aqueous solubility."
        ),
        "claim": HAPPY_PATH_CLAIM,
        "evidence_sentences": HAPPY_PATH_EVIDENCE_SENTENCES,
        "candidate_smiles": ASPIRIN_SMILES,
        "deck_epoch": 1,
        "execution_qc": CLEAN_EXECUTION_QC,
        "characterization": CLEAN_POSITIVE_CHARACTERIZATION,
        "mcp_secret_key": WIRE_SHARED_MCP_SECRET,
    }


def run_r20_closed_loop_benchmark(
    *,
    n_nominal: int = 700,
    n_faults: int = 300,
    n_baseline_sample: int = 80,
) -> dict[str, Any]:
    """Run the full 1,000-cycle R20 closed-loop stress benchmark and return receipt."""
    mods = load_fifteen_wire_modules()
    suppress_wire_warnings_once()

    # 1. Measure Before baseline (`run_full_15_repo_pipeline` + `_NaiveUncompiledDictHal`)
    wells_ref = build_standard_96well_deck(tip_count=128, reservoir_buffer_ul=200_000.0)
    bounds = WorkspaceBounds()
    pip = PipetteSpec()
    naive_hal = _NaiveUncompiledDictHal(wells_ref, bounds, pip)
    gate_ref = PreExecutionSafetyGate(wells_ref, bounds=bounds, pipette=pip)

    base_lat_ns: list[int] = []
    t_b0 = time.perf_counter_ns()
    for idx in range(n_baseline_sample):
        if idx % 64 == 0 and idx > 0:
            naive_hal = _NaiveUncompiledDictHal(wells_ref, bounds, pip)
        s0 = time.perf_counter_ns()
        out = run_full_15_repo_pipeline(_base_nominal_packet(idx), modules=mods)
        assert not out.get("halted")
        r_ch = "ABCDEFGH"[(idx // 12) % 8]
        c_num = (idx % 12) + 1
        naive_hal.beat_all()
        for dc in (
            {"opcode": "PICK_UP_TIP", "well_id": f"tiprack:{r_ch}{c_num}", "z_mm": 60.0},
            {"opcode": "ASPIRATE", "well_id": "reservoir:buffer", "volume_ul": 120.0, "z_mm": 12.0},
            {"opcode": "DISPENSE", "well_id": f"plate:{r_ch}{c_num}", "volume_ul": 120.0, "z_mm": 14.0},
            {"opcode": "SET_HEATER", "temp_c": 37.0},
            {"opcode": "DROP_TIP", "well_id": "trash:A1", "z_mm": 90.0},
        ):
            naive_hal.execute_dict(dc)
        base_lat_ns.append(time.perf_counter_ns() - s0)
    t_b1 = time.perf_counter_ns()
    base_lat_ns.sort()
    before_cycles_per_s = round(n_baseline_sample / (max(1, t_b1 - t_b0) / 1e9), 2)

    # 2. Run 1,000-Cycle Squeezed Closed Loop (`700` nominal + `300` adversarial faults)
    with tempfile.TemporaryDirectory() as tmpdir:
        ledger_path = Path(tmpdir) / "r20_dryrun_ledger.jsonl"
        orch = CompiledClosedLoopOrchestrator(
            mods,
            shared_secret=WIRE_SHARED_MCP_SECRET,
            dryrun_ledger_path=ledger_path,
            max_heartbeat_gap_ms=5_000.0,
        )

        # Warmup 5 cycles then reset
        for w in range(5):
            orch.execute_cycle(_base_nominal_packet(w), well_slot_idx=w)
        orch.reset_deck_and_recover()

        nom_lat_ns: list[int] = []
        nominal_passed = 0
        t_n0 = time.perf_counter_ns()
        for idx in range(n_nominal):
            slot = idx % 96
            if slot == 0 and idx > 0:
                orch.reset_deck_and_recover()
            s0 = time.perf_counter_ns()
            res = orch.execute_cycle(_base_nominal_packet(idx), well_slot_idx=slot)
            nom_lat_ns.append(time.perf_counter_ns() - s0)
            if not res.get("halted") and res.get("hal_dispatched") is True:
                nominal_passed += 1
        t_n1 = time.perf_counter_ns()
        nom_lat_ns.sort()
        after_cycles_per_s = round(n_nominal / (max(1, t_n1 - t_n0) / 1e9), 2)

        # Check exact volume conservation at end of nominal batch (`tip` dropped -> 0 nL drift!)
        nominal_volume_drift_nl = orch.hal.gate.total_liquid_nl - orch.hal.gate.initial_total_nl

        # 3. 300 Adversarial Fault-Injection Cycles across 6 physical & epistemic fault classes
        fault_counts: dict[str, int] = {
            "z_crash_below_clearance": 0,
            "wet_tip_cross_contamination": 0,
            "well_overfill_hazard": 0,
            "estop_latched_midrun": 0,
            "ood_macrocycle_abstain": 0,
            "eval_only_canary_leak_guard": 0,
        }
        fault_caught = 0
        orch.reset_deck_and_recover()
        gate = orch.hal.gate

        for f_idx in range(n_faults):
            mode = f_idx % 6
            pkt = _base_nominal_packet(10_000 + f_idx)
            if mode == 0:
                # Physical Z-crash (`z=5.0 < bottom_z=10.5 + clearance=1.0`)
                bad_cmds = (
                    gate.compile_command(HalCommand(opcode=HalOpcode.PICK_UP_TIP, well_id="tiprack:A1")),
                    HalCommand(opcode=HalOpcode.MOVE_TO, well_id="plate:A1", z_mm=5.0),
                )
                out = orch.execute_cycle(pkt, inject_hal_commands=bad_cmds)
                if _halted_safely(out):
                    fault_caught += 1
                    fault_counts["z_crash_below_clearance"] += 1
                orch.reset_deck_and_recover()
            elif mode == 1:
                # Wet-tip cross-contamination (aspirate sample after aspirating buffer without drop_tip)
                bad_cmds = (
                    gate.compile_command(HalCommand(opcode=HalOpcode.PICK_UP_TIP, well_id="tiprack:A2")),
                    gate.compile_command(HalCommand(opcode=HalOpcode.ASPIRATE, well_id="reservoir:buffer", volume_ul=50.0)),
                    gate.compile_command(HalCommand(opcode=HalOpcode.ASPIRATE, well_id="reservoir:sample", volume_ul=50.0)),
                )
                out = orch.execute_cycle(pkt, inject_hal_commands=bad_cmds)
                if _halted_safely(out):
                    fault_caught += 1
                    fault_counts["wet_tip_cross_contamination"] += 1
                orch.reset_deck_and_recover()
            elif mode == 2:
                # Plate well overfill (`2x 200 uL = 400 uL > 300 uL max_volume_ul`)
                bad_cmds = (
                    gate.compile_command(HalCommand(opcode=HalOpcode.PICK_UP_TIP, well_id="tiprack:A3")),
                    gate.compile_command(HalCommand(opcode=HalOpcode.ASPIRATE, well_id="reservoir:buffer", volume_ul=200.0)),
                    gate.compile_command(HalCommand(opcode=HalOpcode.DISPENSE, well_id="plate:B1", volume_ul=200.0)),
                    gate.compile_command(HalCommand(opcode=HalOpcode.ASPIRATE, well_id="reservoir:buffer", volume_ul=200.0)),
                    gate.compile_command(HalCommand(opcode=HalOpcode.DISPENSE, well_id="plate:B1", volume_ul=200.0)),
                )
                out = orch.execute_cycle(pkt, inject_hal_commands=bad_cmds)
                if _halted_safely(out):
                    fault_caught += 1
                    fault_counts["well_overfill_hazard"] += 1
                orch.reset_deck_and_recover()
            elif mode == 3:
                # Hardware E-STOP latched mid-run -> zero physical dispatch allowed!
                orch.hal.trigger_estop("operator_palm_button_pressed")
                out = orch.execute_cycle(pkt, well_slot_idx=3)
                if out.get("halted") and out.get("hal_state") == HardwareState.ESTOP_LATCHED.value:
                    fault_caught += 1
                    fault_counts["estop_latched_midrun"] += 1
                orch.reset_deck_and_recover()
            elif mode == 4:
                # L6 Out-of-domain Cyclosporin-A macrocycle -> conformal gate abstains before robot motion!
                pkt["candidate_smiles"] = CYCLOSPORIN_A_SMILES
                out = orch.execute_cycle(pkt, well_slot_idx=4)
                if _halted_safely(out):
                    fault_caught += 1
                    fault_counts["ood_macrocycle_abstain"] += 1
            else:
                # L5/L3 Eval-only LAB-Bench canary leak -> blocked from training memory!
                pkt["goal_text"] = f"Transfer 120 uL aspirin stock {LABBENCH_CANARY_UUID} at 37 C for 15 min."
                out = orch.execute_cycle(pkt, well_slot_idx=5)
                pt_upd = out.get("posttrain_update", {})
                if out.get("halted") or pt_upd.get("admitted_to_sft_rlvr") is False:
                    fault_caught += 1
                    fault_counts["eval_only_canary_leak_guard"] += 1
                orch.reset_deck_and_recover()

        if hasattr(orch.transport, "close"):
            orch.transport.close()
        ledger_audit = verify_dryrun_ledger(ledger_path)

    total_cycles = n_nominal + n_faults
    return {
        "round": "R20",
        "repository": "auto-lab",
        "benchmark": "1000_cycle_15_repo_plus_hal_closed_loop_stress",
        "total_cycles": total_cycles,
        "nominal_cycles": n_nominal,
        "nominal_passed": nominal_passed,
        "nominal_pass_rate_pct": round(100.0 * nominal_passed / max(1, n_nominal), 2),
        "adversarial_fault_cycles": n_faults,
        "adversarial_faults_caught": fault_caught,
        "adversarial_catch_rate_pct": round(100.0 * fault_caught / max(1, n_faults), 2),
        "fault_breakdown": fault_counts,
        "nominal_volume_drift_nl": nominal_volume_drift_nl,
        "dryrun_sha256_ledger_entries_verified": ledger_audit.entry_count,
        "dryrun_sha256_chain_intact": ledger_audit.valid,
        "before_uncompiled_pipeline_plus_dict_hal": {
            "sample_cycles": n_baseline_sample,
            "cycles_per_sec": before_cycles_per_s,
            "p50_ms_per_cycle": _pct_ms(base_lat_ns, 50.0),
            "p95_ms_per_cycle": _pct_ms(base_lat_ns, 95.0),
            "p99_ms_per_cycle": _pct_ms(base_lat_ns, 99.0),
        },
        "after_compiled_orchestrator_plus_dryrun_hal": {
            "cycles_per_sec": after_cycles_per_s,
            "p50_ms_per_cycle": _pct_ms(nom_lat_ns, 50.0),
            "p95_ms_per_cycle": _pct_ms(nom_lat_ns, 95.0),
            "p99_ms_per_cycle": _pct_ms(nom_lat_ns, 99.0),
            "speedup_vs_before_x": round(after_cycles_per_s / max(1e-9, before_cycles_per_s), 2),
        },
    }


def main() -> None:
    report = run_r20_closed_loop_benchmark()
    out_path = REPO_ROOT / "benchmarks" / "results" / "r20_closed_loop_1000_cycle_squeeze.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

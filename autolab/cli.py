"""Single ``autolab`` command line for every layer of the package."""

from __future__ import annotations

import argparse
import json
import importlib
import sys

from autolab.catalog import COMPANION_REPOS, LAYERS, modules_for_layer
from autolab.hardware.hal import (
    DryRunRecorderTransport,
    HalTransportError,
    HardwareSafetyError,
    HeartbeatWatchdog,
    LedgerTamperError,
    OpentronsHttpHalTransport,
    RobotHalController,
    SimHalTransport,
    build_standard_96well_deck,
    run_hal_microbench,
    verify_dryrun_ledger,
)
from autolab.loop import SCENARIOS, run_closed_loop_scenario
from autolab.decision.memory import build_seed_undergrad_memory
from autolab.rehearsal.gate.trust_regime import LeanBatchKernel, audit_lean_sources, find_autolab_lean_binary


def _cmd_modules(_args: argparse.Namespace) -> int:
    for layer in LAYERS:
        print(f"[{layer}]")
        for mod in modules_for_layer(layer):
            print(f"  {mod.package:28s} (was {mod.replaces}) - {mod.role}")
    print("\nCompanion projects (separate repositories):")
    for comp in COMPANION_REPOS:
        print(f"  {comp['repo']:20s} - {comp['role']}")
    return 0


# Tool name -> module whose ``main(argv)`` implements it.
TOOLS: dict[str, tuple[str, str]] = {
    "protocol": ("autolab.protocol.cli", "Protocol density reports and quantity parsing"),
    "rehearse": ("autolab.rehearsal.cli", "Rehearse protocols on the deck-state twin"),
    "gate": ("autolab.rehearsal.gate.cli", "Default-deny protocol, Lean and Lean-MCP gates"),
    "twins": ("autolab.rehearsal.twins.cli", "Generate and evaluate protocol error twins"),
    "schedule": ("autolab.schedule.cli", "Solve, check, pad and co-execute schedules"),
    "opentrons": ("autolab.hardware.opentrons.cli", "Compile, check and run Opentrons protocols"),
    "sourcing": ("autolab.decision.sourcing.cli", "Make-vs-buy triage for target molecules"),
}


def _cmd_loop(args: argparse.Namespace) -> int:
    report = run_closed_loop_scenario(
        args.scenario,
        strict_gate=not args.no_strict_gate,
        use_episodic_recall=not args.no_recall,
    )
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    print(f"Scenario : {report['title']} (hash={report['protocol_hash']})")
    print(f"Outcome  : {report['final_status']} ({report['total_simulated_ms']} ms simulated)\n")
    for idx, step in enumerate(report["steps"], start=1):
        print(
            f"  {idx:02d}. [{step['layer']}] {step['repo']:28s} -> {step['verdict']:9s} | {step['summary']}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="autolab",
        description="Auto-Lab: protocol, rehearsal, schedule, hardware and decision tools.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_mod = sub.add_parser("modules", help="Show layers, modules and the repositories they replace")
    p_mod.set_defaults(func=_cmd_modules)
    for name, (_, help_text) in TOOLS.items():
        sub.add_parser(name, help=help_text, add_help=False)

    p_loop = sub.add_parser("loop", help="Run a deterministic 7-layer closed-loop scenario trace")
    p_loop.add_argument(
        "--scenario",
        default="serial_dilution",
        choices=sorted(SCENARIOS.keys()),
        help="Scenario identifier",
    )
    p_loop.add_argument("--no-strict-gate", action="store_true", help="Disable strict L6/L4 blocking")
    p_loop.add_argument("--no-recall", action="store_true", help="Disable L4 episodic recall")
    p_loop.add_argument("--json", action="store_true", help="Emit JSON trace")
    p_loop.set_defaults(func=_cmd_loop)

    p_trust = sub.add_parser("trust", help="Inspect the Lean 4 AutoLabLean Trust Regime & empirical lift")
    p_trust.add_argument("--json", action="store_true", help="Emit JSON summary")
    p_trust.set_defaults(func=_cmd_trust)

    p_mem = sub.add_parser("memory", help="Inspect and test the 4-layer lab memory with offline dreaming")
    p_mem.add_argument("--json", action="store_true", help="Emit JSON summary")
    p_mem.set_defaults(func=_cmd_memory)

    p_hal_pf = sub.add_parser(
        "hal-preflight",
        help="Run physical/dry-run/sim HAL preflight, watchdog check, and optional SHA-256 rehearsal",
    )
    p_hal_pf.add_argument(
        "--transport",
        default="dry-run",
        choices=["sim", "dry-run", "opentrons-http"],
        help="HAL transport backend (default: dry-run for zero-motor cable check)",
    )
    p_hal_pf.add_argument(
        "--base-url",
        default="http://127.0.0.1:31950",
        help="Opentrons Robot Server HTTP API v3 base URL",
    )
    p_hal_pf.add_argument(
        "--probe-http",
        action="store_true",
        help="In dry-run mode, probe live GET /health + /calibration/status without moving motors",
    )
    p_hal_pf.add_argument("--ledger", help="Optional path to write dry-run SHA-256 JSONL ledger")
    p_hal_pf.add_argument("--max-heartbeat-gap-ms", type=float, default=100.0, help="Watchdog timeout (ms)")
    p_hal_pf.add_argument("--json", action="store_true", help="Emit JSON report")
    p_hal_pf.set_defaults(func=_cmd_hal_preflight)

    p_hal_bench = sub.add_parser(
        "hal-bench",
        help="Benchmark HAL interlock, SimHalTransport, E-STOP latch, and SHA-256 dry-run recorder",
    )
    p_hal_bench.add_argument("--commands", type=int, default=10000, help="Number of commands to benchmark")
    p_hal_bench.add_argument("--json", action="store_true", help="Emit JSON benchmark summary")
    p_hal_bench.set_defaults(func=_cmd_hal_bench)
    return parser


def _cmd_memory(args: argparse.Namespace) -> int:
    store = build_seed_undergrad_memory()
    dream = store.dream_consolidate()
    kernel = LeanBatchKernel()
    rusty_demo = store.invoke_skill(
        "viscous-liquid-handling",
        current_day=145,
        current_deck_epoch=2,
        physical_params={
            "viscosity_cp": 95.0,
            "nominal_dead_vol_ul": 5.0,
            "transfer_total_ul": 180.0,
            "source_vol_ul": 186.0,
        },
        auto_refresh_if_rusty=True,
        kernel=kernel,
    )
    novel_demo = store.onboard_novel_assay(
        "peg400_crowding_buffer_dispense",
        query_tags={"pipetting", "high-viscosity", "surfactant-or-polyol", "multi-dispense"},
        raw_params={
            "viscosity_cp": 115.0,
            "nominal_dead_vol_ul": 5.0,
            "transfer_total_ul": 150.0,
            "source_vol_ul": 155.0,
            "temp_c": 37.0,
        },
        use_bottom_trace=True,
        query_lab_tools=True,
        kernel=kernel,
    )
    payload = {
        "dream_consolidation": dream.__dict__,
        "injected_markdown": store.render_injected_markdown(),
        "rusty_skill_recovery": rusty_demo,
        "novel_assay_onboarding": novel_demo,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0
    print("=== Auto-Lab 4-layer lab memory and dreaming ===")
    print(
        f"Dreaming : {dream.raw_candidates} raw notes -> {dream.injected_notes_count} injected "
        f"({dream.injected_tokens}/{dream.token_budget} tok, {dream.quarantined_unverified_or_rote} poisoned/rote quarantined)"
    )
    print(f"Rusty SOP: {rusty_demo['concept_id']} after {rusty_demo['days_since_last_use']}d -> {rusty_demo['lean_verdict']['rule']}")
    print(
        f"Novel SOP: {novel_demo['assay_name']} -> analogy={novel_demo['nearest_concept']} "
        f"({novel_demo['analogy_sim_permille']} permille) -> {novel_demo['lean_verdict']['rule']}"
    )
    return 0


def _cmd_trust(args: argparse.Namespace) -> int:
    audit = audit_lean_sources()
    bin_path = find_autolab_lean_binary()
    if args.json:
        print(json.dumps({"lean_audit": audit, "binary_compiled": bin_path is not None}, indent=2))
        return 0 if audit["zero_sorry_verified"] else 1
    print("=== AutoLabLean trust regime ===")
    print(f"Files    : {audit['file_count']} Lean 4 modules")
    print(f"Theorems : {audit['theorem_count']} theorems, {audit['guard_count']} #guard witnesses")
    print(
        f"Hygiene  : zero_sorry_verified={audit['zero_sorry_verified']} | "
        f"native_binary={'READY' if bin_path else 'NOT_BUILT'}"
    )
    return 0 if audit["zero_sorry_verified"] else 1

def _cmd_hal_preflight(args: argparse.Namespace) -> int:
    wells = build_standard_96well_deck(tip_count=8)
    watchdog = HeartbeatWatchdog(max_heartbeat_gap_ms=args.max_heartbeat_gap_ms)
    watchdog.beat_all()

    recorder: DryRunRecorderTransport | None = None
    if args.transport == "sim":
        transport = SimHalTransport()
    elif args.transport == "opentrons-http":
        transport = OpentronsHttpHalTransport(base_url=args.base_url)
    else:
        probe = None
        if args.probe_http:
            http_client = OpentronsHttpHalTransport(base_url=args.base_url)
            probe = http_client.check_health_and_calibration
        recorder = DryRunRecorderTransport(ledger_target=args.ledger, preflight_probe=probe)
        transport = recorder

    hal = RobotHalController(transport, wells, watchdog=watchdog)
    try:
        pf_report = hal.run_preflight()
        audit_summary: dict[str, object] | None = None
        if recorder is not None:
            watchdog.beat_all()
            hal.arm()
            hal.home()
            hal.pick_up_tip("tiprack:A1")
            hal.aspirate("reservoir:buffer", 50.0, z_mm=12.0)
            hal.dispense("plate:A1", 50.0, z_mm=13.0)
            hal.drop_tip("trash:A1")
            hal.finish_execution()
            audit = verify_dryrun_ledger(
                recorder.getvalue(),
                expected_head_hash=recorder.head_hash,
                expected_count=recorder.seq,
            )
            recorder.close()
            audit_summary = {
                "valid": audit.valid,
                "entry_count": audit.entry_count,
                "head_hash": audit.head_hash,
                "motors_actuated": recorder.motors_actuated,
            }
        payload = {
            "ok": True,
            "state": hal.state.value,
            "transport": args.transport,
            "preflight": pf_report,
            "dry_run_audit": audit_summary,
        }
    except (HardwareSafetyError, HalTransportError, LedgerTamperError) as exc:
        if recorder is not None:
            recorder.close()
        err_payload = {
            "ok": False,
            "state": hal.state.value,
            "transport": args.transport,
            "error": str(exc),
        }
        if args.json:
            print(json.dumps(err_payload, indent=2))
        else:
            print(f"HAL Preflight FAILED ({hal.state.value}): {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    print("=== Auto-Lab Physical Robot HAL Preflight ===")
    print(f"Transport : {args.transport} | State : {hal.state.value}")
    print(f"Watchdog  : max_gap={watchdog.max_heartbeat_gap_ms} ms across {', '.join(watchdog.subsystems)}")
    if audit_summary is not None:
        print(
            f"Dry-Run   : {audit_summary['entry_count']} SHA-256 chained commands verified "
            f"(head={str(audit_summary['head_hash'])[:16]}..., motors_actuated=0)"
        )
    return 0


def _cmd_hal_bench(args: argparse.Namespace) -> int:
    report = run_hal_microbench(n_commands=args.commands)
    if args.json:
        print(json.dumps(report, indent=2))
        return 0
    sim = report["sim_hal_interlock"]
    est = report["estop_latch_rejection"]
    dry = report["dryrun_sha256_recorder"]
    print(f"=== Auto-Lab HAL Latency & Throughput Benchmark (N={report['n_commands']:,} cmds) ===")
    print(
        f"SimHal + Gate + Watchdog : {sim['cmds_per_sec']:,.1f} cmds/sec "
        f"(mean {sim['mean_us_per_cmd']:.3f} us, p50 {sim['p50_us_per_cmd']:.3f} us, p99 {sim['p99_us_per_cmd']:.3f} us)"
    )
    print(
        f"E-STOP Latch Rejection   : mean {est['mean_us_per_cmd']:.3f} us, "
        f"p50 {est['p50_us_per_cmd']:.3f} us, p99 {est['p99_us_per_cmd']:.3f} us (leaked={est['leaked_commands']})"
    )
    print(
        f"Dry-Run SHA-256 Ledger   : {dry['cmds_per_sec']:,.1f} cmds/sec "
        f"(p50 {dry['p50_us_per_cmd']:.3f} us, p99 {dry['p99_us_per_cmd']:.3f} us, verified={dry['chain_verified']})"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in TOOLS:
        module = importlib.import_module(TOOLS[argv[0]][0])
        return int(module.main(argv[1:]) or 0)
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())

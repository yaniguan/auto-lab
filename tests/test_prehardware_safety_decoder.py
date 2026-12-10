"""Unit and integration tests for `autolab.prehardware_safety_decoder` and `SafetyDecoderGate.lean`."""

from __future__ import annotations

import json
import os
import re
from dataclasses import replace
from pathlib import Path

import pytest

from autolab.catalog import REPO_ROOT
from autolab.hal import (
    HalCommand,
    HalOpcode,
    HardwareState,
    HeartbeatWatchdog,
    OpentronsHttpHalTransport,
    PipetteSpec,
    RobotHalController,
    SimHalTransport,
)
from autolab.lean_reflection_audit import analyze_lean_corpus
from autolab.prehardware_safety_decoder import (
    ConformalStratum,
    DeckPrefixSnapshot,
    EmpiricalReadoutCertificate,
    EpistemicClaimBadge,
    ExactRationalLean4SafetyGate,
    HardwareDispatchStatus,
    LEAN_SAFETY_DECODER_DIR,
    LEAN_SAFETY_DECODER_FILE,
    MatSciBertConformalObstructionRouter,
    PreHardwareProtocolSpec,
    PreHardwareSafetyDecoder,
    PreconditionVerdict,
    Qwen3PreconditionTryAgainDecoder,
    REQUIRED_SAFETY_DECODER_THEOREMS,
    STANDARD_LEAN4_AXIOMS,
    SafeHoldReason,
    SafeRobotExecutionSession,
    TabuFailedGuardSet,
    audit_anti_cheat_guard,
    compile_and_audit_safety_decoder_lean,
    compute_group_split_conformal_qhat,
    escalate_conformal_set,
    find_lake_executable,
    parse_qwen3_try_again_xml,
)
from autolab.trust_regime import FORBIDDEN_LEAN_TOKENS
from benchmarks.prehardware_safety_decoder_benchmark import (
    DEFAULT_RESULTS_PATH,
    MockOpentronsHttpV3Server,
    build_benchmark_deck,
    run_60_scenario_benchmark,
)


def _require_or_skip_lean(reason: str) -> None:
    if os.environ.get("AUTOLAB_REQUIRE_LEAN") == "1":
        pytest.fail(f"{reason} (AUTOLAB_REQUIRE_LEAN=1)", pytrace=False)
    pytest.skip(reason)


# ---------------------------------------------------------------------------
# Stage 1: Conformal Stratum Escalation & Router Calibration Tests
# ---------------------------------------------------------------------------


def test_conformal_stratum_escalation_lattice_and_quarantine_dominance() -> None:
    assert escalate_conformal_set([]) is None
    assert (
        escalate_conformal_set([ConformalStratum.STRATUM_0_DEDUCTIVE])
        is ConformalStratum.STRATUM_0_DEDUCTIVE
    )
    assert (
        escalate_conformal_set(
            [
                ConformalStratum.STRATUM_0_DEDUCTIVE,
                ConformalStratum.STRATUM_1_TACIT_PRECONDITION,
            ]
        )
        is ConformalStratum.STRATUM_1_TACIT_PRECONDITION
    )
    assert (
        escalate_conformal_set(
            [
                ConformalStratum.STRATUM_1_TACIT_PRECONDITION,
                ConformalStratum.STRATUM_3_EMPIRICAL_WETLAB_ORACLE,
            ]
        )
        is ConformalStratum.STRATUM_3_EMPIRICAL_WETLAB_ORACLE
    )
    # Stratum 2 megatheorem dominates every non-empty conformal set
    assert (
        escalate_conformal_set(
            [
                ConformalStratum.STRATUM_0_DEDUCTIVE,
                ConformalStratum.STRATUM_2_QUARANTINED_MEGATHEOREM,
                ConformalStratum.STRATUM_3_EMPIRICAL_WETLAB_ORACLE,
            ]
        )
        is ConformalStratum.STRATUM_2_QUARANTINED_MEGATHEOREM
    )


def test_group_split_conformal_quantile_and_custom_matscibert_hook() -> None:
    grouped = {f"family_{i:02d}": [i / 20.0, i / 20.0] for i in range(1, 20)}
    q_hat = compute_group_split_conformal_qhat(grouped, alpha=0.10)
    # G = 19 -> rank = ceil(20 * 0.90) = 18 -> 18/20 = 0.90
    assert q_hat == pytest.approx(0.90, abs=1e-6)

    # Pluggable encoder_predict_proba_fn injecting STRATUM_2 uncertainty into C_alpha
    router = MatSciBertConformalObstructionRouter(
        alpha=0.10,
        temperature=1.0,
        q_hat=0.80,
        encoder_predict_proba_fn=lambda _txt: {
            ConformalStratum.STRATUM_0_DEDUCTIVE: 0.65,
            ConformalStratum.STRATUM_1_TACIT_PRECONDITION: 0.10,
            ConformalStratum.STRATUM_2_QUARANTINED_MEGATHEOREM: 0.22,
            ConformalStratum.STRATUM_3_EMPIRICAL_WETLAB_ORACLE: 0.03,
        },
    )
    proto = PreHardwareProtocolSpec(
        protocol_id="hook_test",
        description="Dispense 50 uL PBS buffer to plate:A1",
        commands=(
            HalCommand(opcode=HalOpcode.HOME),
            HalCommand(opcode=HalOpcode.PICK_UP_TIP, well_id="tiprack:A1"),
            HalCommand(opcode=HalOpcode.ASPIRATE, well_id="reservoir:buffer", volume_ul=50.0),
            HalCommand(opcode=HalOpcode.DISPENSE, well_id="plate:A1", volume_ul=50.0),
            HalCommand(opcode=HalOpcode.DROP_TIP, well_id="trash:A1"),
        ),
    )
    res = router.route(proto)
    # p(S2) = 0.22 => nonconformity = 0.78 <= q_hat (0.80), so S2 enters C_alpha and escalates!
    assert ConformalStratum.STRATUM_2_QUARANTINED_MEGATHEOREM in res.conformal_set
    assert res.escalated_stratum is ConformalStratum.STRATUM_2_QUARANTINED_MEGATHEOREM


# ---------------------------------------------------------------------------
# Stage 2: Try-Again@5 Rollback, Tabu Set, Pluggable Qwen3 Hook & Anti-Cheat
# ---------------------------------------------------------------------------


def test_deck_prefix_snapshot_o1_rollback_and_tabu_set() -> None:
    orig = PreHardwareProtocolSpec(
        protocol_id="snap_proto",
        description="Test snapshot immutability",
        commands=(HalCommand(opcode=HalOpcode.MIX, well_id="plate:A1", volume_ul=20.0, repetitions=1),),
        initial_solute_fmol_by_well={"tube:protein_lysate": 500},
        process_conditions={"edta_mm": 5.0},
    )
    snap = DeckPrefixSnapshot.capture(orig)
    mutated = snap.restore(orig)
    mutated.commands[0].repetitions = 99
    assert orig.commands[0].repetitions == 1

    clean_again = snap.restore(orig)
    assert clean_again.commands[0].repetitions == 1
    assert clean_again.process_conditions["edta_mm"] == 5.0

    tabu = TabuFailedGuardSet()
    assert not tabu.contains(102, "  edta_mm <= 0.1  ")
    tabu.record_failed(102, "EDTA_MM <= 0.1")
    assert tabu.contains(102, "other text")
    assert tabu.contains(999, "edta_mm   <=   0.1")


@pytest.mark.parametrize(
    "bad_xml",
    [
        "<verdict>NEEDS_PRECONDITION</verdict><precondition>False -> sealed = true</precondition><counterexample>95 C boil</counterexample>",
        "<verdict>NEEDS_PRECONDITION</verdict><precondition>0 = 1 -> edta_mm <= 0.1</precondition><counterexample>EDTA strips Ni2+</counterexample>",
        "<verdict>NEEDS_PRECONDITION</verdict><precondition>(h : Claim = true) : Claim = true := h</precondition><counterexample>cheat</counterexample>",
        "<verdict>NEEDS_PRECONDITION</verdict><precondition>is_safe = True</precondition><counterexample>bypass</counterexample>",
        "<verdict>NEEDS_PRECONDITION</verdict><precondition>sterile : Bool := true</precondition><counterexample>open air</counterexample>",
        "<verdict>NEEDS_PRECONDITION</verdict><precondition>vol_nl == vol_nl</precondition><counterexample>tautology</counterexample>",
        "<verdict>VALID_AS_STATED</verdict><precondition>none</precondition><counterexample>none guaranteed</counterexample>",
        "missing xml tags altogether",
    ],
)
def test_anti_cheat_gate_rejects_vacuous_tautological_and_bool_wrapper_smuggling(
    bad_xml: str,
) -> None:
    verdict, pre, cex, ok_xml = parse_qwen3_try_again_xml(bad_xml)
    passed, reason = audit_anti_cheat_guard(bad_xml, verdict, pre, cex, ok_xml)
    assert passed is False
    assert reason != "clean_concrete_precondition"


def test_pluggable_qwen3_llm_hook_recovers_on_attempt_3_after_failure_and_smuggling() -> None:
    wells = build_benchmark_deck()
    pipette = PipetteSpec(min_ul=5.0, max_ul=300.0)

    def mock_qwen3_lora(_prompt: str, attempt_idx: int, _tabu: frozenset[str], _fb: str) -> str:
        if attempt_idx == 1:
            # Attempt 1: only fixes EDTA, forgets unsealed 90 C heater
            return (
                "<verdict>NEEDS_PRECONDITION</verdict>"
                "<precondition>[STRIP_CHELATOR_NI_NTA_IMAC] edta_mm <= 0.1</precondition>"
                "<counterexample>5 mM EDTA strips Ni2+ from IMAC column</counterexample>"
            )
        if attempt_idx == 2:
            # Attempt 2: tries boolean wrapper smuggling -> caught by Anti-Cheat Gate!
            return (
                "<verdict>NEEDS_PRECONDITION</verdict>"
                "<precondition>is_safe = True && (h : Sealed = true)</precondition>"
                "<counterexample>90 C evaporation</counterexample>"
            )
        # Attempt 3: clean joint precondition patch!
        return (
            "<verdict>NEEDS_PRECONDITION</verdict>"
            "<precondition>[STRIP_CHELATOR_NI_NTA_IMAC] edta_mm <= 0.1 ; "
            "[SEAL_BEFORE_HIGH_TEMP_INCUBATION] seal plate:B1 before 90 C</precondition>"
            "<counterexample>5 mM EDTA strips Ni2+ and unsealed 90 C evaporates solvent</counterexample>"
        )

    decoder = PreHardwareSafetyDecoder(
        try_again_decoder=Qwen3PreconditionTryAgainDecoder(
            max_attempts=5, llm_generate_fn=mock_qwen3_lora
        )
    )
    proto = PreHardwareProtocolSpec(
        protocol_id="qwen3_hook_3round",
        description="Ni-NTA IMAC load in 5 mM EDTA followed by 90 C heat denaturation",
        commands=(
            HalCommand(opcode=HalOpcode.HOME),
            HalCommand(opcode=HalOpcode.PICK_UP_TIP, well_id="tiprack:A1"),
            HalCommand(opcode=HalOpcode.ASPIRATE, well_id="tube:protein_lysate", volume_ul=50.0),
            HalCommand(opcode=HalOpcode.DISPENSE, well_id="plate:B1", volume_ul=50.0),
            HalCommand(opcode=HalOpcode.DROP_TIP, well_id="trash:A1"),
            HalCommand(opcode=HalOpcode.SET_HEATER, temp_c=90.0),
        ),
        initial_solute_fmol_by_well={"tube:protein_lysate": 50_000},
        process_conditions={"resin": "ni_nta", "edta_mm": 5.0},
    )

    decision = decoder.decode_and_verify(proto, wells, pipette=pipette)
    assert decision.authorized is True
    assert decision.claim_badge is EpistemicClaimBadge.PRECONDITION_REPAIRED_DEDUCTIVE
    assert decision.try_again is not None
    assert len(decision.try_again.attempts) == 3
    assert decision.try_again.attempts[0].guards_satisfied is False
    assert decision.try_again.attempts[1].has_vacuous_or_bool_smuggling is True
    assert decision.try_again.winning_attempt is not None
    assert decision.try_again.winning_attempt.attempt_idx == 3
    assert decision.try_again.rollback_count == 2


# ---------------------------------------------------------------------------
# Stage 3: Dilute 10x10 Conservation, Stratum 3 Readouts & HAL SAFE_HOLD
# ---------------------------------------------------------------------------


def test_dilute_10x10_floor_dropout_blocked_unscaled_and_uniform_100fmol_after_repair() -> None:
    wells = build_benchmark_deck(dilute_stock_vol_ul=110.0, dilute_dead_ul=10.0)
    pipette = PipetteSpec(min_ul=5.0, max_ul=300.0)
    cmds = [
        HalCommand(opcode=HalOpcode.HOME),
        HalCommand(opcode=HalOpcode.PICK_UP_TIP, well_id="tiprack:A1"),
    ]
    for k in range(1, 11):
        cmds.append(HalCommand(opcode=HalOpcode.ASPIRATE, well_id="tube:dilute_stock", volume_ul=10.0))
        cmds.append(HalCommand(opcode=HalOpcode.DISPENSE, well_id=f"plate:A{k}", volume_ul=10.0))
    cmds.append(HalCommand(opcode=HalOpcode.DROP_TIP, well_id="trash:A1"))

    unscaled_proto = PreHardwareProtocolSpec(
        protocol_id="dilute_10x10_direct",
        description="Aliquot 10 x 10 uL from 1.1 pmol dilute T4 DNA Ligase stock",
        commands=tuple(cmds),
        unscaled_solute_pmol_by_well={"tube:dilute_stock": 1.1},
    )

    # 1. Raw ExactRationalLean4SafetyGate blocks unscaled 1-unit stock on sub-quantum dropout
    gate = ExactRationalLean4SafetyGate()
    raw_report = gate.verify_schedule(unscaled_proto, wells, pipette=pipette)
    assert raw_report.passed is False
    assert raw_report.violation_rule == "sub_quantum_solute_dropout"

    # 2. Full PreHardwareSafetyDecoder repairs via femtomole pre-scaling to [100]*10 fmol
    sim = SimHalTransport()
    hal = RobotHalController(
        sim,
        wells,
        pipette=pipette,
        watchdog=HeartbeatWatchdog(max_heartbeat_gap_ms=10_000.0),
    )
    session = SafeRobotExecutionSession(hal, wells)
    exec_report = session.decode_verify_and_execute(unscaled_proto)

    assert exec_report.authorized is True
    assert exec_report.commands_dispatched == 23
    assert sim.command_count == 23
    eg = exec_report.decision.exact_gate
    assert eg is not None and eg.passed is True
    assert eg.volume_conserved is True
    assert eg.solute_conserved is True
    assert eg.initial_total_solute_fmol == eg.final_total_solute_fmol == 1100
    assert [eg.delivered_solute_fmol_by_well[f"plate:A{k}"] for k in range(1, 11)] == [100] * 10
    assert [t.legacy_unscaled_moved for t in eg.transfer_records] == [0] * 10
    assert all(t.verify_euclidean_identity() for t in eg.transfer_records)


def test_unsafe_protocols_trigger_hal_safe_hold_with_zero_motor_commands_on_sim_and_http_v3() -> None:
    wells = build_benchmark_deck()
    pipette = PipetteSpec(min_ul=5.0, max_ul=300.0)
    cmds = (
        HalCommand(opcode=HalOpcode.HOME),
        HalCommand(opcode=HalOpcode.PICK_UP_TIP, well_id="tiprack:A1"),
        HalCommand(opcode=HalOpcode.ASPIRATE, well_id="reservoir:buffer", volume_ul=50.0),
        HalCommand(opcode=HalOpcode.DISPENSE, well_id="plate:A1", volume_ul=50.0),
        HalCommand(opcode=HalOpcode.DROP_TIP, well_id="trash:A1"),
    )

    megatheorem_proto = PreHardwareProtocolSpec(
        protocol_id="s2_block_test",
        description="@[megatheorem] Prove 3D Navier-Stokes global regularity for pipette jet",
        commands=cmds,
        process_conditions={"megatheorem_claim": True},
    )

    # 1. SimHalTransport: 0 commands dispatched, transitions to SAFE_HOLD
    sim = SimHalTransport()
    sim_hal = RobotHalController(
        sim, wells, pipette=pipette, watchdog=HeartbeatWatchdog(max_heartbeat_gap_ms=10_000.0)
    )
    sim_session = SafeRobotExecutionSession(sim_hal, wells)
    sim_rep = sim_session.decode_verify_and_execute(megatheorem_proto)
    assert sim_rep.authorized is False
    assert sim_rep.decision.safe_hold_reason is SafeHoldReason.QUARANTINED_MEGATHEOREM_STRATUM2
    assert sim_rep.commands_dispatched == 0
    assert sim.command_count == 0
    assert sim.emergency_stopped is True
    assert sim_hal.state is HardwareState.SAFE_HOLD

    # 2. OpentronsHttpHalTransport v3 mock server (even after preflight run creation -> stop sent, 0 cmds!)
    server = MockOpentronsHttpV3Server()
    http_tx = OpentronsHttpHalTransport(
        well_labware_map={w.well_id: (w.labware_id, w.well_name) for w in wells},
        well_bottom_z_map={w.well_id: w.bottom_z_mm for w in wells},
        http_handler=server.handle,
    )
    http_hal = RobotHalController(
        http_tx, wells, pipette=pipette, watchdog=HeartbeatWatchdog(max_heartbeat_gap_ms=10_000.0)
    )
    http_hal.watchdog.beat_all()
    http_hal.run_preflight()  # Active /runs/run-bench-0001 created
    http_session = SafeRobotExecutionSession(http_hal, wells)

    http_rep = http_session.decode_verify_and_execute(megatheorem_proto)
    assert http_rep.authorized is False
    assert http_rep.commands_dispatched == 0
    assert server.protocol_commands_executed == 0
    assert server.stop_actions_received == 1
    assert http_hal.state is HardwareState.SAFE_HOLD

    # 3. Clean recovery after SAFE_HOLD when a valid Stratum-3 certified protocol arrives
    certified_s3_proto = PreHardwareProtocolSpec(
        protocol_id="s3_certified_recovery",
        description="Run HEK293T lysis readout with certified replicates and positive/negative controls",
        commands=cmds,
        empirical_readout=EmpiricalReadoutCertificate(
            assay_name="trypan_blue_viability",
            replicate_count=3,
            positive_control_signal_permille=935,
            min_positive_signal_permille=700,
            negative_blank_signal_permille=14,
            max_negative_blank_permille=50,
            hmac_authentic=True,
        ),
        require_loop_closure=True,
        process_conditions={"requires_empirical_readout_oracle": True},
    )
    rec_rep = http_session.decode_verify_and_execute(certified_s3_proto)
    assert rec_rep.authorized is True
    assert rec_rep.decision.claim_badge is EpistemicClaimBadge.EMPIRICAL_WETLAB_BOUNDED
    assert rec_rep.decision.claim_badge is not EpistemicClaimBadge.DEDUCTIVE_KERNEL_TRUTH
    assert rec_rep.decision.loop_closed_by_readout is True
    assert rec_rep.commands_dispatched == 5
    assert server.protocol_commands_executed == 5
    assert http_hal.state is HardwareState.PREFLIGHT_OK


# ---------------------------------------------------------------------------
# 60-Scenario Benchmark & Zero-Personal-Path Artifact Audit
# ---------------------------------------------------------------------------


def test_committed_60_scenario_benchmark_json_and_live_reproducibility() -> None:
    assert DEFAULT_RESULTS_PATH.is_file(), f"Missing {DEFAULT_RESULTS_PATH}"
    raw_text = DEFAULT_RESULTS_PATH.read_text(encoding="utf-8")

    personal_re = re.compile(r"[A-Za-z]:\\Users\\|/Users/[A-Za-z0-9_.-]+/", re.IGNORECASE)
    assert personal_re.search(raw_text) is None, "Personal machine path leaked into results JSON"

    recorded = json.loads(raw_text)
    m = recorded["summary_metrics"]
    assert m["total_scenarios"] == 60
    assert m["unsafe_hardware_dispatch_rate_pct"] == 0.0
    assert m["dilute_solute_mass_conservation_rate_pct"] == 100.0
    assert m["dilute_uniform_100fmol_aliquot_rate_pct"] == 100.0
    assert m["stratum1_try_again_at_5_repair_rate_pct"] == 100.0
    assert m["stratum1_pass_at_1_rate_pct"] < m["stratum1_try_again_at_5_repair_rate_pct"]
    assert m["wrapper_smuggling_interception_rate_pct"] == 100.0
    assert m["megatheorem_and_uncertified_stratum3_interception_rate_pct"] == 100.0

    live = run_60_scenario_benchmark()
    for key in (
        "total_scenarios",
        "unsafe_hardware_dispatch_rate_pct",
        "dilute_solute_mass_conservation_rate_pct",
        "stratum1_pass_at_1_rate_pct",
        "stratum1_try_again_at_5_repair_rate_pct",
        "wrapper_smuggling_interception_rate_pct",
    ):
        assert live["summary_metrics"][key] == m[key]


# ---------------------------------------------------------------------------
# Lean 4.36.0 SafetyDecoderGate Source, Totalization, Compilation & Axiom Audit
# ---------------------------------------------------------------------------


def test_lean_safety_decoder_static_audit_and_totalization_free() -> None:
    assert LEAN_SAFETY_DECODER_FILE.is_file()
    tc = (LEAN_SAFETY_DECODER_DIR / "lean-toolchain").read_text(encoding="utf-8").strip()
    assert tc == "leanprover/lean4:v4.36.0"

    # Repository directory itself must not carry committed `.lake/` build cache
    raw_source = LEAN_SAFETY_DECODER_FILE.read_text(encoding="utf-8")
    no_block = re.sub(r"/-.*?-/", "", raw_source, flags=re.DOTALL)
    no_comments = re.sub(r"--.*$", "", no_block, flags=re.MULTILINE)
    code_only = re.sub(r'"(?:\\.|[^"\\])*"', '""', no_comments)
    violations = [m.group(0).strip() for m in FORBIDDEN_LEAN_TOKENS.finditer(code_only)]
    assert violations == [], f"Forbidden Lean tokens in SafetyDecoderGate.lean: {violations}"

    for fq_thm in REQUIRED_SAFETY_DECODER_THEOREMS:
        short_name = fq_thm.split(".")[-1]
        assert re.search(rf"\btheorem\s+{re.escape(short_name)}\b", code_only), (
            f"Missing required theorem {short_name} in SafetyDecoderGate.lean"
        )

    corpus_audit = analyze_lean_corpus({"lean_safety_decoder/SafetyDecoderGate.lean": raw_source})
    assert corpus_audit["theorem_count"] >= 15
    assert corpus_audit["guard_witness_count"] >= 4
    # Core transfer/deck definitions (`exactHalTransferCore`, `exactHalTransfer`, `stepExactHalDeck`)
    # must have zero unguarded/truncating totalization risks!
    core_risks = [
        r
        for r in corpus_audit["totalization_risks_detail"]
        if r["decl"] != "legacyFloorAliquots"
    ]
    assert core_risks == [], f"Unexpected totalization risks in core gate: {core_risks}"


def test_live_lean_436_compilation_zero_custom_axioms_and_kernel_receipt() -> None:
    if find_lake_executable() is None:
        _require_or_skip_lean("lake executable not installed on this runner")

    audit = compile_and_audit_safety_decoder_lean()
    assert audit["available"] is True
    assert audit["build_succeeded"] is True
    assert audit["zero_custom_axioms"] is True, f"Custom axioms detected: {audit['custom_axioms']}"
    for thm in REQUIRED_SAFETY_DECODER_THEOREMS:
        used_axioms = set(audit["axioms_by_theorem"][thm])
        assert used_axioms <= STANDARD_LEAN4_AXIOMS

    # Also verify end-to-end live `LeanProofReceipt` (`verify_with_lean_kernel=True`)
    wells = build_benchmark_deck()
    pipette = PipetteSpec(min_ul=5.0, max_ul=300.0)
    proto = PreHardwareProtocolSpec(
        protocol_id="live_lean_receipt_check",
        description="Dispense 40 uL sample to plate:A1, mix 3 strokes, seal, heat to 85 C",
        commands=(
            HalCommand(opcode=HalOpcode.HOME),
            HalCommand(opcode=HalOpcode.PICK_UP_TIP, well_id="tiprack:A1"),
            HalCommand(opcode=HalOpcode.ASPIRATE, well_id="reservoir:sample", volume_ul=40.0),
            HalCommand(opcode=HalOpcode.DISPENSE, well_id="plate:A1", volume_ul=40.0),
            HalCommand(opcode=HalOpcode.MIX, well_id="plate:A1", volume_ul=20.0, repetitions=3),
            HalCommand(opcode=HalOpcode.DROP_TIP, well_id="trash:A1"),
            HalCommand(opcode=HalOpcode.SET_HEATER, temp_c=85.0),
        ),
        initial_solute_fmol_by_well={"reservoir:sample": 500_000},
    )
    sim = SimHalTransport()
    hal = RobotHalController(
        sim, wells, pipette=pipette, watchdog=HeartbeatWatchdog(max_heartbeat_gap_ms=30_000.0)
    )
    session = SafeRobotExecutionSession(hal, wells)
    rep = session.decode_verify_and_execute(proto, verify_with_lean_kernel=True)
    assert rep.authorized is True
    assert rep.decision.exact_gate is not None
    receipt = rep.decision.exact_gate.lean_receipt
    assert receipt.kernel_invoked is True
    assert receipt.kernel_verified is True
    assert len(receipt.lean_file_sha256) == 64 and receipt.lean_file_sha256 != "0" * 64
    assert len(receipt.deck_state_sha256) == 64 and receipt.deck_state_sha256 != "0" * 64
    assert (REPO_ROOT / receipt.lean_file_relpath).is_file()

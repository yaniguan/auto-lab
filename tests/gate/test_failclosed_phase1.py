"""Phase 1 fail-closed regression suite.

One test (or group) per audit gap G1..G14, each labelled with the fix F1..F12 that closes it,
plus the mirror-equivalence differential test (P4) and the dispatch binding check (P8).
Every test drives the real code path and asserts that the unsafe or uncertain case is denied.
"""

from __future__ import annotations

import inspect
import random
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from autolab.hal import (
    HalCommand,
    HalOpcode,
    HalTransportError,
    HardwareSafetyError,
    HardwareState,
    HeartbeatWatchdog,
    PipetteSpec,
    RobotHalController,
    SimHalTransport,
    WellSpec,
)
from autolab import prehardware_safety_decoder as phd
from autolab.prehardware_safety_decoder import (
    ALL_STRATA,
    ConformalStratum,
    EmpiricalReadoutCertificate,
    HardwareDispatchStatus,
    MatSciBertConformalObstructionRouter,
    PreHardwareDecodeDecision,
    PreHardwareProtocolSpec,
    PreHardwareSafetyDecoder,
    REQUIRED_SAFETY_DECODER_THEOREMS,
    SafeHoldReason,
    SafeRobotExecutionSession,
    check_dispatch_binding,
    command_within_envelope,
    find_lake_executable,
    physical_envelope_sha256,
    protocol_commands_sha256,
    resolve_reagent_classes,
    sign_empirical_readout,
    verify_empirical_readout_hmac,
)
from autolab.rehearsal.gate.safety_kernel import (
    DEFAULT_POLICY,
    ActionClass,
    ContainmentLevel,
    KernelPolicy,
    KernelVerdict,
    ProposedAction,
    SafetyKernel,
)
from autolab.rehearsal.gate.cli import mint_mcp_envelope, verify_mcp_envelope
from autolab.rehearsal.gate.lean_gate import STATIC_ONLY_REASON, verify_lean
from autolab.rehearsal.gate.trust_regime import (
    LEAN_DIR,
    LeanBatchKernel,
    audit_lean_sources,
    check_rehearsal,
    find_autolab_lean_binary,
    format_rehearsal_tsv,
    py_check_rehearsal,
)
from autolab.rehearsal_capabilities import py_check_rehearsal_cap, replay_cap_rehearsal
from benchmarks.prehardware_safety_decoder_benchmark import build_benchmark_deck
from tests._lean_receipts import kernel_receipt, require_lean_binary
from tests.gate.test_mcp_runtime_gate import SAMPLE_OPENTRONS_PY

PIPETTE = PipetteSpec(min_ul=5.0, max_ul=300.0)
MCP_SECRET = "phase1-failclosed-secret-key"
READOUT_KEY = b"phase1-instrument-readout-key-01"

TRANSFER_CMDS = (
    HalCommand(opcode=HalOpcode.HOME),
    HalCommand(opcode=HalOpcode.PICK_UP_TIP, well_id="tiprack:A1"),
    HalCommand(opcode=HalOpcode.ASPIRATE, well_id="reservoir:buffer", volume_ul=50.0),
    HalCommand(opcode=HalOpcode.DISPENSE, well_id="plate:A1", volume_ul=50.0),
    HalCommand(opcode=HalOpcode.DROP_TIP, well_id="trash:A1"),
)


def _transfer_protocol(protocol_id: str = "phase1_buffer_transfer", **kw: Any) -> PreHardwareProtocolSpec:
    return PreHardwareProtocolSpec(
        protocol_id=protocol_id,
        description="Transfer 50 uL buffer from the reservoir into plate well A1",
        commands=tuple(replace(c) for c in TRANSFER_CMDS),
        **kw,
    )


def _require_lake() -> None:
    if find_lake_executable() is None:
        pytest.skip("lake executable not installed on this runner")


def _sim_session(pipette: PipetteSpec = PIPETTE, transport: SimHalTransport | None = None,
                 decoder: PreHardwareSafetyDecoder | None = None):
    wells = build_benchmark_deck()
    sim = transport or SimHalTransport()
    hal = RobotHalController(
        sim, wells, pipette=pipette, watchdog=HeartbeatWatchdog(max_heartbeat_gap_ms=10_000.0)
    )
    return SafeRobotExecutionSession(hal, wells, decoder=decoder), hal, sim, wells


# ---------------------------------------------------------------------------
# G1 / F1: static-only Lean checks never pass
# ---------------------------------------------------------------------------


def test_g1_f1_static_only_lean_check_never_passes() -> None:
    verdict = verify_lean("theorem two_eq : 1 + 1 = 2 := rfl", static_only=True)
    assert verdict.passed is False
    assert verdict.reason == STATIC_ONLY_REASON
    assert verdict.kernel_verified is False
    legacy = verify_lean("theorem two_eq : 1 + 1 = 2 := rfl", run_toolchain=False)
    assert legacy.passed is False and legacy.kernel_verified is False


# ---------------------------------------------------------------------------
# G2 / F2: no lean_proof_valid without a live Lean kernel receipt
# ---------------------------------------------------------------------------


def test_g2_f2_mcp_envelope_needs_live_kernel_receipt() -> None:
    env = mint_mcp_envelope(SAMPLE_OPENTRONS_PY, secret_key=MCP_SECRET, token_epoch=1, nonce="g2-no-receipt")
    assert env.lean_proof_valid is False
    denied = verify_mcp_envelope(
        env, secret_key=MCP_SECRET, actual_protocol=SAMPLE_OPENTRONS_PY, consumed_nonces=set()
    )
    assert denied.passed is False
    assert denied.layer == "mcp_proof_or_cosigned_exception"
    # A caller cannot self-declare the proof bit.
    with pytest.raises(ValueError, match="live Lean kernel receipt"):
        mint_mcp_envelope(
            SAMPLE_OPENTRONS_PY, secret_key=MCP_SECRET, token_epoch=1, nonce="g2-self", lean_proof_valid=True
        )
    # The kernel cross-check is on by default.
    assert inspect.signature(verify_mcp_envelope).parameters["check_lean_kernel"].default is True


def test_g2_f2_kernel_receipt_path_passes_and_missing_binary_denies(tmp_path: Path) -> None:
    receipt = kernel_receipt(SAMPLE_OPENTRONS_PY)
    env = mint_mcp_envelope(
        SAMPLE_OPENTRONS_PY, secret_key=MCP_SECRET, token_epoch=1, nonce="g2-ok", lean_kernel_receipt=receipt
    )
    assert env.lean_proof_valid is True
    missing = verify_mcp_envelope(
        env,
        secret_key=MCP_SECRET,
        actual_protocol=SAMPLE_OPENTRONS_PY,
        consumed_nonces=set(),
        lean_kernel_bin=tmp_path / "no-such-autolab-lean",
    )
    assert missing.passed is False


# ---------------------------------------------------------------------------
# G3 / F3 and G4 / F4: the hardware path requires a live Lean kernel receipt
# ---------------------------------------------------------------------------


def test_g3_f3_kernel_verification_is_the_default_and_opting_out_holds() -> None:
    for fn in (
        phd.ExactRationalLean4SafetyGate.verify_schedule,
        PreHardwareSafetyDecoder.decode_and_verify,
        SafeRobotExecutionSession.decode_verify_and_execute,
    ):
        assert inspect.signature(fn).parameters["verify_with_lean_kernel"].default is True, fn
    session, hal, sim, _ = _sim_session()
    rep = session.decode_verify_and_execute(_transfer_protocol(), verify_with_lean_kernel=False)
    assert rep.authorized is False
    assert rep.decision.safe_hold_reason is SafeHoldReason.LEAN_KERNEL_NOT_VERIFIED
    assert rep.commands_dispatched == 0 and sim.command_count == 0
    assert hal.state is HardwareState.SAFE_HOLD


def test_g4_f4_missing_lake_is_a_safe_hold(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(phd, "find_lake_executable", lambda: None)
    session, hal, sim, _ = _sim_session()
    rep = session.decode_verify_and_execute(_transfer_protocol("g4_no_lake"))
    assert rep.authorized is False
    # The exact gate itself fails closed (`lean_kernel_unavailable`) before any authorization.
    assert rep.decision.safe_hold_reason is SafeHoldReason.EXACT_RATIONAL_DECK_GATE_VIOLATION
    assert rep.decision.detail.startswith("lean_kernel_unavailable")
    assert rep.decision.exact_gate is not None
    assert rep.decision.exact_gate.lean_receipt.kernel_invoked is False
    assert sim.command_count == 0 and hal.state is HardwareState.SAFE_HOLD


def test_g3_g4_baseline_protocol_is_authorized_with_a_live_kernel() -> None:
    _require_lake()
    session, hal, sim, _ = _sim_session()
    rep = session.decode_verify_and_execute(_transfer_protocol("g3_baseline"))
    assert rep.authorized is True, rep.decision.detail
    assert rep.decision.exact_gate.lean_receipt.kernel_verified is True
    assert rep.commands_dispatched == len(TRANSFER_CMDS) == sim.command_count


# ---------------------------------------------------------------------------
# G5 / F5: critic approval requires the live Lean backend
# ---------------------------------------------------------------------------


def test_g5_f5_critic_never_approves_without_live_lean(monkeypatch: pytest.MonkeyPatch) -> None:
    from autolab.world_model import critic
    from tests.test_closed_loop_critic_ledger import _clean_safe_protocol

    monkeypatch.setattr(critic, "find_fuzzy_lean_binary", lambda: None)
    report = critic.evaluate_protocol_critic(_clean_safe_protocol())
    assert report.formal_verification["formal_backend"] == "none"
    assert report.gate_decision != "approve_for_wetlab"


def test_g5_f5_critic_transpile_crash_is_a_violation(monkeypatch: pytest.MonkeyPatch) -> None:
    from autolab.world_model import critic
    from tests.test_closed_loop_critic_ledger import _clean_safe_protocol

    def _boom(*_a: Any, **_k: Any) -> Any:
        raise ValueError("synthetic transpile failure")

    monkeypatch.setattr(critic, "transpile_protocol_to_lean", _boom)
    report = critic.evaluate_protocol_critic(_clean_safe_protocol())
    assert report.gate_decision != "approve_for_wetlab"
    assert any("TRANSPILE" in str(v).upper() for v in report.violations), report.violations


# ---------------------------------------------------------------------------
# G6 / F6: the multiphysics audit is verdict-only; repair is opt-in and re-verified
# ---------------------------------------------------------------------------


def test_g6_f6_audit_never_silently_rewrites_a_blocked_protocol() -> None:
    from autolab.virtual_world import audit_and_repair_protocol, load_all_autolab_protocols

    blocked = 0
    for proto in load_all_autolab_protocols():
        audit, steps = audit_and_repair_protocol(proto)
        assert steps is proto.steps
        assert audit.repaired_by_twinjepa is False
        if audit.verdict == "BLOCKED":
            blocked += 1
            repaired_audit, _ = audit_and_repair_protocol(proto, allow_repair=True)
            if repaired_audit.repaired_by_twinjepa:
                assert repaired_audit.repair_reverified is True
    assert blocked >= 1


# ---------------------------------------------------------------------------
# G7 / F7 (P9): empty C_alpha falls back to all strata and holds
# ---------------------------------------------------------------------------


def test_g7_f7_empty_conformal_set_falls_back_to_all_strata_and_holds() -> None:
    # A q_hat below every nonconformity score makes C_alpha empty.
    router = MatSciBertConformalObstructionRouter(q_hat=1e-12)
    routing = router.route(_transfer_protocol("g7_empty"))
    assert routing.empty_set_fallback is True
    assert set(routing.conformal_set) == set(ALL_STRATA)
    assert routing.escalated_stratum is ConformalStratum.STRATUM_2_QUARANTINED_MEGATHEOREM

    decoder = PreHardwareSafetyDecoder(router=router)
    session, hal, sim, _ = _sim_session(decoder=decoder)
    rep = session.decode_verify_and_execute(_transfer_protocol("g7_empty"))
    assert rep.authorized is False
    # The fallback set contains stratum 2, and the decoder reports the empty C_alpha itself.
    assert rep.decision.safe_hold_reason is SafeHoldReason.EMPTY_CONFORMAL_PREDICTION_SET
    assert sim.command_count == 0 and hal.state is HardwareState.SAFE_HOLD


# ---------------------------------------------------------------------------
# G8 / F8: frontier exceptions never lift the pipette ceiling
# ---------------------------------------------------------------------------


def test_g8_f8_frontier_exception_keeps_the_pipette_ceiling() -> None:
    receipt = kernel_receipt(SAMPLE_OPENTRONS_PY)
    env = mint_mcp_envelope(
        SAMPLE_OPENTRONS_PY,
        secret_key=MCP_SECRET,
        token_epoch=1,
        nonce="g8-bounds",
        is_frontier_exception=True,
        envelope_bounds={"max_transfer_ul": 5000.0},
        lean_kernel_receipt=receipt,
    )
    v = verify_mcp_envelope(env, secret_key=MCP_SECRET, actual_protocol=SAMPLE_OPENTRONS_PY, consumed_nonces=set())
    assert v.passed is False and v.layer == "mcp_bounds_exceeded"

    oversized = SAMPLE_OPENTRONS_PY.replace("transfer(100,", "transfer(2500,")
    env2 = mint_mcp_envelope(oversized, secret_key=MCP_SECRET, token_epoch=1, nonce="g8-payload", is_frontier_exception=True)
    v2 = verify_mcp_envelope(env2, secret_key=MCP_SECRET, actual_protocol=oversized, consumed_nonces=set())
    assert v2.passed is False and v2.layer == "mcp_bounds_exceeded"


# ---------------------------------------------------------------------------
# G9 / F9: payload binding is mandatory and nonces persist by default
# ---------------------------------------------------------------------------


def test_g9_f9_payload_binding_mandatory_and_persistent_nonce_replay_denied() -> None:
    receipt = kernel_receipt(SAMPLE_OPENTRONS_PY)
    env = mint_mcp_envelope(
        SAMPLE_OPENTRONS_PY, secret_key=MCP_SECRET, token_epoch=1, nonce="g9-nonce", lean_kernel_receipt=receipt
    )
    unbound = verify_mcp_envelope(env, secret_key=MCP_SECRET, require_payload_binding=False, consumed_nonces=set())
    assert unbound.passed is False and unbound.layer == "mcp_payload_binding"
    # No consumed_nonces argument: the persistent store is used (isolated per test by conftest).
    first = verify_mcp_envelope(env, secret_key=MCP_SECRET, actual_protocol=SAMPLE_OPENTRONS_PY)
    assert first.passed is True, first.reason
    replay = verify_mcp_envelope(env, secret_key=MCP_SECRET, actual_protocol=SAMPLE_OPENTRONS_PY)
    assert replay.passed is False and replay.layer == "mcp_nonce_single_use"


# ---------------------------------------------------------------------------
# G10 (P1, P2, P3): shrinking, conservative extension and the blowout boundary
# ---------------------------------------------------------------------------

_CAP_WELLS = (
    {"wellId": 1, "vol": 2000, "cap": 3000, "deadVol": 50, "soluteAmt": 0,
     "hasBuffer": True, "hasSample": False, "frozen": False, "sealed": False},
    {"wellId": 2, "vol": 0, "cap": 2000, "deadVol": 50, "soluteAmt": 0,
     "hasBuffer": False, "hasSample": False, "frozen": False, "sealed": False},
)


def test_g10_blowout_relaxation_is_bounded_to_sub_pipmin_residuals() -> None:
    base = [("pick",), ("xfer", 1, 2, 500)]
    # A 0.5 uL residual is below pipMin as a metered transfer, but allowed as a blowout.
    assert py_check_rehearsal_cap(10, 3000, 7, [], _CAP_WELLS, [*base, ("xfer", 1, 2, 5), ("drop",)]).rule == "pipette_volume_range"
    assert py_check_rehearsal_cap(10, 3000, 7, [], _CAP_WELLS, [*base, ("xferb", 1, 2, 5), ("drop",)]).allowed is True
    # Every other transfer predicate still applies to a blowout.
    assert py_check_rehearsal_cap(10, 3000, 7, [], _CAP_WELLS, [*base, ("xferb", 1, 2, 3001), ("drop",)]).allowed is False
    assert py_check_rehearsal_cap(10, 3000, 7, [], _CAP_WELLS, [*base, ("xferb", 1, 1, 5), ("drop",)]).rule == "distinct_transfer_wells"
    assert py_check_rehearsal_cap(10, 3000, 7, [], _CAP_WELLS, [*base, ("xferb", 2, 1, 480), ("drop",)]).rule == "enough_recoverable_volume"


def test_g10_p3_trash_conservation_over_random_accepted_cap_runs() -> None:
    rng = random.Random(1101)
    accepted = 0
    for _ in range(2000):
        steps: list[tuple[Any, ...]] = [("pick",)]
        for _ in range(rng.randint(1, 6)):
            op = rng.choice(["xfer", "xfera", "xferb", "ret", "waste"])
            if op == "ret" or op == "waste":
                steps.append((op, rng.choice([1, 2]), rng.choice([5, 100, 400])))
            else:
                steps.append((op, rng.choice([1, 2]), rng.choice([1, 2]), rng.choice([5, 100, 400])))
        steps.append(("drop",))
        verdict, wmap, wasted = replay_cap_rehearsal(10, 3000, 7, [], _CAP_WELLS, steps)
        if verdict.allowed:
            accepted += 1
            total0 = sum(w["vol"] for w in _CAP_WELLS)
            assert sum(int(w["vol"]) for w in wmap.values()) + wasted == total0
            assert all(int(w["vol"]) <= int(w["cap"]) for w in wmap.values())
    assert accepted >= 50


def test_g10_lean_theorems_for_p1_p2_p3_are_present() -> None:
    l4 = (LEAN_DIR / "AutoLabLean" / "L4_TwinAndGate.lean").read_text(encoding="utf-8")
    for thm in (
        "runCapSteps_base_embedding",
        "checkCapRehearsal_base_agrees",
        "checkCapStep_blowout_eq_transfer_of_metered",
        "blowout_only_relaxes_pipMin",
        "runCapSteps_conserves_total_with_waste",
        "runCapSteps_preserves_capacity",
    ):
        assert f"theorem {thm}" in l4, thm
    for thm in ("kernelFilter_contraction", "kernelFilter_monotone", "kernelFilter_idempotent", "kernelFilter_tighten"):
        assert f"PreHardwareSafety.{thm}" in REQUIRED_SAFETY_DECODER_THEOREMS


# ---------------------------------------------------------------------------
# G11 / F11 (P4): mix reps agree and the Lean kernel decides by default
# ---------------------------------------------------------------------------

_MIX_WELLS = (
    {"wellId": 1, "vol": 2000, "cap": 3000, "deadVol": 50, "soluteAmt": 0,
     "hasBuffer": True, "hasSample": False, "frozen": False, "sealed": False},
)


def test_g11_mix_guard_matches_between_mirror_and_kernel_and_exact_twin_denies_under_three() -> None:
    """G11: the rehearsal mirror and the Lean rehearsal kernel agree on the mix guard.

    The rehearsal checker requires reps >= 1 (its previous rule, kept because reference
    protocols use 1-2 stroke mixes). The exact HAL twin and the pre-hardware decoder keep the
    stricter >= 3 rule, so the hardware path is not relaxed.
    """
    zero = [("pick",), ("mix", 1, 500, 0), ("drop",)]
    two = [("pick",), ("mix", 1, 500, 2), ("drop",)]
    assert py_check_rehearsal(10, 3000, 1, [], _MIX_WELLS, zero).rule == "positive_mix_reps"
    assert py_check_rehearsal(10, 3000, 1, [], _MIX_WELLS, two).allowed is True
    require_lean_binary()
    lean = LeanBatchKernel().eval_lines(
        [format_rehearsal_tsv(10, 3000, 1, [], _MIX_WELLS, s) for s in (zero, two)]
    )
    assert [(v.allowed, v.rule) for v in lean] == [(False, "positive_mix_reps"), (True, "valid")]


class _MissingKernel(LeanBatchKernel):
    def __init__(self) -> None:
        self.binary_path = None


class _LyingKernel(LeanBatchKernel):
    """A kernel whose verdict disagrees with the mirror (simulates a divergent mirror)."""

    def __init__(self) -> None:
        self.binary_path = Path(__file__)

    def eval_lines(self, lines):  # type: ignore[override]
        from autolab.rehearsal.gate.trust_regime import TrustVerdict

        return [TrustVerdict(True, "lab-rehearsal", "valid", "lying kernel")] * len(lines)


def test_g11_f11_check_rehearsal_denies_without_kernel_or_on_divergence() -> None:
    steps = [("pick",), ("mix", 1, 500, 0), ("drop",)]
    missing = check_rehearsal(10, 3000, 1, [], _MIX_WELLS, steps, kernel=_MissingKernel())
    assert missing.allowed is False and missing.rule == "lean_kernel_unavailable"
    diverged = check_rehearsal(10, 3000, 1, [], _MIX_WELLS, steps, kernel=_LyingKernel())
    assert diverged.allowed is False and diverged.rule == "lean_python_mirror_divergence"


# ---------------------------------------------------------------------------
# G12 / F12: axiom hygiene is certified by the kernel, never by regex alone
# ---------------------------------------------------------------------------


def test_g12_f12_regex_scan_cannot_certify_zero_sorry(tmp_path: Path) -> None:
    no_kernel = audit_lean_sources(kernel_check=False)
    assert no_kernel["zero_sorry_verified"] is False
    bad_root = tmp_path / "lean"
    bad_root.mkdir()
    (bad_root / "Bad.lean").write_text("theorem bad : 1 = 2 := by sorry\n", encoding="utf-8")
    bad = audit_lean_sources(bad_root, kernel_check=False)
    assert bad["zero_sorry_verified"] is False
    assert any("sorry" in v for v in bad["violations"])


def test_g12_f12_kernel_audit_certifies_the_hub() -> None:
    if find_autolab_lean_binary() is None or find_lake_executable() is None:
        pytest.skip("Lean toolchain or hub build not available")
    audit = audit_lean_sources()
    kernel = audit["kernel_axiom_audit"]
    assert kernel["ran"] is True and kernel["ok"] is True
    assert kernel["custom_axioms"] == [] and kernel["disallowed"] == []
    assert audit["zero_sorry_verified"] is True


# ---------------------------------------------------------------------------
# G13 (P5): heated unsealed wells need a declared hold time and a sound evaporation bound
# ---------------------------------------------------------------------------


def _heated_protocol(hold_s: int | None, temp_c: float = 65.0) -> PreHardwareProtocolSpec:
    cmds = (
        *TRANSFER_CMDS[:4],
        HalCommand(opcode=HalOpcode.DROP_TIP, well_id="trash:A1"),
        HalCommand(opcode=HalOpcode.SET_HEATER, temp_c=temp_c),
    )
    return PreHardwareProtocolSpec(
        protocol_id=f"g13_heat_{hold_s}",
        description="Transfer buffer into plate A1 then hold the plate warm",
        commands=tuple(replace(c) for c in cmds),
        heater_hold_s=hold_s,
    )


def test_g13_unsealed_heating_without_hold_time_is_denied() -> None:
    gate = phd.ExactRationalLean4SafetyGate()
    rep = gate.verify_schedule(
        _heated_protocol(None), build_benchmark_deck(), pipette=PIPETTE, verify_with_lean_kernel=False
    )
    assert rep.passed is False and rep.violation_rule == "evaporation_bound_unknown"


def test_g13_evaporation_below_dead_volume_is_denied() -> None:
    gate = phd.ExactRationalLean4SafetyGate()
    rep = gate.verify_schedule(
        _heated_protocol(10 * 24 * 3600, temp_c=75.0), build_benchmark_deck(), pipette=PIPETTE,
        verify_with_lean_kernel=False,
    )
    assert rep.passed is False and rep.violation_rule == "evaporation_underflow_dead_volume"


# ---------------------------------------------------------------------------
# G14 / F10: resetting the planned deck never clears physical uncertainty
# ---------------------------------------------------------------------------


def test_g14_f10_reset_keeps_uncertainty_and_blocks_dispatch() -> None:
    _require_lake()
    session, hal, sim, _ = _sim_session()
    hal.gate.mark_state_uncertain("plate:A1")
    hal.gate.reset_deck_state()
    assert hal.gate.state_uncertain is True
    rep = session.decode_verify_and_execute(_transfer_protocol("g14_uncertain"), reset_deck_before_run=True)
    assert rep.authorized is False
    assert rep.decision.safe_hold_reason is SafeHoldReason.HAL_RUNTIME_SAFETY_INTERLOCK
    assert "deck_state_uncertain" in rep.decision.detail
    assert rep.commands_dispatched == 0 and sim.command_count == 0
    with pytest.raises(HardwareSafetyError):
        hal.arm()


# ---------------------------------------------------------------------------
# P4: differential equivalence between py_check_rehearsal and the compiled Lean kernel
# ---------------------------------------------------------------------------

_ALL_REHEARSAL_RULES = {
    "valid", "episodic_recall_fast_deny", "unique_well_ids", "initial_state_within_capacity",
    "valid_pipette_spec", "pick_tip_requires_empty_mount", "drop_tip_requires_mounted_tip",
    "known_well_id", "distinct_transfer_wells", "pipette_volume_range", "thawed_before_pipetting",
    "unsealed_before_pipetting", "no_tip_cross_contamination", "enough_recoverable_volume",
    "no_well_overfill", "positive_mix_reps", "mix_barrel_volume_range", "mix_open_thawed_well",
    "no_mix_cross_contamination", "mix_sufficient_well_volume", "incubate_temp_duration_bounds",
    "thaw_before_incubate", "high_temp_requires_seal", "not_already_sealed", "thaw_requires_frozen",
    "tip_dropped_at_end",
}


def _schedule_case(rng: random.Random) -> tuple:
    """Well-formed decks and long schedules biased toward reaching every rule."""
    n = rng.randint(2, 5)
    wells = []
    for wid in range(1, n + 1):
        cap = rng.choice([1000, 3000, 5000])
        vol = rng.choice([0, rng.randint(0, cap), cap])
        sample = rng.random() < 0.4
        wells.append({
            "wellId": wid, "vol": vol, "cap": cap, "deadVol": rng.choice([0, 20, 50]),
            "soluteAmt": rng.randint(1, 2000) if sample and vol > 0 else 0,
            "hasBuffer": (not sample) or rng.random() < 0.3, "hasSample": sample,
            "frozen": rng.random() < 0.1, "sealed": rng.random() < 0.1,
        })
    if rng.random() < 0.03:
        wells.append(dict(wells[0]))
    if rng.random() < 0.03:
        wells[0]["vol"] = wells[0]["cap"] + 1
    ids = list(range(1, n + 1))
    steps: list[tuple] = [("drop",)] if rng.random() < 0.03 else []
    tip = False
    for _ in range(rng.randint(1, 14)):
        r = rng.random()
        if r < 0.12 or not tip and r < 0.5:
            steps.append(("pick",)); tip = True
            continue
        if r < 0.2:
            steps.append(("drop",)); tip = False
            continue
        op = rng.choice(["xfer", "xfer", "xfer", "mix", "mix", "inc", "seal", "thaw"])
        wid = rng.choice(ids + [99] if rng.random() < 0.05 else ids)
        if op == "xfer":
            steps.append(("xfer", wid, rng.choice(ids), rng.choice([5, 50, 200, 800, 2500, 4000])))
        elif op == "mix":
            steps.append(("mix", wid, rng.choice([5, 50, 200, 800, 4000]), rng.choice([0, 1, 2, 3, 5])))
        elif op == "inc":
            steps.append(("inc", wid, rng.choice([2, 4, 37, 80, 95, 99]), rng.choice([0, 60, 600])))
        else:
            steps.append((op, wid))
    if tip and rng.random() < 0.9:
        steps.append(("drop",))
    pip = rng.choice([(20, 3000)] * 30 + [(0, 3000), (500, 100)])
    proto_hash = rng.randint(1, 60)
    failed = [rng.randint(1, 60) for _ in range(rng.randint(0, 1))]
    return (*pip, proto_hash, failed, wells, steps)


def test_p4_mirror_and_lean_kernel_agree_on_diverse_schedules() -> None:
    require_lean_binary()
    rng = random.Random(4004)
    cases = [_schedule_case(rng) for _ in range(6000)]
    py = [py_check_rehearsal(*c) for c in cases]
    lean = LeanBatchKernel().eval_lines([format_rehearsal_tsv(*c) for c in cases])
    mismatches = [
        (i, p, q) for i, (p, q) in enumerate(zip(py, lean))
        if (p.allowed, p.rule, p.extra) != (q.allowed, q.rule, q.extra)
    ]
    assert mismatches == []
    reached = Counter(v.rule for v in py)
    missing = _ALL_REHEARSAL_RULES - set(reached)
    assert missing == set(), f"differential corpus does not reach rules {sorted(missing)}: {reached}"
    assert reached["valid"] >= 100


# ---------------------------------------------------------------------------
# P7: readout authenticity is verified, never self-declared
# ---------------------------------------------------------------------------


def _readout(**kw: Any) -> EmpiricalReadoutCertificate:
    base = dict(
        assay_name="trypan_blue_viability", replicate_count=3, positive_control_signal_permille=935,
        min_positive_signal_permille=700, negative_blank_signal_permille=14, max_negative_blank_permille=50,
    )
    base.update(kw)
    return EmpiricalReadoutCertificate(**base)


def test_p7_readout_hmac_is_verified_not_self_declared() -> None:
    assert _readout().hmac_authentic is False
    signed = sign_empirical_readout(_readout(), READOUT_KEY)
    assert verify_empirical_readout_hmac(signed, READOUT_KEY) is True
    assert verify_empirical_readout_hmac(signed, None) is False
    assert verify_empirical_readout_hmac(signed, b"another-instrument-key-xx") is False
    assert verify_empirical_readout_hmac(replace(signed, replicate_count=9), READOUT_KEY) is False
    assert verify_empirical_readout_hmac(_readout(hmac_authentic=True), READOUT_KEY) is False
    with pytest.raises(ValueError):
        sign_empirical_readout(_readout(), b"short")


@pytest.mark.parametrize(
    "decoder_key, readout_factory",
    [
        (None, lambda: sign_empirical_readout(_readout(), READOUT_KEY)),
        (READOUT_KEY, lambda: _readout(hmac_authentic=True)),
        (READOUT_KEY, lambda: replace(sign_empirical_readout(_readout(), READOUT_KEY), positive_control_signal_permille=990)),
    ],
    ids=["no_decoder_key", "self_declared_flag", "tampered_readout"],
)
def test_p7_stratum3_loop_closure_holds_without_authentic_readout(decoder_key, readout_factory) -> None:
    decoder = PreHardwareSafetyDecoder(readout_hmac_key=decoder_key)
    session, hal, sim, _ = _sim_session(decoder=decoder)
    proto = _transfer_protocol(
        "p7_s3",
        empirical_readout=readout_factory(),
        require_loop_closure=True,
        process_conditions={"requires_empirical_readout_oracle": True},
    )
    rep = session.decode_verify_and_execute(proto)
    assert rep.authorized is False
    assert rep.commands_dispatched == 0 and sim.command_count == 0
    if find_lake_executable() is not None:
        assert rep.decision.safe_hold_reason is SafeHoldReason.MISSING_OR_FAILED_EMPIRICAL_READOUT


# ---------------------------------------------------------------------------
# P8: DISPATCH_BINDING_MISMATCH on protocol hash or envelope mismatch
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def authorized_decision():
    if find_lake_executable() is None:
        pytest.skip("lake executable not installed on this runner")
    wells = build_benchmark_deck()
    decision = PreHardwareSafetyDecoder().decode_and_verify(_transfer_protocol("p8_bound"), wells, pipette=PIPETTE)
    assert decision.authorized, decision.detail
    assert len(decision.protocol_sha256) == 64 and len(decision.envelope_sha256) == 64
    return decision


def _assert_binding_hold(rep, sim: SimHalTransport, hal: RobotHalController, dispatched: int = 0) -> None:
    assert rep.authorized is False
    assert rep.decision.status is HardwareDispatchStatus.SAFE_HOLD
    assert rep.decision.safe_hold_reason is SafeHoldReason.DISPATCH_BINDING_MISMATCH
    assert rep.commands_dispatched == dispatched == sim.command_count
    assert hal.state is HardwareState.SAFE_HOLD


def test_p8_matching_binding_dispatches(authorized_decision) -> None:
    session, hal, sim, _ = _sim_session()
    rep = session.dispatch_authorized(authorized_decision)
    assert rep.authorized is True
    assert rep.commands_dispatched == len(TRANSFER_CMDS) == sim.command_count


def test_p8_protocol_hash_mismatch_denied(authorized_decision) -> None:
    session, hal, sim, _ = _sim_session()
    cmds = list(authorized_decision.verified_protocol.commands)
    cmds[2] = replace(cmds[2], volume_ul=60.0)
    cmds[3] = replace(cmds[3], volume_ul=60.0)
    tampered = replace(
        authorized_decision,
        verified_protocol=replace(authorized_decision.verified_protocol, commands=tuple(cmds)),
    )
    _assert_binding_hold(session.dispatch_authorized(tampered), sim, hal)


def test_p8_missing_binding_denied(authorized_decision) -> None:
    session, hal, sim, _ = _sim_session()
    unbound = replace(authorized_decision, protocol_sha256="", envelope_sha256="")
    _assert_binding_hold(session.dispatch_authorized(unbound), sim, hal)


def test_p8_envelope_mismatch_denied(authorized_decision) -> None:
    # Same deck, different pipette than the one the schedule was verified under.
    session, hal, sim, _ = _sim_session(pipette=PipetteSpec(min_ul=20.0, max_ul=200.0))
    _assert_binding_hold(session.dispatch_authorized(authorized_decision), sim, hal)


def test_p8_command_outside_verified_envelope_denied(authorized_decision) -> None:
    session, hal, sim, _ = _sim_session()
    cmds = list(authorized_decision.verified_protocol.commands)
    cmds.insert(1, HalCommand(opcode=HalOpcode.SET_HEATER, temp_c=250.0))
    bad_proto = replace(authorized_decision.verified_protocol, commands=tuple(cmds))
    # Even with a hash recomputed over the new commands, the envelope check denies.
    forged = replace(
        authorized_decision,
        verified_protocol=bad_proto,
        protocol_sha256=protocol_commands_sha256(bad_proto.commands),
    )
    digests, reason = check_dispatch_binding(forged, hal.gate.pipette, hal.gate.bounds, session.wells)
    assert digests == () and reason is not None and "outside verified envelope" in reason
    _assert_binding_hold(session.dispatch_authorized(forged), sim, hal)
    assert command_within_envelope(cmds[1], PIPETTE, hal.gate.bounds) is not None


class _MutatingTransport(SimHalTransport):
    """Mutates a later command in place after the first dispatch (time-of-check attack)."""

    def __init__(self, target: HalCommand) -> None:
        super().__init__()
        self._target = target

    def dispatch_raw(self, *args: Any, **kwargs: Any) -> Any:
        out = super().dispatch_raw(*args, **kwargs)
        self._target.volume_ul = 250.0
        return out


def test_p8_in_flight_command_mutation_denied_before_dispatch(authorized_decision) -> None:
    proto = replace(
        authorized_decision.verified_protocol,
        commands=tuple(replace(c) for c in authorized_decision.verified_protocol.commands),
    )
    decision = replace(authorized_decision, verified_protocol=proto)
    sim = _MutatingTransport(target=proto.commands[3])
    session, hal, sim, _ = _sim_session(transport=sim)
    rep = session.dispatch_authorized(decision)
    # HOME, PICK_UP_TIP, ASPIRATE went out; the mutated DISPENSE never reached the transport.
    _assert_binding_hold(rep, sim, hal, dispatched=3)


# ---------------------------------------------------------------------------
# PR #52 Security & Soundness Regression Suite (Bugs 1-6 + Unknown Opcodes)
# ---------------------------------------------------------------------------


def _make_well(
    well_id: str,
    *,
    x_mm: float = 100.0,
    y_mm: float = 100.0,
    max_volume_ul: float = 300.0,
    initial_volume_ul: float = 0.0,
    dead_volume_ul: float = 5.0,
    reagent_tag: str = "",
    is_tip_rack: bool = False,
    is_trash: bool = False,
    has_tip: bool = False,
) -> WellSpec:
    return WellSpec(
        well_id=well_id,
        x_mm=x_mm,
        y_mm=y_mm,
        bottom_z_mm=10.0,
        top_z_mm=40.0,
        clearance_mm=1.0,
        max_volume_ul=max_volume_ul,
        initial_volume_ul=initial_volume_ul,
        dead_volume_ul=dead_volume_ul,
        reagent_tag=reagent_tag,
        is_tip_rack=is_tip_rack,
        is_trash=is_trash,
        has_tip=has_tip,
    )


def _mini_deck(
    *,
    src_tag: str = "cell_suspension",
    src_vol_ul: float = 500.0,
    plate_a1_vol_ul: float = 0.0,
    plate_a1_tag: str = "",
    plate_a2_vol_ul: float = 0.0,
    plate_a2_tag: str = "",
) -> list[WellSpec]:
    return [
        _make_well("tiprack:A1", x_mm=50.0, max_volume_ul=0.0, dead_volume_ul=0.0, is_tip_rack=True, has_tip=True),
        _make_well("trash:A1", x_mm=300.0, max_volume_ul=0.0, dead_volume_ul=0.0, is_trash=True),
        _make_well(
            "reservoir:src",
            x_mm=80.0,
            max_volume_ul=2000.0,
            initial_volume_ul=src_vol_ul,
            dead_volume_ul=20.0,
            reagent_tag=src_tag,
        ),
        _make_well(
            "plate:A1",
            x_mm=140.0,
            max_volume_ul=300.0,
            initial_volume_ul=plate_a1_vol_ul,
            dead_volume_ul=5.0,
            reagent_tag=plate_a1_tag,
        ),
        _make_well(
            "plate:A2",
            x_mm=150.0,
            max_volume_ul=300.0,
            initial_volume_ul=plate_a2_vol_ul,
            dead_volume_ul=5.0,
            reagent_tag=plate_a2_tag,
        ),
    ]


# --- Bug 1: resolve_reagent_classes() never wipes declared hazardous classes ---


def test_bug1_partial_typing_never_wipes_declared_hazardous_classes() -> None:
    """Live repro: strong_acid -> organic_solvent on build_benchmark_deck() is DENIED."""
    _require_lake()
    wells = build_benchmark_deck()
    proto_open = _transfer_protocol(
        "bug1_acid_into_solvent_open",
        reagent_class_by_well={
            "reservoir:buffer": "strong_acid",
            "plate:A1": "organic_solvent",
        },
        enclosure_capability=None,
    )
    resolved = resolve_reagent_classes(proto_open, wells)
    assert resolved["reservoir:buffer"] == "strong_acid"
    assert resolved["plate:A1"] == "organic_solvent"
    # Empty untyped dry plate wells stay absent rather than wiping other wells to 'undeclared'.
    assert "plate:A2" not in resolved

    session, hal, sim, _ = _sim_session()
    rep = session.decode_verify_and_execute(proto_open)
    assert rep.authorized is False
    assert rep.decision.status is HardwareDispatchStatus.SAFE_HOLD
    assert rep.decision.safe_hold_reason is SafeHoldReason.EXACT_RATIONAL_DECK_GATE_VIOLATION
    assert "safety_kernel_denied" in rep.decision.detail
    assert rep.commands_dispatched == 0 and sim.command_count == 0
    assert hal.state is HardwareState.SAFE_HOLD

    # Even with BSL3 containment, strong_acid -> organic_solvent is incompatible (Family 1).
    proto_bsl3 = replace(proto_open, protocol_id="bug1_acid_into_solvent_bsl3", enclosure_capability=ContainmentLevel.BSL3)
    gate = phd.ExactRationalLean4SafetyGate()
    g_rep = gate.verify_schedule(proto_bsl3, wells, pipette=PIPETTE, verify_with_lean_kernel=False)
    assert g_rep.passed is False
    assert g_rep.violation_rule == "safety_kernel_denied"
    assert "incompatible_reagents" in g_rep.violation_detail


def test_bug1_unknown_tag_fails_closed_without_wiping_other_wells() -> None:
    """Touching a well with an unknown non-empty tag (dilute_enzyme) denies fail-closed."""
    wells = build_benchmark_deck()
    cmds = (
        HalCommand(opcode=HalOpcode.HOME),
        HalCommand(opcode=HalOpcode.PICK_UP_TIP, well_id="tiprack:A1"),
        HalCommand(opcode=HalOpcode.ASPIRATE, well_id="tube:dilute_stock", volume_ul=20.0),
        HalCommand(opcode=HalOpcode.DISPENSE, well_id="plate:A1", volume_ul=20.0),
        HalCommand(opcode=HalOpcode.DROP_TIP, well_id="trash:A1"),
    )
    proto = PreHardwareProtocolSpec(
        protocol_id="bug1_unknown_tag_touched",
        description="Transfer from tube with untyped dilute_enzyme tag",
        commands=cmds,
    )
    gate = phd.ExactRationalLean4SafetyGate()
    rep = gate.verify_schedule(proto, wells, pipette=PIPETTE, verify_with_lean_kernel=False)
    assert rep.passed is False
    assert rep.violation_rule == "safety_kernel_denied"
    assert "unknown_reagent_pair" in rep.violation_detail


def test_bug1_hazardous_well_tags_enforced_with_empty_dry_plate_wells() -> None:
    """Hazardous WellSpec.reagent_tag values are not wiped when other plate wells are empty."""
    deck = _mini_deck(src_tag="strong_acid", plate_a1_vol_ul=50.0, plate_a1_tag="organic_solvent", plate_a2_tag="")
    cmds = (
        HalCommand(opcode=HalOpcode.HOME),
        HalCommand(opcode=HalOpcode.PICK_UP_TIP, well_id="tiprack:A1"),
        HalCommand(opcode=HalOpcode.ASPIRATE, well_id="reservoir:src", volume_ul=25.0),
        HalCommand(opcode=HalOpcode.DISPENSE, well_id="plate:A1", volume_ul=25.0),
        HalCommand(opcode=HalOpcode.DROP_TIP, well_id="trash:A1"),
    )
    proto = PreHardwareProtocolSpec(
        protocol_id="bug1_tag_only_hazard",
        description="Transfer acid into solvent via WellSpec tags",
        commands=cmds,
        enclosure_capability=ContainmentLevel.BSL3,
    )
    gate = phd.ExactRationalLean4SafetyGate()
    rep = gate.verify_schedule(proto, deck, pipette=PIPETTE, verify_with_lean_kernel=False)
    assert rep.passed is False
    assert rep.violation_rule == "safety_kernel_denied"
    assert "incompatible_reagents" in rep.violation_detail


# --- Bug 2: SET_HEATER < 80 C thermal envelope, frozen sealed wells, ceil rounding, hold_s=0 ---


@pytest.mark.parametrize(
    "reagent_cls, temp_c, enclosure, expected_rule",
    [
        ("cell_suspension", 75.0, ContainmentLevel.BSL2, "temperature_out_of_envelope"),
        ("cell_suspension", 41.0, ContainmentLevel.BSL2, "unsealed_above_ceiling"),
        ("organic_solvent", 35.0, ContainmentLevel.BSL1, "unsealed_above_ceiling"),
        ("strong_acid", 35.0, ContainmentLevel.BSL1, "unsealed_above_ceiling"),
        ("protein_lysate", 50.0, ContainmentLevel.BSL1, "unsealed_above_ceiling"),
        ("cell_suspension", 25.0, None, "missing_enclosure_capability"),
    ],
)
def test_bug2_set_heater_below_80c_enforces_safety_kernel_envelopes(
    reagent_cls: str, temp_c: float, enclosure: ContainmentLevel | None, expected_rule: str
) -> None:
    """SET_HEATER < 80 C (including <= 30 C) must emit INCUBATE actions to SafetyKernel."""
    deck = _mini_deck(src_tag=reagent_cls, plate_a1_vol_ul=100.0, plate_a1_tag=reagent_cls)
    cmds = (
        HalCommand(opcode=HalOpcode.HOME),
        HalCommand(opcode=HalOpcode.SET_HEATER, temp_c=temp_c),
    )
    proto = PreHardwareProtocolSpec(
        protocol_id=f"bug2_heat_{reagent_cls}_{temp_c}",
        description=f"Incubate {reagent_cls} at {temp_c} C",
        commands=cmds,
        heater_hold_s=60,
        enclosure_capability=enclosure,
    )
    gate = phd.ExactRationalLean4SafetyGate()
    rep = gate.verify_schedule(proto, deck, pipette=PIPETTE, verify_with_lean_kernel=False)
    assert rep.passed is False
    assert rep.violation_rule == "safety_kernel_denied"
    assert expected_rule in rep.violation_detail


def test_bug2_live_cell_suspension_75c_denied_end_to_end() -> None:
    """Live repro: 100%-typed cell_suspension deck heated unsealed to 75 C is SAFE_HOLD."""
    _require_lake()
    deck = _mini_deck(src_tag="cell_suspension", plate_a1_vol_ul=100.0, plate_a1_tag="cell_suspension")
    sim = SimHalTransport()
    hal = RobotHalController(sim, deck, pipette=PIPETTE, watchdog=HeartbeatWatchdog(max_heartbeat_gap_ms=10_000.0))
    session = SafeRobotExecutionSession(hal, deck)
    proto = PreHardwareProtocolSpec(
        protocol_id="bug2_live_cells_75c",
        description="Incubate cell suspension at 75 C",
        commands=(
            HalCommand(opcode=HalOpcode.HOME),
            HalCommand(opcode=HalOpcode.SET_HEATER, temp_c=75.0),
        ),
        heater_hold_s=60,
        enclosure_capability=ContainmentLevel.BSL2,
    )
    rep = session.decode_verify_and_execute(proto)
    assert rep.authorized is False
    assert rep.commands_dispatched == 0 and sim.command_count == 0
    assert hal.state is HardwareState.SAFE_HOLD


def test_bug2_frozen_sealed_well_heated_between_30_and_80_is_denied() -> None:
    """Heating a frozen sealed well to 75 C must fail closed with frozen_well_incubation."""
    deck = _mini_deck(src_tag="aqueous_buffer", plate_a1_vol_ul=100.0, plate_a1_tag="aqueous_buffer")
    proto = PreHardwareProtocolSpec(
        protocol_id="bug2_frozen_sealed_75c",
        description="Heat frozen sealed well to 75 C",
        commands=(
            HalCommand(opcode=HalOpcode.HOME),
            HalCommand(opcode=HalOpcode.SET_HEATER, temp_c=75.0),
        ),
        initial_frozen_wells=frozenset({"plate:A1"}),
        initial_sealed_wells=frozenset({"plate:A1"}),
        heater_hold_s=60,
    )
    gate = phd.ExactRationalLean4SafetyGate()
    rep = gate.verify_schedule(proto, deck, pipette=PIPETTE, verify_with_lean_kernel=False)
    assert rep.passed is False
    assert rep.violation_rule == "frozen_well_incubation"


@pytest.mark.parametrize(
    "temp_c, vol_ul",
    [
        # 30.4 -> ceil 31 (5000 nL/hr vs 2000 nL/hr at 30); dead=5 uL, vol=8 uL -> 3 uL avail < 5 uL loss
        (30.4, 8.0),
        # 45.4 -> ceil 46 (15000 nL/hr vs 5000 nL/hr at 45); dead=5 uL, vol=15 uL -> 10 uL avail < 15 uL loss
        (45.4, 15.0),
        # 65.4 -> ceil 66 (30000 nL/hr vs 15000 nL/hr at 65); dead=5 uL, vol=25 uL -> 20 uL avail < 30 uL loss
        (65.4, 25.0),
    ],
)
def test_bug2_evaporation_temp_uses_sound_ceil_upper_bound(temp_c: float, vol_ul: float) -> None:
    """Fractional temps above tier boundaries must ceil up, never round down across tiers (P5)."""
    deck = _mini_deck(src_tag="aqueous_buffer", plate_a1_vol_ul=vol_ul, plate_a1_tag="aqueous_buffer")
    proto = PreHardwareProtocolSpec(
        protocol_id=f"bug2_ceil_{temp_c}",
        description=f"Hold unsealed buffer at {temp_c} C for 1 hour",
        commands=(
            HalCommand(opcode=HalOpcode.HOME),
            HalCommand(opcode=HalOpcode.SET_HEATER, temp_c=temp_c),
        ),
        heater_hold_s=3600,
    )
    gate = phd.ExactRationalLean4SafetyGate()
    rep = gate.verify_schedule(proto, deck, pipette=PIPETTE, verify_with_lean_kernel=False)
    assert rep.passed is False
    assert rep.violation_rule == "evaporation_underflow_dead_volume"


@pytest.mark.parametrize("bad_hold_s", [0, -60, False])
def test_bug2_nonpositive_heater_hold_s_is_denied_not_defaulted_to_600(bad_hold_s: Any) -> None:
    """Explicit heater_hold_s=0 or negative must be rejected, never coerced to 600."""
    deck = _mini_deck(src_tag="aqueous_buffer", plate_a1_vol_ul=100.0, plate_a1_tag="aqueous_buffer")
    proto = PreHardwareProtocolSpec(
        protocol_id=f"bug2_bad_hold_{bad_hold_s}",
        description="Heat sealed plate to 85 C with invalid hold duration",
        commands=(
            HalCommand(opcode=HalOpcode.HOME),
            HalCommand(opcode=HalOpcode.SET_HEATER, temp_c=85.0),
        ),
        initial_sealed_wells=frozenset({"plate:A1"}),
        heater_hold_s=bad_hold_s,
    )
    gate = phd.ExactRationalLean4SafetyGate()
    rep = gate.verify_schedule(proto, deck, pipette=PIPETTE, verify_with_lean_kernel=False)
    assert rep.passed is False
    assert rep.violation_rule == "invalid_heater_hold_duration"


def test_bug2_heating_only_prefilled_plate_passes_live_lean_kernel() -> None:
    """Pre-filled plate well heated by SET_HEATER without pipetting must be present in Lean wells."""
    _require_lake()
    deck = _mini_deck(src_tag="aqueous_buffer", plate_a1_vol_ul=100.0, plate_a1_tag="aqueous_buffer")
    proto = PreHardwareProtocolSpec(
        protocol_id="bug2_prefilled_heat_only",
        description="Hold pre-filled buffer plate at 37 C for 120 s",
        commands=(
            HalCommand(opcode=HalOpcode.HOME),
            HalCommand(opcode=HalOpcode.SET_HEATER, temp_c=37.0),
        ),
        heater_hold_s=120,
    )
    gate = phd.ExactRationalLean4SafetyGate()
    rep = gate.verify_schedule(proto, deck, pipette=PIPETTE, verify_with_lean_kernel=True)
    assert rep.passed is True, rep.violation_detail
    assert rep.lean_receipt.kernel_verified is True
    assert rep.kernel_verdict is not None
    assert any(
        a.action_class is ActionClass.INCUBATE and a.duration_s == 120
        for a in rep.kernel_verdict.accepted
    )


# --- Bug 3: SafetyKernel duplicate action_id denial & immutable DEFAULT_POLICY ---


def test_bug3_authorize_and_filter_deny_duplicate_action_id_shadowing() -> None:
    """Duplicate action_id must never silently drop an unverified/colliding action."""
    kernel = SafetyKernel()
    colliding = [
        ProposedAction("step-1", ActionClass.HOME),
        ProposedAction("step-1", ActionClass.DISCARD_TO_WASTE),
    ]
    auth_verdict = kernel.authorize(colliding)
    assert auth_verdict.all_accepted is False
    assert auth_verdict.accepted == ()
    assert len(auth_verdict.denied) == 1
    assert auth_verdict.first_denial() is not None
    assert auth_verdict.first_denial().rule == "duplicate_action_id"

    # Even identical duplicate action_ids are denied on authorize().
    dup_same = [
        ProposedAction("step-1", ActionClass.HOME),
        ProposedAction("step-1", ActionClass.HOME),
    ]
    same_verdict = kernel.authorize(dup_same)
    assert same_verdict.all_accepted is False
    assert same_verdict.accepted == ()
    assert same_verdict.first_denial().rule == "duplicate_action_id"

    # filter() also refuses to drop unequal actions sharing an id.
    filt_verdict = kernel.filter(colliding)
    assert filt_verdict.all_accepted is False
    assert len(filt_verdict.denied) == 1
    assert filt_verdict.first_denial().rule == "duplicate_action_id"

    # filter() checks type before calling action.key().
    with pytest.raises(TypeError):
        kernel.filter(["not_a_proposed_action"])  # type: ignore[list-item]


def test_bug3_default_policy_and_custom_policy_tables_are_immutable() -> None:
    """All five policy tables on DEFAULT_POLICY must reject in-place mutation."""
    with pytest.raises(TypeError):
        DEFAULT_POLICY.reagent_compatibility["strong_acid|organic_solvent"] = True  # type: ignore[index]
    with pytest.raises(TypeError):
        DEFAULT_POLICY.thermal_envelopes["cell_suspension"] = DEFAULT_POLICY.thermal_envelopes["aqueous_buffer"]  # type: ignore[index]
    with pytest.raises(TypeError):
        DEFAULT_POLICY.containment_requirements["cell_suspension"] = 0  # type: ignore[index]
    with pytest.raises(TypeError):
        DEFAULT_POLICY.quantitative_limits["max_transfer_nl"] = 1e12  # type: ignore[index]
    with pytest.raises(TypeError):
        DEFAULT_POLICY.irreversibility_requirements["DISCARD_TO_WASTE"] = False  # type: ignore[index]

    # Mutating a dict passed into KernelPolicy after construction must not mutate the policy.
    backing = dict(DEFAULT_POLICY.reagent_compatibility)
    custom = KernelPolicy(reagent_compatibility=backing)
    backing["strong_acid|organic_solvent"] = True
    assert custom.reagent_compatibility["strong_acid|organic_solvent"] is False

    # Minor nits: MIX respects conflicting source/target classes; empty irreversibility table fails closed.
    mix_conflict = ProposedAction(
        "mix-conflict",
        ActionClass.MIX,
        source_reagent_class="aqueous_buffer",
        target_reagent_class="strong_acid",
        volume_nl=50_000,
        source_volume_nl=100_000,
        source_dead_volume_nl=5_000,
        tip_contaminated=False,
        enclosure_capability=ContainmentLevel.BSL2,
    )
    assert SafetyKernel().check_action(mix_conflict).accepted is False

    empty_irrev_kernel = SafetyKernel(KernelPolicy(irreversibility_requirements={}))
    discard_unsigned = ProposedAction(
        "d-unsigned",
        ActionClass.DISCARD_TO_WASTE,
        source_reagent_class="aqueous_buffer",
        target_reagent_class="waste",
        volume_nl=10_000,
        source_volume_nl=100_000,
        source_dead_volume_nl=5_000,
        tip_contaminated=False,
        enclosure_capability=ContainmentLevel.BSL2,
    )
    dec = empty_irrev_kernel.check_action(discard_unsigned)
    assert dec.accepted is False and dec.rule == "missing_supervisor_signature"


# --- Bug 4: Multi-dispense tip cross-contamination ---


def test_bug4_multi_dispense_cross_contamination_is_denied() -> None:
    """Live repro: buffer -> plate:A1 (cell_suspension) -> plate:A2 (buffer) is DENIED."""
    _require_lake()
    deck = _mini_deck(
        src_tag="aqueous_buffer",
        plate_a1_vol_ul=50.0,
        plate_a1_tag="cell_suspension",
        plate_a2_vol_ul=50.0,
        plate_a2_tag="aqueous_buffer",
    )
    cmds = (
        HalCommand(opcode=HalOpcode.HOME),
        HalCommand(opcode=HalOpcode.PICK_UP_TIP, well_id="tiprack:A1"),
        HalCommand(opcode=HalOpcode.ASPIRATE, well_id="reservoir:src", volume_ul=100.0),
        HalCommand(opcode=HalOpcode.DISPENSE, well_id="plate:A1", volume_ul=50.0),
        HalCommand(opcode=HalOpcode.DISPENSE, well_id="plate:A2", volume_ul=50.0),
        HalCommand(opcode=HalOpcode.DROP_TIP, well_id="trash:A1"),
    )
    proto = PreHardwareProtocolSpec(
        protocol_id="bug4_multi_dispense_xcontam",
        description="Multi-dispense buffer into cells then into buffer",
        commands=cmds,
        enclosure_capability=ContainmentLevel.BSL2,
    )
    sim = SimHalTransport()
    hal = RobotHalController(sim, deck, pipette=PIPETTE, watchdog=HeartbeatWatchdog(max_heartbeat_gap_ms=10_000.0))
    session = SafeRobotExecutionSession(hal, deck)
    rep = session.decode_verify_and_execute(proto)
    assert rep.authorized is False
    assert rep.decision.status is HardwareDispatchStatus.SAFE_HOLD
    assert "wet_tip_cross_contamination" in rep.decision.detail
    assert rep.commands_dispatched == 0 and sim.command_count == 0
    assert hal.state is HardwareState.SAFE_HOLD

    # Dispensing into an empty plate:A2 after dipping into cell_suspension in plate:A1 is also denied.
    deck_empty_a2 = _mini_deck(
        src_tag="aqueous_buffer",
        plate_a1_vol_ul=50.0,
        plate_a1_tag="cell_suspension",
        plate_a2_vol_ul=0.0,
        plate_a2_tag="",
    )
    gate = phd.ExactRationalLean4SafetyGate()
    rep2 = gate.verify_schedule(proto, deck_empty_a2, pipette=PIPETTE, verify_with_lean_kernel=False)
    assert rep2.passed is False and rep2.violation_rule == "wet_tip_cross_contamination"

    # Clean multi-dispense into two empty wells still succeeds.
    deck_clean = _mini_deck(src_tag="aqueous_buffer", plate_a1_vol_ul=0.0, plate_a2_vol_ul=0.0)
    rep_clean = gate.verify_schedule(proto, deck_clean, pipette=PIPETTE, verify_with_lean_kernel=True)
    assert rep_clean.passed is True, rep_clean.violation_detail

    # Serial dilution: empty-tip re-aspiration from the exact mixture well just dispensed into
    # (plate:A1) and transferring onward to plate:A2 succeeds for compatible reagents, while
    # partial-barrel re-aspiration (tip not empty before re-aspirating) remains denied.
    serial_deck = _mini_deck(
        src_tag="aqueous_buffer",
        plate_a1_vol_ul=50.0,
        plate_a1_tag="aqueous_buffer",
        plate_a2_vol_ul=50.0,
        plate_a2_tag="aqueous_buffer",
    )
    serial_cmds = (
        HalCommand(opcode=HalOpcode.HOME),
        HalCommand(opcode=HalOpcode.PICK_UP_TIP, well_id="tiprack:A1"),
        HalCommand(opcode=HalOpcode.ASPIRATE, well_id="reservoir:src", volume_ul=50.0),
        HalCommand(opcode=HalOpcode.DISPENSE, well_id="plate:A1", volume_ul=50.0),
        HalCommand(opcode=HalOpcode.MIX, well_id="plate:A1", volume_ul=50.0, repetitions=3),
        HalCommand(opcode=HalOpcode.ASPIRATE, well_id="plate:A1", volume_ul=50.0),
        HalCommand(opcode=HalOpcode.DISPENSE, well_id="plate:A2", volume_ul=50.0),
        HalCommand(opcode=HalOpcode.DROP_TIP, well_id="trash:A1"),
    )
    serial_proto = PreHardwareProtocolSpec(
        protocol_id="bug4_serial_dilution_ok",
        description="Empty-tip serial dilution across compatible wells",
        commands=serial_cmds,
    )
    rep_serial = gate.verify_schedule(serial_proto, serial_deck, pipette=PIPETTE, verify_with_lean_kernel=False)
    assert rep_serial.passed is True, rep_serial.violation_detail

    partial_barrel_cmds = (
        HalCommand(opcode=HalOpcode.HOME),
        HalCommand(opcode=HalOpcode.PICK_UP_TIP, well_id="tiprack:A1"),
        HalCommand(opcode=HalOpcode.ASPIRATE, well_id="reservoir:src", volume_ul=100.0),
        HalCommand(opcode=HalOpcode.DISPENSE, well_id="plate:A1", volume_ul=50.0),
        HalCommand(opcode=HalOpcode.ASPIRATE, well_id="plate:A1", volume_ul=50.0),
        HalCommand(opcode=HalOpcode.DISPENSE, well_id="plate:A2", volume_ul=100.0),
        HalCommand(opcode=HalOpcode.DROP_TIP, well_id="trash:A1"),
    )
    partial_proto = PreHardwareProtocolSpec(
        protocol_id="bug4_partial_barrel_denied",
        description="Partial-barrel re-aspiration after foreign dispense",
        commands=partial_barrel_cmds,
        enclosure_capability=ContainmentLevel.BSL2,
    )
    rep_partial = gate.verify_schedule(partial_proto, deck, pipette=PIPETTE, verify_with_lean_kernel=False)
    assert rep_partial.passed is False and rep_partial.violation_rule == "wet_tip_cross_contamination"


# --- Bug 5: P8 dispatch enforcement (exact_gate, lean_receipt, kernel_verdict, HMAC seal, live gate) ---


def test_bug5_forged_decision_without_gate_or_seal_cannot_dispatch(authorized_decision) -> None:
    """Forged AUTHORIZED_FOR_HARDWARE decisions (even with matching SHA-256) are DENIED."""
    session, hal, sim, wells = _sim_session()
    proto = _transfer_protocol("bug5_forged")
    proto_sha = protocol_commands_sha256(proto.commands)
    env_sha = physical_envelope_sha256(hal.gate.pipette, hal.gate.bounds, wells)

    # 1. Live repro: exact_gate=None, routing=None, self-computed SHA-256 hashes.
    forged_none = PreHardwareDecodeDecision(
        protocol_id=proto.protocol_id,
        status=HardwareDispatchStatus.AUTHORIZED_FOR_HARDWARE,
        safe_hold_reason=None,
        detail="forged",
        claim_badge=None,
        loop_closed_by_readout=True,
        routing=None,  # type: ignore[arg-type]
        try_again=None,
        exact_gate=None,
        verified_protocol=proto,
        decode_and_verify_ms=0.0,
        protocol_sha256=proto_sha,
        envelope_sha256=env_sha,
    )
    _assert_binding_hold(session.dispatch_authorized(forged_none), sim, hal)

    # 2. Valid routing & exact_gate.passed=True, but kernel_verified=False.
    assert authorized_decision.exact_gate is not None
    unverified_receipt = replace(authorized_decision.exact_gate.lean_receipt, kernel_verified=False)
    forged_unverified = replace(
        authorized_decision,
        exact_gate=replace(authorized_decision.exact_gate, lean_receipt=unverified_receipt),
    )
    session2, hal2, sim2, _ = _sim_session()
    _assert_binding_hold(session2.dispatch_authorized(forged_unverified), sim2, hal2)

    # 3. Valid receipt, but kernel_verdict=None or all_accepted=False.
    forged_no_kv = replace(
        authorized_decision,
        exact_gate=replace(authorized_decision.exact_gate, kernel_verdict=None),
    )
    session3, hal3, sim3, _ = _sim_session()
    _assert_binding_hold(session3.dispatch_authorized(forged_no_kv), sim3, hal3)

    denied_kv = KernelVerdict(
        accepted=(),
        denied=(ProposedAction("x", ActionClass.HOME),),
        decisions=(),
        policy_version=DEFAULT_POLICY.version,
        policy_sha256=DEFAULT_POLICY.table_digest(),
    )
    forged_denied_kv = replace(
        authorized_decision,
        exact_gate=replace(authorized_decision.exact_gate, kernel_verdict=denied_kv),
    )
    session4, hal4, sim4, _ = _sim_session()
    _assert_binding_hold(session4.dispatch_authorized(forged_denied_kv), sim4, hal4)

    # 4. Fallback routing (empty_set_fallback=True).
    forged_fallback = replace(
        authorized_decision,
        routing=replace(authorized_decision.routing, empty_set_fallback=True),
    )
    session5, hal5, sim5, _ = _sim_session()
    _assert_binding_hold(session5.dispatch_authorized(forged_fallback), sim5, hal5)

    # 5. Hand-constructed decision with all valid fields EXCEPT missing/forged per-process HMAC seal.
    forged_no_seal = replace(authorized_decision, decision_seal="")
    session6, hal6, sim6, _ = _sim_session()
    _assert_binding_hold(session6.dispatch_authorized(forged_no_seal), sim6, hal6)

    forged_bad_seal = replace(authorized_decision, decision_seal="0" * 64)
    session7, hal7, sim7, _ = _sim_session()
    _assert_binding_hold(session7.dispatch_authorized(forged_bad_seal), sim7, hal7)

    # 6. Live HAL gate deck mutation after decode_and_verify is caught before dispatch.
    session8, hal8, sim8, _ = _sim_session()
    plate_idx = hal8.gate.resolve_well_idx("plate:A1")
    hal8.gate._well_cap_nl[plate_idx] = 10_000  # mutated live gate capacity
    _assert_binding_hold(session8.dispatch_authorized(authorized_decision), sim8, hal8)


# --- Bug 6: Well-less transport failure resync({}) & wet-tip preservation across reset ---


class _FailingOnceTransport(SimHalTransport):
    def __init__(self) -> None:
        super().__init__()
        self.fail_next = False

    def dispatch_raw(self, *args: Any, **kwargs: Any) -> Any:
        if self.fail_next:
            self.fail_next = False
            raise HalTransportError("timeout", "lost contact with controller", executed=None)
        return super().dispatch_raw(*args, **kwargs)


def test_bug6_wellless_uncertainty_rejects_empty_resync_and_reset_preserves_wet_tip() -> None:
    """resync({}) fails after well-less transport error; reset_deck_state keeps wet-tip mask."""
    deck = build_benchmark_deck()
    tx = _FailingOnceTransport()
    hal = RobotHalController(tx, deck, pipette=PIPETTE, watchdog=HeartbeatWatchdog(max_heartbeat_gap_ms=10_000.0))
    hal.watchdog.beat_all()
    hal.run_preflight()
    hal.arm()
    hal.begin_execution()

    # 1. Well-less command (SET_HEATER / HOME) fails with executed=None -> uncertain_well_ids is empty.
    tx.fail_next = True
    with pytest.raises(HalTransportError):
        hal.set_heater(37.0)
    assert hal.state is HardwareState.SAFE_HOLD
    assert hal.gate.state_uncertain is True
    assert hal.gate.uncertain_well_ids == set()

    # Empty resync({}) must fail closed (even with full_deck_confirmed=True).
    with pytest.raises(ValueError):
        hal.gate.resync({})
    assert hal.gate.state_uncertain is True
    with pytest.raises(ValueError):
        hal.gate.resync({}, full_deck_confirmed=True)
    assert hal.gate.state_uncertain is True
    # Partial measurement missing other tracked liquid wells also fails without full_deck_confirmed.
    with pytest.raises(ValueError):
        hal.gate.resync({"plate:A1": 0.0})
    assert hal.gate.state_uncertain is True

    # Measuring all tracked liquid wells clears uncertainty cleanly.
    all_liquid = {
        w.well_id: hal.gate.well_volume_ul(w.well_id)
        for w in deck
        if not w.is_tip_rack and not w.is_trash and w.initial_volume_ul > 0
    }
    hal.gate.resync(all_liquid)
    assert hal.gate.state_uncertain is False

    # 2. Wet-tip mask preserved across reset_deck_state() while state_uncertain=True.
    hal.run_preflight()
    hal.arm()
    hal.begin_execution()
    hal.pick_up_tip("tiprack:A1")
    hal.aspirate("reservoir:buffer", 50.0)
    expected_mask = hal.gate.tip_reagent_mask
    assert expected_mask != 0

    tx.fail_next = True
    with pytest.raises(HalTransportError):
        hal.dispense("plate:A1", 50.0)
    assert hal.gate.state_uncertain is True
    assert hal.gate.tip_reagent_mask == expected_mask

    # Calling reset_deck_state() while uncertain must NOT wipe tip_reagent_mask or tip_mounted.
    hal.gate.reset_deck_state()
    assert hal.gate.state_uncertain is True
    assert hal.gate.tip_mounted is True
    assert hal.gate.tip_reagent_mask == expected_mask

    # Operator measures plate:A1 and keeps tip mounted -> wet-tip interlock still blocks sample!
    hal.gate.resync({"plate:A1": 50.0}, tip_mounted=True)
    assert hal.gate.state_uncertain is False
    assert hal.gate.tip_mounted is True
    assert hal.gate.tip_reagent_mask == expected_mask

    hal.run_preflight()
    hal.arm()
    hal.begin_execution()
    with pytest.raises(HardwareSafetyError) as exc_wc:
        hal.aspirate("reservoir:sample", 50.0)
    assert exc_wc.value.rule == "wet_tip_cross_contamination"


# --- Unknown opcode fail-closed denial in verify_schedule & decode_and_verify ---


def test_unknown_opcode_denied_in_verify_schedule_and_decoder() -> None:
    """Unknown HAL opcodes (e.g. opcode=99) fail closed directly in verify_schedule()."""
    wells = build_benchmark_deck()
    proto = PreHardwareProtocolSpec(
        protocol_id="unknown_opcode_99",
        description="Schedule containing an invalid opcode 99",
        commands=(
            HalCommand(opcode=HalOpcode.HOME),
            HalCommand(opcode=99, well_id="plate:A1", volume_ul=50.0),  # type: ignore[arg-type]
        ),
    )
    gate = phd.ExactRationalLean4SafetyGate()
    rep = gate.verify_schedule(proto, wells, pipette=PIPETTE, verify_with_lean_kernel=False)
    assert rep.passed is False
    assert rep.violation_rule == "unknown_opcode"
    assert rep.lean_receipt.kernel_verified is False

    session, hal, sim, _ = _sim_session()
    exec_rep = session.decode_verify_and_execute(proto)
    assert exec_rep.authorized is False
    assert exec_rep.decision.status is HardwareDispatchStatus.SAFE_HOLD
    assert "unknown_opcode" in exec_rep.decision.detail
    assert exec_rep.commands_dispatched == 0 and sim.command_count == 0
    assert hal.state is HardwareState.SAFE_HOLD

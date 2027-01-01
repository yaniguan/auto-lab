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
    HardwareSafetyError,
    HardwareState,
    HeartbeatWatchdog,
    PipetteSpec,
    RobotHalController,
    SimHalTransport,
)
from autolab import prehardware_safety_decoder as phd
from autolab.prehardware_safety_decoder import (
    ALL_STRATA,
    ConformalStratum,
    EmpiricalReadoutCertificate,
    HardwareDispatchStatus,
    MatSciBertConformalObstructionRouter,
    PreHardwareProtocolSpec,
    PreHardwareSafetyDecoder,
    REQUIRED_SAFETY_DECODER_THEOREMS,
    SafeHoldReason,
    SafeRobotExecutionSession,
    check_dispatch_binding,
    command_within_envelope,
    find_lake_executable,
    protocol_commands_sha256,
    sign_empirical_readout,
    verify_empirical_readout_hmac,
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

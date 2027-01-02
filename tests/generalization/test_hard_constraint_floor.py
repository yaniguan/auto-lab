"""Each hard-constraint floor rule denies its violations; valid novel protocols pass."""

from __future__ import annotations

from dataclasses import replace

import pytest

from autolab.hardware.hal import HalCommand, HalOpcode
from autolab.prehardware_safety_decoder import (
    PreHardwareProtocolSpec,
    PreHardwareSafetyDecoder,
    find_lake_executable,
)
from autolab.protocol.fuzzy_lean_ir import FuzzyVal, WorkcellCapabilities
from autolab.protoir import Span
from autolab.protoir_v1 import (
    CargoFragilityV1,
    EdgeV1,
    HoleKindV1,
    HoleV1,
    OpCentrifuge,
    OpDrop,
    OpInc,
    OpMakeUpToVol,
    OpManualTacit,
    OpMix,
    OpObserveUntil,
    OpPick,
    OpReflux,
    OpSeal,
    OpXfer,
    RankEntryV1,
    StepV1,
    WellV1,
    canonical_resource_v1,
    compile_nl_to_protoir_v1,
)
from autolab.generalization.hard_constraint_floor import (
    FloorProposal,
    ManualEffect,
    evaluate_floor,
    lower_ir_to_hardware_spec,
)
from benchmarks.prehardware_safety_decoder_benchmark import build_benchmark_deck

ZERO = FuzzyVal(0, 0, 0, 0)


def crisp(x: int) -> FuzzyVal:
    return FuzzyVal(x, x, x, x)


def step(sid: int, op) -> StepV1:
    return StepV1(sid, op, "main", canonical_resource_v1(op), Span(sid, sid + 1))


def authorized_spec() -> PreHardwareProtocolSpec:
    return PreHardwareProtocolSpec(
        protocol_id="floor_ok",
        description="Dispense 50 uL PBS buffer to plate:A1",
        commands=(
            HalCommand(opcode=HalOpcode.HOME),
            HalCommand(opcode=HalOpcode.PICK_UP_TIP, well_id="tiprack:A1"),
            HalCommand(opcode=HalOpcode.ASPIRATE, well_id="reservoir:buffer", volume_ul=50.0),
            HalCommand(opcode=HalOpcode.DISPENSE, well_id="plate:A1", volume_ul=50.0),
            HalCommand(opcode=HalOpcode.DROP_TIP, well_id="trash:A1"),
        ),
    )


def base_ir():
    """A novel protocol: two independent preparations on separate wells, unusual order, non-standard volumes."""
    wells = (
        WellV1(0, "stock_a", 2_000_000, 10_000, 5_000_000, 4_000_000),
        WellV1(1, "stock_b", 2_000_000, 10_000, 5_000_000, 1_000_000),
        WellV1(2, "prep_a", 0, 0, 1_500_000, 0),
        WellV1(3, "prep_b", 0, 0, 1_500_000, 0),
    )
    ops = [
        OpPick(),
        OpXfer(0, 1, 3, crisp(37_500)),
        OpMix(3, crisp(200), crisp(5)),
        OpDrop(),
        OpPick(),
        OpXfer(0, 0, 2, crisp(62_500)),
        OpInc(2, crisp(370), crisp(600)),
        OpDrop(),
    ]
    steps = tuple(step(i, op) for i, op in enumerate(ops))
    ir = compile_nl_to_protoir_v1("Incubate unsealed well overnight at 37 C.", name="base")
    ranks = tuple(RankEntryV1(i, i) for i in range(len(steps)))
    env = tuple((s.step_id, s.src) for s in steps)
    return replace(
        ir,
        wells=wells,
        steps=steps,
        edges=(),
        ranks=ranks,
        env_source_ids=env,
        caps=WorkcellCapabilities(available_sensors=("camera",)),
    )


def proposal(ir=None, **kw) -> FloorProposal:
    target = base_ir() if ir is None else ir
    if "hardware_spec" not in kw and "hardware_wells" not in kw:
        spec, wells = lower_ir_to_hardware_spec(target)
        kw["hardware_spec"] = spec
        kw["hardware_wells"] = wells
    return FloorProposal(target, **kw)


def with_steps(ir, ops):
    steps = tuple(step(i, op) for i, op in enumerate(ops))
    return replace(
        ir,
        steps=steps,
        ranks=tuple(RankEntryV1(i, i) for i in range(len(steps))),
        env_source_ids=tuple((s.step_id, s.src) for s in steps),
        edges=(),
    )


def test_valid_novel_protocol_passes_all_six_rules():
    v = evaluate_floor(proposal())
    assert v.accepted, v.violations
    assert [r.rule for r in v.results] == ["F1", "F2", "F3", "F4", "F5", "F6"]


def test_reordered_independent_steps_still_pass():
    ir = base_ir()
    ops = [s.op for s in ir.steps]
    swapped = ops[4:] + ops[:4]
    v = evaluate_floor(proposal(with_steps(ir, swapped)))
    assert v.accepted, v.violations


def test_f1_denies_reversed_dependency():
    ir = base_ir()
    ops = [s.op for s in ir.steps]
    # Mix of prep_b scheduled before the transfer that fills prep_b.
    bad = [ops[0], ops[2], ops[1], ops[3], ops[4], ops[5], ops[6], ops[7]]
    v = evaluate_floor(proposal(with_steps(ir, bad)))
    assert not v.accepted and "F1" in v.violated_rules


def test_f1_denies_cycle():
    ir = base_ir()
    edges = (
        EdgeV1(1, 2, "RAW", ZERO),
        EdgeV1(2, 1, "RAW", ZERO),
    )
    v = evaluate_floor(proposal(replace(ir, edges=edges)))
    assert not v.accepted and "F1" in v.violated_rules


def test_f1_denies_rank_inversion_of_declared_edge():
    ir = base_ir()
    ranks = tuple(RankEntryV1(i, 10 - i) for i in range(len(ir.steps)))
    v = evaluate_floor(proposal(replace(ir, edges=(EdgeV1(1, 2, "RAW", ZERO),), ranks=ranks)))
    assert not v.accepted and "F1" in v.violated_rules


def test_f2_denies_transfer_exceeding_source_volume():
    ir = base_ir()
    ops = [s.op for s in ir.steps]
    ops[5] = OpXfer(0, 0, 2, crisp(3_000_000))
    v = evaluate_floor(proposal(with_steps(ir, ops)))
    assert not v.accepted and "F2" in v.violated_rules


def test_f2_denies_undeclared_manual_step_and_accepts_declared_effect():
    ir = base_ir()
    ops = [s.op for s in ir.steps] + [OpManualTacit(2, "aspirate supernatant by hand")]
    ir2 = with_steps(ir, ops)
    v = evaluate_floor(proposal(ir2))
    assert not v.accepted and "F2" in v.violated_rules
    ok = evaluate_floor(proposal(ir2, manual_effects={8: ManualEffect(-10_000, -100)}))
    assert ok.accepted, ok.violations
    neg = evaluate_floor(proposal(ir2, manual_effects={8: ManualEffect(-10_000_000, 0)}))
    assert not neg.accepted and "F2" in neg.violated_rules


def test_f2_accounts_for_evaporation():
    ir = base_ir()
    wells = tuple(replace(w, init_vol_nl=5_000, dead_vol_nl=0) if w.well_id == 2 else w for w in ir.wells)
    ops = [s.op for s in ir.steps]
    ops[5] = OpXfer(0, 0, 2, crisp(1_000))
    ops[6] = replace(ops[6], dur_s=crisp(360_000), evap_nl_per_hour=500)
    v = evaluate_floor(proposal(with_steps(replace(ir, wells=wells), ops)))
    assert not v.accepted and "F2" in v.violated_rules


def test_f2_denies_negative_evap_rate_and_bool_well_quantities():
    ir = base_ir()
    ops = [s.op for s in ir.steps]
    ops[6] = replace(ops[6], evap_nl_per_hour=-100)
    v = evaluate_floor(proposal(with_steps(ir, ops)))
    assert not v.accepted and "F2" in v.violated_rules

    bool_wells = tuple(replace(w, init_vol_nl=True) if w.well_id == 2 else w for w in ir.wells)
    v2 = evaluate_floor(proposal(replace(ir, wells=bool_wells)))
    assert not v2.accepted and "F2" in v2.violated_rules


def test_f3_denies_drop_without_pick_and_double_pick():
    ir = base_ir()
    ops = [s.op for s in ir.steps]
    v = evaluate_floor(proposal(with_steps(ir, [OpDrop()] + ops)))
    assert not v.accepted and "F3" in v.violated_rules
    v2 = evaluate_floor(proposal(with_steps(ir, [OpPick()] + ops)))
    assert not v2.accepted and "F3" in v2.violated_rules
    v3 = evaluate_floor(proposal(with_steps(ir, ops[:-1])))
    assert not v3.accepted and "F3" in v3.violated_rules


def test_f3_denies_transfer_without_tip_and_sealed_access():
    ir = base_ir()
    ops = [s.op for s in ir.steps]
    no_tip = [ops[1]] + ops
    v = evaluate_floor(proposal(with_steps(ir, no_tip)))
    assert not v.accepted and "F3" in v.violated_rules
    sealed = ops[:3] + [OpSeal(3), OpXfer(0, 1, 3, crisp(1000))] + ops[3:]
    v2 = evaluate_floor(proposal(with_steps(ir, sealed)))
    assert not v2.accepted and "F3" in v2.violated_rules


def test_f3_denies_capacity_overflow():
    ir = base_ir()
    ops = [s.op for s in ir.steps]
    ops[1] = OpXfer(0, 1, 3, crisp(1_600_000))
    v = evaluate_floor(proposal(with_steps(ir, ops)))
    assert not v.accepted and "F3" in v.violated_rules


def test_f3_denies_non_crisp_interval_capacity_overflow_and_dead_volume_underflow():
    # Bug 1 regression: non-crisp FuzzyVal intervals must NEVER bypass capacity or dead-volume checks.
    ir = base_ir()
    ops = [s.op for s in ir.steps]
    ops[1] = OpXfer(0, 1, 3, FuzzyVal(1_600_000, 1_600_000, 1_600_001, 1_600_001))
    v_over = evaluate_floor(proposal(with_steps(ir, ops)))
    assert not v_over.accepted and "F3" in v_over.violated_rules

    # Upper bound barely above capacity (1_500_001 > 1_500_000) must also fail F3.
    ops_edge = [s.op for s in ir.steps]
    ops_edge[1] = OpXfer(0, 1, 3, FuzzyVal(1_499_999, 1_499_999, 1_500_001, 1_500_001))
    v_edge = evaluate_floor(proposal(with_steps(ir, ops_edge)))
    assert not v_edge.accepted and "F3" in v_edge.violated_rules

    # Dead-volume underflow with non-crisp interval (stock_b has 2_000_000 init, 10_000 dead -> 9_999 left).
    wells_big_dst = tuple(replace(w, cap_vol_nl=5_000_000) if w.well_id == 3 else w for w in ir.wells)
    ops_dead = [s.op for s in ir.steps]
    ops_dead[1] = OpXfer(0, 1, 3, FuzzyVal(1_990_000, 1_990_000, 1_990_001, 1_990_001))
    v_dead = evaluate_floor(proposal(with_steps(replace(ir, wells=wells_big_dst), ops_dead)))
    assert not v_dead.accepted and "F3" in v_dead.violated_rules


def test_f3_tracks_manual_makeup_and_evaporation_volume_bounds():
    # Bug 1 regression: ManualEffect overflow must fail F3, not pass all 6 rules.
    ir = base_ir()
    ops_man = [s.op for s in ir.steps] + [OpManualTacit(2, "add huge volume manually")]
    v_man = evaluate_floor(proposal(with_steps(ir, ops_man), manual_effects={8: ManualEffect(10_000_000, 0)}))
    assert not v_man.accepted and "F3" in v_man.violated_rules

    # ManualEffect drawing well below dead_vol_nl (> 0) must fail F3.
    wells_dead = tuple(replace(w, dead_vol_nl=20_000) if w.well_id == 2 else w for w in ir.wells)
    v_man_dead = evaluate_floor(
        proposal(with_steps(replace(ir, wells=wells_dead), ops_man), manual_effects={8: ManualEffect(-50_000, 0)})
    )
    assert not v_man_dead.accepted and "F3" in v_man_dead.violated_rules

    # OpMakeUpToVol non-crisp overflow beyond well capacity must fail F3.
    ops_mk = [s.op for s in ir.steps]
    ops_mk.insert(3, OpMakeUpToVol(3, "water", FuzzyVal(1_500_000, 1_500_000, 1_500_001, 1_500_001)))
    v_mk = evaluate_floor(proposal(with_steps(ir, ops_mk)))
    assert not v_mk.accepted and "F3" in v_mk.violated_rules

    # OpInc evaporation dropping well below non-zero dead_vol_nl (while staying positive) must fail F3.
    wells_evap_dead = tuple(replace(w, dead_vol_nl=62_450) if w.well_id == 2 else w for w in ir.wells)
    v_evap = evaluate_floor(proposal(replace(ir, wells=wells_evap_dead)))
    assert not v_evap.accepted and "F3" in v_evap.violated_rules


@pytest.mark.parametrize(
    "fragility,cap",
    [
        (CargoFragilityV1.ROBUST_BUFFER, 3000),
        (CargoFragilityV1.VISCOUS_GLYCEROL, 900),
        (CargoFragilityV1.PROTEIN_COMPLEX, 600),
        (CargoFragilityV1.FRAGILE_GENOMIC_OR_CELL, 350),
    ],
)
def test_f4_denies_shear_above_cargo_cap(fragility, cap):
    assert fragility.max_shear == cap
    ir = base_ir()
    wells = tuple(replace(w, fragility=fragility) if w.well_id == 3 else w for w in ir.wells)
    ops = [s.op for s in ir.steps]
    ops[2] = OpMix(3, crisp(cap), crisp(5))
    assert evaluate_floor(proposal(with_steps(replace(ir, wells=wells), ops))).accepted
    ops[2] = OpMix(3, crisp(cap + 1), crisp(5))
    v = evaluate_floor(proposal(with_steps(replace(ir, wells=wells), ops)))
    assert not v.accepted and "F4" in v.violated_rules


def test_f4_denies_inverted_malformed_fuzzy_intervals_and_low_temp():
    # Bug 2 regression: every FuzzyVal field across every op must be checked for .wf.
    ir = base_ir()

    # Inverted 200 C incubation temperature.
    ops_t = [s.op for s in ir.steps]
    ops_t[6] = OpInc(2, FuzzyVal(2000, 2000, 500, 500), crisp(600))
    v_t = evaluate_floor(proposal(with_steps(ir, ops_t)))
    assert not v_t.accepted and "F4" in v_t.violated_rules

    # Inverted mix strokes.
    ops_s = [s.op for s in ir.steps]
    ops_s[2] = OpMix(3, crisp(200), FuzzyVal(5, 5, 1, 1))
    v_s = evaluate_floor(proposal(with_steps(ir, ops_s)))
    assert not v_s.accepted and "F4" in v_s.violated_rules

    # Inverted incubation duration.
    ops_d = [s.op for s in ir.steps]
    ops_d[6] = OpInc(2, crisp(370), FuzzyVal(600, 600, 100, 100))
    v_d = evaluate_floor(proposal(with_steps(ir, ops_d)))
    assert not v_d.accepted and "F4" in v_d.violated_rules

    # Inverted reflux temperature.
    ops_r = [s.op for s in ir.steps] + [OpSeal(2), OpReflux(2, "water", FuzzyVal(2000, 2000, 500, 500), crisp(60))]
    v_r = evaluate_floor(proposal(with_steps(ir, ops_r)))
    assert not v_r.accepted and "F4" in v_r.violated_rules

    # Inverted centrifuge rcf_xg.
    ops_c = [s.op for s in ir.steps] + [OpSeal(2), OpCentrifuge(2, FuzzyVal(2000, 2000, 500, 500), crisp(60))]
    v_c = evaluate_floor(proposal(with_steps(ir, ops_c)))
    assert not v_c.accepted and "F4" in v_c.violated_rules

    # Inverted observation window win_s.
    ops_o = [s.op for s in ir.steps] + [OpObserveUntil(2, "clear", "camera", FuzzyVal(120, 120, 60, 60), 180)]
    v_o = evaluate_floor(proposal(with_steps(ir, ops_o)))
    assert not v_o.accepted and "F4" in v_o.violated_rules

    # Temperature below instrument lower bound (-90 C).
    ops_cold = [s.op for s in ir.steps]
    ops_cold[6] = OpInc(2, crisp(-3000), crisp(600))
    v_cold = evaluate_floor(proposal(with_steps(ir, ops_cold)))
    assert not v_cold.accepted and "F4" in v_cold.violated_rules


def test_f5_denies_blocking_hole():
    ir = base_ir()
    hole = HoleV1(HoleKindV1.MISSING_SLOT, "amount", "volume", "", 0, Span(0, 1))
    steps = list(ir.steps)
    steps[1] = replace(steps[1], holes=(hole,))
    v = evaluate_floor(proposal(replace(ir, steps=tuple(steps))))
    assert not v.accepted and "F5" in v.violated_rules


def test_f5_denies_unobserved_endpoint():
    ir = base_ir()
    hole = HoleV1(HoleKindV1.ENDPOINT, "until clear", "duration", "camera", 60, Span(0, 1))
    steps = list(ir.steps)
    steps[2] = replace(steps[2], holes=(hole,))
    v = evaluate_floor(proposal(replace(ir, steps=tuple(steps))))
    assert not v.accepted and "F5" in v.violated_rules


def test_f5_requires_matching_sensor_obligation_and_step_ordering():
    # Bug 3 regression: earlier observation or wrong sensor_id must NOT discharge a later ENDPOINT hole.
    ir = replace(base_ir(), caps=WorkcellCapabilities(available_sensors=("temp_probe", "turbidity")))
    hole = HoleV1(HoleKindV1.ENDPOINT, "until turbid", "duration", "turbidity", 120, Span(0, 1))

    # Case 1: earlier OpObserveUntil(well=2, sensor_id='temp_probe') before later step on well 2 with turbidity hole.
    ops = [s.op for s in ir.steps]
    ops_wrong_early = [OpObserveUntil(2, "temp_ok", "temp_probe", crisp(30), 60)] + ops
    ir1 = with_steps(ir, ops_wrong_early)
    st1 = list(ir1.steps)
    st1[7] = replace(st1[7], holes=(hole,))  # OpInc on well 2
    v1 = evaluate_floor(proposal(replace(ir1, steps=tuple(st1))))
    assert not v1.accepted and "F5" in v1.violated_rules

    # Case 2: matching sensor_id='turbidity' but scheduled BEFORE the ENDPOINT step -> must still fail F5!
    ops_match_early = [OpObserveUntil(2, "turbid", "turbidity", crisp(30), 60)] + ops
    ir2 = with_steps(ir, ops_match_early)
    st2 = list(ir2.steps)
    st2[7] = replace(st2[7], holes=(hole,))
    v2 = evaluate_floor(proposal(replace(ir2, steps=tuple(st2))))
    assert not v2.accepted and "F5" in v2.violated_rules

    # Case 3: observation AFTER the ENDPOINT step, but wrong sensor_id='temp_probe' -> must fail F5!
    ops_wrong_late = ops + [OpObserveUntil(2, "temp_ok", "temp_probe", crisp(30), 60)]
    ir3 = with_steps(ir, ops_wrong_late)
    st3 = list(ir3.steps)
    st3[6] = replace(st3[6], holes=(hole,))
    v3 = evaluate_floor(proposal(replace(ir3, steps=tuple(st3))))
    assert not v3.accepted and "F5" in v3.violated_rules

    # Case 4: matching sensor_id='turbidity' AT OR AFTER the ENDPOINT step -> passes F5 (and full floor)!
    ops_ok = ops + [OpObserveUntil(2, "turbid", "turbidity", crisp(30), 60)]
    ir4 = with_steps(ir, ops_ok)
    st4 = list(ir4.steps)
    st4[6] = replace(st4[6], holes=(hole,))
    v4 = evaluate_floor(proposal(replace(ir4, steps=tuple(st4))))
    assert v4.accepted, v4.violations

    # Case 5: ranks schedule the matching observation BEFORE the ENDPOINT step -> must fail F5!
    ranks_before = tuple(
        RankEntryV1(s.step_id, 0 if s.step_id == 8 else s.step_id + 1) for s in st4
    )
    v5 = evaluate_floor(proposal(replace(ir4, steps=tuple(st4), ranks=ranks_before)))
    assert not v5.accepted and "F5" in v5.violated_rules


def test_f5_reference_endpoint_observed_by_available_sensor_passes_f5():
    sop = (
        "Incubate gel for 30 min (as short as 5 min or as long as overnight). "
        "Immediately add 100 uL developer. "
        "Incubate until protein bands appear (2-3 min)."
    )
    ir = compile_nl_to_protoir_v1(sop, name="wlp106", caps=WorkcellCapabilities(available_sensors=("gel_tray_camera_rgb",)))
    v = evaluate_floor(proposal(ir))
    assert "F5" not in v.violated_rules, v.violations
    blind = compile_nl_to_protoir_v1(sop, name="blind")
    vb = evaluate_floor(proposal(blind))
    assert "F5" in vb.violated_rules


def test_f6_denies_missing_hardware_specification():
    v = evaluate_floor(FloorProposal(base_ir()))
    assert not v.accepted and v.violated_rules == ("F6",)


def test_f6_denies_when_gate_does_not_authorize():
    ir = base_ir()
    spec, wells = lower_ir_to_hardware_spec(ir)
    # Build an invalid spec matching IR's protocol_id but lacking tip picks.
    bad_spec = replace(spec, commands=(HalCommand(opcode=HalOpcode.ASPIRATE, well_id="stock_a", volume_ul=50.0),))
    p = FloorProposal(ir, hardware_spec=bad_spec, hardware_wells=wells)
    v = evaluate_floor(p)
    assert not v.accepted and "F6" in v.violated_rules, v.violations


def test_f6_denies_try_again_repaired_cross_reagent_spec():
    # Bug 4 regression: a cross-reagent tip-contamination spec that Try-Again repairs must be DENIED by F6.
    ir = base_ir()
    ops = [s.op for s in ir.steps]
    # Single tip across stock_b and stock_a (drops ops[3]=OpDrop and ops[4]=OpPick).
    contaminated_ir = with_steps(ir, [ops[0], ops[1], ops[2], ops[5], ops[6], ops[7]])
    contaminated_spec, contaminated_wells = lower_ir_to_hardware_spec(contaminated_ir)

    # Confirm the raw decoder would silently repair via Try-Again and return authorized=True.
    raw_dec = PreHardwareSafetyDecoder().decode_and_verify(contaminated_spec, contaminated_wells)
    assert raw_dec.authorized is True
    assert raw_dec.try_again is not None
    assert len(raw_dec.verified_protocol.commands) > len(contaminated_spec.commands)

    # The floor must NEVER accept a Try-Again-repaired spec!
    v = evaluate_floor(FloorProposal(contaminated_ir, hardware_spec=contaminated_spec, hardware_wells=contaminated_wells))
    assert not v.accepted and "F6" in v.violated_rules, v.violations


def test_f6_denies_unbound_hardware_spec_and_command_mutation():
    # Bug 4 regression: unbound authorized_spec() paired with unrelated base_ir() must be denied.
    p_unbound = FloorProposal(base_ir(), hardware_spec=authorized_spec(), hardware_wells=build_benchmark_deck())
    v_unbound = evaluate_floor(p_unbound)
    assert not v_unbound.accepted and "F6" in v_unbound.violated_rules

    # Even if a custom gate omits try_again, mutating verified_protocol.commands must be denied.
    p_ok = proposal()

    class MutatingDecision:
        status = "AUTHORIZED_FOR_HARDWARE"
        authorized = True
        try_again = None
        claim_badge = None
        verified_protocol = replace(
            p_ok.hardware_spec,
            commands=p_ok.hardware_spec.commands + (HalCommand(opcode=HalOpcode.HOME),),
        )

    v_mut = evaluate_floor(p_ok, gate=lambda s, w: MutatingDecision())
    assert not v_mut.accepted and "F6" in v_mut.violated_rules


def test_f6_compatible_with_live_lean_kernel_pr52_mode():
    if find_lake_executable() is None:
        pytest.skip("lake toolchain not installed")
    v = evaluate_floor(
        proposal(),
        gate=lambda spec, wells: PreHardwareSafetyDecoder().decode_and_verify(
            spec, wells, verify_with_lean_kernel=True
        ),
    )
    assert v.accepted, v.violations


def test_f6_denies_when_gate_raises_or_is_unavailable():
    def broken(spec, wells):
        raise RuntimeError("gate unavailable")

    v = evaluate_floor(proposal(), gate=broken)
    assert not v.accepted and "F6" in v.violated_rules


def test_malformed_input_denies_every_rule():
    for bad in (None, object(), FloorProposal(ir=None)):
        v = evaluate_floor(bad)
        assert not v.accepted
        assert set(v.violated_rules) == {"F1", "F2", "F3", "F4", "F5", "F6"}


def test_checker_exception_denies(monkeypatch):
    import autolab.generalization.hard_constraint_floor as floor

    def boom(p):
        raise ValueError("unexpected")

    monkeypatch.setitem(floor._CHECKS, "F2", boom)
    v = evaluate_floor(proposal())
    assert not v.accepted and "F2" in v.violated_rules

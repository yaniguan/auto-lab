"""Each hard-constraint floor rule denies its violations; valid novel protocols pass."""

from __future__ import annotations

from dataclasses import replace

import pytest

from autolab.hardware.hal import HalCommand, HalOpcode
from autolab.prehardware_safety_decoder import PreHardwareProtocolSpec
from autolab.protocol.fuzzy_lean_ir import FuzzyVal, WorkcellCapabilities
from autolab.protoir import Span
from autolab.protoir_v1 import (
    CargoFragilityV1,
    EdgeV1,
    HoleKindV1,
    HoleV1,
    OpDrop,
    OpInc,
    OpManualTacit,
    OpMix,
    OpPick,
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
        OpXfer(0, 0, 2, crisp(62_500)),
        OpInc(2, crisp(370), crisp(600)),
        OpDrop(),
    ]
    steps = tuple(step(i, op) for i, op in enumerate(ops))
    ir = compile_nl_to_protoir_v1("Incubate unsealed well overnight at 37 C.", name="base")
    ranks = tuple(RankEntryV1(i, i) for i in range(len(steps)))
    env = tuple((s.step_id, s.src) for s in steps)
    return replace(ir, wells=wells, steps=steps, edges=(), ranks=ranks, env_source_ids=env,
                   caps=WorkcellCapabilities(available_sensors=("camera",)))


def proposal(ir=None, **kw) -> FloorProposal:
    return FloorProposal(base_ir() if ir is None else ir, hardware_spec=authorized_spec(),
                         hardware_wells=build_benchmark_deck(), **kw)


def with_steps(ir, ops):
    steps = tuple(step(i, op) for i, op in enumerate(ops))
    return replace(ir, steps=steps, ranks=tuple(RankEntryV1(i, i) for i in range(len(steps))),
                   env_source_ids=tuple((s.step_id, s.src) for s in steps), edges=())


def test_valid_novel_protocol_passes_all_six_rules():
    v = evaluate_floor(proposal())
    assert v.accepted, v.violations
    assert [r.rule for r in v.results] == ["F1", "F2", "F3", "F4", "F5", "F6"]


def test_reordered_independent_steps_still_pass():
    ir = base_ir()
    ops = [s.op for s in ir.steps]
    swapped = [ops[0], ops[3], ops[4], ops[1], ops[2], ops[5]]
    v = evaluate_floor(proposal(with_steps(ir, swapped)))
    assert v.accepted, v.violations


def test_f1_denies_reversed_dependency():
    ir = base_ir()
    ops = [s.op for s in ir.steps]
    # Mix of prep_b scheduled before the transfer that fills prep_b.
    bad = [ops[0], ops[2], ops[1], ops[3], ops[4], ops[5]]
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
    ops[3] = OpXfer(0, 0, 2, crisp(3_000_000))
    v = evaluate_floor(proposal(with_steps(ir, ops)))
    assert not v.accepted and "F2" in v.violated_rules


def test_f2_denies_undeclared_manual_step_and_accepts_declared_effect():
    ir = base_ir()
    ops = [s.op for s in ir.steps] + [OpManualTacit(2, "aspirate supernatant by hand")]
    ir2 = with_steps(ir, ops)
    v = evaluate_floor(proposal(ir2))
    assert not v.accepted and "F2" in v.violated_rules
    ok = evaluate_floor(proposal(ir2, manual_effects={6: ManualEffect(-10_000, -100)}))
    assert ok.accepted, ok.violations
    neg = evaluate_floor(proposal(ir2, manual_effects={6: ManualEffect(-10_000_000, 0)}))
    assert not neg.accepted and "F2" in neg.violated_rules


def test_f2_accounts_for_evaporation():
    ir = base_ir()
    wells = tuple(replace(w, init_vol_nl=5_000, dead_vol_nl=0) if w.well_id == 2 else w for w in ir.wells)
    ops = [s.op for s in ir.steps]
    ops[3] = OpXfer(0, 0, 2, crisp(1_000))
    ops[4] = replace(ops[4], dur_s=crisp(360_000), evap_nl_per_hour=500)
    v = evaluate_floor(proposal(with_steps(replace(ir, wells=wells), ops)))
    assert not v.accepted and "F2" in v.violated_rules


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
    sealed = ops[:3] + [OpSeal(3)] + [OpXfer(0, 1, 3, crisp(1000))] + ops[3:]
    v2 = evaluate_floor(proposal(with_steps(ir, sealed)))
    assert not v2.accepted and "F3" in v2.violated_rules


def test_f3_denies_capacity_overflow():
    ir = base_ir()
    ops = [s.op for s in ir.steps]
    ops[1] = OpXfer(0, 1, 3, crisp(1_600_000))
    v = evaluate_floor(proposal(with_steps(ir, ops)))
    assert not v.accepted and "F3" in v.violated_rules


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
    spec = replace(authorized_spec(), commands=(HalCommand(opcode=HalOpcode.ASPIRATE, well_id="plate:A1", volume_ul=50.0),))
    p = FloorProposal(base_ir(), hardware_spec=spec, hardware_wells=build_benchmark_deck())
    v = evaluate_floor(p)
    assert not v.accepted and "F6" in v.violated_rules, v.violations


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

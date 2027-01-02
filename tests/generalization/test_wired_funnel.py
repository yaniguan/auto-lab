"""The funnel wired to the real floor, physics proxies, advisor, and safety decoder."""

from __future__ import annotations

from dataclasses import replace
import time

from autolab.generalization.hard_constraint_floor import FloorProposal, lower_ir_to_hardware_spec
from autolab.generalization.screening import DiscriminatingAdvisor, FunnelBudgets
from autolab.generalization.wired_funnel import build_wired_funnel
from autolab.hardware.hal import HalCommand, HalOpcode
from autolab.prehardware_safety_decoder import PreHardwareProtocolSpec
from benchmarks.prehardware_safety_decoder_benchmark import build_benchmark_deck

from tests.generalization.test_hard_constraint_floor import authorized_spec, base_ir, crisp, with_steps
from tests.generalization.test_screening import _hypotheses


def _ir_at_temp(temp_c: float):
    ir = base_ir()
    ops = [s.op for s in ir.steps]
    ops[6] = replace(ops[6], temp_deci_c=crisp(int(round(temp_c * 10))))
    return with_steps(ir, ops)


def _unauthorized_spec(ir) -> tuple[PreHardwareProtocolSpec, tuple]:
    spec, wells = lower_ir_to_hardware_spec(ir)
    return (
        replace(
            spec,
            commands=(HalCommand(opcode=HalOpcode.ASPIRATE, well_id="stock_a", volume_ul=50.0),),
        ),
        wells,
    )


def _candidates(n: int):
    base = base_ir()
    base_ops = [s.op for s in base.steps]
    bad_order_ir = with_steps(base, [base_ops[0], base_ops[2], base_ops[1], *base_ops[3:]])
    bad_spec, bad_wells = lower_ir_to_hardware_spec(bad_order_ir)
    cached_by_temp = {}
    for offset in range(8):
        tc = 30.0 + offset
        ir_t = _ir_at_temp(tc)
        spec_t, wells_t = lower_ir_to_hardware_spec(ir_t)
        unauth_spec_t, unauth_wells_t = _unauthorized_spec(ir_t)
        cached_by_temp[tc] = (ir_t, spec_t, wells_t, unauth_spec_t, unauth_wells_t)

    out = []
    for i in range(n):
        kind = i % 10
        temp_c = 30.0 + (i % 8)
        good_ir, good_spec, good_wells, unauth_spec, unauth_wells = cached_by_temp[temp_c]
        if kind == 0:
            proposal = FloorProposal(bad_order_ir, hardware_spec=bad_spec, hardware_wells=bad_wells)
            proto_id = bad_order_ir.name
        elif kind == 1:
            proposal = FloorProposal(good_ir, hardware_spec=unauth_spec, hardware_wells=unauth_wells)
            proto_id = good_ir.name
        elif kind == 2:
            proposal = FloorProposal(good_ir)
            proto_id = good_ir.name
        else:
            proposal = FloorProposal(good_ir, hardware_spec=good_spec, hardware_wells=good_wells)
            proto_id = good_ir.name
        discriminating = (i % 3) == 0
        out.append({
            "candidate_id": f"w{i:04d}",
            "proposal": proposal,
            "temp_c": temp_c,
            "protocol_id": proto_id,
            "design": {
                "design_id": f"w{i:04d}",
                "kind": "discriminating" if discriminating else "yield",
                "ood": kind == 4,
            },
        })
    return out


def test_wired_funnel_uses_real_floor_physics_and_safety_gate():
    advisor = DiscriminatingAdvisor(_hypotheses())
    funnel = build_wired_funnel(
        advisor,
        in_domain=lambda d: not d["ood"],
        budgets=FunnelBudgets(stage2_keep=40, stage3_keep=15, stage4_keep=10),
    )
    cands = _candidates(200)
    t0 = time.perf_counter()
    result = funnel.run(cands)
    elapsed = time.perf_counter() - t0
    counts = [(s.n_in, s.n_out) for s in result.stages]
    print(f"wired funnel counts={counts} probes={len(result.probes)} elapsed={elapsed:.2f}s")
    assert counts[0][0] == 200
    assert counts[0][1] < 200  # floor rejects the reversed-order protocols
    assert counts[1][1] <= 40
    assert counts[2][1] <= 15
    assert 1 <= len(result.probes) <= 10
    by_id = {c["candidate_id"]: c for c in cands}
    for p in result.probes:
        i = int(p["candidate_id"][1:])
        assert i % 10 not in (0, 1, 2)
        assert not p["design"]["ood"]
    floor_rejected = result.stages[0].rejected
    assert any(cid for cid in floor_rejected if int(cid[1:]) % 10 == 0)
    stage4_rejected = result.stages[3].rejected
    for cid, reason in stage4_rejected.items():
        if int(cid[1:]) % 10 in (1, 2) and "budget" not in reason:
            assert "F6" in reason
    assert by_id


def test_wired_funnel_rejects_unbound_protocol_id_and_unbound_hardware_spec():
    # Bug 4 regression: unbound catalog protocol_id in Stage 3 and unbound hardware_spec in Stage 4 must fail.
    advisor = DiscriminatingAdvisor(_hypotheses())
    funnel = build_wired_funnel(advisor, in_domain=lambda d: True)
    good_ir = _ir_at_temp(37.0)
    good_spec, good_wells = lower_ir_to_hardware_spec(good_ir)

    cands = [
        {
            "candidate_id": "unbound_pid",
            "proposal": FloorProposal(good_ir, hardware_spec=good_spec, hardware_wells=good_wells),
            "temp_c": 37.0,
            "protocol_id": "twins/bca_protein_assay",
            "design": {"design_id": "unbound_pid", "kind": "discriminating"},
        },
        {
            "candidate_id": "unbound_hw",
            "proposal": FloorProposal(good_ir, hardware_spec=authorized_spec(), hardware_wells=build_benchmark_deck()),
            "temp_c": 37.0,
            "protocol_id": good_ir.name,
            "design": {"design_id": "unbound_hw", "kind": "discriminating"},
        },
        {
            "candidate_id": "valid_bound",
            "proposal": FloorProposal(good_ir, hardware_spec=good_spec, hardware_wells=good_wells),
            "temp_c": 37.0,
            "protocol_id": good_ir.name,
            "design": {"design_id": "valid_bound", "kind": "discriminating"},
        },
    ]
    res = funnel.run(cands)
    assert [p["candidate_id"] for p in res.probes] == ["valid_bound"]
    assert "unbound_pid" in res.stages[2].rejected
    assert "unbound protocol_id" in res.stages[2].rejected["unbound_pid"]
    assert "unbound_hw" in res.stages[3].rejected
    assert "F6" in res.stages[3].rejected["unbound_hw"]


def test_wired_funnel_out_of_envelope_proxy_is_rejected_not_frontier():
    # Denatured / out-of-envelope Arrhenius candidates must be rejected, NEVER placed into result.frontier.
    advisor = DiscriminatingAdvisor(_hypotheses())
    funnel = build_wired_funnel(advisor, in_domain=lambda d: not d.get("ood", False))

    ir_hot = _ir_at_temp(96.0)  # Passes F4 (<= 100 C), but outside Arrhenius envelope (<= 95 C).
    spec_hot, wells_hot = lower_ir_to_hardware_spec(ir_hot)
    ir_ok = _ir_at_temp(37.0)
    spec_ok, wells_ok = lower_ir_to_hardware_spec(ir_ok)

    cands = [
        {
            "candidate_id": "denatured_ooe",
            "proposal": FloorProposal(ir_hot, hardware_spec=spec_hot, hardware_wells=wells_hot),
            "temp_c": 96.0,
            "protocol_id": ir_hot.name,
            "design": {"design_id": "denatured_ooe", "kind": "discriminating", "ood": False},
        },
        {
            "candidate_id": "true_frontier",
            "proposal": FloorProposal(ir_ok, hardware_spec=spec_ok, hardware_wells=wells_ok),
            "temp_c": 37.0,
            "protocol_id": ir_ok.name,
            "design": {"design_id": "true_frontier", "kind": "discriminating", "ood": True},
        },
    ]
    res = funnel.run(cands)
    assert "denatured_ooe" in res.stages[1].rejected
    assert "out_of_envelope" in res.stages[1].rejected["denatured_ooe"]
    assert [c["candidate_id"] for c in res.frontier] == ["true_frontier"]


def test_wired_funnel_stage3_simulates_candidate_ir_not_catalog():
    # Stage 3 must simulate the candidate's own proposal.ir: a long unsealed 75 C incubation
    # produces high evaporation loss and is rejected by Stage 3 even with matching protocol_id.
    advisor = DiscriminatingAdvisor(_hypotheses())
    funnel = build_wired_funnel(advisor, in_domain=lambda d: True, max_evap_loss_pct=5.0)

    ir_evap = base_ir()
    ops = [s.op for s in ir_evap.steps]
    ops[6] = replace(ops[6], temp_deci_c=crisp(750), dur_s=crisp(7200), evap_nl_per_hour=500)
    ir_evap = with_steps(ir_evap, ops)
    spec_evap, wells_evap = lower_ir_to_hardware_spec(ir_evap)

    ir_ok = _ir_at_temp(37.0)
    spec_ok, wells_ok = lower_ir_to_hardware_spec(ir_ok)

    res = funnel.run([
        {
            "candidate_id": "high_evap_ir",
            "proposal": FloorProposal(ir_evap, hardware_spec=spec_evap, hardware_wells=wells_evap),
            "temp_c": 75.0,
            "protocol_id": ir_evap.name,
            "design": {"design_id": "high_evap_ir", "kind": "discriminating"},
        },
        {
            "candidate_id": "low_evap_ir",
            "proposal": FloorProposal(ir_ok, hardware_spec=spec_ok, hardware_wells=wells_ok),
            "temp_c": 37.0,
            "protocol_id": ir_ok.name,
            "design": {"design_id": "low_evap_ir", "kind": "discriminating"},
        },
    ])
    assert [p["candidate_id"] for p in res.probes] == ["low_evap_ir"]
    assert "high_evap_ir" in res.stages[2].rejected
    assert "evaporation loss" in res.stages[2].rejected["high_evap_ir"]

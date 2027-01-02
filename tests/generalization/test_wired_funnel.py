"""The funnel wired to the real floor, physics proxies, advisor, and safety decoder."""

from __future__ import annotations

from dataclasses import replace
import time

from autolab.generalization.hard_constraint_floor import FloorProposal
from autolab.generalization.screening import DiscriminatingAdvisor, FunnelBudgets
from autolab.generalization.wired_funnel import build_wired_funnel
from autolab.hardware.hal import HalCommand, HalOpcode
from autolab.prehardware_safety_decoder import PreHardwareProtocolSpec
from benchmarks.prehardware_safety_decoder_benchmark import build_benchmark_deck

from tests.generalization.test_hard_constraint_floor import authorized_spec, base_ir, with_steps
from tests.generalization.test_screening import _hypotheses


def _unauthorized_spec() -> PreHardwareProtocolSpec:
    return replace(
        authorized_spec(),
        commands=(HalCommand(opcode=HalOpcode.ASPIRATE, well_id="plate:A1", volume_ul=50.0),),
    )


def _candidates(n: int):
    deck = build_benchmark_deck()
    good_ir = base_ir()
    ops = [s.op for s in good_ir.steps]
    bad_ir = with_steps(good_ir, [ops[0], ops[2], ops[1], ops[3], ops[4], ops[5]])
    out = []
    for i in range(n):
        kind = i % 10
        if kind == 0:
            proposal = FloorProposal(bad_ir, hardware_spec=authorized_spec(), hardware_wells=deck)
        elif kind == 1:
            proposal = FloorProposal(good_ir, hardware_spec=_unauthorized_spec(), hardware_wells=deck)
        elif kind == 2:
            proposal = FloorProposal(good_ir)
        else:
            proposal = FloorProposal(good_ir, hardware_spec=authorized_spec(), hardware_wells=deck)
        discriminating = (i % 3) == 0
        out.append({
            "candidate_id": f"w{i:04d}",
            "proposal": proposal,
            "temp_c": 30.0 + (i % 8),
            "protocol_id": "twins/bca_protein_assay",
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
        budgets=FunnelBudgets(stage2_keep=40, stage3_keep=20, stage4_keep=10),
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
    assert counts[2][1] <= 20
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

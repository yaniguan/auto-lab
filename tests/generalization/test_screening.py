"""Advisor selection and funnel reduction tests."""

from __future__ import annotations

import time

import numpy as np
import pytest

from autolab.generalization.screening import (
    AdvisorInputError,
    DiscriminatingAdvisor,
    FunnelBudgets,
    MechanismHypothesis,
    ScreeningFunnel,
    jensen_shannon_divergence,
)


def _norm(x):
    x = np.asarray(x, dtype=float)
    return x / x.sum()


def _hypotheses():
    # Three mechanisms. Design "dose" separates them; design "yield" is high-yield but all agree.
    def mech_a(d):
        if d["kind"] == "discriminating":
            return _norm([0.8, 0.15, 0.05])
        return _norm([0.05, 0.15, 0.8])

    def mech_b(d):
        if d["kind"] == "discriminating":
            return _norm([0.05, 0.15, 0.8])
        return _norm([0.05, 0.15, 0.8])

    def mech_c(d):
        if d["kind"] == "discriminating":
            return _norm([0.1, 0.8, 0.1])
        return _norm([0.05, 0.15, 0.8])

    return [MechanismHypothesis("a", mech_a), MechanismHypothesis("b", mech_b), MechanismHypothesis("c", mech_c)]


def test_js_divergence_zero_when_hypotheses_agree_and_positive_otherwise():
    p = _norm([0.2, 0.8])
    assert jensen_shannon_divergence([p, p], [0.5, 0.5]) == pytest.approx(0.0)
    q = _norm([0.9, 0.1])
    assert jensen_shannon_divergence([p, q], [0.5, 0.5]) > 0.1


def test_advisor_selects_discriminating_design_over_high_yield_design():
    advisor = DiscriminatingAdvisor(_hypotheses())
    designs = [
        {"design_id": "high_yield", "kind": "yield", "yield": 0.99},
        {"design_id": "discriminating", "kind": "discriminating", "yield": 0.40},
    ]
    advice = advisor.advise(designs, in_domain=lambda d: True)
    assert advice.selected is not None
    assert advice.selected.design_id == "discriminating"
    assert {c.kind for c in advice.controls} == {"vehicle_blank", "matched_reference", "perturbation"}


def test_out_of_domain_designs_are_not_scored_and_go_to_frontier():
    advisor = DiscriminatingAdvisor(_hypotheses())
    designs = [
        {"design_id": "ood", "kind": "discriminating"},
        {"design_id": "inside", "kind": "yield"},
    ]
    advice = advisor.advise(designs, in_domain=lambda d: d["design_id"] != "ood")
    by_id = {s.design_id: s for s in advice.scores}
    assert by_id["ood"].scored is False and by_id["ood"].information_gain is None
    assert advice.frontier == ("ood",)
    assert advice.selected.design_id == "inside"


def test_posterior_update_concentrates_on_consistent_hypothesis():
    advisor = DiscriminatingAdvisor(_hypotheses())
    design = {"design_id": "d", "kind": "discriminating"}
    post = advisor.update(design, 0)  # bin 0 is likely only under mechanism a
    assert post[0] > 0.7
    assert post.sum() == pytest.approx(1.0)


def _candidates(n, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        out.append({
            "candidate_id": f"c{i:06d}",
            "floor_ok": bool(rng.random() > 0.3),
            "ood": bool(rng.random() < 0.1),
            "proxy": float(rng.random()),
            "physics": float(rng.random()),
            "critic_ok": bool(rng.random() > 0.2),
            "safe": bool(rng.random() > 0.2),
            "boom": bool(rng.random() < 0.01),
        })
    return out


def _funnel():
    def floor(c):
        if c["boom"]:
            raise RuntimeError("checker crashed")
        return c["floor_ok"], "floor denied"

    def proxy(c):
        return None if c["ood"] else c["proxy"]

    def physics(c):
        return c["physics"] if c["critic_ok"] else None

    def safety(c):
        return c["safe"], "not authorized"

    return ScreeningFunnel(floor, proxy, physics, safety, FunnelBudgets(stage2_keep=1500, stage3_keep=150, stage4_keep=10))


def test_funnel_reduces_twenty_thousand_candidates_to_at_most_ten_probes():
    cands = _candidates(20_000)
    t0 = time.perf_counter()
    result = _funnel().run(cands)
    elapsed = time.perf_counter() - t0
    counts = [(s.stage, s.n_in, s.n_out) for s in result.stages]
    assert counts[0][1] == 20_000
    for a, b in zip(result.stages, result.stages[1:]):
        assert b.n_in == a.n_out
        assert b.n_out <= a.n_out
    assert result.stages[1].n_out <= 1500
    assert result.stages[2].n_out <= 150
    assert 1 <= len(result.probes) <= 10
    assert result.stages[1].n_out < result.stages[0].n_out
    assert result.stages[2].n_out < result.stages[1].n_out
    print(f"funnel 20000 candidates in {elapsed:.3f}s; counts={counts}; probes={len(result.probes)}")


def test_rejected_candidates_never_reappear_and_probes_passed_every_stage():
    cands = _candidates(5_000, seed=3)
    result = _funnel().run(cands)
    probe_ids = {c["candidate_id"] for c in result.probes}
    assert probe_ids.isdisjoint(result.rejected_ids)
    by_id = {c["candidate_id"]: c for c in cands}
    for pid in probe_ids:
        c = by_id[pid]
        assert c["floor_ok"] and not c["ood"] and c["critic_ok"] and c["safe"] and not c["boom"]
    frontier_ids = {c["candidate_id"] for c in result.frontier}
    assert frontier_ids <= result.rejected_ids
    assert all(by_id[f]["ood"] for f in frontier_ids)


def test_stage_errors_reject_candidates():
    cands = _candidates(3_000, seed=5)
    result = _funnel().run(cands)
    boom = {c["candidate_id"] for c in cands if c["boom"]}
    assert boom
    assert boom <= set(result.stages[0].rejected)
    assert all(result.stages[0].rejected[b].startswith("stage error") for b in boom)


def test_duplicate_candidate_ids_rejected():
    with pytest.raises(AdvisorInputError):
        _funnel().run([{"candidate_id": "a"}, {"candidate_id": "a"}])


def test_funnel_is_deterministic():
    cands = _candidates(2_000, seed=9)
    a = _funnel().run(cands)
    b = _funnel().run(cands)
    assert [c["candidate_id"] for c in a.probes] == [c["candidate_id"] for c in b.probes]


def test_advisor_update_rejects_negative_and_nonfinite_likelihoods():
    # Bug 7 regression: negative or non-finite custom likelihoods must raise ValueError
    # without corrupting the advisor posterior.
    h_neg = MechanismHypothesis("neg", lambda d: _norm([0.8, 0.2]), likelihood=lambda d, b: -0.5)
    h_pos = MechanismHypothesis("pos", lambda d: _norm([0.2, 0.8]), likelihood=lambda d, b: 2.0)
    advisor = DiscriminatingAdvisor([h_neg, h_pos])
    before = advisor.posterior.copy()
    with pytest.raises(ValueError):
        advisor.update({"design_id": "d1"}, 0)
    assert np.allclose(advisor.posterior, before)
    # Subsequent information_gain must still work cleanly.
    assert advisor.information_gain({"design_id": "d1"}) >= 0.0

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        h_bad = MechanismHypothesis("bad", lambda d: _norm([0.5, 0.5]), likelihood=lambda d, b, v=bad_val: v)
        adv2 = DiscriminatingAdvisor([h_bad, h_pos])
        with pytest.raises(ValueError):
            adv2.update({"design_id": "d1"}, 0)
        assert np.allclose(adv2.posterior, [0.5, 0.5])


def test_js_divergence_clamps_negative_floating_point_noise():
    # Without clamping, raw H(mix) - sum(w_i H(p_i)) produces -2.22e-16 for uniform 7-bin x 5 weights.
    p = np.full(7, 1.0 / 7.0)
    val = jensen_shannon_divergence([p] * 5, [0.2] * 5)
    assert val == 0.0
    for k in range(2, 10):
        q = np.full(k, 1.0 / k)
        for n in (2, 3, 5, 7):
            assert jensen_shannon_divergence([q] * n, [1.0 / n] * n) >= 0.0

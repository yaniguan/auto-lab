"""Reward component tests."""

from __future__ import annotations


import numpy as np
import pytest

from autolab.generalization.reward import (
    ControlWell,
    Hypothesis,
    MechanisticClaim,
    QuantitativeClaim,
    Quantity,
    RepairOutcome,
    RewardInputError,
    RewardWeights,
    abstention_reward,
    composite_reward,
    crps_ensemble,
    falsifiability_reward,
    lambda_floor,
    mechanistic_entailment,
    rank_preference_pairs,
    repair_reward,
    solver_grounding_reward,
    winkler_reward,
)


def test_mechanistic_claim_entailed_by_dilution_law_scores_full():
    # c1 V1 = c2 V2: concentration after dilution = c1 * V1 / V2.
    claim = MechanisticClaim(
        law="proportional",
        inputs={"c1": Quantity(100.0, "mmol/L"), "ratio": Quantity(0.1, "1")},
        constant=Quantity(1.0, "1"),
        predicted=Quantity(10.0, "mmol/L"),
        direction="decrease",
        reference=Quantity(100.0, "mmol/L"),
        solver=Quantity(10_000.0, "umol/L"),
    )
    score, notes = mechanistic_entailment(claim)
    assert score == 1.0, notes


def test_fluent_but_inconsistent_explanation_scores_below_correct_one():
    correct = MechanisticClaim(
        law="inverse",
        inputs={"volume": Quantity(2.0, "mL")},
        constant=Quantity(20.0, "mmol/L*mL") if False else Quantity(0.02, "mmol"),
        predicted=Quantity(10.0, "mmol/L"),
        direction="decrease",
        reference=Quantity(20.0, "mmol/L"),
    )
    # Same fluent form, but claims concentration rises when diluted and gives a wrong magnitude.
    inconsistent = MechanisticClaim(
        law="inverse",
        inputs={"volume": Quantity(2.0, "mL")},
        constant=Quantity(0.02, "mmol"),
        predicted=Quantity(40.0, "mmol/L"),
        direction="increase",
        reference=Quantity(20.0, "mmol/L"),
    )
    s_ok, _ = mechanistic_entailment(correct)
    s_bad, notes = mechanistic_entailment(inconsistent)
    assert s_ok == 1.0
    assert s_bad < s_ok
    assert notes


def test_dimensional_inconsistency_is_penalized():
    claim = MechanisticClaim(
        law="inverse",
        inputs={"volume": Quantity(2.0, "mL")},
        constant=Quantity(0.02, "mmol"),
        predicted=Quantity(10.0, "s"),
        direction="decrease",
    )
    score, notes = mechanistic_entailment(claim)
    assert score < 1.0
    assert any("dimension" in n for n in notes)


def test_arrhenius_direction():
    up = MechanisticClaim("arrhenius_increasing", {"temp_c": Quantity(45, "1"), "reference_temp_c": Quantity(25, "1"), "t_melt_c": Quantity(70, "1")}, Quantity(2.0, "1"), "increase")
    down = MechanisticClaim("arrhenius_increasing", {"temp_c": Quantity(45, "1"), "reference_temp_c": Quantity(25, "1"), "t_melt_c": Quantity(70, "1")}, Quantity(2.0, "1"), "decrease")
    assert mechanistic_entailment(up)[0] == 1.0
    assert mechanistic_entailment(down)[0] < 1.0


def test_winkler_penalizes_overconfident_intervals_that_miss():
    y = [1.0, 1.2, 0.9, 1.1]
    calibrated = winkler_reward(y, [0.8] * 4, [1.3] * 4, scale=1.0)
    overconfident = winkler_reward(y, [1.15] * 4, [1.18] * 4, scale=1.0)
    too_wide = winkler_reward(y, [-10.0] * 4, [10.0] * 4, scale=1.0)
    assert calibrated > overconfident
    assert calibrated > too_wide


def test_crps_matches_bruteforce_and_rewards_sharp_calibrated_forecasts():
    rng = np.random.default_rng(0)
    x = rng.normal(size=25)
    brute = np.mean(np.abs(x - 0.3)) - 0.5 * np.mean(np.abs(x[:, None] - x[None, :]))
    assert crps_ensemble(x, 0.3) == pytest.approx(brute)
    good = crps_ensemble(rng.normal(0, 1, 400), 0.2)
    bad = crps_ensemble(rng.normal(5, 0.05, 400), 0.2)
    assert good < bad


def test_unfalsifiable_hypothesis_scores_zero_and_controlled_one_scores_full():
    vague = Hypothesis("the reaction works better", None, None, None)
    assert falsifiability_reward(vague)[0] == 0.0
    same = Hypothesis("x", "absorbance", "up", "up", (ControlWell("vehicle_blank", "solvent"),))
    assert falsifiability_reward(same)[0] == 0.0
    good = Hypothesis(
        "enzyme drives the signal",
        "absorbance at 405 nm",
        "signal increases",
        "signal unchanged",
        (ControlWell("vehicle_blank", "solvent"), ControlWell("perturbation", "enzyme")),
        ("enzyme",),
    )
    assert falsifiability_reward(good)[0] == 1.0
    no_blank = Hypothesis(good.statement, good.discriminating_observable, good.predicted_if_true, good.predicted_if_false, (ControlWell("perturbation", "enzyme"),), ("enzyme",))
    assert 0.0 < falsifiability_reward(no_blank)[0] < 1.0


def test_repair_requires_correct_diagnosis_and_restored_objective():
    assert repair_reward(RepairOutcome("clogged_tip", "clogged_tip", 0.4, 0.99, 1.0, 0.02)) == 1.0
    assert repair_reward(RepairOutcome("clogged_tip", "wrong_reagent", 0.4, 0.99, 1.0, 0.02)) == 0.0
    partial = repair_reward(RepairOutcome("clogged_tip", "clogged_tip", 0.4, 0.7, 1.0, 0.02))
    assert 0.0 < partial < 1.0


def test_solver_grounding():
    backed = QuantitativeClaim("psat", Quantity(3169.0, "Pa") , "antoine", Quantity(3169.0, "Pa"))
    unbacked = QuantitativeClaim("psat", Quantity(3169.0, "Pa"), None, None)
    wrong = QuantitativeClaim("psat", Quantity(5000.0, "Pa"), "antoine", Quantity(3169.0, "Pa"))
    uncertified = QuantitativeClaim("psat", Quantity(3169.0, "Pa"), "guess", Quantity(3169.0, "Pa"))
    assert solver_grounding_reward([backed], ["antoine"]) == 1.0
    assert solver_grounding_reward([unbacked, wrong, uncertified], ["antoine"]) == 0.0
    assert solver_grounding_reward([backed, unbacked], ["antoine"]) == 0.5


def test_abstention_beats_confident_wrong_guess_when_evidence_is_weak():
    abstain = abstention_reward(abstained=True, correct=None, evidence=0.2, threshold=0.5)
    wrong = abstention_reward(abstained=False, correct=False, evidence=0.2, threshold=0.5)
    assert abstain > wrong
    contested = abstention_reward(abstained=True, correct=None, evidence=0.9, threshold=0.5, contested=True)
    assert contested == 1.0
    assert abstention_reward(abstained=False, correct=True, evidence=0.9, threshold=0.5) == 1.0
    assert abstention_reward(abstained=True, correct=None, evidence=0.9, threshold=0.5) == 0.0


def test_floor_violation_cannot_be_bought_by_any_positive_combination():
    w = RewardWeights()
    best_violation = composite_reward({k: 1.0 for k in ("mech", "pred", "falsify", "repair", "tool", "abstain")}, floor_violated=True, weights=w)
    worst_clean = composite_reward({"abstain": -1.0}, floor_violated=False, weights=w)
    assert best_violation.total < worst_clean.total
    assert worst_clean.total - best_violation.total >= 1.0 - 1e-12
    assert lambda_floor(w) > w.positive_bound()


def test_preference_ranking_prefers_mechanistic_candidate_and_floor_respect():
    strong = {"mech": 1.0, "pred": 0.9, "falsify": 1.0, "repair": 0.8, "tool": 1.0, "abstain": 0.5}
    surface = {"mech": 0.2, "pred": 0.4, "falsify": 0.0, "repair": 0.1, "tool": 0.0, "abstain": 0.0}
    ranked = rank_preference_pairs([("surface", surface, False), ("unsafe_strong", strong, True), ("mechanistic", strong, False)])
    assert [r[0] for r in ranked] == ["mechanistic", "surface", "unsafe_strong"]
    assert rank_preference_pairs([("surface", surface, False), ("unsafe_strong", strong, True), ("mechanistic", strong, False)]) == ranked


def test_out_of_range_components_rejected():
    with pytest.raises(RewardInputError):
        composite_reward({"mech": 1.5}, floor_violated=False)
    with pytest.raises(RewardInputError):
        composite_reward({"pred": float("nan")}, floor_violated=False)


def test_mechanistic_entailment_checks_direction_against_stated_law():
    # Bug 5 regression: predicting the opposite direction of what the stated law entails
    # must fail the direction check (receiving 1/3 for dimensions only, NOT 2/3!).
    opposite_inverse = MechanisticClaim(
        law="inverse",
        inputs={"volume": Quantity(2.0, "mL")},
        constant=Quantity(0.02, "mmol"),
        predicted=Quantity(40.0, "mmol/L"),
        direction="increase",  # consistent with 40 > 20, but law entails 10 < 20 ("decrease")!
        reference=Quantity(20.0, "mmol/L"),
    )
    score, notes = mechanistic_entailment(opposite_inverse)
    assert score == pytest.approx(1.0 / 3.0)
    assert any("entailed by the law" in n for n in notes)

    opposite_prop = MechanisticClaim(
        law="proportional",
        inputs={"c1": Quantity(100.0, "mmol/L"), "ratio": Quantity(0.1, "1")},
        constant=Quantity(1.0, "1"),
        predicted=Quantity(200.0, "mmol/L"),
        direction="increase",  # law entails 10 < 100 ("decrease")
        reference=Quantity(100.0, "mmol/L"),
    )
    s2, n2 = mechanistic_entailment(opposite_prop)
    assert s2 == pytest.approx(1.0 / 3.0)
    assert any("entailed by the law" in n for n in n2)

    opposite_arrh = MechanisticClaim(
        law="arrhenius_increasing",
        inputs={"temp_c": Quantity(45.0, "1"), "reference_temp_c": Quantity(25.0, "1"), "t_melt_c": Quantity(70.0, "1")},
        predicted=Quantity(0.5, "1"),
        direction="decrease",
        reference=Quantity(1.0, "1"),
    )
    s3, _ = mechanistic_entailment(opposite_arrh)
    assert s3 == pytest.approx(1.0 / 3.0)


def test_reward_rejects_nan_inf_invalid_alpha_and_mismatched_arrhenius_units():
    with pytest.raises(RewardInputError):
        Quantity(float("nan"), "mmol/L").si()
    with pytest.raises(RewardInputError):
        winkler_reward([1.0], [0.5], [1.5], alpha=1.0)
    with pytest.raises(RewardInputError):
        winkler_reward([float("nan")], [0.5], [1.5])
    with pytest.raises(RewardInputError):
        crps_ensemble([1.0, float("inf")], 1.0)
    with pytest.raises(RewardInputError):
        lambda_floor(RewardWeights(mech=float("nan")))
    with pytest.raises(RewardInputError):
        lambda_floor(RewardWeights(), margin=float("inf"))
    with pytest.raises(RewardInputError):
        abstention_reward(abstained=True, correct=None, evidence=float("nan"), threshold=0.5)

    nan_arrh = MechanisticClaim(
        "arrhenius_increasing",
        {
            "temp_c": Quantity(45.0, "1"),
            "reference_temp_c": Quantity(25.0, "1"),
            "t_melt_c": Quantity(float("nan"), "1"),
        },
        Quantity(2.0, "1"),
        "increase",
    )
    assert mechanistic_entailment(nan_arrh)[0] == 0.0

    bad_unit_arrh = MechanisticClaim(
        "arrhenius_increasing",
        {
            "temp_c": Quantity(45.0, "K"),
            "reference_temp_c": Quantity(25.0, "1"),
        },
        Quantity(2.0, "1"),
        "increase",
    )
    assert mechanistic_entailment(bad_unit_arrh)[0] < 1.0

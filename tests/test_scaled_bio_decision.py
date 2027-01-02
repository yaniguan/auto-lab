"""Unit and scientific-integrity tests for scaled_bio_decision (339-protocol counterfactual study)."""

from __future__ import annotations

import numpy as np
import pytest

from autolab.world_model import scaled_bio_decision as sbd
from autolab.world_model.scaled_bio_decision import (
    ScaledBioDecisionSpec,
    build_339_protocol_counterfactual_bundle,
    compute_evoi_acquisition_score,
    extract_protoir_fuzzy_features,
    is_ambiguous_hole_text,
    run_scaled_bio_decision_benchmark,
    run_scaled_bio_decision_seed,
)


def test_339_protocol_bundle_zero_overlap_and_oracle_label() -> None:
    bundle = build_339_protocol_counterfactual_bundle(seed=0)
    m = bundle["manifest"]
    assert m["outcome_oracle_kind"] == "rule_and_md_calibrated_sim_oracle"
    assert m["n_protocols"] == 339
    assert m["zero_group_overlap_verified"] is True
    assert m["n_transitions"] == m["n_scenarios"] * m["n_interventions"]
    assert m["splits"]["test_broken_scenarios"] >= 40
    assert all(bundle["trap_flags"]), "All ProtoIR v1 ambiguous-hole traps must trigger fail-closed flag"
    assert all(bundle["qualified_non_trap_flags"]), (
        "Valid qualified ProtoIR v1 lexicon phrases (brieflyWash/brieflySpin/brieflyDry/brieflyVortex) "
        "must not trigger unqualified-briefly traps"
    )

    # Nonzero fuzzy features across train / calib / test when scanning corpus step 'label' fields
    nz = m["fuzzy_feature_nonzero_protocols"]
    assert nz["train"] >= 50
    assert nz["calib"] >= 20
    assert nz["test"] >= 15
    assert m["splits"]["test_vague_hole_scenarios"] > 0

    # Explicit train/calib/test protocol-ID disjointness
    spl = bundle["split_ids"]
    grps = bundle["group_ids"]
    g_tr = set(grps[spl == 0].tolist())
    g_ca = set(grps[spl == 1].tolist())
    g_te = set(grps[spl == 2].tolist())
    assert g_tr.isdisjoint(g_ca)
    assert g_tr.isdisjoint(g_te)
    assert g_ca.isdisjoint(g_te)


def test_extract_protoir_fuzzy_features_scans_label_key_and_qualified_briefly() -> None:
    proto_label_only = {
        "title": "Standard Buffer Assay",
        "steps": [
            {"op": "mix", "label": "Gently invert tube at room temperature and incubate overnight"},
            {"op": "transfer", "label": "Add a few drops of lysis buffer"},
        ],
    }
    ff = extract_protoir_fuzzy_features(proto_label_only)
    assert ff.shape == (8,)
    assert ff[0] > 0.0, "room temperature width must be extracted from step['label']"
    assert ff[1] > 0.0, "overnight duration width must be extracted from step['label']"
    assert ff[2] == 1.0, "vague hole ('a few drops') must be detected in step['label']"
    assert ff[4] == 1.0, "gentle/invert shear-fragile flag must be detected in step['label']"
    assert ff[6] == 1.0, "overnight flag must be detected in step['label']"
    assert ff[7] == 1.0, "thermal shorthand flag must be detected in step['label']"

    # Qualified ProtoIR v1 briefly phrases vs unqualified briefly
    qualified_proto = {
        "title": "Pellet Wash",
        "steps": [{"op": "wash", "label": "Wash briefly and spin briefly, then air-dry briefly"}],
    }
    ff_qual = extract_protoir_fuzzy_features(qualified_proto)
    assert ff_qual[1] > 0.0, "qualified brieflyWash/brieflySpin/brieflyDry should populate dur_width"
    assert ff_qual[3] == 0.0, "qualified briefly phrases must NOT set has_unqual_briefly"
    assert not is_ambiguous_hole_text("Wash briefly and spin briefly")
    assert is_ambiguous_hole_text("Incubate briefly at room temperature")
    assert is_ambiguous_hole_text("Heat briefly before sealing")


def test_evoi_acquisition_masks_forbidden_actions_below_negative_allowed_scores() -> None:
    # All shield-allowed actions have negative scores (as happens when 0.35 * log(probs_full) < 0);
    # multiplying by binary shield_mask would turn forbidden actions into 0.0 > allowed scores!
    flagship = np.asarray([-0.9, -2.5, -0.4, -3.1], dtype=np.float32)
    std = np.asarray([0.04, 0.08, 0.04, 0.12], dtype=np.float32)
    haz = np.asarray([0.05, 0.90, 0.02, 0.95], dtype=np.float32)
    shield = np.asarray([1, 0, 1, 0], dtype=np.int64)

    score = compute_evoi_acquisition_score(flagship, std, haz, shield)
    expected_allowed = max(
        float(flagship[0] + 0.25 * std[0] - 0.8 * haz[0]),
        float(flagship[2] + 0.25 * std[2] - 0.8 * haz[2]),
    )
    assert score < 0.0, "Forbidden actions must be masked to -1e6, never zeroed to 0.0"
    assert np.isclose(score, expected_allowed, atol=1e-6)

    # Ranking between two negative-score scenarios must preserve the higher allowed action
    flagship_worse = np.asarray([-2.2, -0.1, -2.8, -0.1], dtype=np.float32)
    score_worse = compute_evoi_acquisition_score(flagship_worse, std, haz, shield)
    assert score > score_worse


def test_wm_nofz_matches_wm_full_ensemble_size_and_standalone_policy_arm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle = build_339_protocol_counterfactual_bundle(seed=0)
    recorded_sizes: list[int] = []
    orig_cls = sbd._ScaledEnsembleWorldModel

    class _TrackingWM(orig_cls):  # type: ignore[misc,valid-type]
        def __init__(self, d_in: int, d_hidden: int, n_members: int, seed: int) -> None:
            recorded_sizes.append(n_members)
            super().__init__(d_in, d_hidden, n_members, seed)

    monkeypatch.setattr(sbd, "_ScaledEnsembleWorldModel", _TrackingWM)

    spec = ScaledBioDecisionSpec(
        ensemble_size=4,
        hidden_dim=24,
        wm_epochs=4,
        sft_epochs=6,
        dpo_epochs=4,
        gdpo_steps=4,
        gdpo_group_size=4,
        active_rounds=2,
        active_batch_size=6,
    )
    seed_res = run_scaled_bio_decision_seed(bundle, spec, seed=0)

    # First 3 WMs instantiated in run_scaled_bio_decision_seed are wm_expert, wm_nofz, wm_full
    assert len(recorded_sizes) >= 3
    assert recorded_sizes[0] == spec.ensemble_size
    assert recorded_sizes[1] == spec.ensemble_size
    assert recorded_sizes[2] == spec.ensemble_size
    assert seed_res["ensemble_sizes"]["full"] == spec.ensemble_size
    assert seed_res["ensemble_sizes"]["nofuzzy"] == spec.ensemble_size
    assert seed_res["ensemble_sizes"]["expert_only"] == spec.ensemble_size

    # Standalone SFT->DPO->GDPO linear policy arm exists alongside SFT and full conformal stack
    arms = seed_res["arms"]
    assert "wm_sft_policy" in arms
    assert "wm_sft_dpo_gdpo_policy_only" in arms
    assert "wm_sft_dpo_gdpo_conformal" in arms
    assert arms["wm_sft_dpo_gdpo_policy_only"]["abstention_rate"] == 0.0
    assert arms["wm_sft_dpo_gdpo_conformal"]["abstention_rate"] > 0.0, (
        "Flagship arm must abstain on held-out test scenarios flagged with ProtoIR v1 vague holes"
    )


def test_scaled_bio_decision_blind_hazard_and_flagship_dominance() -> None:
    fast_spec = ScaledBioDecisionSpec(
        ensemble_size=3,
        hidden_dim=32,
        wm_epochs=8,
        sft_epochs=10,
        dpo_epochs=8,
        gdpo_steps=10,
        gdpo_group_size=6,
        active_rounds=3,
        active_batch_size=8,
    )
    report = run_scaled_bio_decision_benchmark(seeds=(0,), spec=fast_spec)
    wm = report["aggregated_wm_metrics"]
    arms = report["aggregated_arms"]

    # Expert-only feasible training produces a blind hazard head on INFEASIBLE actions
    assert wm["hazard_mean_prob_on_infeasible_full"]["mean"] > wm["hazard_mean_prob_on_infeasible_expert_only"]["mean"] + 0.30
    assert wm["ambiguous_hole_abstention_recall"]["mean"] == 1.0
    assert wm["qualified_lexicon_non_trap_specificity"]["mean"] == 1.0
    assert wm["dual_null_counterfactual_snr"]["mean"] > 1.5

    # Standalone SFT->DPO->GDPO policy arm and flagship conformal arm both present
    assert "wm_sft_dpo_gdpo_policy_only" in arms
    assert arms["wm_sft_dpo_gdpo_policy_only"]["top1_feasible_repair_rate"]["mean"] > 0.70

    # Flagship SFT->DPO->GDPO + conformal + safety shield strongly beats persistence and lowers unsafe exec
    assert arms["wm_sft_dpo_gdpo_conformal"]["top1_feasible_repair_rate"]["mean"] > arms["dumb_persistence"]["top1_feasible_repair_rate"]["mean"] + 0.50
    assert arms["wm_sft_dpo_gdpo_conformal"]["catastrophic_unsafe_exec_rate"]["mean"] <= arms["uncalibrated_wm_greedy"]["catastrophic_unsafe_exec_rate"]["mean"]
    assert np.isfinite(wm["conformal_90_coverage"]["mean"])
    assert wm["conformal_90_coverage"]["mean"] >= 0.78

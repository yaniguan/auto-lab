"""Unit and scientific-integrity tests for scaled_bio_decision (339-protocol counterfactual study)."""

from __future__ import annotations

import numpy as np

from autolab.world_model.scaled_bio_decision import (
    ScaledBioDecisionSpec,
    build_339_protocol_counterfactual_bundle,
    run_scaled_bio_decision_benchmark,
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

    # Explicit train/calib/test protocol-ID disjointness
    spl = bundle["split_ids"]
    grps = bundle["group_ids"]
    g_tr = set(grps[spl == 0].tolist())
    g_ca = set(grps[spl == 1].tolist())
    g_te = set(grps[spl == 2].tolist())
    assert g_tr.isdisjoint(g_ca)
    assert g_tr.isdisjoint(g_te)
    assert g_ca.isdisjoint(g_te)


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
    assert wm["dual_null_counterfactual_snr"]["mean"] > 1.5

    # Flagship SFT->DPO->GDPO + conformal + safety shield strongly beats persistence and lowers unsafe exec
    assert arms["wm_sft_dpo_gdpo_conformal"]["top1_feasible_repair_rate"]["mean"] > arms["dumb_persistence"]["top1_feasible_repair_rate"]["mean"] + 0.50
    assert arms["wm_sft_dpo_gdpo_conformal"]["catastrophic_unsafe_exec_rate"]["mean"] <= arms["uncalibrated_wm_greedy"]["catastrophic_unsafe_exec_rate"]["mean"]
    assert np.isfinite(wm["conformal_90_coverage"]["mean"])
    assert wm["conformal_90_coverage"]["mean"] >= 0.78

"""End-to-end and unit verification suite for `autolab.world_model`:
- Immutable specs & strict Leave-Group-Out (LOAO) zero-leakage splits on real Auto-Lab trajectories
- Fit-only-on-train IQR + robust z-score scaling
- Multi-Scale Masked LabWorldJEPA (`Rank + Value`, `Batch Metatoken` inference zeroing, `step/block/protocol`)
- Anti-collapse `SIGReg` (Sliced-Wasserstein Isotropic Gaussian Matching) & `VICReg` + `erank`
- Action-Conditioned Closed-Loop Multi-Step Latent Unroll (`AC-JEPA`) vs `StaticMaskedJEPA` & baselines
- Counterfactual Virtual DOE (`Sliced-W2`) vs Inert & Random-Permutation Dual Null Controls (`SNR > 1.5`)
- `IntentToActionPlanner` (Inverse Dynamics + Latent CEM + Split-Conformal Trust Gate + Physical Safety Shield)
"""

from __future__ import annotations

import dataclasses
import json
import math

import numpy as np
import pytest

from autolab.world_model import (
    ActionConditionedJEPAWorldModel,
    ClassicalRidgeBCBaseline,
    CounterfactualPerturbationEngine,
    CounterfactualSpec,
    DumbPersistenceBaseline,
    IntentPlannerSpec,
    IntentToActionPlanner,
    LabMultiScaleJEPA,
    PhysicalSafetyShield,
    SplitConformalLatentGate,
    StaticMaskedJEPA,
    TrainOnlyRobustScaler,
    WorldModelSpec,
    WorldModelTrajectoryBundle,
    build_four_part_world_model_report,
    compute_within_sample_ranks_numpy,
    effective_rank,
    load_autolab_real_world_model_bundle,
    sigreg_loss_numpy,
    sliced_wasserstein_2,
    verify_zero_group_overlap,
    vicreg_loss_numpy,
)


@pytest.fixture(scope="module")
def loao_bundle() -> WorldModelTrajectoryBundle:
    return load_autolab_real_world_model_bundle()


@pytest.fixture(scope="module")
def trained_numpy_models(
    loao_bundle: WorldModelTrajectoryBundle,
) -> tuple[ActionConditionedJEPAWorldModel, StaticMaskedJEPA]:
    spec = WorldModelSpec(
        d_state=loao_bundle.states.shape[1],
        d_action=loao_bundle.actions_norm.shape[1],
        n_platforms=int(loao_bundle.platform_ids.max() + 2),
        d_model=64,
        n_heads=4,
        n_layers=2,
        epochs=24,
        unroll_horizon=2,
        regularizer="sigreg+vicreg",
        backend="numpy",
        seed=0,
    )
    wm = ActionConditionedJEPAWorldModel(spec)
    wm.fit_bundle(loao_bundle)

    static_jepa = StaticMaskedJEPA(spec)
    static_jepa.fit_bundle(loao_bundle)
    return wm, static_jepa


def test_immutable_specs_and_validation() -> None:
    wm_spec = WorldModelSpec()
    cf_spec = CounterfactualSpec()
    plan_spec = IntentPlannerSpec()

    with pytest.raises(dataclasses.FrozenInstanceError):
        wm_spec.epochs = 100  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        cf_spec.n_projections = 16  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        plan_spec.cem_iters = 10  # type: ignore[misc]

    with pytest.raises(ValueError, match="divisible by n_heads"):
        WorldModelSpec(d_model=65, n_heads=4)
    with pytest.raises(ValueError, match="mask_ratio"):
        WorldModelSpec(mask_ratio=1.2)
    with pytest.raises(ValueError, match="ema_tau"):
        WorldModelSpec(ema_tau=1.0)
    with pytest.raises(ValueError, match="regularizer"):
        WorldModelSpec(regularizer="none")
    with pytest.raises(ValueError, match="min_dual_null_snr"):
        CounterfactualSpec(min_dual_null_snr=0.8)
    with pytest.raises(ValueError, match="conformal_alpha"):
        IntentPlannerSpec(conformal_alpha=0.0)


def test_real_autolab_loao_bundle_and_train_only_scaler(loao_bundle: WorldModelTrajectoryBundle) -> None:
    assert loao_bundle.manifest["zero_group_overlap_verified"] is True
    assert loao_bundle.manifest["total_transitions"] >= 900
    assert set(loao_bundle.domains) == {
        "embodied_manipulation",
        "protocol_corpora",
        "sdl_chemistry_doe",
    }

    s_ids = loao_bundle.split_ids
    g_ids = loao_bundle.group_ids
    counts = verify_zero_group_overlap(g_ids, s_ids)
    assert counts["train_groups"] >= 80
    assert counts["calib_groups"] >= 20
    assert counts["test_groups"] >= 20

    # Injecting a leaked group across train & test must immediately raise ValueError
    leaked_groups = g_ids.copy()
    first_train_group = str(g_ids[np.where(s_ids == 0)[0][0]])
    first_test_idx = int(np.where(s_ids == 2)[0][0])
    leaked_groups[first_test_idx] = first_train_group
    with pytest.raises(ValueError, match="Group leakage"):
        verify_zero_group_overlap(leaked_groups, s_ids)

    # Fit-only-on-train proof: corrupting calib/test rows by +1e6 before fit leaves scaler bit-identical
    raw_clean = loao_bundle.raw_states.copy()
    raw_corrupted = loao_bundle.raw_states.copy()
    raw_corrupted[s_ids != 0] += 1.0e6

    scaler_clean = TrainOnlyRobustScaler().fit(raw_clean, s_ids)
    scaler_corrupted = TrainOnlyRobustScaler().fit(raw_corrupted, s_ids)

    np.testing.assert_array_equal(scaler_clean.clip_lo_, scaler_corrupted.clip_lo_)
    np.testing.assert_array_equal(scaler_clean.clip_hi_, scaler_corrupted.clip_hi_)
    np.testing.assert_array_equal(scaler_clean.mean_, scaler_corrupted.mean_)
    np.testing.assert_array_equal(scaler_clean.std_, scaler_corrupted.std_)
    np.testing.assert_array_equal(
        scaler_clean.transform(raw_clean[s_ids == 0]),
        scaler_corrupted.transform(raw_corrupted[s_ids == 0]),
    )

    with pytest.raises(RuntimeError, match="immutable once fitted"):
        scaler_clean.fit(raw_clean, s_ids)


def test_rank_value_batch_metatoken_zeroing_multiscale_and_no_decoder(
    loao_bundle: WorldModelTrajectoryBundle,
) -> None:
    x_sample = np.array([[10.0, -2.0, 5.0, 0.0], [100.0, -20.0, 50.0, 0.0]], dtype=np.float32)
    ranks = compute_within_sample_ranks_numpy(x_sample)
    # Monotonic positive rescaling preserves exact ordinal ranks
    np.testing.assert_array_equal(ranks[0], ranks[1])
    np.testing.assert_array_equal(ranks[0], np.array([3, 0, 2, 1]))

    spec = WorldModelSpec(d_state=24, n_platforms=12, d_model=32, n_heads=4, n_layers=2, backend="numpy", seed=7)
    jepa = LabMultiScaleJEPA(spec)

    # Ensure strictly non-generative JEPA (no raw high-entropy state decoder attribute)
    assert not hasattr(jepa, "raw_decoder")

    te_states = loao_bundle.states[loao_bundle.split_ids == 2][:16]
    p_zero = np.zeros((len(te_states),), dtype=np.int64)
    p_alt = np.full((len(te_states),), 7, dtype=np.int64)

    # During training mode (`inference_zero_metatoken=False`), platform metatokens modulate embeddings
    z_train_p0 = jepa.encode(te_states, platform_ids=p_zero, inference_zero_metatoken=False)
    z_train_p7 = jepa.encode(te_states, platform_ids=p_alt, inference_zero_metatoken=False)
    assert float(np.max(np.abs(z_train_p0 - z_train_p7))) > 1.0e-4

    # At inference (`inference_zero_metatoken=True`), platform metatoken is strictly ZEROED (bit-exact!)
    z_inf_p0 = jepa.encode(te_states, platform_ids=p_zero, inference_zero_metatoken=True)
    z_inf_p7 = jepa.encode(te_states, platform_ids=p_alt, inference_zero_metatoken=True)
    z_inf_none = jepa.encode(te_states, platform_ids=None, inference_zero_metatoken=True)
    assert float(np.max(np.abs(z_inf_p0 - z_inf_p7))) == 0.0
    assert float(np.max(np.abs(z_inf_p0 - z_inf_none))) == 0.0

    ms = jepa.encode_multiscale(te_states, platform_ids=p_alt, inference_zero_metatoken=True)
    for scale_key in ("step", "block", "protocol", "raw", "fused"):
        assert scale_key in ms
        assert ms[scale_key].shape == (16, 32)
    norms = np.linalg.norm(ms["fused"], axis=-1)
    np.testing.assert_allclose(norms, np.ones_like(norms), atol=1.0e-5)


def test_vicreg_and_sigreg_anti_collapse_and_effective_rank(
    loao_bundle: WorldModelTrajectoryBundle,
    trained_numpy_models: tuple[ActionConditionedJEPAWorldModel, StaticMaskedJEPA],
) -> None:
    rng = np.random.default_rng(42)
    z_collapsed = np.repeat(rng.standard_normal((1, 32)).astype(np.float32) * 0.01, 128, axis=0)
    z_isotropic = rng.standard_normal((128, 32)).astype(np.float32)

    assert vicreg_loss_numpy(z_collapsed) > vicreg_loss_numpy(z_isotropic) + 0.5
    assert sigreg_loss_numpy(z_collapsed) > sigreg_loss_numpy(z_isotropic) + 0.3
    assert effective_rank(z_collapsed) == pytest.approx(1.0, abs=1.0e-3)
    assert effective_rank(z_isotropic) > 20.0

    wm, _ = trained_numpy_models
    te = loao_bundle.split_ids == 2
    z_te = wm.encode(loao_bundle.states[te], loao_bundle.platform_ids[te], inference_zero_metatoken=True)
    assert effective_rank(z_te) >= 12.0


def test_loao_probe_and_closed_loop_rollout_vs_baselines_and_static_jepa(
    loao_bundle: WorldModelTrajectoryBundle,
    trained_numpy_models: tuple[ActionConditionedJEPAWorldModel, StaticMaskedJEPA],
) -> None:
    wm, static_jepa = trained_numpy_models

    dumb_metrics = DumbPersistenceBaseline().fit_bundle(loao_bundle).evaluate(loao_bundle, rollout_horizon=3)
    classical_metrics = ClassicalRidgeBCBaseline().fit_bundle(loao_bundle).evaluate(loao_bundle, rollout_horizon=3)
    wm_metrics = wm.evaluate_representation_and_rollout(loao_bundle, rollout_horizon=3)
    static_metrics = static_jepa.evaluate_representation_and_rollout(loao_bundle, rollout_horizon=3)

    # 1. Frozen-backbone JEPA probe strictly beats Dumb baseline on held-out LOAO groups
    assert wm_metrics["probe_global_r2"] > dumb_metrics["probe_global_r2"] + 0.45
    assert wm_metrics["probe_global_mae"] < dumb_metrics["probe_global_mae"]
    assert wm_metrics["probe_macro_domain_r2"] > 0.35
    assert classical_metrics["probe_global_r2"] > dumb_metrics["probe_global_r2"]

    # 2. Action-Conditioned closed-loop JEPA dynamics strictly outperform Static Masked JEPA
    assert wm_metrics["rollout_1step_cosine"] > static_metrics["rollout_1step_cosine"] + 0.10
    assert wm_metrics["rollout_top5_recall"] > static_metrics["rollout_top5_recall"] + 0.10
    assert wm_metrics["rollout_3step_cosine"] > static_metrics["rollout_3step_cosine"] + 0.10

    # 3. Verify explicit closed-loop H-step L2 sphere manifold invariant at every unrolled horizon step
    te = loao_bundle.split_ids == 2
    z0 = wm.encode(loao_bundle.states[te][:10], inference_zero_metatoken=True)
    a_seq = np.repeat(loao_bundle.actions_norm[te][:10, None, :], 4, axis=1)
    t_seq = np.repeat(loao_bundle.action_types[te][:10, None], 4, axis=1)
    z_traj, unc_traj = wm.unroll_closed_loop(z0, a_seq, t_seq)
    assert z_traj.shape == (10, 4, wm.spec.d_model)
    assert unc_traj.shape == (10, 4)
    np.testing.assert_allclose(np.linalg.norm(z_traj, axis=-1), np.ones((10, 4)), atol=1.0e-5)
    assert np.all(unc_traj > 0.0)


def test_counterfactual_sliced_w2_dual_null_controls_and_knockouts(
    loao_bundle: WorldModelTrajectoryBundle,
    trained_numpy_models: tuple[ActionConditionedJEPAWorldModel, StaticMaskedJEPA],
) -> None:
    wm, _ = trained_numpy_models
    cf_spec = CounterfactualSpec(min_dual_null_snr=1.5, seed=0)
    engine = CounterfactualPerturbationEngine(wm, cf_spec)

    cf_res = engine.evaluate_bundle_test_split(loao_bundle)
    assert cf_res.w2_active > cf_res.w2_inert_null
    assert cf_res.w2_active > cf_res.w2_random_perm_null
    assert cf_res.snr_vs_inert > 1.5
    assert cf_res.snr_vs_random_perm > 1.5
    assert cf_res.dual_null_snr > 1.5
    assert cf_res.passes_dual_null_gate is True

    te = loao_bundle.split_ids == 2
    knockouts = engine.rank_component_knockouts(
        loao_bundle.states[te], platform_ids=loao_bundle.platform_ids[te]
    )
    assert len(knockouts) == 4
    assert knockouts[0].w2_shift >= knockouts[-1].w2_shift
    assert knockouts[0].dual_null_snr > 1.5

    # Virtual DOE candidate screening from single held-out state
    cand_acts = loao_bundle.actions_norm[te][:8]
    cand_types = loao_bundle.action_types[te][:8]
    ranked_doe = engine.rank_virtual_doe_candidates(
        state_t=loao_bundle.states[te][0],
        goal_state=loao_bundle.goal_states[te][0],
        candidate_actions_norm=cand_acts,
        candidate_action_types=cand_types,
        conformal_radius=1.0,
    )
    assert len(ranked_doe) == 8
    assert ranked_doe[0]["goal_latent_cosine"] >= ranked_doe[-1]["goal_latent_cosine"]

    # Unequal sample size support in sliced_wasserstein_2
    w2_unequal = sliced_wasserstein_2(
        np.zeros((15, 16), dtype=np.float32),
        np.ones((27, 16), dtype=np.float32),
        n_projections=32,
        seed=0,
    )
    assert w2_unequal > 0.5


def test_intent_to_action_cem_conformal_and_physical_safety_shield(
    loao_bundle: WorldModelTrajectoryBundle,
    trained_numpy_models: tuple[ActionConditionedJEPAWorldModel, StaticMaskedJEPA],
) -> None:
    wm, _ = trained_numpy_models
    plan_spec = IntentPlannerSpec(
        cem_candidates=64,
        cem_iters=3,
        conformal_alpha=0.10,
        use_safety_shield=True,
        seed=0,
    )

    # 1. Verify PhysicalSafetyShield detects and safely projects all 4 wet-lab hazard classes
    shield = PhysicalSafetyShield(plan_spec)
    hazardous_raw = np.zeros((4, 12), dtype=np.float32)
    hazardous_types = np.array([0, 2, 1, 5], dtype=np.int64)
    hazardous_raw[0, 1] = float(math.log1p(4500.0))        # > 2500 uL well overflow
    hazardous_raw[1, 2] = float((95.0 + 80.0) / 200.0)     # 95 C unsealed boil
    hazardous_raw[2, 4] = float(math.log1p(1600.0))        # 1600 s^-1 excessive shear
    hazardous_raw[3, 1:7] = 0.85                           # sum = 5.10 > 2.60 SE(3) slosh spill

    pre_masks = shield.inspect_raw(hazardous_raw, hazardous_types)
    assert bool(pre_masks["deck_volume_overflow"][0]) is True
    assert bool(pre_masks["unsealed_thermal_hazard"][1]) is True
    assert bool(pre_masks["excessive_hydrodynamic_shear"][2]) is True
    assert bool(pre_masks["se3_pendulum_slosh_spill"][3]) is True
    assert shield.violation_rate_raw(hazardous_raw, hazardous_types) == 1.0

    projected_raw = shield.project_raw_to_safe_envelope(hazardous_raw, hazardous_types)
    assert shield.violation_rate_raw(projected_raw, hazardous_types) == 0.0

    # 2. Calibrate Split-Conformal Latent Trust Gate strictly on held-out calib split
    gate = SplitConformalLatentGate(alpha=plan_spec.conformal_alpha).calibrate_from_bundle(wm, loao_bundle)
    assert gate.is_calibrated is True
    assert (gate.uncertainty_q_hat_ or 0.0) > 0.0
    assert (gate.residual_q_hat_ or 0.0) > 0.0

    # 3. Evaluate IntentToActionPlanner on held-out LOAO test split (nominal & boundary-stress intents)
    planner = IntentToActionPlanner(wm, loao_bundle.action_scaler, gate, plan_spec)
    plan_eval = planner.evaluate_on_bundle(loao_bundle, stress_multiplier=2.5)

    assert plan_eval["conformal_calibration"]["empirical_coverage"] >= 0.80
    assert plan_eval["cem_shielded_goal_latent_cosine"] >= plan_eval["policy_only_goal_latent_cosine"] - 1.0e-3
    assert plan_eval["shielded_nominal_safety_violation_rate"] == 0.0
    assert plan_eval["shielded_stress_safety_violation_rate"] == 0.0

    # 4. Assemble and validate JSON-serializable 4-part evaluation report
    rep_dyn = wm.evaluate_representation_and_rollout(loao_bundle, rollout_horizon=3)
    cf_res = CounterfactualPerturbationEngine(wm).evaluate_bundle_test_split(loao_bundle)
    dumb_m = DumbPersistenceBaseline().fit_bundle(loao_bundle).evaluate(loao_bundle)
    cls_m = ClassicalRidgeBCBaseline().fit_bundle(loao_bundle).evaluate(loao_bundle)

    report = build_four_part_world_model_report(
        world_model_spec=wm.spec,
        counterfactual_spec=CounterfactualSpec(),
        planner_spec=plan_spec,
        bundle_manifest=loao_bundle.manifest,
        representation_metrics={
            "probe_global_mae": rep_dyn["probe_global_mae"],
            "probe_global_r2": rep_dyn["probe_global_r2"],
            "probe_macro_domain_r2": rep_dyn["probe_macro_domain_r2"],
            "erank": rep_dyn["erank"],
        },
        dynamics_metrics={
            "rollout_1step_cosine": rep_dyn["rollout_1step_cosine"],
            "rollout_top5_recall": rep_dyn["rollout_top5_recall"],
            "rollout_3step_cosine": rep_dyn["rollout_3step_cosine"],
        },
        counterfactual_metrics=cf_res.to_dict(),
        planner_metrics=plan_eval,
        baseline_metrics={
            "dumb_persistence": dumb_m,
            "classical_ridge_bc": cls_m,
        },
    )
    serialized = json.dumps(report)
    parsed = json.loads(serialized)
    assert parsed["honesty_audit"]["zero_group_overlap_verified"] is True
    assert parsed["part4_intent_to_action_conformal_and_safety_shield"]["shielded_stress_safety_violation_rate"] == 0.0


def test_pytorch_backend_end_to_end_loao_parity(loao_bundle: WorldModelTrajectoryBundle) -> None:
    pytest.importorskip("torch")
    spec = WorldModelSpec(
        d_state=loao_bundle.states.shape[1],
        d_action=loao_bundle.actions_norm.shape[1],
        n_platforms=int(loao_bundle.platform_ids.max() + 2),
        d_model=64,
        n_heads=4,
        n_layers=2,
        epochs=20,
        unroll_horizon=2,
        regularizer="sigreg+vicreg",
        backend="torch",
        seed=0,
    )
    wm = ActionConditionedJEPAWorldModel(spec)
    assert wm.backend_name == "torch"
    wm.fit_bundle(loao_bundle)

    static_jepa = StaticMaskedJEPA(spec)
    static_jepa.fit_bundle(loao_bundle)

    te = loao_bundle.split_ids == 2
    z_p0 = wm.encode(loao_bundle.states[te][:12], np.zeros((12,), dtype=np.int64), inference_zero_metatoken=True)
    z_p8 = wm.encode(loao_bundle.states[te][:12], np.full((12,), 8, dtype=np.int64), inference_zero_metatoken=True)
    assert float(np.max(np.abs(z_p0 - z_p8))) == 0.0

    wm_m = wm.evaluate_representation_and_rollout(loao_bundle, rollout_horizon=3)
    st_m = static_jepa.evaluate_representation_and_rollout(loao_bundle, rollout_horizon=3)
    assert wm_m["erank"] >= 12.0
    assert wm_m["probe_global_r2"] > 0.35
    assert wm_m["rollout_1step_cosine"] > st_m["rollout_1step_cosine"] + 0.10
    assert wm_m["rollout_3step_cosine"] > st_m["rollout_3step_cosine"] + 0.10

    cf_res = CounterfactualPerturbationEngine(wm).evaluate_bundle_test_split(loao_bundle)
    assert cf_res.dual_null_snr > 1.5

    gate = SplitConformalLatentGate(alpha=0.10).calibrate_from_bundle(wm, loao_bundle)
    planner = IntentToActionPlanner(wm, loao_bundle.action_scaler, gate)
    plan_eval = planner.evaluate_on_bundle(loao_bundle)
    assert plan_eval["shielded_nominal_safety_violation_rate"] == 0.0
    assert plan_eval["shielded_stress_safety_violation_rate"] == 0.0


def test_sim2real_bridge_protocol_rollout() -> None:
    from autolab.virtual_world import load_all_autolab_protocols
    from autolab.world_model import (
        build_studio_world_model_calibration,
        encode_protocol_steps_to_wm_arrays,
        evaluate_protocol_sim2real_rollout,
    )

    proto = load_all_autolab_protocols()[0]
    states, actions, action_types = encode_protocol_steps_to_wm_arrays(proto.steps, plate_format=proto.plate_format)
    assert states.shape == (len(proto.steps), 24)
    assert actions.shape == (len(proto.steps), 12)
    assert action_types.shape == (len(proto.steps),)

    summary = evaluate_protocol_sim2real_rollout(proto, domain_gap_scale=1.2)
    assert summary.n_steps == len(proto.steps)
    assert summary.mean_conformal_radius > 0.0
    for lo, real_v, hi in zip(
        summary.real_conformal_lo_trace,
        summary.real_conversion_trace,
        summary.real_conformal_hi_trace,
        strict=True,
    ):
        assert 0.0 <= lo <= real_v <= hi <= 1.0

    cal = build_studio_world_model_calibration()
    assert cal["conformal_alpha"] == 0.10
    assert cal["conformal_z_multiplier"] > 1.0

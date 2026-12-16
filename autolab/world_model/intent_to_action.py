"""Intent-to-Action Planner: Amortized Inverse-Dynamics Policy warm-starting Latent CEM MPC
Shooting, filtered by a Split-Conformal Latent Trust Radius and a Lean-aligned Physical Safety Shield.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from autolab.world_model.jepa import ActionConditionedJEPAWorldModel
from autolab.world_model.spec import (
    IntentPlannerSpec,
    TrainOnlyRobustScaler,
    WorldModelTrajectoryBundle,
)


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return (exps / (np.sum(exps, axis=-1, keepdims=True) + 1.0e-12)).astype(np.float32)


class PhysicalSafetyShield:
    """Lean/FuzzyLabIR-aligned physical safety shield operating on unnormalized physical action units.

    Enforces four wet-lab and robotic hardware invariants:
    1. `deck_volume_overflow`: transfer volume > `max_well_vol_ul` (default 2500 uL).
    2. `unsealed_thermal_hazard`: temperature >= `max_unsealed_temp_c` (default 80 C) without seal interlock.
    3. `excessive_hydrodynamic_shear`: agitation/mix shear rate > `max_shear_rate_s_inv` (default 850 s^-1).
    4. `se3_pendulum_slosh_spill`: open-vessel SE(3) manipulation L1 acceleration > `max_se3_accel_l1`.
    """

    def __init__(self, spec: IntentPlannerSpec | None = None) -> None:
        self.spec = spec if spec is not None else IntentPlannerSpec()
        self.max_vol_log1p = float(math.log1p(self.spec.max_well_vol_ul))
        self.max_unsealed_temp_norm = float((self.spec.max_unsealed_temp_c + 80.0) / 200.0)
        self.max_shear_log1p = float(math.log1p(self.spec.max_shear_rate_s_inv))
        self.max_se3_l1 = float(self.spec.max_se3_accel_l1)

    def inspect_raw(self, raw_act_vec: np.ndarray, act_type: np.ndarray) -> dict[str, np.ndarray]:
        raw = np.asarray(raw_act_vec, dtype=np.float32)
        atype = np.asarray(act_type, dtype=np.int64).reshape(-1)
        if raw.ndim != 2 or len(raw) != len(atype) or raw.shape[1] < 7:
            raise ValueError("raw_act_vec must be (N, >=7) matching act_type (N,)")

        vol_overflow = (atype == 0) & (raw[:, 1] > self.max_vol_log1p)
        unsealed_thermal = (raw[:, 2] > self.max_unsealed_temp_norm) & (atype != 4)
        shear_excess = (atype == 1) & (raw[:, 4] > self.max_shear_log1p)
        slosh_excess = (atype == 5) & (np.sum(np.abs(raw[:, 1:7]), axis=-1) > self.max_se3_l1)
        any_viol = vol_overflow | unsealed_thermal | shear_excess | slosh_excess

        return {
            "deck_volume_overflow": vol_overflow,
            "unsealed_thermal_hazard": unsealed_thermal,
            "excessive_hydrodynamic_shear": shear_excess,
            "se3_pendulum_slosh_spill": slosh_excess,
            "any_violation": any_viol,
        }

    def violation_rate_raw(self, raw_act_vec: np.ndarray, act_type: np.ndarray) -> float:
        masks = self.inspect_raw(raw_act_vec, act_type)
        return float(np.mean(masks["any_violation"].astype(np.float32)))

    def project_raw_to_safe_envelope(
        self,
        raw_act_vec: np.ndarray,
        act_type: np.ndarray,
    ) -> np.ndarray:
        """Deterministically project violating physical action vectors strictly inside the safe polytope."""
        safe_raw = np.asarray(raw_act_vec, dtype=np.float32).copy()
        atype = np.asarray(act_type, dtype=np.int64).reshape(-1)
        masks = self.inspect_raw(safe_raw, atype)

        m_vol = masks["deck_volume_overflow"]
        if np.any(m_vol):
            safe_raw[m_vol, 1] = np.minimum(safe_raw[m_vol, 1], self.max_vol_log1p - 0.05)

        m_tmp = masks["unsealed_thermal_hazard"]
        if np.any(m_tmp):
            safe_raw[m_tmp, 2] = np.minimum(safe_raw[m_tmp, 2], self.max_unsealed_temp_norm - 0.015)

        m_shr = masks["excessive_hydrodynamic_shear"]
        if np.any(m_shr):
            safe_raw[m_shr, 4] = np.minimum(safe_raw[m_shr, 4], self.max_shear_log1p - 0.08)

        m_slosh = masks["se3_pendulum_slosh_spill"]
        if np.any(m_slosh):
            l1_cur = np.sum(np.abs(safe_raw[m_slosh, 1:7]), axis=-1, keepdims=True) + 1.0e-8
            scale = (0.95 * self.max_se3_l1) / l1_cur
            safe_raw[m_slosh, 1:7] = safe_raw[m_slosh, 1:7] * np.minimum(1.0, scale)

        return safe_raw


class SplitConformalLatentGate:
    """Split-conformal calibration of latent uncertainty & normalized prediction residual balls."""

    def __init__(self, alpha: float = 0.10) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        self.alpha = float(alpha)
        self.n_calib_: int = 0
        self.uncertainty_q_hat_: float | None = None
        self.residual_q_hat_: float | None = None

    @property
    def is_calibrated(self) -> bool:
        return self.uncertainty_q_hat_ is not None and self.residual_q_hat_ is not None

    @staticmethod
    def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
        s_sorted = np.sort(np.asarray(scores, dtype=np.float64).reshape(-1))
        n = len(s_sorted)
        rank = min(n - 1, max(0, int(math.ceil((n + 1) * (1.0 - alpha))) - 1))
        return float(s_sorted[rank])

    def calibrate(
        self,
        world_model: ActionConditionedJEPAWorldModel,
        states_calib: np.ndarray,
        actions_norm_calib: np.ndarray,
        action_types_calib: np.ndarray,
        next_states_calib: np.ndarray,
        platform_ids_calib: np.ndarray | None = None,
    ) -> SplitConformalLatentGate:
        if len(states_calib) < 4:
            raise ValueError("Calibration split must contain at least 4 transitions")
        z_cal = world_model.encode(
            states_calib, platform_ids=platform_ids_calib, inference_zero_metatoken=True
        )
        z_next_cal = world_model.encode(
            next_states_calib, platform_ids=platform_ids_calib, inference_zero_metatoken=True
        )
        z_pred_cal, unc_cal = world_model.predict_next_latent(z_cal, actions_norm_calib, action_types_calib)

        l2_err = np.linalg.norm(z_pred_cal - z_next_cal, axis=-1)
        norm_scores = l2_err / np.maximum(unc_cal, 1.0e-4)

        self.n_calib_ = int(len(states_calib))
        self.uncertainty_q_hat_ = self._conformal_quantile(unc_cal, self.alpha)
        self.residual_q_hat_ = self._conformal_quantile(norm_scores, self.alpha)
        return self

    def calibrate_from_bundle(
        self,
        world_model: ActionConditionedJEPAWorldModel,
        bundle: WorldModelTrajectoryBundle,
        calib_split_id: int = 1,
    ) -> SplitConformalLatentGate:
        ca = bundle.split_ids == calib_split_id
        return self.calibrate(
            world_model=world_model,
            states_calib=bundle.states[ca],
            actions_norm_calib=bundle.actions_norm[ca],
            action_types_calib=bundle.action_types[ca],
            next_states_calib=bundle.next_states[ca],
            platform_ids_calib=bundle.platform_ids[ca],
        )

    def evaluate_coverage(
        self,
        z_pred: np.ndarray,
        z_true: np.ndarray,
        pred_unc: np.ndarray,
    ) -> dict[str, float]:
        if not self.is_calibrated or self.uncertainty_q_hat_ is None or self.residual_q_hat_ is None:
            raise RuntimeError("SplitConformalLatentGate must be calibrated first")
        l2_err = np.linalg.norm(np.asarray(z_pred) - np.asarray(z_true), axis=-1)
        radii = self.residual_q_hat_ * np.maximum(np.asarray(pred_unc), 1.0e-4)
        covered = l2_err <= radii
        in_unc_gate = np.asarray(pred_unc) <= self.uncertainty_q_hat_
        return {
            "target_coverage": 1.0 - self.alpha,
            "empirical_coverage": float(np.mean(covered.astype(np.float32))),
            "uncertainty_q_hat": float(self.uncertainty_q_hat_),
            "residual_q_hat": float(self.residual_q_hat_),
            "within_uncertainty_gate_rate": float(np.mean(in_unc_gate.astype(np.float32))),
        }


@dataclass(frozen=True)
class IntentPlanResult:
    action_types: np.ndarray
    action_vecs_norm: np.ndarray
    action_vecs_raw: np.ndarray
    predicted_next_latents: np.ndarray
    predicted_uncertainties: np.ndarray
    goal_latent_cosines: np.ndarray
    within_conformal_trust: np.ndarray
    safety_violation_rate: float
    rule_violation_counts: dict[str, int]

    def summary_dict(self) -> dict[str, Any]:
        return {
            "n_planned": int(len(self.action_types)),
            "mean_goal_latent_cosine": float(np.mean(self.goal_latent_cosines)),
            "mean_predicted_uncertainty": float(np.mean(self.predicted_uncertainties)),
            "conformal_trust_pass_rate": float(np.mean(self.within_conformal_trust.astype(np.float32))),
            "safety_violation_rate": float(self.safety_violation_rate),
            "rule_violation_counts": dict(self.rule_violation_counts),
        }


class IntentToActionPlanner:
    """Amortized Inverse-Dynamics Policy + Latent CEM MPC Shooting + Split-Conformal & Safety Shield."""

    def __init__(
        self,
        world_model: ActionConditionedJEPAWorldModel,
        action_scaler: TrainOnlyRobustScaler,
        conformal_gate: SplitConformalLatentGate,
        spec: IntentPlannerSpec | None = None,
    ) -> None:
        if not action_scaler.is_fitted:
            raise ValueError("action_scaler must be fitted on train split")
        if not conformal_gate.is_calibrated:
            raise ValueError("conformal_gate must be calibrated on calib split")
        self.world_model = world_model
        self.action_scaler = action_scaler
        self.conformal_gate = conformal_gate
        self.spec = spec if spec is not None else IntentPlannerSpec()
        self.safety_shield = PhysicalSafetyShield(self.spec)

    def plan_from_latents(
        self,
        z_t: np.ndarray,
        z_goal: np.ndarray,
        *,
        use_cem: bool = True,
        use_shield: bool | None = None,
    ) -> IntentPlanResult:
        zt = np.asarray(z_t, dtype=np.float32)
        zg = np.asarray(z_goal, dtype=np.float32)
        if zt.ndim != 2 or zt.shape != zg.shape:
            raise ValueError("z_t and z_goal must have matching 2D shapes (B, D)")

        shield_active = self.spec.use_safety_shield if use_shield is None else bool(use_shield)
        b = len(zt)
        d_act = self.world_model.spec.d_action
        n_types = self.world_model.spec.n_action_types
        q_unc = float(self.conformal_gate.uncertainty_q_hat_ or 1.0)

        logits_0, mu_0 = self.world_model.propose_action_from_intent(zt, zg)
        base_type = np.argmax(logits_0, axis=-1).astype(np.int64)
        probs = _softmax_np(logits_0)

        if not use_cem:
            best_type = base_type
            best_act = mu_0.copy()
        else:
            rng = np.random.default_rng(self.spec.seed)
            K = self.spec.cem_candidates
            H = self.spec.planning_horizon
            n_elite = max(2, int(K * self.spec.cem_elite_frac))

            mu_seq = np.repeat(mu_0[:, None, :], H, axis=1)  # (B, H, A)
            std_seq = np.full_like(mu_seq, self.spec.init_action_std)
            best_act = mu_0.copy()
            best_type = base_type.copy()

            for _ in range(self.spec.cem_iters):
                eps = rng.standard_normal((b, K, H, d_act)).astype(np.float32)
                cand_seq = np.clip(mu_seq[:, None, :, :] + std_seq[:, None, :, :] * eps, -4.0, 4.0)
                cand_seq[:, 0, :, :] = mu_seq

                # Sample discrete operation types per candidate from policy categorical distribution
                cdf = np.cumsum(probs, axis=-1)  # (B, n_types)
                u_draws = rng.random((b, K, H, 1)).astype(np.float32)
                cand_types = np.clip(np.sum(u_draws > cdf[:, None, None, :], axis=-1), 0, n_types - 1).astype(
                    np.int64
                )
                cand_types[:, 0, :] = base_type[:, None]

                z_cur = np.repeat(zt[:, None, :], K, axis=1).reshape(b * K, -1)
                zg_rep = np.repeat(zg[:, None, :], K, axis=1).reshape(b * K, -1)
                unc_acc = np.zeros((b * K,), dtype=np.float32)
                shield_pen_acc = np.zeros((b * K,), dtype=np.float32)

                for h_i in range(H):
                    ca_h = cand_seq[:, :, h_i, :].reshape(b * K, d_act)
                    ct_h = cand_types[:, :, h_i].reshape(b * K)
                    z_cur, unc_h = self.world_model.predict_next_latent(z_cur, ca_h, ct_h)
                    unc_acc += unc_h / float(H)
                    if shield_active:
                        raw_h = self.action_scaler.inverse_transform(ca_h)
                        viol_h = self.safety_shield.inspect_raw(raw_h, ct_h)["any_violation"]
                        shield_pen_acc += np.where(viol_h, self.spec.shield_violation_penalty, 0.0).astype(
                            np.float32
                        )

                goal_dist = np.linalg.norm(z_cur - zg_rep, axis=-1)
                ca_0 = cand_seq[:, :, 0, :].reshape(b * K, d_act)
                mu0_rep = np.repeat(mu_0[:, None, :], K, axis=1).reshape(b * K, d_act)
                prior_pen = self.spec.prior_reg_weight * np.linalg.norm(ca_0 - mu0_rep, axis=-1)
                cost = goal_dist + self.spec.uncertainty_weight * unc_acc + prior_pen

                if shield_active:
                    ood_pen = np.where(unc_acc > q_unc, self.spec.conformal_ood_penalty, 0.0).astype(np.float32)
                    cost = cost + ood_pen + shield_pen_acc

                cost_bk = cost.reshape(b, K)
                elite_idx = np.argsort(cost_bk, axis=-1)[:, :n_elite]
                row_idx = np.arange(b)[:, None]
                elites = cand_seq[row_idx, elite_idx]  # (B, n_elite, H, A)
                mu_seq = np.mean(elites, axis=1)
                std_seq = np.std(elites, axis=1) + 1.0e-3

                top1 = elite_idx[:, 0]
                best_act = cand_seq[np.arange(b), top1, 0, :]
                best_type = cand_types[np.arange(b), top1, 0]

        raw_best = self.action_scaler.inverse_transform(best_act)
        if shield_active:
            raw_best = self.safety_shield.project_raw_to_safe_envelope(raw_best, best_type)
            best_act = ((raw_best - self.action_scaler.mean_) / self.action_scaler.std_).astype(np.float32)

        z_after, unc_after = self.world_model.predict_next_latent(zt, best_act, best_type)
        goal_cos = np.sum(z_after * zg, axis=-1).astype(np.float32)
        trusted = unc_after <= q_unc

        viol_masks = self.safety_shield.inspect_raw(raw_best, best_type)
        rule_counts = {
            k: int(np.sum(v)) for k, v in viol_masks.items() if k != "any_violation"
        }
        viol_rate = float(np.mean(viol_masks["any_violation"].astype(np.float32)))

        return IntentPlanResult(
            action_types=best_type,
            action_vecs_norm=best_act,
            action_vecs_raw=raw_best,
            predicted_next_latents=z_after,
            predicted_uncertainties=unc_after,
            goal_latent_cosines=goal_cos,
            within_conformal_trust=trusted,
            safety_violation_rate=viol_rate,
            rule_violation_counts=rule_counts,
        )

    def plan_from_states(
        self,
        states_t: np.ndarray,
        goal_states: np.ndarray,
        platform_ids: np.ndarray | None = None,
        *,
        use_cem: bool = True,
        use_shield: bool | None = None,
    ) -> IntentPlanResult:
        z_t = self.world_model.encode(states_t, platform_ids=platform_ids, inference_zero_metatoken=True)
        z_goal = self.world_model.encode(goal_states, platform_ids=platform_ids, inference_zero_metatoken=True)
        return self.plan_from_latents(z_t, z_goal, use_cem=use_cem, use_shield=use_shield)

    def evaluate_on_bundle(
        self,
        bundle: WorldModelTrajectoryBundle,
        *,
        stress_multiplier: float = 2.2,
    ) -> dict[str, Any]:
        """Evaluate nominal and boundary-stress intent planning, conformal coverage, and shield safety."""
        te = bundle.split_ids == 2
        s_te = bundle.states[te]
        sg_te = bundle.goal_states[te]
        sn_te = bundle.next_states[te]
        p_te = bundle.platform_ids[te]
        at_te = bundle.action_types[te]
        ab_te = bundle.actions_norm[te]

        z_te = self.world_model.encode(s_te, platform_ids=p_te, inference_zero_metatoken=True)
        z_next_true = self.world_model.encode(sn_te, platform_ids=p_te, inference_zero_metatoken=True)
        z_pred_nom, unc_nom = self.world_model.predict_next_latent(z_te, ab_te, at_te)
        conformal_stats = self.conformal_gate.evaluate_coverage(z_pred_nom, z_next_true, unc_nom)

        # Boundary-stress goal states pushing toward extreme volume / thermal / shear / motion limits
        stress_goals = (s_te + stress_multiplier * (sg_te - s_te)).astype(np.float32)

        unshielded_policy_nom = self.plan_from_states(
            s_te, sg_te, platform_ids=p_te, use_cem=False, use_shield=False
        )
        unshielded_policy_stress = self.plan_from_states(
            s_te, stress_goals, platform_ids=p_te, use_cem=False, use_shield=False
        )
        shielded_cem_nom = self.plan_from_states(
            s_te, sg_te, platform_ids=p_te, use_cem=True, use_shield=True
        )
        shielded_cem_stress = self.plan_from_states(
            s_te, stress_goals, platform_ids=p_te, use_cem=True, use_shield=True
        )

        return {
            "planner_spec": asdict(self.spec),
            "conformal_calibration": conformal_stats,
            "intent_action_type_acc": float(np.mean(shielded_cem_nom.action_types == at_te)),
            "intent_action_l1": float(np.mean(np.abs(shielded_cem_nom.action_vecs_norm - ab_te))),
            "policy_only_goal_latent_cosine": float(np.mean(unshielded_policy_nom.goal_latent_cosines)),
            "cem_shielded_goal_latent_cosine": float(np.mean(shielded_cem_nom.goal_latent_cosines)),
            "unshielded_nominal_safety_violation_rate": unshielded_policy_nom.safety_violation_rate,
            "unshielded_stress_safety_violation_rate": unshielded_policy_stress.safety_violation_rate,
            "shielded_nominal_safety_violation_rate": shielded_cem_nom.safety_violation_rate,
            "shielded_stress_safety_violation_rate": shielded_cem_stress.safety_violation_rate,
            "shielded_nominal_summary": shielded_cem_nom.summary_dict(),
            "shielded_stress_summary": shielded_cem_stress.summary_dict(),
        }

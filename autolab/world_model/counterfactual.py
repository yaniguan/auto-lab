"""Virtual Counterfactual DOE & In-Silico Perturbation / Knockout Attribution Engine.

Quantifies distributional latent shifts via 1D-projected Sliced-Wasserstein-2 (Sliced-W2)
distance and benchmarks every active physical or stoichiometric perturbation against two
mandatory negative controls:
1. Inert Null Control (sub-tolerance instrument deadband jitter)
2. Random-Permutation Null Control (row-permuted spectator action/state subspaces)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from autolab.world_model.jepa import ActionConditionedJEPAWorldModel
from autolab.world_model.spec import (
    STATE_BLOCK_SLICES,
    CounterfactualSpec,
    WorldModelTrajectoryBundle,
)


def sliced_wasserstein_2(
    z_a: np.ndarray,
    z_b: np.ndarray,
    n_projections: int = 64,
    seed: int = 0,
) -> float:
    """Compute empirical Sliced-Wasserstein-2 distance across unit-sphere random projections."""
    a = np.asarray(z_a, dtype=np.float32)
    b = np.asarray(z_b, dtype=np.float32)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError(f"z_a {a.shape} and z_b {b.shape} must be 2D arrays with matching latent dimension")
    if len(a) == 0 or len(b) == 0:
        raise ValueError("z_a and z_b must be non-empty")

    rng = np.random.default_rng(seed)
    d = a.shape[1]
    dirs = rng.standard_normal((d, n_projections)).astype(np.float32)
    dirs /= np.linalg.norm(dirs, axis=0, keepdims=True) + 1.0e-8

    pa = a @ dirs
    pb = b @ dirs
    if len(pa) == len(pb):
        pa_q = np.sort(pa, axis=0)
        pb_q = np.sort(pb, axis=0)
    else:
        n_grid = min(256, max(len(pa), len(pb)))
        q_grid = np.linspace(0.0, 1.0, n_grid)
        pa_q = np.quantile(pa, q_grid, axis=0)
        pb_q = np.quantile(pb, q_grid, axis=0)

    return float(np.sqrt(np.mean((pa_q - pb_q) ** 2)))


@dataclass(frozen=True)
class CounterfactualDOEResult:
    w2_active: float
    w2_inert_null: float
    w2_random_perm_null: float
    snr_vs_inert: float
    snr_vs_random_perm: float
    dual_null_snr: float
    passes_dual_null_gate: bool
    mean_pointwise_cosine_shift: float
    mean_active_uncertainty: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class KnockoutAttributionEntry:
    block_name: str
    col_range: tuple[int, int]
    w2_shift: float
    dual_null_snr: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CounterfactualPerturbationEngine:
    """In-silico virtual DOE perturbation and subsystem knockout engine with Dual Null Controls."""

    def __init__(
        self,
        world_model: ActionConditionedJEPAWorldModel,
        spec: CounterfactualSpec | None = None,
    ) -> None:
        self.world_model = world_model
        self.spec = spec if spec is not None else CounterfactualSpec()

    def evaluate_action_counterfactual(
        self,
        states: np.ndarray,
        actions_norm: np.ndarray,
        action_types: np.ndarray,
        platform_ids: np.ndarray | None = None,
    ) -> CounterfactualDOEResult:
        """Compare active physical action regime shift against Inert and Random-Permutation nulls."""
        s_arr = np.asarray(states, dtype=np.float32)
        a_arr = np.asarray(actions_norm, dtype=np.float32)
        t_arr = np.asarray(action_types, dtype=np.int64)
        n = len(s_arr)
        if n < 2:
            raise ValueError("Counterfactual DOE evaluation requires at least 2 state transitions")

        rng = np.random.default_rng(self.spec.seed)
        z_t = self.world_model.encode(s_arr, platform_ids=platform_ids, inference_zero_metatoken=True)
        z_nom, _ = self.world_model.predict_next_latent(z_t, a_arr, t_arr)

        # Active physical intervention: invert/scale primary operational parameters & shift action regime
        n_types = self.world_model.spec.n_action_types
        act_active = -self.spec.active_scale * a_arr
        type_active = (t_arr + self.spec.action_type_shift) % n_types
        z_active, unc_active = self.world_model.predict_next_latent(z_t, act_active, type_active)

        # Null Control 1: Inert sub-tolerance instrument deadband jitter
        act_inert = (
            a_arr + rng.normal(0.0, self.spec.inert_jitter_std, size=a_arr.shape)
        ).astype(np.float32)
        z_inert, _ = self.world_model.predict_next_latent(z_t, act_inert, t_arr)

        # Null Control 2: Random-permutation of spectator action coordinates across trajectories
        perm = rng.permutation(n)
        act_perm = a_arr.copy()
        valid_cols = [c for c in self.spec.spectator_cols if 0 <= c < a_arr.shape[1]]
        if valid_cols:
            act_perm[:, valid_cols] = a_arr[perm][:, valid_cols]
        else:
            act_perm[:, -1] = a_arr[perm, -1]
        z_perm, _ = self.world_model.predict_next_latent(z_t, act_perm, t_arr)

        w2_active = sliced_wasserstein_2(
            z_nom, z_active, n_projections=self.spec.n_projections, seed=self.spec.seed
        )
        w2_inert = sliced_wasserstein_2(
            z_nom, z_inert, n_projections=self.spec.n_projections, seed=self.spec.seed
        )
        w2_perm = sliced_wasserstein_2(
            z_nom, z_perm, n_projections=self.spec.n_projections, seed=self.spec.seed
        )

        floor = 1.0e-4
        snr_inert = float(w2_active / max(w2_inert, floor))
        snr_perm = float(w2_active / max(w2_perm, floor))
        dual_snr = float(w2_active / max(w2_inert, w2_perm, floor))
        cos_shift = float(np.mean(1.0 - np.sum(z_nom * z_active, axis=-1)))

        return CounterfactualDOEResult(
            w2_active=w2_active,
            w2_inert_null=w2_inert,
            w2_random_perm_null=w2_perm,
            snr_vs_inert=snr_inert,
            snr_vs_random_perm=snr_perm,
            dual_null_snr=dual_snr,
            passes_dual_null_gate=bool(dual_snr >= self.spec.min_dual_null_snr),
            mean_pointwise_cosine_shift=cos_shift,
            mean_active_uncertainty=float(np.mean(unc_active)),
        )

    def evaluate_bundle_test_split(self, bundle: WorldModelTrajectoryBundle) -> CounterfactualDOEResult:
        te = bundle.split_ids == 2
        return self.evaluate_action_counterfactual(
            states=bundle.states[te],
            actions_norm=bundle.actions_norm[te],
            action_types=bundle.action_types[te],
            platform_ids=bundle.platform_ids[te],
        )

    def rank_component_knockouts(
        self,
        states: np.ndarray,
        platform_ids: np.ndarray | None = None,
        block_slices: dict[str, tuple[int, int]] | None = None,
    ) -> list[KnockoutAttributionEntry]:
        """Rank physical state blocks by Sliced-W2 latent knockout shift over dual null controls."""
        s_arr = np.asarray(states, dtype=np.float32)
        blocks = block_slices if block_slices is not None else STATE_BLOCK_SLICES
        rng = np.random.default_rng(self.spec.seed)

        z_base = self.world_model.encode(s_arr, platform_ids=platform_ids, inference_zero_metatoken=True)

        # Inert state jitter null
        s_inert = (s_arr + rng.normal(0.0, self.spec.inert_jitter_std, size=s_arr.shape)).astype(np.float32)
        z_inert = self.world_model.encode(s_inert, platform_ids=platform_ids, inference_zero_metatoken=True)
        w2_inert = sliced_wasserstein_2(
            z_base, z_inert, n_projections=self.spec.n_projections, seed=self.spec.seed
        )

        # Sham single-slot permutation null on last padding/context slot
        perm = rng.permutation(len(s_arr))
        s_sham = s_arr.copy()
        s_sham[:, -1] = s_arr[perm, -1]
        z_sham = self.world_model.encode(s_sham, platform_ids=platform_ids, inference_zero_metatoken=True)
        w2_sham = sliced_wasserstein_2(
            z_base, z_sham, n_projections=self.spec.n_projections, seed=self.spec.seed
        )
        null_denom = max(w2_inert, w2_sham, 1.0e-4)

        entries: list[KnockoutAttributionEntry] = []
        for name, (c0, c1) in blocks.items():
            hi = min(c1, s_arr.shape[1])
            lo = min(c0, hi)
            s_ko = s_arr.copy()
            s_ko[:, lo:hi] = 0.0
            z_ko = self.world_model.encode(s_ko, platform_ids=platform_ids, inference_zero_metatoken=True)
            w2_ko = sliced_wasserstein_2(
                z_base, z_ko, n_projections=self.spec.n_projections, seed=self.spec.seed
            )
            entries.append(
                KnockoutAttributionEntry(
                    block_name=name,
                    col_range=(lo, hi),
                    w2_shift=w2_ko,
                    dual_null_snr=float(w2_ko / null_denom),
                )
            )
        entries.sort(key=lambda item: item.w2_shift, reverse=True)
        return entries

    def rank_virtual_doe_candidates(
        self,
        state_t: np.ndarray,
        goal_state: np.ndarray,
        candidate_actions_norm: np.ndarray,
        candidate_action_types: np.ndarray,
        conformal_radius: float | None = None,
    ) -> list[dict[str, Any]]:
        """Screen candidate in-silico actions from a single state toward a target goal state."""
        s0 = np.asarray(state_t, dtype=np.float32).reshape(1, -1)
        sg = np.asarray(goal_state, dtype=np.float32).reshape(1, -1)
        c_acts = np.asarray(candidate_actions_norm, dtype=np.float32)
        c_types = np.asarray(candidate_action_types, dtype=np.int64).reshape(-1)
        k = len(c_acts)

        z0 = self.world_model.encode(s0, inference_zero_metatoken=True)
        zg = self.world_model.encode(sg, inference_zero_metatoken=True)
        z0_rep = np.repeat(z0, k, axis=0)
        zg_rep = np.repeat(zg, k, axis=0)

        z_pred, unc = self.world_model.predict_next_latent(z0_rep, c_acts, c_types)
        goal_cos = np.sum(z_pred * zg_rep, axis=-1)

        ranked: list[dict[str, Any]] = []
        for i in range(k):
            u_i = float(unc[i])
            trusted = True if conformal_radius is None else bool(u_i <= conformal_radius)
            ranked.append(
                {
                    "candidate_index": i,
                    "action_type": int(c_types[i]),
                    "goal_latent_cosine": float(goal_cos[i]),
                    "predicted_uncertainty": u_i,
                    "within_conformal_trust": trusted,
                }
            )
        ranked.sort(key=lambda r: (r["within_conformal_trust"], r["goal_latent_cosine"]), reverse=True)
        return ranked

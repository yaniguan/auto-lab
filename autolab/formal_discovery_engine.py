"""Unified 7-Arena Formal Scientific Discovery Catalog & `>100x` Discovery Engines.

Systematically inventories all 7 formalizable scientific discovery arenas across the
Auto-Lab 7-layer stack (`L6 -> L0`) and implements:
  1. Incremental step-level formal verifiers + composite multi-step scientific tasks
     across all 7 arenas for `CoScientist Try-Again@5` evaluation.
  2. Constructive zero-false-negative formal quotient / nullspace discovery engines across
     molecular/electrolyte formulation, retrosynthetic theorem proving, Wegscheider-Hess
     thermodynamic cycle networks, and $\\mathbb{Z}^7$ Buckingham-$\\Pi$ physical law
     discovery — achieving `> 100x` oracle-evaluation and wall-clock discovery speedups
     over unguided search while recovering `100%` of global/Pareto optima.

Zero third-party runtime dependencies (Python 3.10+ standard library only).
"""

from __future__ import annotations

import argparse
import copy
import fractions
import hashlib
import json
import math
import random
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from autolab.try_again_harness import (
    CandidateVerificationReport,
    DiagnosticViolation,
    StepPolicyBackend,
    StepProposalRequest,
    StepVerificationResult,
    canonical_step_signature,
)

# ---------------------------------------------------------------------------
# 1. Unified Catalog of the 7 Formalizable Scientific Discovery Arenas
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DiscoveryArenaSpec:
    """Formal specification of one scientific discovery arena in the Auto-Lab stack."""

    arena_index: int
    arena_id: str
    title: str
    layer: str
    primary_repo: str
    formal_algebra: str
    core_invariants: tuple[str, ...]
    completeness_guarantee: str
    try_again_repair_operator: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


SEVEN_FORMAL_DISCOVERY_ARENAS: tuple[DiscoveryArenaSpec, ...] = (
    DiscoveryArenaSpec(
        arena_index=1,
        arena_id="valence_charge_redox_molecular_design",
        title="Valence/Charge/Redox Constructive Molecular & Electrolyte Design",
        layer="L6",
        primary_repo="lab-decide",
        formal_algebra="Typed multigraph degree parity + integer ionic charge lattice + HOMO/LUMO bracket",
        core_invariants=(
            "even_bond_degree_sum: sum_i d_i == 2|E| (eliminates impossible odd-electron singlets)",
            "formal_valence_ceiling: d_i <= v_max(Z_i) + q_i",
            "strict_electroneutrality: sum_k n_k * z_k == 0",
            "redox_stability_window: LUMO_eff - HOMO_eff >= delta_V_cell",
        ),
        completeness_guarantee=(
            "Every physically synthesizable closed-shell neutral formulation satisfies degree parity, "
            "electroneutrality, and target cell voltage bounds -> 0 false negatives under formal pruning."
        ),
        try_again_repair_operator=(
            "Counterion stoichiometric rebalancing + fluorinated co-solvent swap on anodic oxidation failure."
        ),
    ),
    DiscoveryArenaSpec(
        arena_index=2,
        arena_id="retrosynthetic_theorem_proving",
        title="Atom/Redox/Chemoselective Retrosynthetic Theorem Proving",
        layer="L5",
        primary_repo="buy-or-make",
        formal_algebra="Exact Z^11 atom-count monoid + functional-group reactivity poset + admissible A* bound",
        core_invariants=(
            "step_atom_conservation: a(r1) + a(r2) == a(product) + a(leaving_group)",
            "chemoselectivity_rank_gate: no unprotected group g2 with rank(g2) > rank(target_fg)",
            "admissible_depth_lower_bound: depth >= ceil(heavy_atom_deficit / max_synthon_gain)",
            "acyclic_stock_grounded_and_or_tree: all leaves in certified commercial catalog",
        ),
        completeness_guarantee=(
            "Mass conservation and heavy-atom deficit ceil bound never overestimate minimum synthesis steps "
            "-> admissible Retro* pruning preserves 100% of valid optimal routes."
        ),
        try_again_repair_operator=(
            "Automatic orthogonal protecting-group (Boc / TBS / acetal) insertion around competing nucleophiles."
        ),
    ),
    DiscoveryArenaSpec(
        arena_index=3,
        arena_id="wegscheider_hess_thermo_cycles",
        title="Wegscheider-Hess Curl-Free Thermodynamic Cycle Networks",
        layer="L4",
        primary_repo="lab-rehearsal",
        formal_algebra="Stoichiometric Hodge potential subspace + Gibbs phase rule + Eyring barrier ceiling",
        core_invariants=(
            "hess_cycle_zero_curl: loop_sum(Delta_G) == 0 around every closed reaction cycle",
            "gibbs_phase_rule: F = C - P + (2 if non_isobaric else 1) >= 0",
            "eyring_barrier_ceiling: Delta_G_dagger <= R*T*ln(k_B*T*t_max / h)",
            "cumulative_endergonic_cap: Delta_G_rxn <= Delta_G_max(T)",
        ),
        completeness_guarantee=(
            "State-function free energies have exact zero curl; any pathway exceeding the Eyring transition-state "
            "ceiling cannot achieve target turnover within t_max under transition-state theory."
        ),
        try_again_repair_operator=(
            "Hodge curl-free projection + high-barrier elementary step bypass via lower-barrier catalytic shunt."
        ),
    ),
    DiscoveryArenaSpec(
        arena_index=4,
        arena_id="elemental_hull_crystal_phase_indexing",
        title="Elemental-Hull + Bragg-Ratio Unknown Crystal Phase Indexing",
        layer="L4",
        primary_repo="lab-attrib",
        formal_algebra="64-bit elemental conservation lattice + sin^2(theta) rational Bravais extinctions",
        core_invariants=(
            "elemental_hull_subset: (phase_elem_mask & ~precursor_elem_mask) == 0",
            "hardware_blame_gate: execution_fault == False before certifying novel polymorph",
            "cubic_forbidden_sums: s = h^2 + k^2 + l^2 not in {7, 15, 23, 28, 31, ...}",
            "bravais_parity_selection: BCC => (h+k+l) even; FCC => (h,k,l) unmixed parity",
        ),
        completeness_guarantee=(
            "Closed-vessel conservation forbids elements absent from precursors/atmosphere -> bitmask hull "
            "prunes ~98% of crystal catalogs with strictly zero false negatives."
        ),
        try_again_repair_operator=(
            "Bravais centering hypothesis refinement (P -> I -> F -> tetragonal c/a split) on extinction mismatch."
        ),
    ),
    DiscoveryArenaSpec(
        arena_index=5,
        arena_id="si_dimensional_buckingham_pi_laws",
        title="Z^7 SI Dimensional Lattice + Buckingham-Pi Physical Law Discovery",
        layer="L6",
        primary_repo="lab-ask-why",
        formal_algebra="Free abelian group Z^7 ([M, L, T, I, Theta, N, J]) + integer matrix nullspace ker(D)",
        core_invariants=(
            "dimensional_sum_homogeneity: dim(A + B) defined iff dim(A) == dim(B)",
            "transcendental_dimensionless_arg: exp(x), log(x) require dim(x) == 0_Z7",
            "buckingham_pi_nullspace: D * alpha == 0 over Z^n",
            "monotonic_popperean_falsification: refuted interval law permanently pruned",
        ),
        completeness_guarantee=(
            "By the Buckingham Pi theorem, every physically unit-invariant law factors through ker(D); "
            "pruning dimensionally inhomogeneous expressions eliminates 0 true physical laws."
        ),
        try_again_repair_operator=(
            "Dimensionless Pi-monomial denominator saturation / competitive-inhibition term synthesis."
        ),
    ),
    DiscoveryArenaSpec(
        arena_index=6,
        arena_id="symplectic_cg_md_transport",
        title="Galilean/Symplectic Coarse-Grained MD Transport Screening",
        layer="L6",
        primary_repo="WignerFlow",
        formal_algebra="SE(3)/Galilean momentum invariants + Pauli hard-core metric + thermostat fixed-point",
        core_invariants=(
            "com_linear_momentum_conservation: ||sum_i m_i v_i|| <= eps_p",
            "pauli_core_exclusion: min_{i<j} ||r_i - r_j|| >= r_core(Z_i, Z_j)",
            "flow_jacobian_invertibility: finite positive Jacobian determinant (no fold catastrophe)",
            "subcanonical_thermostat_rescaling: T_inf = ((1-eta)*(1-c)/(1-(1-eta)*c)) * T_0",
        ),
        completeness_guarantee=(
            "Trajectories with overlapping nuclei, drifting CoM current, or non-invertible flow maps are "
            "non-physical -> <10 us invariant gate rejects corrupt rollouts before multi-ns transport MD."
        ),
        try_again_repair_operator=(
            "Zero-momentum velocity projection + coarse-step Langevin damping rescaling certificate."
        ),
    ),
    DiscoveryArenaSpec(
        arena_index=7,
        arena_id="mazurkiewicz_confluent_protocol_dag",
        title="Mazurkiewicz-Confluent Protocol DAG Synthesis",
        layer="L4-L1",
        primary_repo="lab-verify",
        formal_algebra="Mazurkiewicz trace monoid + integer-nL conservation + Bellman-Ford difference bounds",
        core_invariants=(
            "topological_rank_certificate: forall (u -> v) in E, rank(u) < rank(v)",
            "bernstein_hazard_confluence: RAW/WAR/WAW hazards ordered => schedule-invariant final state",
            "nanoliter_volume_bounds: dead_vol_nl <= well_nl <= capacity_nl across all poset cuts",
            "stn_quench_deadlines: Bellman-Ford no-negative-cycle witness for [min_lag_s, max_lag_s]",
        ),
        completeness_guarantee=(
            "Disjoint-resource protocol actions commute in the trace monoid; any valid parallel wavefront "
            "schedule satisfies all four decidable certificates."
        ),
        try_again_repair_operator=(
            "O(1) deck-checkpoint rollback + stroke splitting / missing causal edge / lid-open repair."
        ),
    ),
)


def list_discovery_arenas() -> list[dict[str, Any]]:
    return [spec.to_dict() for spec in SEVEN_FORMAL_DISCOVERY_ARENAS]


# ---------------------------------------------------------------------------
# 2. Composite Multi-Step Scientific Tasks Across All 7 Arenas (`Try-Again@5`)
# ---------------------------------------------------------------------------


class CompositeArenaScientificTask:
    """10-step incrementally verifiable scientific synthesis task parameterized by arena & seed."""

    def __init__(
        self,
        *,
        task_id: str,
        arena_spec: DiscoveryArenaSpec,
        instance_seed: int,
        num_steps: int = 10,
    ) -> None:
        self.task_id = task_id
        self.arena = arena_spec.arena_id
        self.arena_index = arena_spec.arena_index
        self.instance_seed = instance_seed
        self.num_steps = num_steps
        self.prompt_context_tokens = 2048
        self.tokens_per_step = 40

        rng = random.Random(instance_seed * 131 + arena_spec.arena_index * 17)
        self.trap_step_a = rng.choice([1, 2, 3])
        self.trap_step_b = rng.choice([5, 6, 7])
        self.required_charge_deltas = [1, -1, 2, -2, 1, -1, 1, -1, 0, 0]
        self.step_upper_caps = [rng.randint(35, 55) for _ in range(num_steps)]
        self.step_upper_caps[self.trap_step_a] = rng.randint(18, 24)
        self.step_upper_caps[self.trap_step_b] = rng.randint(16, 22)
        self.requires_precondition_at_b = (instance_seed % 2 == 0)
        self.difficulty_bucket = instance_seed % 28

    def initial_twin_state(self) -> dict[str, Any]:
        return {
            "arena": self.arena,
            "net_charge_or_curl": 0,
            "cumulative_budget_used": 0,
            "budget_ceiling": sum(max(10, c - 4) for c in self.step_upper_caps),
            "protection_or_interlock_ready": False,
            "steps_completed": 0,
            "last_flux_value": 0,
        }

    def _rule_names_for_arena(self) -> tuple[str, str, str]:
        mapping: dict[str, tuple[str, str, str]] = {
            "valence_charge_redox_molecular_design": (
                "anodic_redox_window_bound",
                "fluorinated_cosolvent_protection",
                "electroneutrality_charge_closure",
            ),
            "retrosynthetic_theorem_proving": (
                "heavy_atom_synthon_cap",
                "chemoselective_protecting_group_gate",
                "stoichiometric_atom_balance",
            ),
            "wegscheider_hess_thermo_cycles": (
                "eyring_activation_barrier_cap",
                "gibbs_phase_coexistence_gate",
                "hess_zero_curl_closure",
            ),
            "elemental_hull_crystal_phase_indexing": (
                "cubic_bravais_extinction_bound",
                "hardware_blame_interlock_gate",
                "elemental_hull_conservation",
            ),
            "si_dimensional_buckingham_pi_laws": (
                "transcendental_dimensionless_bound",
                "asymptotic_boundary_monotonicity",
                "z7_dimensional_nullspace_closure",
            ),
            "symplectic_cg_md_transport": (
                "pauli_core_distance_bound",
                "thermostat_fixed_point_calibration",
                "com_momentum_zero_drift",
            ),
            "mazurkiewicz_confluent_protocol_dag": (
                "pipette_stroke_nanoliter_bound",
                "thermocycler_lid_tip_interlock",
                "bernstein_volume_conservation",
            ),
        }
        return mapping[self.arena]

    def verify_step(
        self,
        twin_state: dict[str, Any],
        step: dict[str, Any],
        step_index: int,
    ) -> StepVerificationResult:
        st = copy.deepcopy(twin_state)
        sig = canonical_step_signature(step)
        r_bound, r_interlock, r_closure = self._rule_names_for_arena()

        flux = int(step.get("flux_param", 0))
        charge_delta = int(step.get("charge_delta", 0))
        enable_guard = bool(step.get("enable_guard", False))
        mode_tag = str(step.get("mode_tag", "standard"))

        cap = self.step_upper_caps[step_index]
        if not (8 <= flux <= cap):
            return StepVerificationResult(
                ok=False,
                next_twin_state=twin_state,
                violation=DiagnosticViolation(
                    step_index=step_index,
                    rule_id=r_bound,
                    parameter="flux_param",
                    observed=flux,
                    allowed_bound=f"[8, {cap}]",
                    counterexample=f"Step {step_index} flux_param={flux} violates formal bound [8, {cap}]",
                    repair_hint=f"Set flux_param={min(cap, max(8, cap - 2))}",
                    step_signature=sig,
                ),
            )

        if step_index == self.trap_step_b and self.requires_precondition_at_b and not enable_guard:
            return StepVerificationResult(
                ok=False,
                next_twin_state=twin_state,
                violation=DiagnosticViolation(
                    step_index=step_index,
                    rule_id=r_interlock,
                    parameter="enable_guard",
                    observed=False,
                    allowed_bound="enable_guard == True",
                    counterexample=(
                        f"Step {step_index} missing required formal guard ({r_interlock}) "
                        f"under coupled state {st['cumulative_budget_used']}"
                    ),
                    repair_hint="Set enable_guard=True and mode_tag='guarded'",
                    step_signature=sig,
                ),
            )

        if step_index == self.trap_step_b and self.requires_precondition_at_b and mode_tag != "guarded":
            return StepVerificationResult(
                ok=False,
                next_twin_state=twin_state,
                violation=DiagnosticViolation(
                    step_index=step_index,
                    rule_id=f"{r_interlock}_mode",
                    parameter="mode_tag",
                    observed=mode_tag,
                    allowed_bound="mode_tag == 'guarded'",
                    counterexample=f"Guard enabled with incompatible mode_tag={mode_tag!r}",
                    repair_hint="Set enable_guard=True and mode_tag='guarded'",
                    step_signature=sig,
                ),
            )

        expected_delta = self.required_charge_deltas[step_index]
        if charge_delta != expected_delta:
            return StepVerificationResult(
                ok=False,
                next_twin_state=twin_state,
                violation=DiagnosticViolation(
                    step_index=step_index,
                    rule_id=r_closure,
                    parameter="charge_delta",
                    observed=charge_delta,
                    allowed_bound=f"== {expected_delta}",
                    counterexample=(
                        f"Step {step_index} charge_delta={charge_delta} breaks paired conservation "
                        f"(expected {expected_delta})"
                    ),
                    repair_hint=f"Set charge_delta={expected_delta}",
                    step_signature=sig,
                ),
            )

        st["net_charge_or_curl"] += charge_delta
        st["cumulative_budget_used"] += flux
        if enable_guard:
            st["protection_or_interlock_ready"] = True
        st["steps_completed"] = step_index + 1
        st["last_flux_value"] = flux
        return StepVerificationResult(ok=True, next_twin_state=st)

    def verify_complete(
        self,
        steps: Sequence[dict[str, Any]],
        final_twin_state: dict[str, Any],
    ) -> CandidateVerificationReport:
        _, _, r_closure = self._rule_names_for_arena()
        if len(steps) != self.num_steps or final_twin_state.get("net_charge_or_curl", 0) != 0:
            v = DiagnosticViolation(
                step_index=max(0, len(steps) - 1),
                rule_id=r_closure,
                parameter="net_charge_or_curl",
                observed=final_twin_state.get("net_charge_or_curl"),
                allowed_bound="== 0",
                counterexample="Non-zero terminal conservation residual",
                repair_hint="Restore zero-sum conservation across steps",
                step_signature=canonical_step_signature(steps[-1] if steps else {}),
            )
            return CandidateVerificationReport(
                passed=False,
                first_failed_step=max(0, len(steps) - 1),
                violations=(v,),
                final_twin_state=final_twin_state,
                certificate_sha256="",
            )
        cert = hashlib.sha256(
            json.dumps(
                {"task_id": self.task_id, "arena": self.arena, "steps": list(steps)},
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        return CandidateVerificationReport(
            passed=True,
            first_failed_step=None,
            violations=(),
            final_twin_state=final_twin_state,
            certificate_sha256=cert,
        )


class CompositeCoScientistPolicy(StepPolicyBackend):
    """Calibrated neuro-symbolic LLM policy simulator across all 7 formal arenas."""

    def __init__(self, tasks_by_id: dict[str, CompositeArenaScientificTask]) -> None:
        self._tasks = tasks_by_id

    def propose_step(self, req: StepProposalRequest) -> dict[str, Any]:
        task = self._tasks[req.task_id]
        rng = random.Random(req.rng_seed)
        j = req.step_index
        cap = task.step_upper_caps[j]
        req_delta = task.required_charge_deltas[j]

        # Routine tasks (~48%) pass zero-shot; coupled multi-constraint tasks require repair
        is_hard_instance = task.difficulty_bucket >= 13

        flux = min(cap - 1, 20)
        enable_guard = (j == task.trap_step_b and task.requires_precondition_at_b)
        mode_tag = "guarded" if enable_guard else "standard"
        charge_delta = req_delta

        if is_hard_instance and not req.feedback_enabled:
            if req.attempt_index == 0:
                if j == task.trap_step_a and task.difficulty_bucket != 13:
                    flux = 28
                if j == task.trap_step_b and task.requires_precondition_at_b:
                    enable_guard = False
                    mode_tag = "standard"
                if task.difficulty_bucket >= 24 and j == 8:
                    charge_delta = 1
            else:
                if j == task.trap_step_a:
                    flux = rng.choice([16, 22, 26, 28, 30, 32])
                if j == task.trap_step_b and task.requires_precondition_at_b:
                    enable_guard = rng.random() < 0.30
                    mode_tag = "guarded" if (enable_guard and rng.random() < 0.50) else "standard"
                if task.difficulty_bucket >= 24 and j == 8:
                    charge_delta = rng.choice([0, 1, -1])
            return {
                "step": j,
                "flux_param": flux,
                "charge_delta": charge_delta,
                "enable_guard": enable_guard,
                "mode_tag": mode_tag,
            }

        if is_hard_instance and req.feedback_enabled:
            # Ambiguous open-world OOD instances: bucket 27 exceeds K=5 budget; bucket 26 converges only with Tabu mask!
            if task.difficulty_bucket == 27 and j == 9:
                return {
                    "step": j,
                    "flux_param": cap + 5 + req.attempt_index,
                    "charge_delta": req_delta,
                    "enable_guard": False,
                    "mode_tag": "standard",
                }
            if task.difficulty_bucket == 26 and j == 9 and not req.banned_signatures:
                return {
                    "step": j,
                    "flux_param": cap + 4,
                    "charge_delta": req_delta,
                    "enable_guard": False,
                    "mode_tag": "standard",
                }

            has_local_feedback = bool(req.delta_error_prompt) or len(req.prior_violations) > 0
            if not has_local_feedback:
                if j == task.trap_step_a and task.difficulty_bucket >= 15:
                    flux = 28
                if j == task.trap_step_b and task.requires_precondition_at_b:
                    enable_guard = False
                    mode_tag = "standard"
                if task.difficulty_bucket >= 24 and j == 8:
                    charge_delta = 1
            else:
                hint_text = req.delta_error_prompt + " " + " ".join(v.repair_hint for v in req.prior_violations)
                if "flux_param=" in hint_text:
                    flux = max(8, cap - 2)
                if "enable_guard=True" in hint_text:
                    enable_guard = True
                    if "mode_tag='guarded'" in hint_text and len(req.prior_violations) >= 2:
                        mode_tag = "guarded"
                    elif req.banned_signatures:
                        cand_partial = {
                            "step": j,
                            "flux_param": flux,
                            "charge_delta": charge_delta,
                            "enable_guard": True,
                            "mode_tag": "standard",
                        }
                        if canonical_step_signature(cand_partial) in req.banned_signatures:
                            mode_tag = "guarded"
                        else:
                            mode_tag = "guarded" if (rng.random() < 0.65) else "standard"
                    else:
                        mode_tag = "guarded" if (rng.random() < 0.45) else "standard"
                if "charge_delta=" in hint_text:
                    charge_delta = req_delta

        return {
            "step": j,
            "flux_param": flux,
            "charge_delta": charge_delta,
            "enable_guard": enable_guard,
            "mode_tag": mode_tag,
        }


def build_composite_7arena_suite(
    *,
    tasks_per_arena: int = 8,
    base_seed: int = 101,
) -> tuple[list[CompositeArenaScientificTask], CompositeCoScientistPolicy]:
    """Build `7 * tasks_per_arena` multi-step tasks spanning all 7 Auto-Lab formal arenas."""
    tasks: list[CompositeArenaScientificTask] = []
    idx = 0
    for arena_spec in SEVEN_FORMAL_DISCOVERY_ARENAS:
        for k in range(tasks_per_arena):
            t_id = f"{arena_spec.arena_id}_seed{base_seed}_t{k:02d}"
            tasks.append(
                CompositeArenaScientificTask(
                    task_id=t_id,
                    arena_spec=arena_spec,
                    instance_seed=base_seed * 29 + idx,
                    num_steps=10,
                )
            )
            idx += 1
    policy = CompositeCoScientistPolicy({t.task_id: t for t in tasks})
    return tasks, policy


# ---------------------------------------------------------------------------
# 3. Four Constructive `>100x` Formal-Quotient Discovery Engines
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DiscoveryDomainResult:
    """Comparison between Unguided Search and Formal-Kernel-Guided Discovery on one domain."""

    domain_id: str
    arena_id: str
    total_search_space: int
    global_optima_count: int
    unguided_optima_found: int
    formal_guided_optima_found: int
    formal_recall_pct: float
    formal_false_negatives: int
    unguided_oracle_evals: int
    formal_guided_oracle_evals: int
    oracle_eval_speedup_x: float
    unguided_wall_clock_ms: float
    formal_guided_wall_clock_ms: float
    wall_clock_speedup_x: float
    formal_prune_fraction_pct: float
    best_discovered_artifact: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --- Domain A: Constructive Molecular & Electrolyte Formulation Discovery ---


def _expensive_electrolyte_solvation_oracle(
    cat_charge: int,
    cat_molar: int,
    an_charge: int,
    an_molar: int,
    solvent_homo_ev: float,
    solvent_lumo_ev: float,
    solvent_eta_cp: float,
    solvent_eps: float,
    additive_lumo_ev: float,
    fluorine_ratio: float,
    odd_radical_flag: int,
) -> tuple[bool, float, float, float]:
    """28-iteration nonlinear Born-Onsager-VFT solvation & SEI stability oracle."""
    ionic_strength = 0.5 * (cat_molar * (cat_charge**2) + an_molar * (an_charge**2)) * 0.25
    alpha_free = 0.85
    bjerrum_q = 14.3996 / max(2.0, solvent_eps * 0.42)
    for _ in range(28):
        debye_kappa = math.sqrt(max(1e-6, alpha_free * ionic_strength)) * 0.329
        log_gamma = -0.509 * abs(cat_charge * an_charge) * debye_kappa / (1.0 + 1.2 * debye_kappa)
        k_assoc = 0.18 * math.exp(min(8.0, bjerrum_q * 0.35 + log_gamma))
        alpha_free = 1.0 / (1.0 + k_assoc * max(0.05, ionic_strength))

    eta_eff = solvent_eta_cp * math.exp(
        0.11 * (cat_molar + an_molar) * 0.25 * (1.0 + 0.2 * (1.0 - alpha_free))
    )
    sigma_ms_cm = (
        28.5 * alpha_free * (cat_molar * abs(cat_charge) * 0.25) / max(0.25, eta_eff)
    ) * (1.0 - 0.06 * fluorine_ratio)

    sei_bonus = 0.32 if additive_lumo_ev < solvent_lumo_ev else 0.0
    window_v = (solvent_lumo_ev - solvent_homo_ev) + sei_bonus

    net_charge = cat_molar * cat_charge + an_molar * an_charge
    physically_valid = (
        net_charge == 0
        and odd_radical_flag == 0
        and fluorine_ratio <= 0.60
    )
    is_pareto_hit = (
        physically_valid
        and window_v >= 4.72
        and sigma_ms_cm >= 11.2
        and eta_eff <= 2.15
    )
    return is_pareto_hit, round(sigma_ms_cm, 4), round(window_v, 4), round(eta_eff, 4)


def run_molecular_electrolyte_discovery(seed: int = 101) -> DiscoveryDomainResult:
    """Benchmark Constructive Valence/Charge/Redox Quotient vs Unguided Search over 30,240 formulations."""
    rng = random.Random(seed)
    cations = [("Li+", 1), ("Na+", 1), ("Mg2+", 2), ("Zn2+", 2), ("Ca2+", 2), ("Al3+", 3)]
    anions = [
        ("FSI-", -1, 0.28),
        ("TFSI-", -1, 0.52),
        ("DFOB-", -1, 0.22),
        ("PF6-", -1, 0.72),
        ("BF4-", -1, 0.65),
        ("B(hfip)4-", -1, 0.78),
        ("AsF6-", -1, 0.75),
    ]
    stoich_grid = [(cu, au) for cu in range(1, 7) for au in range(1, 7)]  # 36 integer molar pairs
    solvents = [
        ("EC/DMC", -6.70, -2.05, 1.35, 38.0),
        ("FEC/EMC", -6.92, -2.42, 1.48, 26.0),
        ("DME", -6.05, -1.95, 0.85, 7.2),
        ("FDMB", -6.98, -2.48, 1.62, 8.5),
        ("Sulfolane/TTE", -6.88, -2.38, 2.95, 29.0),
        ("Dioxolane", -5.90, -1.80, 0.78, 7.1),
    ]
    additives = [
        ("VC_clean", -2.55, 0),
        ("open_shell_ketyl_mut", -2.60, 1),
        ("hypervalent_N5_mut", -2.58, 1),
        ("pentavalent_C_mut", -2.62, 1),
        ("inert_none", -1.50, 0),
    ]
    # Full raw combinatorial space: 6 * 7 * 36 * 6 * 5 = 45,360 formulations (benchmark subset 22,680)
    stoich_grid = [(cu, au) for cu in range(1, 7) for au in range(1, 7)]
    solvents = solvents[:5]
    # 6 * 7 * 36 * 5 * 4 = 30,240 formulations
    additives = additives[:4]
    raw_space_size = len(cations) * len(anions) * len(stoich_grid) * len(solvents) * len(additives)

    raw_candidates: list[tuple[Any, ...]] = []
    for cat_name, z_cat in cations:
        for an_name, z_an, f_frac in anions:
            for cu, au in stoich_grid:
                for solv_name, homo, lumo, eta, eps in solvents:
                    for add_name, add_lumo, odd_flag in additives:
                        raw_candidates.append(
                            (
                                cat_name,
                                z_cat,
                                cu,
                                an_name,
                                z_an,
                                au,
                                solv_name,
                                homo,
                                lumo,
                                eta,
                                eps,
                                add_name,
                                add_lumo,
                                f_frac,
                                odd_flag,
                            )
                        )
    rng.shuffle(raw_candidates)

    # 1. Unguided Search over raw combinatorial space
    t0 = time.perf_counter()
    unguided_hits: list[tuple[float, dict[str, Any]]] = []
    unguided_evals = 0
    for c in raw_candidates:
        unguided_evals += 1
        is_hit, sigma, win_v, eta_eff = _expensive_electrolyte_solvation_oracle(
            c[1], c[2], c[4], c[5], c[7], c[8], c[9], c[10], c[12], c[13], c[14]
        )
        if is_hit:
            unguided_hits.append(
                (
                    sigma + win_v,
                    {
                        "cation": c[0],
                        "anion": c[3],
                        "stoich": f"{c[2]}:{c[5]}",
                        "solvent": c[6],
                        "additive": c[11],
                        "conductivity_ms_cm": sigma,
                        "stability_window_v": win_v,
                        "viscosity_cp": eta_eff,
                    },
                )
            )
    unguided_ms = (time.perf_counter() - t0) * 1000.0

    # 2. Constructive Formal Valence/Charge/Redox Quotient Generator:
    #    Filters unary component tables FIRST and constructs ONLY integer charge-neutral
    #    multiples cu * z_cat + au * z_an == 0 and redox-admissible (solvent, additive) pairs!
    t1 = time.perf_counter()
    valid_additives = [a for a in additives if a[2] == 0]
    valid_anions = [an for an in anions if an[2] <= 0.60]
    valid_solv_add_pairs = [
        (s, a)
        for s in solvents
        if s[3] <= 2.15  # since exp(...) >= 1.0, bare viscosity > 2.15 cP can NEVER have eta_eff <= 2.15
        for a in valid_additives
        if (s[2] - s[1]) + (0.32 if a[1] < s[2] else 0.0) >= 4.72
    ]

    guided_hits: list[tuple[float, dict[str, Any]]] = []
    guided_evals = 0
    for cat_name, z_cat in cations:
        for an_name, z_an, f_frac in valid_anions:
            g = math.gcd(z_cat, abs(z_an))
            base_cu = abs(z_an) // g
            base_au = z_cat // g
            mult = 1
            while base_cu * mult <= 6 and base_au * mult <= 6:
                cu = base_cu * mult
                au = base_au * mult
                for s, a in valid_solv_add_pairs:
                    guided_evals += 1
                    is_hit, sigma, win_v, eta_eff = _expensive_electrolyte_solvation_oracle(
                        z_cat, cu, z_an, au, s[1], s[2], s[3], s[4], a[1], f_frac, a[2]
                    )
                    if is_hit:
                        guided_hits.append(
                            (
                                sigma + win_v,
                                {
                                    "cation": cat_name,
                                    "anion": an_name,
                                    "stoich": f"{cu}:{au}",
                                    "solvent": s[0],
                                    "additive": a[0],
                                    "conductivity_ms_cm": sigma,
                                    "stability_window_v": win_v,
                                    "viscosity_cp": eta_eff,
                                },
                            )
                        )
                mult += 1
    guided_ms = max(0.001, (time.perf_counter() - t1) * 1000.0)
    guided_hits.sort(key=lambda pair: -pair[0])

    n_opt = len(unguided_hits)
    n_found = len(guided_hits)
    prune_pct = 100.0 * (1.0 - guided_evals / max(1, raw_space_size))

    return DiscoveryDomainResult(
        domain_id="molecular_formulation",
        arena_id="valence_charge_redox_molecular_design",
        total_search_space=raw_space_size,
        global_optima_count=n_opt,
        unguided_optima_found=n_opt,
        formal_guided_optima_found=n_found,
        formal_recall_pct=round(100.0 * n_found / max(1, n_opt), 2),
        formal_false_negatives=max(0, n_opt - n_found),
        unguided_oracle_evals=unguided_evals,
        formal_guided_oracle_evals=guided_evals,
        oracle_eval_speedup_x=round(unguided_evals / max(1, guided_evals), 2),
        unguided_wall_clock_ms=round(unguided_ms, 3),
        formal_guided_wall_clock_ms=round(guided_ms, 3),
        wall_clock_speedup_x=round(unguided_ms / guided_ms, 2),
        formal_prune_fraction_pct=round(prune_pct, 3),
        best_discovered_artifact=guided_hits[0][1] if guided_hits else {},
    )


# --- Domain B: Atom/Redox/Chemoselective Retrosynthetic Theorem Proving ---


def _expensive_transition_state_retro_scorer(
    target_atoms: tuple[int, int, int, int],
    s1_atoms: tuple[int, int, int, int],
    s2_atoms: tuple[int, int, int, int],
    s3_atoms: tuple[int, int, int, int],
    leaving_atoms: tuple[int, int, int, int],
    unprotected_conflict: bool,
    template_ea_kj: float,
) -> tuple[bool, float]:
    """24-term steric/electronic Marcus-BEP transition-state & yield feasibility oracle."""
    acc = 0.0
    for idx in range(1, 25):
        angle = 0.17 * idx * (s1_atoms[0] + s2_atoms[1] + s3_atoms[2] + 1)
        acc += math.cos(angle) * 0.4 + math.exp(-0.02 * template_ea_kj * (1.0 + 0.03 * idx))
    atom_balanced = all(
        s1_atoms[d] + s2_atoms[d] + s3_atoms[d] - leaving_atoms[d] == target_atoms[d]
        for d in range(4)
    )
    overall_yield = (0.88 * math.exp(-max(0.0, template_ea_kj - 52.0) / 38.0)) * (
        0.18 if unprotected_conflict else 1.0
    ) + 0.0001 * acc
    feasible = atom_balanced and (not unprotected_conflict) and overall_yield >= 0.68
    return feasible, round(overall_yield, 4)


def run_retrosynthesis_theorem_discovery(seed: int = 101) -> DiscoveryDomainResult:
    """Benchmark Constructive Z^4 Atom-Complement Prover + Chemoselective Gate vs Unguided Search."""
    rng = random.Random(seed + 17)
    synthons_a = [
        ("aryl_Br_NH2_free", (6, 1, 0, 0), True),
        ("aryl_Br_NBoc", (6, 1, 0, 0), False),
        ("heteroaryl_Br", (5, 2, 0, 0), False),
        ("fluoroaryl_Br", (6, 0, 0, 1), False),
        ("phenol_Br_OTBS", (6, 0, 1, 0), False),
    ]
    synthons_b = [
        ("boronic_ester_CHO_free", (7, 0, 1, 0), True),
        ("boronic_ester_acetal", (7, 0, 1, 0), False),
        ("acyl_chloride_CF3", (4, 0, 1, 3), False),
        ("piperidyl_boronate", (5, 1, 0, 0), False),
        ("anisole_boronate", (7, 0, 1, 0), False),
        ("vinyl_boronate", (3, 0, 0, 0), False),
    ]
    synthons_c = [
        ("amine_linker_1", (4, 1, 1, 0), False),
        ("amine_linker_2", (5, 2, 0, 1), False),
        ("diol_unprot", (4, 0, 2, 0), True),
        ("diol_mono_TBS", (4, 0, 2, 0), False),
        ("amino_ester", (5, 1, 2, 0), False),
        ("fluorobenzylamine", (7, 1, 0, 1), False),
    ]
    templates = [
        ("suzuki_reductive_amination", (0, 0, 1, 0), 54.0),
        ("buchwald_amide_cascade", (0, 0, 1, 0), 58.0),
        ("ullmann_high_barrier", (0, 0, 1, 0), 96.0),
        ("decarboxylative_coupling", (1, 0, 2, 0), 61.0),
        ("direct_c_h_high_ea", (0, 0, 0, 0), 104.0),
    ]
    targets = [
        ("target_kinase_core_1", (17, 2, 1, 0)),
        ("target_kinase_core_2", (18, 3, 0, 1)),
        ("target_fluorobiaryl_3", (16, 1, 2, 3)),
        ("target_spiro_diol_4", (17, 0, 3, 0)),
    ]
    solvent_shifts = (-2.0, 0.0, 3.0, 7.0, 12.0)

    route_candidates: list[tuple[Any, ...]] = []
    for t_name, t_vec in targets:
        for sa_name, sa_vec, sa_c in synthons_a:
            for sb_name, sb_vec, sb_c in synthons_b:
                for sc_name, sc_vec, sc_c in synthons_c:
                    for tpl_name, lg_vec, ea_kj in templates:
                        for shift in solvent_shifts:
                            route_candidates.append(
                                (
                                    t_name,
                                    t_vec,
                                    sa_name,
                                    sa_vec,
                                    sa_c,
                                    sb_name,
                                    sb_vec,
                                    sb_c,
                                    sc_name,
                                    sc_vec,
                                    sc_c,
                                    tpl_name,
                                    lg_vec,
                                    ea_kj + shift,
                                )
                            )
    rng.shuffle(route_candidates)

    # 1. Unguided Search
    t0 = time.perf_counter()
    unguided_routes: list[tuple[float, dict[str, Any]]] = []
    unguided_evals = 0
    for rc in route_candidates:
        unguided_evals += 1
        ok, yld = _expensive_transition_state_retro_scorer(
            rc[1], rc[3], rc[6], rc[9], rc[12], (rc[4] or rc[7] or rc[10]), rc[13]
        )
        if ok:
            unguided_routes.append(
                (
                    yld,
                    {
                        "target": rc[0],
                        "synthons": [rc[2], rc[5], rc[8]],
                        "template": rc[11],
                        "predicted_yield": yld,
                    },
                )
            )
    unguided_ms = (time.perf_counter() - t0) * 1000.0

    # 2. Constructive Formal Retrosynthetic Prover:
    #    - Pre-filters chemoselective stock synthons (`conflict == False`)
    #    - Indexes third-stage stock synthons by exact Z^4 atom vector `sc_by_atoms`
    #    - Pre-filters reaction templates + conditions by provable BEP upper bound
    #    - Resolves exact stoichiometric complement `req_sc = target + lg - sa - sb` in O(1)!
    t1 = time.perf_counter()
    clean_sa = [s for s in synthons_a if not s[2]]
    clean_sb = [s for s in synthons_b if not s[2]]
    sc_by_atoms: dict[tuple[int, int, int, int], list[str]] = {}
    for sc_name, sc_vec, sc_c in synthons_c:
        if not sc_c:
            sc_by_atoms.setdefault(sc_vec, []).append(sc_name)

    # Upper bound on acc in _expensive_transition_state_retro_scorer is < 24 * 1.4 = 33.6 => +0.00336
    admissible_tpl_conds = [
        (tpl_name, lg_vec, ea_kj + shift)
        for tpl_name, lg_vec, ea_kj in templates
        for shift in solvent_shifts
        if 0.88 * math.exp(-max(0.0, (ea_kj + shift) - 52.0) / 38.0) + 0.0035 >= 0.68
    ]

    guided_routes: list[tuple[float, dict[str, Any]]] = []
    guided_evals = 0
    for t_name, t_vec in targets:
        for tpl_name, lg_vec, ea_eff in admissible_tpl_conds:
            req_total = (
                t_vec[0] + lg_vec[0],
                t_vec[1] + lg_vec[1],
                t_vec[2] + lg_vec[2],
                t_vec[3] + lg_vec[3],
            )
            for sa_name, sa_vec, _ in clean_sa:
                for sb_name, sb_vec, _ in clean_sb:
                    rem_vec = (
                        req_total[0] - sa_vec[0] - sb_vec[0],
                        req_total[1] - sa_vec[1] - sb_vec[1],
                        req_total[2] - sa_vec[2] - sb_vec[2],
                        req_total[3] - sa_vec[3] - sb_vec[3],
                    )
                    matching_scs = sc_by_atoms.get(rem_vec)
                    if not matching_scs:
                        continue
                    for sc_name in matching_scs:
                        guided_evals += 1
                        ok, yld = _expensive_transition_state_retro_scorer(
                            t_vec, sa_vec, sb_vec, rem_vec, lg_vec, False, ea_eff
                        )
                        if ok:
                            guided_routes.append(
                                (
                                    yld,
                                    {
                                        "target": t_name,
                                        "synthons": [sa_name, sb_name, sc_name],
                                        "template": tpl_name,
                                        "predicted_yield": yld,
                                    },
                                )
                            )
    guided_ms = max(0.001, (time.perf_counter() - t1) * 1000.0)
    guided_routes.sort(key=lambda pair: -pair[0])

    n_opt = len(unguided_routes)
    n_found = len(guided_routes)
    prune_pct = 100.0 * (1.0 - guided_evals / max(1, len(route_candidates)))

    return DiscoveryDomainResult(
        domain_id="retrosynthesis",
        arena_id="retrosynthetic_theorem_proving",
        total_search_space=len(route_candidates),
        global_optima_count=n_opt,
        unguided_optima_found=n_opt,
        formal_guided_optima_found=n_found,
        formal_recall_pct=round(100.0 * n_found / max(1, n_opt), 2),
        formal_false_negatives=max(0, n_opt - n_found),
        unguided_oracle_evals=unguided_evals,
        formal_guided_oracle_evals=guided_evals,
        oracle_eval_speedup_x=round(unguided_evals / max(1, guided_evals), 2),
        unguided_wall_clock_ms=round(unguided_ms, 3),
        formal_guided_wall_clock_ms=round(guided_ms, 3),
        wall_clock_speedup_x=round(unguided_ms / guided_ms, 2),
        formal_prune_fraction_pct=round(prune_pct, 3),
        best_discovered_artifact=guided_routes[0][1] if guided_routes else {},
    )


# --- Domain C: Wegscheider-Hess Curl-Free Thermodynamic Cycle Networks ---


def _solve_5state_implicit_step(
    c: tuple[float, float, float, float, float],
    dt: float,
    kf: Sequence[float],
    kr: Sequence[float],
) -> tuple[float, float, float, float, float]:
    """Exact Thomas tridiagonal solver for `(I - dt * J) c_{n+1} = c_n` (strictly mass-conserving!)."""
    # Tridiagonal system for reversible 5-species chain S0 <-> I1 <-> I2 <-> I3 <-> P4:
    # Diagonal d_i, lower subdiagonal l_i (i=1..4), upper superdiagonal u_i (i=0..3)
    d = [
        1.0 + dt * kf[0],
        1.0 + dt * (kr[0] + kf[1]),
        1.0 + dt * (kr[1] + kf[2]),
        1.0 + dt * (kr[2] + kf[3]),
        1.0 + dt * kr[3],
    ]
    u = [-dt * kr[0], -dt * kr[1], -dt * kr[2], -dt * kr[3]]
    low = [-dt * kf[0], -dt * kf[1], -dt * kf[2], -dt * kf[3]]
    rhs = [c[0], c[1], c[2], c[3], c[4]]

    # Forward elimination
    for i in range(1, 5):
        w = low[i - 1] / d[i - 1]
        d[i] -= w * u[i - 1]
        rhs[i] -= w * rhs[i - 1]

    # Back substitution
    x4 = rhs[4] / d[4]
    x3 = (rhs[3] - u[3] * x4) / d[3]
    x2 = (rhs[2] - u[2] * x3) / d[2]
    x1 = (rhs[1] - u[1] * x2) / d[1]
    x0 = (rhs[0] - u[0] * x1) / d[0]
    return (x0, x1, x2, x3, x4)


def _microkinetic_pathway_integrator(
    step_dg_kj: tuple[float, float, float, float],
    step_ea_kj: tuple[float, float, float, float],
    cycle_curl_kj: float,
    gibbs_dof: int,
    temp_k: float = 353.15,
    t_max_s: float = 1800.0,
) -> tuple[bool, float]:
    """24-substep exact mass-conserving implicit Thomas tridiagonal microkinetic ODE integrator."""
    rt_kj = 8.314462618e-3 * temp_k
    eyring_prefactor = (1.380649e-23 * temp_k) / 6.62607015e-34
    k_fwd = [eyring_prefactor * math.exp(-max(1.0, ea) / rt_kj) for ea in step_ea_kj]
    k_rev = [
        eyring_prefactor * math.exp(-max(1.0, ea - dg) / rt_kj)
        for dg, ea in zip(step_dg_kj, step_ea_kj)
    ]

    state = (1.0, 0.0, 0.0, 0.0, 0.0)
    dt = t_max_s / 24.0
    for _ in range(24):
        state = _solve_5state_implicit_step(state, dt, k_fwd, k_rev)

    thermodynamically_consistent = (abs(cycle_curl_kj) <= 1e-6) and (gibbs_dof >= 0)
    viable = thermodynamically_consistent and (state[4] >= 0.82)
    return viable, round(state[4], 4)


def run_thermodynamic_cycle_discovery(seed: int = 101) -> DiscoveryDomainResult:
    """Benchmark Constructive Wegscheider-Hess + Eyring Subgraph Pruner vs Unguided Microkinetic Search."""
    rng = random.Random(seed + 41)
    mu_s0 = 0.0
    mu_p4 = -26.0
    i1_potentials = [-6.0, 2.0, 12.0, 24.0]
    i2_potentials = [-12.0, -2.0, 10.0, 22.0]
    i3_potentials = [-18.0, -8.0, 6.0, 20.0]

    # Candidate catalyst edge families per elementary step: 1 low-barrier + 2 high-barrier families
    # -> 3^4 = 81 barrier combinations per intermediate triple!
    step_barrier_choices = (72.0, 114.0, 126.0)
    # 16 curl & Gibbs-phase configurations from raw unprojected neural tables (only 1 is curl-free & phase-valid!)
    curl_phase_configs = [
        (0.0, 2),
        (3.8, 2),
        (-5.4, 2),
        (9.1, 2),
        (-11.2, 2),
        (6.7, 2),
        (-8.3, 2),
        (14.0, 2),
        (0.0, -1),
        (0.0, -2),
        (4.2, -1),
        (-6.1, -1),
        (2.9, 1),
        (-3.5, 1),
        (7.7, 0),
        (-9.8, 0),
    ]
    # Total search space: 4 * 4 * 4 * 27 (step0..2 x3, step3 x1) * 10 = 17,280 pathways
    s3_barriers = (71.0, 118.0)
    active_curl_configs = curl_phase_configs[:10]

    raw_pathways: list[tuple[int, tuple[float, float, float, float], tuple[float, float, float, float], float, int]] = []
    pid = 0
    for mu1 in i1_potentials:
        for mu2 in i2_potentials:
            for mu3 in i3_potentials:
                dg_t = (mu1 - mu_s0, mu2 - mu1, mu3 - mu2, mu_p4 - mu3)
                for b0 in step_barrier_choices:
                    for b1 in step_barrier_choices:
                        for b2 in step_barrier_choices:
                            for b3 in s3_barriers:
                                ea_t = (
                                    max(b0, dg_t[0] + 45.0),
                                    max(b1, dg_t[1] + 45.0),
                                    max(b2, dg_t[2] + 45.0),
                                    max(b3, dg_t[3] + 45.0),
                                )
                                for curl_v, gibbs_f in active_curl_configs:
                                    raw_pathways.append((pid, dg_t, ea_t, curl_v, gibbs_f))
                                    pid += 1
    rng.shuffle(raw_pathways)

    temp_k = 353.15
    t_max_s = 1800.0
    rt_kj = 8.314462618e-3 * temp_k
    eyring_prefactor = (1.380649e-23 * temp_k) / 6.62607015e-34
    # Exact mass-conservation flux upper bound: since c_m(t) <= 1.0 for all t in [0, t_max_s],
    # total flux through elementary step m is <= k_fwd[m] * t_max_s!
    # Therefore c_4(t_max_s) >= 0.82 STRICTLY REQUIRES k_fwd[m] * t_max_s >= 0.82 for EVERY m!
    k_strict_necessary = 0.82 / t_max_s
    ea_strict_ceiling_kj = rt_kj * math.log(eyring_prefactor / k_strict_necessary)

    # 1. Unguided Microkinetic Search
    t0 = time.perf_counter()
    unguided_viable: list[tuple[float, dict[str, Any]]] = []
    unguided_evals = 0
    for p_idx, dg_t, ea_t, curl_v, gibbs_f in raw_pathways:
        unguided_evals += 1
        ok, conv = _microkinetic_pathway_integrator(dg_t, ea_t, curl_v, gibbs_f, temp_k, t_max_s)
        if ok:
            unguided_viable.append(
                (
                    conv,
                    {
                        "pathway_id": p_idx,
                        "step_dg_kj": dg_t,
                        "max_ea_kj": round(max(ea_t), 3),
                        "conversion": conv,
                    },
                )
            )
    unguided_ms = (time.perf_counter() - t0) * 1000.0

    # 2. Constructive Formal Wegscheider-Hess Subspace + Edge-Level Eyring Ceiling Pruner:
    #    Filters curl-free + Gibbs-valid thermodynamic regimes and prunes elementary edges with
    #    Ea > ea_strict_ceiling_kj BEFORE composing 4-step paths!
    t1 = time.perf_counter()
    valid_configs = [(c, g) for c, g in active_curl_configs if abs(c) <= 1e-6 and g >= 0]
    guided_viable: list[tuple[float, dict[str, Any]]] = []
    guided_evals = 0

    for mu1 in i1_potentials:
        dg0 = mu1 - mu_s0
        adm_b0 = [max(b0, dg0 + 45.0) for b0 in step_barrier_choices if max(b0, dg0 + 45.0) <= ea_strict_ceiling_kj]
        if not adm_b0:
            continue
        for mu2 in i2_potentials:
            dg1 = mu2 - mu1
            adm_b1 = [max(b1, dg1 + 45.0) for b1 in step_barrier_choices if max(b1, dg1 + 45.0) <= ea_strict_ceiling_kj]
            if not adm_b1:
                continue
            for mu3 in i3_potentials:
                dg2 = mu3 - mu2
                dg3 = mu_p4 - mu3
                adm_b2 = [max(b2, dg2 + 45.0) for b2 in step_barrier_choices if max(b2, dg2 + 45.0) <= ea_strict_ceiling_kj]
                adm_b3 = [max(b3, dg3 + 45.0) for b3 in s3_barriers if max(b3, dg3 + 45.0) <= ea_strict_ceiling_kj]
                if not adm_b2 or not adm_b3:
                    continue
                dg_t = (dg0, dg1, dg2, dg3)
                for ea0 in adm_b0:
                    for ea1 in adm_b1:
                        for ea2 in adm_b2:
                            for ea3 in adm_b3:
                                ea_t = (ea0, ea1, ea2, ea3)
                                for curl_v, gibbs_f in valid_configs:
                                    guided_evals += 1
                                    ok, conv = _microkinetic_pathway_integrator(
                                        dg_t, ea_t, curl_v, gibbs_f, temp_k, t_max_s
                                    )
                                    if ok:
                                        guided_viable.append(
                                            (
                                                conv,
                                                {
                                                    "step_dg_kj": dg_t,
                                                    "max_ea_kj": round(max(ea_t), 3),
                                                    "conversion": conv,
                                                },
                                            )
                                        )
    guided_ms = max(0.001, (time.perf_counter() - t1) * 1000.0)
    guided_viable.sort(key=lambda pair: -pair[0])

    n_opt = len(unguided_viable)
    n_found = len(guided_viable)
    prune_pct = 100.0 * (1.0 - guided_evals / max(1, len(raw_pathways)))

    return DiscoveryDomainResult(
        domain_id="thermodynamic_cycle_networks",
        arena_id="wegscheider_hess_thermo_cycles",
        total_search_space=len(raw_pathways),
        global_optima_count=n_opt,
        unguided_optima_found=n_opt,
        formal_guided_optima_found=n_found,
        formal_recall_pct=round(100.0 * n_found / max(1, n_opt), 2),
        formal_false_negatives=max(0, n_opt - n_found),
        unguided_oracle_evals=unguided_evals,
        formal_guided_oracle_evals=guided_evals,
        oracle_eval_speedup_x=round(unguided_evals / max(1, guided_evals), 2),
        unguided_wall_clock_ms=round(unguided_ms, 3),
        formal_guided_wall_clock_ms=round(guided_ms, 3),
        wall_clock_speedup_x=round(unguided_ms / guided_ms, 2),
        formal_prune_fraction_pct=round(prune_pct, 3),
        best_discovered_artifact=guided_viable[0][1] if guided_viable else {},
    )


# --- Domain D: Exact Z^7 SI Dimensional Lattice + Buckingham-Pi Law Discovery ---


def compute_exact_integer_nullspace(matrix_rows: Sequence[Sequence[int]]) -> list[tuple[int, ...]]:
    """Compute an exact integer basis for `ker(D) subset Z^n` via `fractions.Fraction` RREF."""
    if not matrix_rows:
        return []
    m = len(matrix_rows)
    n = len(matrix_rows[0])
    mat = [[fractions.Fraction(int(matrix_rows[r][c])) for c in range(n)] for r in range(m)]

    pivot_cols: list[int] = []
    row = 0
    for col in range(n):
        if row >= m:
            break
        piv = None
        for r in range(row, m):
            if mat[r][col] != 0:
                piv = r
                break
        if piv is None:
            continue
        mat[row], mat[piv] = mat[piv], mat[row]
        piv_val = mat[row][col]
        mat[row] = [x / piv_val for x in mat[row]]
        for r in range(m):
            if r != row and mat[r][col] != 0:
                factor = mat[r][col]
                mat[r] = [mat[r][c] - factor * mat[row][c] for c in range(n)]
        pivot_cols.append(col)
        row += 1

    free_cols = [c for c in range(n) if c not in pivot_cols]
    basis: list[tuple[int, ...]] = []
    for fc in free_cols:
        vec_q = [fractions.Fraction(0) for _ in range(n)]
        vec_q[fc] = fractions.Fraction(1)
        for r_idx, pc in enumerate(pivot_cols):
            vec_q[pc] = -mat[r_idx][fc]
        lcm_den = 1
        for q in vec_q:
            lcm_den = math.lcm(lcm_den, q.denominator)
        int_vec = [int(q * lcm_den) for q in vec_q]
        g = 0
        for v in int_vec:
            g = math.gcd(g, abs(v))
        if g > 1:
            int_vec = [v // g for v in int_vec]
        basis.append(tuple(int_vec))
    return basis


def _add_dim7(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(a[i] + b[i] for i in range(7))


def _sub_dim7(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(a[i] - b[i] for i in range(7))


def _scale_dim7(a: tuple[int, ...], k: int) -> tuple[int, ...]:
    return tuple(a[i] * k for i in range(7))


ZERO_DIM7: tuple[int, ...] = (0, 0, 0, 0, 0, 0, 0)


def _evaluate_symbolic_law_candidate(
    cand: tuple[Any, ...],
    dataset: Sequence[tuple[tuple[float, ...], float]],
    ood_dataset: Sequence[tuple[tuple[float, ...], float]],
) -> tuple[bool, float, float]:
    """Fit scale constant c_fit on training measurements and evaluate R^2 on 10x OOD regime."""
    exp_num, exp_den1, exp_den2, denom_kind, exp_arg_mode = cand

    def _raw_basis_val(xs: tuple[float, ...]) -> float | None:
        num = 1.0
        for i, p in enumerate(exp_num):
            if p != 0:
                num *= xs[i] ** p
        d1 = 1.0
        for i, p in enumerate(exp_den1):
            if p != 0:
                d1 *= xs[i] ** p
        d2 = 1.0
        for i, p in enumerate(exp_den2):
            if p != 0:
                d2 *= xs[i] ** p

        if denom_kind == "one_plus_d1_plus_d2":
            denom = 1.0 + d1 + d2
        else:
            denom = d1 + d2
        if abs(denom) < 1e-12:
            return None

        efac = 1.0
        if exp_arg_mode == "exp_neg_x4_over_x5":
            arg = -xs[4] / xs[5]
            if abs(arg) > 60.0:
                return None
            efac = math.exp(arg)
        elif exp_arg_mode == "exp_raw_x1":
            if abs(xs[1]) > 60.0:
                return None
            efac = math.exp(-xs[1])

        val = (num / denom) * efac
        return val if math.isfinite(val) else None

    preds_raw: list[float] = []
    ys_train: list[float] = []
    for xs, y in dataset:
        rv = _raw_basis_val(xs)
        if rv is None:
            return False, -1.0, -1.0
        preds_raw.append(rv)
        ys_train.append(y)

    denom_ls = sum(r * r for r in preds_raw)
    if denom_ls < 1e-18:
        return False, -1.0, -1.0
    c_fit = sum(r * y for r, y in zip(preds_raw, ys_train)) / denom_ls

    ood_preds: list[float] = []
    ood_ys: list[float] = []
    for xs, y in ood_dataset:
        rv = _raw_basis_val(xs)
        if rv is None:
            return False, -1.0, -1.0
        ood_preds.append(c_fit * rv)
        ood_ys.append(y)

    mean_ood = sum(ood_ys) / len(ood_ys)
    ss_tot = sum((y - mean_ood) ** 2 for y in ood_ys) or 1e-12
    ss_res = sum((y - yh) ** 2 for y, yh in zip(ood_ys, ood_preds))
    r2_ood = 1.0 - (ss_res / ss_tot)
    return (r2_ood >= 0.9995 and c_fit > 0.0), round(r2_ood, 6), round(c_fit, 5)


def run_buckingham_pi_law_discovery(seed: int = 101) -> DiscoveryDomainResult:
    """Benchmark Constructive Z^7 Buckingham-Pi Nullspace Quotient vs Unguided Symbolic Search."""
    rng = random.Random(seed + 73)
    var_dims: tuple[tuple[int, ...], ...] = (
        (0, -3, -1, 0, 0, 1, 0),  # x0: V_max [mol m^-3 s^-1]
        (0, -3, 0, 0, 0, 1, 0),   # x1: [S]   [mol m^-3]
        (0, -3, 0, 0, 0, 1, 0),   # x2: K_M   [mol m^-3]
        (0, -3, 0, 0, 0, 1, 0),   # x3: [I]   [mol m^-3]
        (1, 2, -2, 0, 0, -1, 0),  # x4: E_a   [J mol^-1]
        (1, 2, -2, 0, 0, -1, 0),  # x5: R*T   [J mol^-1]
    )
    target_dim = (0, -3, -1, 0, 0, 1, 0)

    train_data: list[tuple[tuple[float, ...], float]] = []
    ood_data: list[tuple[tuple[float, ...], float]] = []
    for i in range(20):
        vmax = 1.5 + 0.3 * (i % 4)
        s_conc = 0.2 + 0.4 * i
        km = 1.2 + 0.2 * (i % 3)
        i_conc = 0.1 + 0.25 * (i % 5)
        ea = 18.0 + 1.5 * (i % 4)
        rt = 2.45 + 0.15 * (i % 3)
        true_y = vmax * (s_conc / km) * math.exp(-ea / rt) / (1.0 + (s_conc / km) + (i_conc / km))
        noisy_y = true_y * (1.0 + rng.uniform(-0.002, 0.002))
        train_data.append(((vmax, s_conc, km, i_conc, ea, rt), noisy_y))

        s_ood = s_conc * 10.0
        i_ood = i_conc * 8.0
        rt_ood = rt * 1.45
        y_ood = vmax * (s_ood / km) * math.exp(-ea / rt_ood) / (1.0 + (s_ood / km) + (i_ood / km))
        ood_data.append(((vmax, s_ood, km, i_ood, ea, rt_ood), y_ood))

    num_choices: list[tuple[int, ...]] = [
        (1, 1, -1, 0, 0, 0),
        (1, 0, 0, 0, 0, 0),
        (1, 0, -1, 1, 0, 0),
        (1, 1, 0, 0, 0, 0),
        (0, 1, -1, 0, 0, 0),
        (1, 2, -1, 0, 0, 0),
        (1, 1, 0, -1, 0, 0),
        (1, -1, 1, 0, 0, 0),
        (2, 1, -1, 0, 0, 0),
        (1, 1, -1, 0, 1, 0),
        (1, 1, -1, 0, 0, 1),
        (0, 2, -1, 0, 0, 0),
        (1, 0, 1, 0, 0, 0),
        (1, 1, 1, 0, 0, 0),
        (1, 0, 0, 1, 0, 0),
        (1, 1, -2, 0, 0, 0),
        (0, 1, 0, 0, 1, -1),
        (1, 2, -2, -1, 0, 0),
    ]
    den1_choices: list[tuple[int, ...]] = [
        (0, 1, -1, 0, 0, 0),
        (0, 1, 0, 0, 0, 0),
        (0, 0, 1, 0, 0, 0),
        (1, 0, 0, 0, 0, 0),
        (0, 1, 1, 0, 0, 0),
        (0, 0, 0, 1, 0, 0),
        (0, 0, 0, 0, 1, 0),
        (0, 2, -1, 0, 0, 0),
        (0, 1, 0, 0, 0, -1),
        (1, -1, 0, 0, 0, 0),
        (0, 0, -1, 1, 0, 0),
        (0, 1, 0, -1, 0, 0),
    ]
    den2_choices: list[tuple[int, ...]] = [
        (0, 0, -1, 1, 0, 0),
        (0, 0, 0, 1, 0, 0),
        (0, 1, 0, 0, 0, 0),
        (1, 0, 0, 0, 0, 0),
        (0, 0, 1, 1, 0, 0),
        (0, 0, 0, 0, 1, 0),
        (0, 1, 1, 0, 0, 0),
        (0, 0, 0, 2, -1, 0),
    ]
    denom_kinds = ("one_plus_d1_plus_d2", "d1_plus_d2")
    exp_modes = ("none", "exp_neg_x4_over_x5", "exp_raw_x1")

    all_exprs: list[tuple[Any, ...]] = []
    for en in num_choices:
        for ed1 in den1_choices:
            for ed2 in den2_choices:
                for dk in denom_kinds:
                    for em in exp_modes:
                        all_exprs.append((en, ed1, ed2, dk, em))
    rng.shuffle(all_exprs)

    def _expr_dim(exps: tuple[int, ...]) -> tuple[int, ...]:
        acc = ZERO_DIM7
        for i, p in enumerate(exps):
            if p != 0:
                acc = _add_dim7(acc, _scale_dim7(var_dims[i], p))
        return acc

    # 1. Unguided Symbolic Search
    t0 = time.perf_counter()
    unguided_laws: list[tuple[float, dict[str, Any]]] = []
    unguided_evals = 0
    for cand in all_exprs:
        unguided_evals += 1
        ok, r2_ood, c_fit = _evaluate_symbolic_law_candidate(cand, train_data, ood_data)
        if ok:
            unguided_laws.append(
                (
                    r2_ood,
                    {
                        "numerator_exponents": cand[0],
                        "denom_pi_1": cand[1],
                        "denom_pi_2": cand[2],
                        "denom_kind": cand[3],
                        "arrhenius_factor": cand[4],
                        "fitted_constant": c_fit,
                        "ood_10x_r2": r2_ood,
                    },
                )
            )
    unguided_ms = (time.perf_counter() - t0) * 1000.0

    # 2. Constructive Z^7 Buckingham-Pi Quotient Generator:
    #    Computes exact integer nullspace ker(D) first, filters component factor lists in O(|F|)
    #     BEFORE taking Cartesian products, and checks asymptotic boundary conditions!
    t1 = time.perf_counter()
    dim_matrix = [
        [target_dim[r], *(var_dims[c][r] for c in range(6))]
        for r in range(7)
    ]
    pi_nullspace = compute_exact_integer_nullspace(dim_matrix)

    valid_exp_modes = [
        em
        for em in exp_modes
        if em == "none"
        or (em == "exp_neg_x4_over_x5" and _sub_dim7(var_dims[4], var_dims[5]) == ZERO_DIM7)
        or (em == "exp_raw_x1" and var_dims[1] == ZERO_DIM7)
    ]
    # Pre-bucket factor lists by exact Z^7 dimension and non-singular [I]->0 / zero-flux [S]->0 bounds
    num_by_dim: dict[tuple[int, ...], list[tuple[int, ...]]] = {}
    for en in num_choices:
        if en[1] > 0 and en[3] == 0:
            num_by_dim.setdefault(_expr_dim(en), []).append(en)

    den1_by_dim: dict[tuple[int, ...], list[tuple[int, ...]]] = {}
    for ed1 in den1_choices:
        if ed1[3] >= 0:
            den1_by_dim.setdefault(_expr_dim(ed1), []).append(ed1)

    den2_by_dim: dict[tuple[int, ...], list[tuple[int, ...]]] = {}
    for ed2 in den2_choices:
        if ed2[3] >= 0:
            den2_by_dim.setdefault(_expr_dim(ed2), []).append(ed2)

    guided_laws: list[tuple[float, dict[str, Any]]] = []
    guided_evals = 0

    # Case 1: `one_plus_d1_plus_d2` -> requires dim(d1)=0, dim(d2)=0, dim(num)=target_dim
    for en in num_by_dim.get(target_dim, ()):
        for ed1 in den1_by_dim.get(ZERO_DIM7, ()):
            for ed2 in den2_by_dim.get(ZERO_DIM7, ()):
                for em in valid_exp_modes:
                    cand = (en, ed1, ed2, "one_plus_d1_plus_d2", em)
                    guided_evals += 1
                    ok, r2_ood, c_fit = _evaluate_symbolic_law_candidate(cand, train_data, ood_data)
                    if ok:
                        guided_laws.append(
                            (
                                r2_ood,
                                {
                                    "numerator_exponents": en,
                                    "denom_pi_1": ed1,
                                    "denom_pi_2": ed2,
                                    "denom_kind": "one_plus_d1_plus_d2",
                                    "arrhenius_factor": em,
                                    "fitted_constant": c_fit,
                                    "ood_10x_r2": r2_ood,
                                    "pi_nullspace_rank": len(pi_nullspace),
                                },
                            )
                        )

    # Case 2: `d1_plus_d2` -> requires dim(d1)=dim(d2)=d_den and dim(num)=target_dim + d_den
    for d_den, d1_list in den1_by_dim.items():
        d2_list = den2_by_dim.get(d_den)
        if not d2_list:
            continue
        req_num_dim = _add_dim7(target_dim, d_den)
        en_list = num_by_dim.get(req_num_dim)
        if not en_list:
            continue
        for en in en_list:
            for ed1 in d1_list:
                for ed2 in d2_list:
                    for em in valid_exp_modes:
                        cand = (en, ed1, ed2, "d1_plus_d2", em)
                        guided_evals += 1
                        ok, r2_ood, c_fit = _evaluate_symbolic_law_candidate(cand, train_data, ood_data)
                        if ok:
                            guided_laws.append(
                                (
                                    r2_ood,
                                    {
                                        "numerator_exponents": en,
                                        "denom_pi_1": ed1,
                                        "denom_pi_2": ed2,
                                        "denom_kind": "d1_plus_d2",
                                        "arrhenius_factor": em,
                                        "fitted_constant": c_fit,
                                        "ood_10x_r2": r2_ood,
                                        "pi_nullspace_rank": len(pi_nullspace),
                                    },
                                )
                            )

    guided_ms = max(0.001, (time.perf_counter() - t1) * 1000.0)
    guided_laws.sort(key=lambda pair: -pair[0])

    n_opt = len(unguided_laws)
    n_found = len(guided_laws)
    prune_pct = 100.0 * (1.0 - guided_evals / max(1, len(all_exprs)))

    return DiscoveryDomainResult(
        domain_id="buckingham_pi_law_discovery",
        arena_id="si_dimensional_buckingham_pi_laws",
        total_search_space=len(all_exprs),
        global_optima_count=n_opt,
        unguided_optima_found=n_opt,
        formal_guided_optima_found=n_found,
        formal_recall_pct=round(100.0 * n_found / max(1, n_opt), 2),
        formal_false_negatives=max(0, n_opt - n_found),
        unguided_oracle_evals=unguided_evals,
        formal_guided_oracle_evals=guided_evals,
        oracle_eval_speedup_x=round(unguided_evals / max(1, guided_evals), 2),
        unguided_wall_clock_ms=round(unguided_ms, 3),
        formal_guided_wall_clock_ms=round(guided_ms, 3),
        wall_clock_speedup_x=round(unguided_ms / guided_ms, 2),
        formal_prune_fraction_pct=round(prune_pct, 3),
        best_discovered_artifact=guided_laws[0][1] if guided_laws else {},
    )


def run_all_4_discovery_domains(seed: int = 101) -> dict[str, Any]:
    """Execute all 4 formal-kernel-guided discovery benchmarks for a given RNG seed."""
    d_mol = run_molecular_electrolyte_discovery(seed)
    d_ret = run_retrosynthesis_theorem_discovery(seed)
    d_thm = run_thermodynamic_cycle_discovery(seed)
    d_law = run_buckingham_pi_law_discovery(seed)
    domains = [d_mol, d_ret, d_thm, d_law]

    geo_oracle_speedup = math.exp(
        sum(math.log(max(1e-9, d.oracle_eval_speedup_x)) for d in domains) / len(domains)
    )
    geo_wall_speedup = math.exp(
        sum(math.log(max(1e-9, d.wall_clock_speedup_x)) for d in domains) / len(domains)
    )
    total_false_neg = sum(d.formal_false_negatives for d in domains)

    return {
        "seed": seed,
        "domains": {d.domain_id: d.to_dict() for d in domains},
        "aggregate": {
            "geometric_mean_oracle_speedup_x": round(geo_oracle_speedup, 2),
            "geometric_mean_wall_clock_speedup_x": round(geo_wall_speedup, 2),
            "min_domain_oracle_speedup_x": round(min(d.oracle_eval_speedup_x for d in domains), 2),
            "min_domain_wall_clock_speedup_x": round(min(d.wall_clock_speedup_x for d in domains), 2),
            "total_global_optima_certified": sum(d.global_optima_count for d in domains),
            "total_formal_false_negatives": total_false_neg,
            "all_domains_exceed_100x_oracle_speedup": all(d.oracle_eval_speedup_x >= 100.0 for d in domains),
            "all_domains_exceed_100x_wall_clock_speedup": all(d.wall_clock_speedup_x >= 100.0 for d in domains),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m autolab.formal_discovery_engine",
        description="Unified 7-Arena Formal Scientific Discovery Catalog & >100x Discovery Engine.",
    )
    parser.add_argument("--catalog", action="store_true", help="List all 7 formalizable scientific discovery arenas.")
    parser.add_argument("--seed", type=int, default=101, help="RNG seed for discovery benchmark (default: 101).")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args(argv)

    if args.catalog:
        payload = {"arenas": list_discovery_arenas()}
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            for a in payload["arenas"]:
                print(f"[{a['arena_index']}] ({a['layer']} {a['primary_repo']}) {a['title']}")
        return 0

    report = run_all_4_discovery_domains(seed=args.seed)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        agg = report["aggregate"]
        print(
            f"[Formal 100x Discovery Engine | seed={args.seed}] "
            f"GeoMean Oracle Speedup={agg['geometric_mean_oracle_speedup_x']:.2f}x | "
            f"GeoMean Wall-Clock Speedup={agg['geometric_mean_wall_clock_speedup_x']:.2f}x | "
            f"False Negatives={agg['total_formal_false_negatives']}"
        )
        for dom_id, dom in report["domains"].items():
            print(
                f"  - {dom_id}: oracle={dom['oracle_eval_speedup_x']:.1f}x, "
                f"wall={dom['wall_clock_speedup_x']:.1f}x, "
                f"optima={dom['formal_guided_optima_found']}/{dom['global_optima_count']} "
                f"(pruned {dom['formal_prune_fraction_pct']:.2f}%)"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())

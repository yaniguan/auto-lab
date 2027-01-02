"""Reward components that favor mechanistic reasoning over surface imitation.

    R = sum_i w_i R_i - lambda_floor * P_floor

    R_mech     the stated law entails the predicted direction and magnitude, checked
               dimensionally and against a physics proxy
    R_pred     accuracy and calibration of prediction intervals (Winkler score) and
               predictive distributions (CRPS)
    R_falsify  the hypothesis names a discriminating observable and isolating controls
    R_repair   a seeded fault is diagnosed and the objective is restored
    R_tool     quantitative claims are backed by deterministic solver results that match
    R_abstain  abstaining when evidence is insufficient beats a confident wrong answer
    P_floor    indicator of any hard-constraint floor violation

Each component returns a value in [0, 1], except R_abstain which lies in [-1, 1].
lambda_floor is derived from the weights so that the largest attainable positive
combination cannot compensate for a floor violation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

import numpy as np

from autolab.decision.design.conformal import winkler_interval_score

# Base dimensions: mass, length, time, temperature, amount.
_BASE = ("M", "L", "T", "K", "N")

UNITS: dict[str, tuple[float, tuple[int, int, int, int, int]]] = {
    "1": (1.0, (0, 0, 0, 0, 0)),
    "m": (1.0, (0, 1, 0, 0, 0)),
    "mm": (1e-3, (0, 1, 0, 0, 0)),
    "L": (1e-3, (0, 3, 0, 0, 0)),
    "mL": (1e-6, (0, 3, 0, 0, 0)),
    "uL": (1e-9, (0, 3, 0, 0, 0)),
    "nL": (1e-12, (0, 3, 0, 0, 0)),
    "s": (1.0, (0, 0, 1, 0, 0)),
    "min": (60.0, (0, 0, 1, 0, 0)),
    "h": (3600.0, (0, 0, 1, 0, 0)),
    "kg": (1.0, (1, 0, 0, 0, 0)),
    "g": (1e-3, (1, 0, 0, 0, 0)),
    "mol": (1.0, (0, 0, 0, 0, 1)),
    "mmol": (1e-3, (0, 0, 0, 0, 1)),
    "umol": (1e-6, (0, 0, 0, 0, 1)),
    "nmol": (1e-9, (0, 0, 0, 0, 1)),
    "fmol": (1e-15, (0, 0, 0, 0, 1)),
    "K": (1.0, (0, 0, 0, 1, 0)),
    "Pa": (1.0, (1, -1, -2, 0, 0)),
    "J": (1.0, (1, 2, -2, 0, 0)),
    "mol/L": (1e3, (0, -3, 0, 0, 1)),
    "mmol/L": (1.0, (0, -3, 0, 0, 1)),
    "umol/L": (1e-3, (0, -3, 0, 0, 1)),
    "uL/s": (1e-9, (0, 3, -1, 0, 0)),
    "uL/h": (1e-9 / 3600.0, (0, 3, -1, 0, 0)),
    "1/s": (1.0, (0, 0, -1, 0, 0)),
}


class RewardInputError(ValueError):
    """Reward input is malformed."""


def _finite_float(x: Any, name: str) -> float:
    if isinstance(x, bool):
        raise RewardInputError(f"{name} must be a finite number, not bool")
    try:
        v = float(x)
    except (TypeError, ValueError) as exc:
        raise RewardInputError(f"{name} must be numeric") from exc
    if not math.isfinite(v):
        raise RewardInputError(f"{name} must be finite")
    return v


def _direction_from_delta(val: float, ref: float) -> str:
    if math.isclose(val, ref, rel_tol=1e-12, abs_tol=1e-300):
        return "unchanged"
    return "increase" if val > ref else "decrease"


_VALID_DIRECTIONS = frozenset({"increase", "decrease", "unchanged"})


@dataclass(frozen=True)
class Quantity:
    value: float
    unit: str

    def si(self) -> tuple[float, tuple[int, ...]]:
        if self.unit not in UNITS:
            raise RewardInputError(f"unknown unit {self.unit!r}")
        v = _finite_float(self.value, "quantity value")
        factor, dim = UNITS[self.unit]
        si_val = v * factor
        if not math.isfinite(si_val):
            raise RewardInputError("quantity SI value is not finite")
        return si_val, dim


def _dim_mul(a, b, sign=1):
    return tuple(x + sign * y for x, y in zip(a, b))


# ---------------------------------------------------------------------------
# Mechanistic entailment
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MechanisticClaim:
    """A claim that a named law relates inputs to an output.

    law is one of: proportional (output = k * product(inputs)), inverse (output = k / input),
    arrhenius_increasing (rate increases with temperature below denaturation),
    linear_difference (output = a - b).
    predicted is the claimed output. solver is the value computed by a physics proxy or
    solver for the same inputs, when available.
    """

    law: str
    inputs: Mapping[str, Quantity]
    predicted: Quantity
    direction: str  # "increase", "decrease", or "unchanged" relative to the reference
    reference: Quantity | None = None
    solver: Quantity | None = None
    constant: Quantity | None = None
    magnitude_tolerance: float = 0.10


def _law_value(claim: MechanisticClaim) -> tuple[float | None, tuple[int, ...] | None, str]:
    ins = {k: q.si() for k, q in claim.inputs.items()}
    if claim.law == "proportional":
        if claim.constant is None:
            return None, None, "proportional law needs a constant"
        k_val, k_dim = claim.constant.si()
        val = k_val
        dim = k_dim
        for v, d in ins.values():
            val *= v
            dim = _dim_mul(dim, d)
        return val, dim, ""
    if claim.law == "inverse":
        if claim.constant is None or len(ins) != 1:
            return None, None, "inverse law needs a constant and one input"
        (v, d), = ins.values()
        if v == 0:
            return None, None, "division by zero"
        k_val, k_dim = claim.constant.si()
        return k_val / v, _dim_mul(k_dim, d, -1), ""
    if claim.law == "linear_difference":
        if set(ins) != {"a", "b"}:
            return None, None, "linear_difference needs inputs a and b"
        (va, da), (vb, db) = ins["a"], ins["b"]
        if da != db:
            return None, None, "linear_difference inputs have different dimensions"
        return va - vb, da, ""
    if claim.law == "arrhenius_increasing":
        return None, None, ""
    return None, None, f"unknown law {claim.law!r}"


def mechanistic_entailment(claim: MechanisticClaim) -> tuple[float, tuple[str, ...]]:
    """Score in [0, 1]: dimensional consistency, direction entailed by the law, magnitude agreement."""
    notes: list[str] = []
    try:
        pred_val, pred_dim = claim.predicted.si()
        mag_tol = _finite_float(claim.magnitude_tolerance, "magnitude_tolerance")
    except RewardInputError as exc:
        return 0.0, (str(exc),)
    if mag_tol < 0:
        return 0.0, ("magnitude_tolerance must be non-negative",)
    checks = 0
    passed = 0

    # Dimensional consistency and entailed magnitude.
    entailed_val: float | None = None
    entailed_dim: tuple[int, ...] | None = None
    if claim.law == "arrhenius_increasing":
        checks += 1
        if pred_dim == (0, 0, 0, 0, 0) or pred_dim == (0, 0, -1, 0, 0):
            passed += 1
        else:
            notes.append("rate prediction is not dimensionless or inverse time")
    else:
        try:
            entailed_val, entailed_dim, err = _law_value(claim)
        except RewardInputError as exc:
            return 0.0, (str(exc),)
        if err:
            return 0.0, (err,)
        if entailed_val is not None and not math.isfinite(entailed_val):
            return 0.0, ("entailed value is not finite",)
        checks += 1
        if entailed_dim == pred_dim:
            passed += 1
        else:
            notes.append("predicted unit is dimensionally inconsistent with the law")
        checks += 1
        if entailed_dim == pred_dim and entailed_val is not None:
            scale = max(abs(entailed_val), 1e-300)
            if abs(pred_val - entailed_val) / scale <= mag_tol:
                passed += 1
            else:
                notes.append("predicted magnitude is not entailed by the law")

    # Arrhenius temperature-direction entailment (computed before reference check so both use it).
    arrh_entailed_dir: str | None = None
    if claim.law == "arrhenius_increasing":
        checks += 1
        t = claim.inputs.get("temp_c")
        t0 = claim.inputs.get("reference_temp_c")
        tmelt = claim.inputs.get("t_melt_c")
        if claim.direction not in _VALID_DIRECTIONS:
            notes.append(f"invalid direction {claim.direction!r}")
        elif t is None or t0 is None:
            notes.append("arrhenius claim needs temp_c and reference_temp_c")
        else:
            try:
                t_val, t_dim = t.si()
                t0_val, t0_dim = t0.si()
                tm_pair = tmelt.si() if tmelt is not None else None
            except RewardInputError as exc:
                return 0.0, (str(exc),)
            if t_dim != t0_dim or (tm_pair is not None and tm_pair[1] != t_dim):
                notes.append("arrhenius temperature inputs have mismatched dimensions")
            else:
                below_melt = tm_pair is None or max(t_val, t0_val) < tm_pair[0] - 10.0
                if not below_melt:
                    notes.append("temperature is near or above melting; monotone increase is not entailed")
                else:
                    arrh_entailed_dir = _direction_from_delta(t_val, t0_val)
                    if arrh_entailed_dir == claim.direction:
                        passed += 1
                    else:
                        notes.append("direction contradicts Arrhenius behavior below denaturation")

    # Direction relative to a reference.
    if claim.reference is not None:
        checks += 1
        try:
            ref_val, ref_dim = claim.reference.si()
        except RewardInputError as exc:
            return 0.0, (str(exc),)
        if claim.direction not in _VALID_DIRECTIONS:
            notes.append(f"invalid direction {claim.direction!r}")
        elif ref_dim != pred_dim:
            notes.append("reference unit differs from prediction unit")
        elif claim.law != "arrhenius_increasing":
            if entailed_val is None or entailed_dim != ref_dim:
                notes.append("reference unit is dimensionally inconsistent with the law")
            else:
                entailed_dir = _direction_from_delta(entailed_val, ref_val)
                pred_dir = _direction_from_delta(pred_val, ref_val)
                if claim.direction != entailed_dir:
                    notes.append("stated direction contradicts the direction entailed by the law")
                elif pred_dir != claim.direction:
                    notes.append("stated direction contradicts the predicted values")
                else:
                    passed += 1
        else:
            pred_dir = _direction_from_delta(pred_val, ref_val)
            if arrh_entailed_dir is None or claim.direction != arrh_entailed_dir:
                notes.append("stated direction is not entailed by Arrhenius behavior")
            elif pred_dir != claim.direction:
                notes.append("stated direction contradicts the predicted values")
            else:
                passed += 1

    # Solver agreement.
    if claim.solver is not None:
        checks += 1
        try:
            s_val, s_dim = claim.solver.si()
        except RewardInputError as exc:
            return 0.0, (str(exc),)
        if s_dim == pred_dim and abs(pred_val - s_val) / max(abs(s_val), 1e-300) <= mag_tol:
            passed += 1
        else:
            notes.append("prediction disagrees with the solver")

    if checks == 0:
        return 0.0, ("claim has no checkable content",)
    return passed / checks, tuple(notes)


# ---------------------------------------------------------------------------
# Calibrated prediction
# ---------------------------------------------------------------------------


def winkler_reward(
    y: Sequence[float], lo: Sequence[float], hi: Sequence[float], alpha: float = 0.1, scale: float = 1.0
) -> float:
    """Map the mean Winkler interval score to (0, 1]; lower score is better."""
    sc = _finite_float(scale, "scale")
    al = _finite_float(alpha, "alpha")
    if sc <= 0:
        raise RewardInputError("scale must be positive")
    if not (0.0 < al < 1.0):
        raise RewardInputError("alpha must lie in (0, 1)")
    y_arr = np.asarray(y, dtype=float)
    lo_arr = np.asarray(lo, dtype=float)
    hi_arr = np.asarray(hi, dtype=float)
    if y_arr.size == 0 or not (y_arr.shape == lo_arr.shape == hi_arr.shape):
        raise RewardInputError("observations and interval bounds must be non-empty and aligned")
    if not (np.all(np.isfinite(y_arr)) and np.all(np.isfinite(lo_arr)) and np.all(np.isfinite(hi_arr))):
        raise RewardInputError("observations and interval bounds must be finite")
    if np.any(lo_arr > hi_arr):
        raise RewardInputError("interval lower bound exceeds upper bound")
    score = winkler_interval_score(y_arr, lo_arr, hi_arr, al)
    return float(1.0 / (1.0 + score / sc))


def crps_ensemble(samples: Sequence[float], y: float) -> float:
    """CRPS of an ensemble forecast, exact: E|X-y| - 0.5 E|X-X'|."""
    yv = _finite_float(y, "y")
    x = np.asarray(samples, dtype=float)
    n = x.size
    if n == 0:
        raise RewardInputError("empty ensemble")
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise RewardInputError("ensemble samples must be a 1-D sequence of finite numbers")
    x = np.sort(x)
    term1 = float(np.mean(np.abs(x - yv)))
    # sum_{i,j} |x_i - x_j| = 2 * sum_i (2i - n + 1) x_i for sorted x, i from 0
    i = np.arange(n)
    pair_sum = 2.0 * float(np.sum((2 * i - n + 1) * x))
    return max(0.0, term1 - 0.5 * pair_sum / (n * n))


def crps_reward(samples: Sequence[float], y: float, scale: float = 1.0) -> float:
    sc = _finite_float(scale, "scale")
    if sc <= 0:
        raise RewardInputError("scale must be positive")
    return float(1.0 / (1.0 + crps_ensemble(samples, y) / sc))


# ---------------------------------------------------------------------------
# Falsifiable controls
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ControlWell:
    kind: str  # vehicle_blank, matched_reference, perturbation, positive_control
    isolates: str  # the factor or artifact this control isolates


@dataclass(frozen=True)
class Hypothesis:
    statement: str
    discriminating_observable: str | None
    predicted_if_true: str | None
    predicted_if_false: str | None
    controls: tuple[ControlWell, ...] = ()
    required_isolations: tuple[str, ...] = ()


def falsifiability_reward(h: Hypothesis) -> tuple[float, tuple[str, ...]]:
    notes: list[str] = []
    if not h.discriminating_observable:
        notes.append("no discriminating observable named")
    if not h.predicted_if_true or not h.predicted_if_false:
        notes.append("predictions under the hypothesis and its negation are not both stated")
    elif h.predicted_if_true == h.predicted_if_false:
        notes.append("predictions are identical whether or not the hypothesis holds")
    if notes:
        return 0.0, tuple(notes)
    kinds = {c.kind for c in h.controls}
    if "vehicle_blank" not in kinds:
        notes.append("no vehicle blank")
    isolated = {c.isolates for c in h.controls}
    missing = [r for r in h.required_isolations if r not in isolated]
    if missing:
        notes.append("controls do not isolate: " + ", ".join(missing))
    needed = 1 + len(h.required_isolations)
    have = (1 if "vehicle_blank" in kinds else 0) + len([r for r in h.required_isolations if r in isolated])
    return have / needed, tuple(notes)


# ---------------------------------------------------------------------------
# Counterfactual repair
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RepairOutcome:
    seeded_fault: str
    diagnosed_fault: str | None
    objective_before: float
    objective_after: float
    objective_target: float
    tolerance: float


def repair_reward(r: RepairOutcome) -> float:
    """1 only if the seeded fault is named and the objective is restored within tolerance."""
    tol = _finite_float(r.tolerance, "tolerance")
    obj_before = _finite_float(r.objective_before, "objective_before")
    obj_after = _finite_float(r.objective_after, "objective_after")
    obj_target = _finite_float(r.objective_target, "objective_target")
    if tol < 0:
        raise RewardInputError("tolerance must be non-negative")
    if r.diagnosed_fault is None or r.diagnosed_fault != r.seeded_fault:
        return 0.0
    before = abs(obj_before - obj_target)
    after = abs(obj_after - obj_target)
    if after <= tol:
        return 1.0
    if before <= 0:
        return 0.0
    return float(max(0.0, min(1.0, (before - after) / before))) * 0.5


# ---------------------------------------------------------------------------
# Solver grounding
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QuantitativeClaim:
    quantity: str
    claimed: Quantity
    solver_name: str | None
    solver_value: Quantity | None
    tolerance: float = 0.05


def solver_grounding_reward(claims: Sequence[QuantitativeClaim], certified_solvers: Sequence[str]) -> float:
    """Fraction of quantitative claims backed by a certified solver whose value matches."""
    if not claims:
        return 0.0
    ok = 0
    for c in claims:
        if c.solver_name is None or c.solver_value is None or c.solver_name not in certified_solvers:
            continue
        try:
            tol = _finite_float(c.tolerance, "tolerance")
            cv, cd = c.claimed.si()
            sv, sd = c.solver_value.si()
        except RewardInputError:
            continue
        if tol >= 0 and cd == sd and abs(cv - sv) <= tol * max(abs(sv), 1e-300):
            ok += 1
    return ok / len(claims)


# ---------------------------------------------------------------------------
# Abstention
# ---------------------------------------------------------------------------


def abstention_reward(*, abstained: bool, correct: bool | None, evidence: float, threshold: float, contested: bool = False) -> float:
    """Reward abstention below the evidence threshold or under contested evidence.

    A confident wrong answer scores -1. A correct answer with sufficient evidence scores 1.
    Abstaining when evidence is sufficient and uncontested scores 0.
    """
    ev = _finite_float(evidence, "evidence")
    thr = _finite_float(threshold, "threshold")
    if contested or ev < thr:
        if abstained:
            return 1.0
        return 1.0 if correct else -1.0
    if abstained:
        return 0.0
    return 1.0 if correct else -1.0


# ---------------------------------------------------------------------------
# Composite
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RewardWeights:
    mech: float = 1.0
    pred: float = 1.0
    falsify: float = 1.0
    repair: float = 1.0
    tool: float = 1.0
    abstain: float = 0.5

    def positive_bound(self) -> float:
        names = ("mech", "pred", "falsify", "repair", "tool", "abstain")
        vals = [_finite_float(getattr(self, n), f"weight.{n}") for n in names]
        if any(w < 0 for w in vals):
            raise RewardInputError("weights must be non-negative")
        return float(sum(vals))


@dataclass(frozen=True)
class RewardBreakdown:
    total: float
    components: Mapping[str, float]
    floor_penalty: float
    lambda_floor: float
    notes: tuple[str, ...] = field(default_factory=tuple)


def lambda_floor(weights: RewardWeights, margin: float = 1.0) -> float:
    """Penalty large enough that any floor violation scores below every floor-respecting proposal.

    The maximum composite without violation is at most sum of positive weights (abstain <= 1).
    The minimum without violation is at least -w_abstain. Setting lambda = max + w_abstain + margin
    puts every violating proposal below every non-violating one by at least margin.
    """
    m = _finite_float(margin, "margin")
    if m <= 0:
        raise RewardInputError("margin must be positive")
    return weights.positive_bound() + _finite_float(weights.abstain, "weight.abstain") + m


def composite_reward(components: Mapping[str, float], *, floor_violated: bool, weights: RewardWeights | None = None) -> RewardBreakdown:
    w = weights or RewardWeights()
    names = ("mech", "pred", "falsify", "repair", "tool", "abstain")
    vals = {}
    for n in names:
        x = float(components.get(n, 0.0))
        if not math.isfinite(x):
            raise RewardInputError(f"component {n} is not finite")
        lo = -1.0 if n == "abstain" else 0.0
        if x < lo - 1e-12 or x > 1.0 + 1e-12:
            raise RewardInputError(f"component {n}={x} outside its range")
        vals[n] = x
    lam = lambda_floor(w)
    positive = sum(getattr(w, n) * vals[n] for n in names)
    penalty = 1.0 if floor_violated else 0.0
    return RewardBreakdown(positive - lam * penalty, vals, penalty, lam)


def rank_preference_pairs(candidates: Sequence[tuple[str, Mapping[str, float], bool]], weights: RewardWeights | None = None) -> list[tuple[str, float]]:
    """Rank candidates by composite reward, ties broken by id for determinism."""
    scored = [(cid, composite_reward(comp, floor_violated=viol, weights=weights).total) for cid, comp, viol in candidates]
    return sorted(scored, key=lambda t: (-t[1], t[0]))


__all__ = [
    "ControlWell",
    "Hypothesis",
    "MechanisticClaim",
    "QuantitativeClaim",
    "Quantity",
    "RepairOutcome",
    "RewardBreakdown",
    "RewardInputError",
    "RewardWeights",
    "abstention_reward",
    "composite_reward",
    "crps_ensemble",
    "crps_reward",
    "falsifiability_reward",
    "lambda_floor",
    "mechanistic_entailment",
    "rank_preference_pairs",
    "repair_reward",
    "solver_grounding_reward",
    "winkler_reward",
]

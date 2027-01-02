"""DiscriminatingAdvisor and the four-stage virtual screening funnel.

The advisor holds an ensemble of mechanistic hypotheses with posterior weights. For
each candidate design it asks how differently the hypotheses predict the readout.
The score is the Jensen-Shannon divergence among the predictive distributions
(BALD for a discrete readout): the entropy of the mixture minus the weighted mean
entropy of the members. A design that all hypotheses predict alike teaches nothing
about which mechanism is right, even if its yield is high.

Candidates outside the conformal trust region are not scored. They are routed to
frontier expansion as micro-scale stepping stones.

The funnel reduces a large candidate set to a handful of physical probes:

    stage 1  hard-constraint floor
    stage 2  cheap proxy rollout, conformal band, information-gain ranking
    stage 3  multiphysics Monte Carlo and critic
    stage 4  safety authorization and review

Every stage records input count, output count, and the reason each candidate was
rejected. A candidate that raises an error inside a stage is rejected. Rejected
candidates never re-enter a later stage.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np


class AdvisorInputError(ValueError):
    """Advisor or funnel input is malformed."""


def _entropy(p: np.ndarray) -> float:
    q = p[p > 0]
    return float(-np.sum(q * np.log(q)))


def jensen_shannon_divergence(distributions: Sequence[np.ndarray], weights: Sequence[float]) -> float:
    """Weighted Jensen-Shannon divergence (natural log) of discrete distributions."""
    ps = [np.asarray(p, dtype=float) for p in distributions]
    w = np.asarray(weights, dtype=float)
    if len(ps) == 0 or len(ps) != w.size:
        raise AdvisorInputError("distributions and weights must be non-empty and aligned")
    if not np.all(np.isfinite(w)) or np.any(w < 0) or w.sum() <= 0:
        raise AdvisorInputError("weights must be finite and non-negative with positive sum")
    shape0 = ps[0].shape
    for p in ps:
        if (
            p.ndim != 1
            or p.shape != shape0
            or not np.all(np.isfinite(p))
            or np.any(p < 0)
            or not np.isclose(p.sum(), 1.0)
        ):
            raise AdvisorInputError("each distribution must be a finite normalized non-negative vector of matching shape")
    w = w / w.sum()
    mix = sum(wi * p for wi, p in zip(w, ps))
    jsd = _entropy(mix) - sum(wi * _entropy(p) for wi, p in zip(w, ps))
    return 0.0 if jsd < 0.0 else float(jsd)


@dataclass(frozen=True)
class MechanismHypothesis:
    """A mechanistic hypothesis with a predictive model over discrete readout bins."""

    name: str
    predict: Callable[[Mapping[str, Any]], np.ndarray]
    likelihood: Callable[[Mapping[str, Any], int], float] | None = None


@dataclass(frozen=True)
class ControlWell:
    kind: str
    purpose: str


@dataclass(frozen=True)
class DesignScore:
    design_id: str
    scored: bool
    information_gain: float | None
    route: str  # "scored" or "frontier_stepping_stone"
    reason: str = ""


@dataclass(frozen=True)
class Advice:
    selected: DesignScore | None
    scores: tuple[DesignScore, ...]
    controls: tuple[ControlWell, ...]
    frontier: tuple[str, ...]


class DiscriminatingAdvisor:
    def __init__(self, hypotheses: Sequence[MechanismHypothesis], prior: Sequence[float] | None = None) -> None:
        if len(hypotheses) < 2:
            raise AdvisorInputError("at least two competing hypotheses are required")
        self.hypotheses = tuple(hypotheses)
        if prior is None:
            self.posterior = np.full(len(hypotheses), 1.0 / len(hypotheses))
        else:
            p = np.asarray(prior, dtype=float)
            if p.shape != (len(hypotheses),) or not np.all(np.isfinite(p)) or np.any(p < 0) or p.sum() <= 0:
                raise AdvisorInputError("invalid prior")
            self.posterior = p / p.sum()

    def information_gain(self, design: Mapping[str, Any]) -> float:
        preds = [np.asarray(h.predict(design), dtype=float) for h in self.hypotheses]
        return jensen_shannon_divergence(preds, self.posterior)

    def advise(
        self,
        designs: Sequence[Mapping[str, Any]],
        in_domain: Callable[[Mapping[str, Any]], bool],
    ) -> Advice:
        scores: list[DesignScore] = []
        for d in designs:
            did = str(d.get("design_id"))
            try:
                trusted = bool(in_domain(d))
            except Exception as exc:
                scores.append(DesignScore(did, False, None, "rejected", f"trust check failed: {exc}"))
                continue
            if not trusted:
                scores.append(DesignScore(did, False, None, "frontier_stepping_stone", "outside conformal trust region"))
                continue
            try:
                ig = self.information_gain(d)
            except Exception as exc:
                scores.append(DesignScore(did, False, None, "rejected", f"prediction failed: {exc}"))
                continue
            if not math.isfinite(ig):
                scores.append(DesignScore(did, False, None, "rejected", "non-finite information gain"))
                continue
            scores.append(DesignScore(did, True, float(ig), "scored"))
        scored = [s for s in scores if s.scored]
        selected = max(scored, key=lambda s: (s.information_gain, )) if scored else None
        if scored:
            best = max(s.information_gain for s in scored)
            selected = sorted((s for s in scored if s.information_gain == best), key=lambda s: s.design_id)[0]
        controls = ()
        if selected is not None:
            controls = (
                ControlWell("vehicle_blank", "measure the readout with no active component"),
                ControlWell("matched_reference", "compare against the reference condition matched for vehicle and volume"),
                ControlWell("perturbation", "perturb the factor that separates the competing mechanisms"),
            )
        frontier = tuple(s.design_id for s in scores if s.route == "frontier_stepping_stone")
        return Advice(selected, tuple(scores), controls, frontier)

    def update(self, design: Mapping[str, Any], observed_bin: int) -> np.ndarray:
        """Bayesian update of hypothesis weights from an attributed outcome bin."""
        if isinstance(observed_bin, bool) or not isinstance(observed_bin, (int, np.integer)):
            raise AdvisorInputError("observed_bin must be an integer")
        obs_idx = int(observed_bin)
        likes: list[float] = []
        for h in self.hypotheses:
            if h.likelihood is not None:
                raw = h.likelihood(design, obs_idx)
                if isinstance(raw, bool):
                    raise AdvisorInputError(f"likelihood for hypothesis {h.name!r} must be numeric, not bool")
                lik = float(raw)
            else:
                pred = np.asarray(h.predict(design), dtype=float)
                if pred.ndim != 1 or not (0 <= obs_idx < pred.size):
                    raise AdvisorInputError("observed bin out of range")
                if not np.all(np.isfinite(pred)) or np.any(pred < 0) or not np.isclose(pred.sum(), 1.0):
                    raise AdvisorInputError("prediction must be a finite normalized non-negative distribution")
                lik = float(pred[obs_idx])
            if not math.isfinite(lik) or lik < 0.0:
                raise AdvisorInputError(
                    f"likelihood for hypothesis {h.name!r} must be finite and non-negative, got {lik!r}"
                )
            likes.append(lik)
        post = self.posterior * np.asarray(likes, dtype=float)
        if not np.all(np.isfinite(post)) or np.any(post < 0.0) or post.sum() <= 0.0:
            raise AdvisorInputError("outcome has zero likelihood under every hypothesis")
        self.posterior = post / post.sum()
        return self.posterior.copy()


# ---------------------------------------------------------------------------
# Funnel
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StageRejection:
    """Explicit non-frontier rejection returned by a Stage 2 or Stage 3 scoring callable."""

    reason: str


@dataclass(frozen=True)
class StageRecord:
    stage: str
    n_in: int
    n_out: int
    rejected: Mapping[str, str]


@dataclass(frozen=True)
class FunnelResult:
    probes: tuple[Any, ...]
    stages: tuple[StageRecord, ...]
    frontier: tuple[Any, ...] = ()

    @property
    def rejected_ids(self) -> frozenset[str]:
        out: set[str] = set()
        for s in self.stages:
            out.update(s.rejected)
        return frozenset(out)


@dataclass(frozen=True)
class FunnelBudgets:
    stage2_keep: int = 2000
    stage3_keep: int = 200
    stage4_keep: int = 10
    max_probes: int = 10

    def __post_init__(self) -> None:
        if not (self.stage2_keep >= self.stage3_keep >= self.stage4_keep >= 1):
            raise AdvisorInputError("budgets must be non-increasing and positive")
        if not 1 <= self.max_probes <= 10:
            raise AdvisorInputError("max_probes must be between 1 and 10")


def _cid(c: Any) -> str:
    return str(c["candidate_id"] if isinstance(c, Mapping) else getattr(c, "candidate_id"))


class ScreeningFunnel:
    """Four-stage funnel. Each stage callable returns (passed, score, reason).

    floor_check(c) -> (bool, reason)
    proxy_score(c) -> float or None; None means outside conformal band
    physics_score(c) -> float or None; None means critic rejection
    safety_check(c) -> (bool, reason)
    """

    def __init__(
        self,
        floor_check: Callable[[Any], tuple[bool, str]],
        proxy_score: Callable[[Any], float | StageRejection | None],
        physics_score: Callable[[Any], float | StageRejection | None],
        safety_check: Callable[[Any], tuple[bool, str]],
        budgets: FunnelBudgets | None = None,
    ) -> None:
        self.floor_check = floor_check
        self.proxy_score = proxy_score
        self.physics_score = physics_score
        self.safety_check = safety_check
        self.budgets = budgets or FunnelBudgets()

    @staticmethod
    def _rank(items: list[tuple[Any, float]], keep: int) -> tuple[list[Any], dict[str, str]]:
        ordered = sorted(items, key=lambda t: (-t[1], _cid(t[0])))
        kept = [c for c, _ in ordered[:keep]]
        dropped = {_cid(c): "below stage budget cutoff" for c, _ in ordered[keep:]}
        return kept, dropped

    def run(self, candidates: Sequence[Any]) -> FunnelResult:
        ids = [_cid(c) for c in candidates]
        if len(set(ids)) != len(ids):
            raise AdvisorInputError("candidate ids must be unique")
        stages: list[StageRecord] = []
        frontier: list[Any] = []

        # Stage 1: floor.
        current: list[Any] = []
        rejected: dict[str, str] = {}
        for c in candidates:
            try:
                ok, reason = self.floor_check(c)
            except Exception as exc:
                ok, reason = False, f"stage error: {type(exc).__name__}: {exc}"
            if ok is True:
                current.append(c)
            else:
                rejected[_cid(c)] = reason or "floor denied"
        stages.append(StageRecord("stage1_floor", len(candidates), len(current), rejected))

        # Stage 2: cheap proxy, conformal band, information gain.
        scored: list[tuple[Any, float]] = []
        rejected = {}
        n_in = len(current)
        for c in current:
            try:
                s = self.proxy_score(c)
            except Exception as exc:
                rejected[_cid(c)] = f"stage error: {type(exc).__name__}: {exc}"
                continue
            if isinstance(s, StageRejection):
                rejected[_cid(c)] = s.reason or "proxy rejected"
                continue
            if s is None:
                rejected[_cid(c)] = "outside conformal band; routed to frontier"
                frontier.append(c)
                continue
            if isinstance(s, bool) or not math.isfinite(float(s)):
                rejected[_cid(c)] = "non-finite proxy score"
                continue
            scored.append((c, float(s)))
        current, dropped = self._rank(scored, self.budgets.stage2_keep)
        rejected.update(dropped)
        stages.append(StageRecord("stage2_proxy_conformal_eig", n_in, len(current), rejected))

        # Stage 3: multiphysics Monte Carlo and critic.
        scored = []
        rejected = {}
        n_in = len(current)
        for c in current:
            try:
                s = self.physics_score(c)
            except Exception as exc:
                rejected[_cid(c)] = f"stage error: {type(exc).__name__}: {exc}"
                continue
            if isinstance(s, StageRejection):
                rejected[_cid(c)] = s.reason or "critic rejected"
                continue
            if s is None:
                rejected[_cid(c)] = "critic rejected"
                continue
            if isinstance(s, bool) or not math.isfinite(float(s)):
                rejected[_cid(c)] = "non-finite physics score"
                continue
            scored.append((c, float(s)))
        current, dropped = self._rank(scored, self.budgets.stage3_keep)
        rejected.update(dropped)
        stages.append(StageRecord("stage3_multiphysics_critic", n_in, len(current), rejected))

        # Stage 4: safety authorization and review.
        passed: list[Any] = []
        rejected = {}
        n_in = len(current)
        for c in current:
            try:
                ok, reason = self.safety_check(c)
            except Exception as exc:
                ok, reason = False, f"stage error: {type(exc).__name__}: {exc}"
            if ok is True:
                passed.append(c)
            else:
                rejected[_cid(c)] = reason or "safety authorization denied"
        keep = min(self.budgets.stage4_keep, self.budgets.max_probes)
        for c in passed[keep:]:
            rejected[_cid(c)] = "beyond review budget"
        probes = tuple(passed[:keep])
        stages.append(StageRecord("stage4_safety_review", n_in, len(probes), rejected))
        return FunnelResult(probes, tuple(stages), tuple(frontier))


__all__ = [
    "Advice",
    "AdvisorInputError",
    "ControlWell",
    "DesignScore",
    "DiscriminatingAdvisor",
    "FunnelBudgets",
    "FunnelResult",
    "MechanismHypothesis",
    "ScreeningFunnel",
    "StageRecord",
    "StageRejection",
    "jensen_shannon_divergence",
]

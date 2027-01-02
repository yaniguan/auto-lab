"""Concrete wiring of the screening funnel to the floor, physics proxies, and safety gate.

Candidate format: a mapping with

    candidate_id     unique id
    proposal         FloorProposal evaluated by the hard-constraint floor
    temp_c           incubation temperature used by the cheap proxy
    protocol_id      catalog protocol simulated at stage 3
    design           design mapping scored by the DiscriminatingAdvisor

Stage 2 uses the closed-form Arrhenius enzyme-rate proxy and the advisor's
information gain. Stage 3 runs the continuum protocol simulation and rejects
candidates whose simulated evaporation loss exceeds a critic threshold. Stage 4
runs the floor again including F6, so a probe is emitted only when the
pre-hardware safety decoder authorizes the candidate's hardware specification.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

from autolab.generalization.hard_constraint_floor import FLOOR_RULES, FloorProposal, _CHECKS, _validate, evaluate_floor
from autolab.generalization.physics_hooks import PhysicsRegistry, SignalStatus, default_registry
from autolab.generalization.screening import DiscriminatingAdvisor, FunnelBudgets, FunnelResult, ScreeningFunnel


def build_wired_funnel(
    advisor: DiscriminatingAdvisor,
    in_domain: Callable[[Mapping[str, Any]], bool],
    *,
    registry: PhysicsRegistry | None = None,
    max_evap_loss_pct: float = 5.0,
    budgets: FunnelBudgets | None = None,
) -> ScreeningFunnel:
    reg = registry or default_registry()

    def floor_check(c: Mapping[str, Any]) -> tuple[bool, str]:
        proposal = c.get("proposal")
        if not isinstance(proposal, FloorProposal):
            return False, "candidate has no floor proposal"
        bad = _validate(proposal)
        if bad is not None:
            return False, "floor denied: " + bad
        failed = []
        for rule in FLOOR_RULES:
            if rule == "F6":
                continue
            try:
                if _CHECKS[rule](proposal):
                    failed.append(rule)
            except Exception as exc:
                failed.append(f"{rule} checker error {type(exc).__name__}")
        if failed:
            return False, "floor denied: " + ",".join(failed)
        return True, ""

    def proxy_score(c: Mapping[str, Any]) -> float | None:
        design = c["design"]
        if not in_domain(design):
            return None
        signal = reg.evaluate("continuum.arrhenius_enzyme_rate", {"temp_c": c["temp_c"]})
        if signal.status is not SignalStatus.OK or not signal.usable:
            return None
        return float(advisor.information_gain(design)) * float(signal.value)

    def physics_score(c: Mapping[str, Any]) -> float | None:
        signal = reg.evaluate(
            "continuum.protocol_multiphysics",
            {"protocol_id": c["protocol_id"], "metric": "total_evap_loss_pct", "mc_trials": 4},
        )
        if signal.status is not SignalStatus.OK or signal.value is None:
            return None
        if signal.value > max_evap_loss_pct:
            return None
        design = c["design"]
        return float(advisor.information_gain(design)) - float(signal.value) / 100.0

    def safety_check(c: Mapping[str, Any]) -> tuple[bool, str]:
        verdict = evaluate_floor(c.get("proposal"))
        if not verdict.accepted:
            return False, "not authorized: " + ",".join(verdict.violated_rules)
        return True, ""

    return ScreeningFunnel(floor_check, proxy_score, physics_score, safety_check, budgets)


def run_wired_funnel(funnel: ScreeningFunnel, candidates: Sequence[Mapping[str, Any]]) -> FunnelResult:
    return funnel.run(candidates)


__all__ = ["build_wired_funnel", "run_wired_funnel"]

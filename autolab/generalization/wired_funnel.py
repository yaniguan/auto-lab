"""Concrete wiring of the screening funnel to the floor, physics proxies, and safety gate.

Candidate format: a mapping with

    candidate_id     unique id
    proposal         FloorProposal evaluated by the hard-constraint floor
    temp_c           incubation temperature used by the cheap proxy (bound to proposal.ir when incubating)
    protocol_id      optional protocol id (must match proposal.ir.name when supplied)
    design           design mapping scored by the DiscriminatingAdvisor

Stage 2 uses the closed-form Arrhenius enzyme-rate proxy and the advisor's
information gain. Proxy out-of-envelope/error results reject the candidate
rather than routing it into the conformal frontier. Stage 3 compiles and
simulates the candidate's own proposal.ir through the continuum multiphysics
simulator and rejects candidates whose simulated evaporation loss exceeds a
critic threshold or whose protocol_id mismatches proposal.ir.name. Stage 4 runs
the full floor including F6 (binding ir <-> hardware_spec and checking the
pre-hardware safety decoder without Try-Again repair).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Sequence

from autolab.generalization.hard_constraint_floor import (
    FLOOR_RULES,
    FloorProposal,
    _CHECKS,
    _fuzzy_wf,
    _schedule,
    _validate,
    evaluate_floor,
)
from autolab.generalization.physics_hooks import PhysicsRegistry, SignalStatus, default_registry
from autolab.generalization.screening import (
    DiscriminatingAdvisor,
    FunnelBudgets,
    FunnelResult,
    ScreeningFunnel,
    StageRejection,
)
from autolab.protoir_v1 import (
    OpCentrifuge,
    OpInc,
    OpMakeUpToVol,
    OpMix,
    OpReflux,
    OpSeal,
    OpXfer,
    ProtoIRv1,
)


def ir_to_protocol_definition(ir: ProtoIRv1) -> Any:
    """Compile a ProtoIRv1 schedule into a ProtocolDefinition for Stage 3 simulation."""
    from autolab.virtual_world.protocol_multiphysics_sim import CanonicalStep, ProtocolDefinition

    wname = {w.well_id: w.name for w in ir.wells}
    cur_vol_nl = {w.well_id: w.init_vol_nl for w in ir.wells}
    sealed = {w.well_id: bool(w.sealed) for w in ir.wells}
    steps: list[CanonicalStep] = []
    step_idx = 0

    for st in _schedule(ir):
        op = st.op
        if isinstance(op, OpSeal):
            sealed[op.well] = True
        elif isinstance(op, OpXfer):
            vol_nl = op.vol_nl.defuzz_core if _fuzzy_wf(op.vol_nl) else int(op.vol_nl.core_lo)
            steps.append(
                CanonicalStep(
                    step_index=step_idx,
                    op="transfer",
                    instrument="liquid_handler",
                    source=wname.get(op.src, f"well_{op.src}"),
                    dest=wname.get(op.dst, f"well_{op.dst}"),
                    volume_ul=vol_nl / 1000.0,
                )
            )
            step_idx += 1
            if op.src in cur_vol_nl:
                cur_vol_nl[op.src] -= vol_nl
            if op.dst in cur_vol_nl:
                cur_vol_nl[op.dst] += vol_nl
        elif isinstance(op, OpMix):
            reps = op.strokes.core_lo if _fuzzy_wf(op.strokes) else int(op.strokes.core_lo)
            well_vol_ul = max(20.0, cur_vol_nl.get(op.well, 40_000) / 2000.0)
            steps.append(
                CanonicalStep(
                    step_index=step_idx,
                    op="mix",
                    instrument="liquid_handler",
                    source=wname.get(op.well, f"well_{op.well}"),
                    dest=wname.get(op.well, f"well_{op.well}"),
                    volume_ul=well_vol_ul,
                    mix_cycles=max(1, reps),
                )
            )
            step_idx += 1
        elif isinstance(op, OpInc):
            temp_c = (op.temp_deci_c.defuzz_core if _fuzzy_wf(op.temp_deci_c) else op.temp_deci_c.core_lo) / 10.0
            dur_s = float(op.dur_s.defuzz_core if _fuzzy_wf(op.dur_s) else op.dur_s.core_lo)
            steps.append(
                CanonicalStep(
                    step_index=step_idx,
                    op="incubate",
                    instrument="incubator",
                    source=wname.get(op.well, f"well_{op.well}"),
                    dest=wname.get(op.well, f"well_{op.well}"),
                    volume_ul=0.0,
                    temp_c=temp_c,
                    duration_s=dur_s,
                    sealed=sealed.get(op.well, False),
                )
            )
            step_idx += 1
        elif isinstance(op, OpReflux):
            temp_c = (op.temp_deci_c.defuzz_core if _fuzzy_wf(op.temp_deci_c) else op.temp_deci_c.core_lo) / 10.0
            dur_s = float(op.dur_s.defuzz_core if _fuzzy_wf(op.dur_s) else op.dur_s.core_lo)
            steps.append(
                CanonicalStep(
                    step_index=step_idx,
                    op="incubate",
                    instrument="incubator",
                    source=wname.get(op.well, f"well_{op.well}"),
                    dest=wname.get(op.well, f"well_{op.well}"),
                    volume_ul=0.0,
                    temp_c=temp_c,
                    duration_s=dur_s,
                    sealed=True,
                )
            )
            step_idx += 1
        elif isinstance(op, OpCentrifuge):
            dur_s = float(op.dur_s.defuzz_core if _fuzzy_wf(op.dur_s) else op.dur_s.core_lo)
            rcf = float(op.rcf_xg.defuzz_core if _fuzzy_wf(op.rcf_xg) else op.rcf_xg.core_lo)
            steps.append(
                CanonicalStep(
                    step_index=step_idx,
                    op="spin",
                    instrument="centrifuge",
                    source=wname.get(op.well, f"well_{op.well}"),
                    dest=wname.get(op.well, f"well_{op.well}"),
                    volume_ul=0.0,
                    duration_s=dur_s,
                    rpm_or_rcf=rcf,
                    sealed=sealed.get(op.well, True),
                )
            )
            step_idx += 1
        elif isinstance(op, OpMakeUpToVol):
            target_nl = op.target_vol_nl.defuzz_core if _fuzzy_wf(op.target_vol_nl) else op.target_vol_nl.core_lo
            add_nl = max(0, target_nl - cur_vol_nl.get(op.well, 0))
            steps.append(
                CanonicalStep(
                    step_index=step_idx,
                    op="transfer",
                    instrument="liquid_handler",
                    source=f"reservoir:{op.solvent}",
                    dest=wname.get(op.well, f"well_{op.well}"),
                    volume_ul=add_nl / 1000.0,
                )
            )
            step_idx += 1
            cur_vol_nl[op.well] = target_nl

    if not steps:
        first_well = ir.wells[0].name if ir.wells else "well_0"
        steps.append(
            CanonicalStep(
                step_index=0,
                op="incubate",
                instrument="incubator",
                source=first_well,
                dest=first_well,
                volume_ul=0.0,
                temp_c=25.0,
                duration_s=60.0,
                sealed=False,
            )
        )

    reservoirs = {w.name: w.init_vol_nl / 1000.0 for w in ir.wells if w.init_vol_nl > 0}
    return ProtocolDefinition(
        protocol_id=ir.name or "protoir_v1",
        title=ir.name or "protoir_v1",
        family="biochem_twins",
        family_label="ProtoIRv1",
        source_path=f"protoir_v1:{ir.name or 'unnamed'}",
        plate_format=96,
        kinetic_regime="michaelis_menten",
        readout_unit="AU",
        wavelength_nm=562,
        has_seeded_fault=False,
        steps=tuple(steps),
        initial_reservoirs_ul=reservoirs,
    )


def _temp_matches_ir(ir: ProtoIRv1, temp_c: float) -> bool:
    inc_ranges = [
        (st.op.temp_deci_c.supp_lo / 10.0, st.op.temp_deci_c.supp_hi / 10.0)
        for st in ir.steps
        if isinstance(st.op, (OpInc, OpReflux)) and _fuzzy_wf(st.op.temp_deci_c)
    ]
    if not inc_ranges:
        return True
    return any(lo - 1e-6 <= temp_c <= hi + 1e-6 for lo, hi in inc_ranges)


def build_wired_funnel(
    advisor: DiscriminatingAdvisor,
    in_domain: Callable[[Mapping[str, Any]], bool],
    *,
    registry: PhysicsRegistry | None = None,
    max_evap_loss_pct: float = 5.0,
    budgets: FunnelBudgets | None = None,
    gate: Callable[[Any, Sequence[Any]], Any] | None = None,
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

    def proxy_score(c: Mapping[str, Any]) -> float | StageRejection | None:
        design = c["design"]
        if not in_domain(design):
            return None
        proposal = c.get("proposal")
        raw_temp = c.get("temp_c")
        if isinstance(raw_temp, bool) or not isinstance(raw_temp, (int, float)) or not math.isfinite(float(raw_temp)):
            return StageRejection("invalid temp_c for Arrhenius proxy")
        temp_c = float(raw_temp)
        if isinstance(proposal, FloorProposal) and not _temp_matches_ir(proposal.ir, temp_c):
            return StageRejection(f"temp_c={temp_c} does not match proposal.ir incubation temperature")
        signal = reg.evaluate("continuum.arrhenius_enzyme_rate", {"temp_c": temp_c})
        if signal.status is not SignalStatus.OK or not signal.usable:
            return StageRejection(f"proxy {signal.status.value}: {signal.detail}")
        return float(advisor.information_gain(design)) * float(signal.value)

    def physics_score(c: Mapping[str, Any]) -> float | StageRejection | None:
        proposal = c.get("proposal")
        if not isinstance(proposal, FloorProposal):
            return StageRejection("candidate has no floor proposal")
        pid = c.get("protocol_id")
        if pid is not None and pid != proposal.ir.name:
            return StageRejection(
                f"unbound protocol_id {pid!r} does not match proposal.ir.name {proposal.ir.name!r}"
            )
        pdef = ir_to_protocol_definition(proposal.ir)
        signal = reg.evaluate(
            "continuum.protocol_multiphysics",
            {
                "protocol": pdef,
                "protocol_id": pdef.protocol_id,
                "metric": "total_evap_loss_pct",
                "mc_trials": 4,
            },
        )
        if signal.status is not SignalStatus.OK or not signal.usable or signal.value is None:
            return StageRejection(f"multiphysics proxy {signal.status.value}: {signal.detail}")
        if signal.value > max_evap_loss_pct:
            return StageRejection(
                f"simulated evaporation loss {signal.value:.3f}% exceeds limit {max_evap_loss_pct:.3f}%"
            )
        design = c["design"]
        return float(advisor.information_gain(design)) - float(signal.value) / 100.0

    def safety_check(c: Mapping[str, Any]) -> tuple[bool, str]:
        verdict = evaluate_floor(c.get("proposal"), gate=gate)
        if not verdict.accepted:
            return False, "not authorized: " + ",".join(verdict.violated_rules)
        return True, ""

    return ScreeningFunnel(floor_check, proxy_score, physics_score, safety_check, budgets)


def run_wired_funnel(funnel: ScreeningFunnel, candidates: Sequence[Mapping[str, Any]]) -> FunnelResult:
    return funnel.run(candidates)


__all__ = ["build_wired_funnel", "ir_to_protocol_definition", "run_wired_funnel"]

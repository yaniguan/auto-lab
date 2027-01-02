"""Pre-execution Critic closed-loop for automated wet-lab protocols.

Evaluates a draft protocol through three independent gates before hardware dispatch:
  1. Multiphysics & protocol safety checks (evaporation, mixing, volume conservation,
     tip hygiene, reagent/labware thermal & solvent compatibility, Z' proxy, slosh/ZMP).
  2. Formal / Lean 4 invariant verification via the verdict-only audit_protocol and FuzzyLabIR
     (honestly reporting Lean 4 binary availability without fabricating proofs).
  3. LabWorldJEPA uncertainty & conformal out-of-distribution (OOD) gating.

Provides `run_critic_loop` so a lab brain (YLM, planner callback, or deterministic
rule-based reviser) can iteratively revise a draft protocol until it passes all gates
or escalates to human review.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
import json
import subprocess
from typing import Any, Callable, Literal, Mapping

from autolab.protocol.fuzzy_lean_ir import (
    compile_and_verify_fuzzy_ir,
    find_fuzzy_lean_binary,
    transpile_protocol_to_lean,
)
from autolab.virtual_world.protocol_multiphysics_sim import (
    CanonicalStep,
    LABWARE_MATERIAL_CATALOG,
    ProtocolDefinition,
    REAGENT_CATALOG,
    audit_protocol,
    compute_evaporation_rate_ul_s,
    compute_mixing_homogeneity,
    simulate_protocol_multiphysics,
)
from autolab.world_model.ledger import RolloutLedger
from autolab.world_model.sim2real_bridge import (
    encode_protocol_steps_to_wm_arrays,
    evaluate_protocol_sim2real_rollout,
)

GateDecision = Literal["approve_for_wetlab", "revise", "human_review_required"]

_KNOWN_OPS: frozenset[str] = frozenset(
    {
        "transfer",
        "aspirate",
        "dispense",
        "mix",
        "incubate",
        "heat",
        "cool",
        "thermocycle",
        "spin",
        "centrifuge",
        "measure",
        "read",
        "pick_up_tip",
        "drop_tip",
        "move_plate",
        "seal",
        "unseal",
        "wash",
        "magnetic_engage",
    }
)


@dataclass
class CriticThresholds:
    """Configurable thresholds for the three pre-execution Critic gates."""

    max_evap_pct: float = 8.0
    min_mixing_index: float = 0.50
    min_assay_z_prime: float = 0.45
    max_slosh_ratio: float = 0.95
    min_zmp_margin_mm: float = 10.0
    max_step_uncertainty: float = 0.065
    max_latent_drift: float = 0.15


@dataclass
class CriticReport:
    """Structured pre-execution verdict and actionable feedback for the lab brain."""

    passed: bool
    gate_decision: GateDecision
    violations: list[dict[str, Any]] = field(default_factory=list)
    bottlenecks: list[dict[str, Any]] = field(default_factory=list)
    high_uncertainty_steps: list[dict[str, Any]] = field(default_factory=list)
    suggested_patches: list[dict[str, Any]] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    formal_verification: dict[str, Any] = field(default_factory=dict)
    world_model_gate: dict[str, Any] = field(default_factory=dict)
    feedback_for_brain: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CriticLoopResult:
    """Outcome of running the iterative Critic -> Brain revision loop."""

    approved: bool
    final_decision: GateDecision
    iterations: int
    final_protocol: dict[str, Any]
    final_report: CriticReport
    history: list[dict[str, Any]] = field(default_factory=list)
    logged_run_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "approved": self.approved,
            "final_decision": self.final_decision,
            "iterations": self.iterations,
            "final_protocol": self.final_protocol,
            "final_report": self.final_report.to_dict(),
            "history": self.history,
            "logged_run_ids": self.logged_run_ids,
        }


def protocol_to_dict(protocol: ProtocolDefinition | Mapping[str, Any] | str) -> dict[str, Any]:
    """Normalize a ProtocolDefinition, dict, or JSON string into a canonical dict."""
    if isinstance(protocol, str):
        parsed = json.loads(protocol)
        if not isinstance(parsed, dict):
            raise ValueError("Protocol JSON must decode to an object.")
        return protocol_to_dict(parsed)

    if isinstance(protocol, ProtocolDefinition):
        steps = [
            {
                "step_index": int(s.step_index),
                "op": str(s.op),
                "instrument": str(s.instrument),
                "source": str(s.source),
                "dest": str(s.dest),
                "volume_ul": float(s.volume_ul),
                "mix_cycles": int(s.mix_cycles),
                "target_temp_c": float(s.temp_c),
                "duration_s": float(s.duration_s),
                "rpm_or_rcf": float(s.rpm_or_rcf),
                "wavelength_nm": int(s.wavelength_nm),
                "read_mode": str(s.read_mode),
                "sealed": bool(s.sealed),
                "new_tip": bool(s.new_tip),
                "pipette_model": str(s.pipette_model),
                "note": str(s.note),
            }
            for s in protocol.steps
        ]
        return {
            "protocol_id": protocol.protocol_id,
            "title": protocol.title,
            "family": protocol.family,
            "family_label": protocol.family_label,
            "plate_format": int(protocol.plate_format),
            "kinetic_regime": protocol.kinetic_regime,
            "readout_unit": protocol.readout_unit,
            "wavelength_nm": int(protocol.wavelength_nm),
            "reagent_id": getattr(protocol, "default_reagent_id", "aqueous_pbs"),
            "labware_material": getattr(protocol, "default_labware_material", "pp_standard"),
            "tip_material": getattr(protocol, "default_tip_material", "virgin_pp_tip"),
            "ambient_rh": 0.72,
            "wet_floor_mu": 0.24,
            "domain_gap_scale": 1.0,
            "initial_reservoirs_ul": dict(protocol.initial_reservoirs_ul),
            "description": protocol.description,
            "steps": steps,
        }

    raw = deepcopy(dict(protocol))
    raw_steps = list(raw.get("steps") or [])
    norm_steps: list[dict[str, Any]] = []
    for idx, st in enumerate(raw_steps):
        s = dict(st) if isinstance(st, Mapping) else {}
        temp_val = float(s.get("target_temp_c", s.get("temp_c", 25.0)))
        norm_steps.append(
            {
                "step_index": idx,
                "op": str(s.get("op", "transfer")),
                "instrument": str(s.get("instrument", "liquid_handler")),
                "source": str(s.get("source", "res:1")),
                "dest": str(s.get("dest", "A01")),
                "volume_ul": float(s.get("volume_ul", 0.0)),
                "mix_cycles": int(s.get("mix_cycles", 0)),
                "target_temp_c": temp_val,
                "duration_s": float(s.get("duration_s", 4.0)),
                "rpm_or_rcf": float(s.get("rpm_or_rcf", 0.0)),
                "wavelength_nm": int(s.get("wavelength_nm", raw.get("wavelength_nm", 450))),
                "read_mode": str(s.get("read_mode", "absorbance")),
                "sealed": bool(s.get("sealed", False)),
                "new_tip": bool(s.get("new_tip", True)),
                "pipette_model": str(s.get("pipette_model", "p300_single_gen2")),
                "note": str(s.get("note", "")),
            }
        )

    plate_fmt = 384 if int(raw.get("plate_format", 96)) == 384 else 96
    res_init = dict(raw.get("initial_reservoirs_ul") or {"res:1": 5000.0, "res:2": 5000.0})
    return {
        "protocol_id": str(raw.get("protocol_id", "custom/draft_protocol")),
        "title": str(raw.get("title", raw.get("protocol_name", "Draft Lab Protocol"))),
        "family": str(raw.get("family", "opentrons_liquid")),
        "family_label": str(raw.get("family_label", "Custom Protocol")),
        "plate_format": plate_fmt,
        "kinetic_regime": str(raw.get("kinetic_regime", "arrhenius_michaelis_menten")),
        "readout_unit": str(raw.get("readout_unit", "RFU")),
        "wavelength_nm": int(raw.get("wavelength_nm", 450)),
        "reagent_id": str(raw.get("reagent_id", "aqueous_pbs")),
        "labware_material": str(raw.get("labware_material", "pp_standard")),
        "tip_material": str(raw.get("tip_material", "virgin_pp_tip")),
        "ambient_rh": float(raw.get("ambient_rh", 0.72)),
        "wet_floor_mu": float(raw.get("wet_floor_mu", 0.24)),
        "domain_gap_scale": float(raw.get("domain_gap_scale", 1.0)),
        "initial_reservoirs_ul": {str(k): float(v) for k, v in res_init.items()},
        "description": str(raw.get("description", "")),
        "steps": norm_steps,
    }


def _dict_to_protocol_definition(proto_dict: Mapping[str, Any]) -> ProtocolDefinition:
    steps = tuple(
        CanonicalStep(
            step_index=int(s.get("step_index", i)),
            op=str(s.get("op", "transfer")),
            instrument=str(s.get("instrument", "liquid_handler")),
            source=str(s.get("source", "res:1")),
            dest=str(s.get("dest", "A01")),
            volume_ul=float(s.get("volume_ul", 0.0)),
            mix_cycles=int(s.get("mix_cycles", 0)),
            temp_c=float(s.get("target_temp_c", s.get("temp_c", 25.0))),
            duration_s=float(s.get("duration_s", 4.0)),
            rpm_or_rcf=float(s.get("rpm_or_rcf", 0.0)),
            wavelength_nm=int(s.get("wavelength_nm", 450)),
            read_mode=str(s.get("read_mode", "absorbance")),
            sealed=bool(s.get("sealed", False)),
            new_tip=bool(s.get("new_tip", True)),
            pipette_model=str(s.get("pipette_model", "p300_single_gen2")),
            note=str(s.get("note", "")),
        )
        for i, s in enumerate(proto_dict.get("steps") or [])
    )
    family = str(proto_dict.get("family", "opentrons_liquid"))
    valid_families = {
        "biochem_twins",
        "opentrons_liquid",
        "fault_rehearsal",
        "workcell_campaigns",
        "protein_bioprocess",
        "chem_sdl_xdl",
        "embodied_sim2real",
    }
    if family not in valid_families:
        family = "opentrons_liquid"
    plate_fmt: Literal[96, 384] = 384 if int(proto_dict.get("plate_format", 96)) == 384 else 96
    return ProtocolDefinition(
        protocol_id=str(proto_dict.get("protocol_id", "custom/draft_protocol")),
        title=str(proto_dict.get("title", "Draft Lab Protocol")),
        family=family,  # type: ignore[arg-type]
        family_label=str(proto_dict.get("family_label", "Custom Protocol")),
        source_path="critic_runtime",
        plate_format=plate_fmt,
        kinetic_regime=str(proto_dict.get("kinetic_regime", "arrhenius_michaelis_menten")),
        readout_unit=str(proto_dict.get("readout_unit", "RFU")),
        wavelength_nm=int(proto_dict.get("wavelength_nm", 450)),
        has_seeded_fault=False,
        steps=steps,
        initial_reservoirs_ul=dict(proto_dict.get("initial_reservoirs_ul") or {"res:1": 5000.0}),
        description=str(proto_dict.get("description", "")),
    )


def evaluate_protocol_critic(
    protocol: ProtocolDefinition | Mapping[str, Any] | str,
    *,
    thresholds: CriticThresholds | None = None,
    mc_trials: int = 8,
    seed: int = 2026,
) -> CriticReport:
    """Evaluate a protocol across Multiphysics, Formal/Lean 4, and LabWorldJEPA gates."""
    th = thresholds or CriticThresholds()
    proto_dict = protocol_to_dict(protocol)
    proto_def = _dict_to_protocol_definition(proto_dict)

    reagent_id = str(proto_dict.get("reagent_id", "aqueous_pbs"))
    labware_id = str(proto_dict.get("labware_material", "pp_standard"))
    ambient_rh = float(proto_dict.get("ambient_rh", 0.72))
    wet_floor_mu = float(proto_dict.get("wet_floor_mu", 0.24))
    domain_gap_scale = float(proto_dict.get("domain_gap_scale", 1.0))

    reag = REAGENT_CATALOG.get(reagent_id, REAGENT_CATALOG["aqueous_pbs"])
    plate_mat = LABWARE_MATERIAL_CATALOG.get(labware_id, LABWARE_MATERIAL_CATALOG["pp_standard"])

    violations: list[dict[str, Any]] = []
    bottlenecks: list[dict[str, Any]] = []
    suggested_patches: list[dict[str, Any]] = []

    if not proto_def.steps:
        violations.append(
            {
                "gate": "multiphysics",
                "code": "EMPTY_PROTOCOL",
                "step_index": None,
                "message": "Protocol has zero executable steps.",
            }
        )
        return CriticReport(
            passed=False,
            gate_decision="revise",
            violations=violations,
            feedback_for_brain="Protocol contains no steps. Add valid liquid-handling or assay steps before rollout.",
        )

    # ------------------------------------------------------------------
    # Gate B1: Deterministic formal safety invariants (pre-repair!)
    # ------------------------------------------------------------------
    # Verdict-only audit: the critic judges the submitted protocol, never a silent repair of it.
    lean_audit = audit_protocol(proto_def)
    for v_msg in lean_audit.violations:
        step_idx = None
        if v_msg.startswith("STEP_"):
            try:
                step_idx = int(v_msg.split("_")[1])
            except (IndexError, ValueError):
                step_idx = None
        violations.append(
            {
                "gate": "formal_invariants",
                "code": v_msg.split(":")[0],
                "step_index": step_idx,
                "message": v_msg,
            }
        )
        # Emit actionable patch suggestions for known invariant violations
        if step_idx is not None and 0 <= step_idx < len(proto_dict["steps"]):
            st = proto_dict["steps"][step_idx]
            if "EMPTY_RESERVOIR_CAVITATION" in v_msg:
                suggested_patches.append(
                    {
                        "step_index": step_idx,
                        "field": "source",
                        "value": "res:1",
                        "reason": "Route aspiration away from depleted reservoir.",
                    }
                )
            elif "PIPETTE_OUT_OF_RANGE" in v_msg:
                suggested_patches.append(
                    {
                        "step_index": step_idx,
                        "field": "pipette_model",
                        "value": "p20_single_gen2",
                        "reason": "Switch to P20 pipette for sub-20 uL transfer.",
                    }
                )
            elif "WELL_MENISCUS_OVERFLOW" in v_msg:
                max_cap = 360.0 if proto_def.plate_format == 96 else 112.0
                safe_vol = round(max(15.0, min(float(st["volume_ul"]), max_cap * 0.45)), 1)
                suggested_patches.append(
                    {
                        "step_index": step_idx,
                        "field": "volume_ul",
                        "value": safe_vol,
                        "reason": f"Reduce dispense volume below {max_cap:.0f} uL well meniscus capacity.",
                    }
                )
            elif "CROSS_CONTAMINATION_TIP_REUSE" in v_msg or "STOCK_RESERVOIR_CONTAMINATION" in v_msg:
                suggested_patches.append(
                    {
                        "step_index": step_idx,
                        "field": "new_tip",
                        "value": True,
                        "reason": "Enforce fresh tip before transfer/mix to prevent cross-contamination.",
                    }
                )
                if st.get("note") in ("reused_dirty_tip", "dirty_tip_in_stock"):
                    suggested_patches.append(
                        {
                            "step_index": step_idx,
                            "field": "note",
                            "value": "fresh_tip_enforced",
                            "reason": "Clear dirty-tip fault annotation after inserting tip change.",
                        }
                    )
                if "STOCK_RESERVOIR_CONTAMINATION" in v_msg:
                    suggested_patches.append(
                        {
                            "step_index": step_idx,
                            "field": "dest",
                            "value": "A01",
                            "reason": "Mix in assay well instead of stock reservoir.",
                        }
                    )

    # ------------------------------------------------------------------
    # Gate B2: FuzzyLabIR / Lean 4 kernel check (honest binary status)
    # ------------------------------------------------------------------
    lean_bin = find_fuzzy_lean_binary()
    fuzzy_verdict_str = "UNKNOWN"
    fuzzy_alpha = 0
    fuzzy_reason = ""
    # Only a verdict produced by the live Lean binary counts as formal evidence; the Python
    # FuzzyLabIR mirror is advisory and can never lead to approve_for_wetlab.
    formal_backend = "none"
    lean_obligation_status = "not_verified"
    fprog = None
    try:
        fuzzy_steps = [
            {
                "op": s["op"],
                "source": s["source"],
                "dest": s["dest"],
                "volume_ul": s["volume_ul"],
                "temp_c": s["target_temp_c"],
                "duration_s": s["duration_s"],
            }
            for s in proto_dict["steps"]
        ]
        fprog, _ = transpile_protocol_to_lean(
            {"name": proto_dict["protocol_id"], "steps": fuzzy_steps},
            fmt="auto",
        )
    except (KeyError, TypeError, ValueError) as exc:
        fuzzy_reason = f"FuzzyLabIR transpile failed: {exc}"
        violations.append(
            {
                "gate": "formal_lean_ir",
                "code": "FUZZY_IR_TRANSPILE_FAILED",
                "step_index": None,
                "message": f"Protocol could not be transpiled to FuzzyLabIR: {exc}",
            }
        )
    if fprog is not None and lean_bin is None:
        fuzzy_reason = "Lean binary absent; FuzzyLabIR obligations not kernel-checked"
    elif fprog is not None:
        try:
            fres = compile_and_verify_fuzzy_ir(fprog, backend="lean")
        except (AssertionError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            fuzzy_reason = f"Lean FuzzyLabIR kernel error: {exc}"
            violations.append(
                {
                    "gate": "formal_lean_ir",
                    "code": "FUZZY_IR_KERNEL_ERROR",
                    "step_index": None,
                    "message": f"Lean FuzzyLabIR kernel check crashed: {exc}",
                }
            )
        else:
            formal_backend = "lean"
            lean_obligation_status = "verified_by_lean4_binary"
            fuzzy_verdict_str = str(getattr(fres.verdict, "name", fres.verdict))
            fuzzy_alpha = int(getattr(fres, "alpha_star_permille", 0))
            fuzzy_reason = str(getattr(fres, "reason", ""))
            if not bool(getattr(fres, "is_executable", True)):
                violations.append(
                    {
                        "gate": "formal_lean_ir",
                        "code": "FUZZY_IR_NOT_EXECUTABLE",
                        "step_index": None,
                        "message": f"FuzzyLabIR rejected protocol ({fuzzy_verdict_str}): {fuzzy_reason}",
                    }
                )

    formal_verification = {
        "lean_binary_available": lean_bin is not None,
        "formal_backend": formal_backend,
        "lean_obligation_status": lean_obligation_status,
        "lean_audit_verdict": lean_audit.verdict,
        "fuzzy_ir_verdict": fuzzy_verdict_str,
        "fuzzy_ir_alpha_star_permille": fuzzy_alpha,
        "fuzzy_ir_reason": fuzzy_reason,
    }

    # ------------------------------------------------------------------
    # Gate A: Multiphysics Simulation & Pre-Repair Physical Checks
    # ------------------------------------------------------------------
    sim_res = simulate_protocol_multiphysics(proto_def, mc_trials=mc_trials, seed=seed)

    # Check raw reagent/material compatibility, tip hygiene, evaporation, and mixing directly on draft
    if reag.is_organic and not plate_mat.solvent_resistant:
        violations.append(
            {
                "gate": "multiphysics",
                "code": "SOLVENT_LABWARE_INCOMPATIBLE",
                "step_index": None,
                "message": (
                    f"Organic reagent '{reag.label}' is incompatible with labware '{plate_mat.label}'."
                ),
            }
        )
        suggested_patches.append(
            {
                "step_index": None,
                "field": "labware_material",
                "value": "pp_standard",
                "reason": "Switch to solvent-resistant polypropylene labware.",
            }
        )

    raw_well_vol = 0.0
    raw_evap_ul = 0.0
    raw_mixing = 0.25
    has_dispense = False
    has_mix_or_transfer = False

    for idx, st in enumerate(proto_dict["steps"]):
        op = st["op"]
        temp_c = float(st["target_temp_c"])
        dur_s = float(st["duration_s"])
        vol_ul = float(st["volume_ul"])
        mix_c = int(st["mix_cycles"])
        sealed = bool(st["sealed"])
        new_tip = bool(st["new_tip"])

        if op in ("transfer", "aspirate") and not new_tip and st.get("note") not in ("reused_dirty_tip",):
            violations.append(
                {
                    "gate": "multiphysics",
                    "code": "TIP_REUSE_UNSAFE",
                    "step_index": idx,
                    "message": f"Step {idx} ({op}) sets new_tip=False, risking cross-contamination.",
                }
            )
            suggested_patches.append(
                {
                    "step_index": idx,
                    "field": "new_tip",
                    "value": True,
                    "reason": "Use a fresh tip on liquid transfer/aspiration.",
                }
            )

        if temp_c > float(plate_mat.max_temp_c):
            violations.append(
                {
                    "gate": "multiphysics",
                    "code": "LABWARE_THERMAL_LIMIT",
                    "step_index": idx,
                    "message": (
                        f"Step {idx} temperature {temp_c:.1f} C exceeds '{plate_mat.label}' max {plate_mat.max_temp_c:.1f} C."
                    ),
                }
            )
            suggested_patches.append(
                {
                    "step_index": None,
                    "field": "labware_material",
                    "value": "pp_standard",
                    "reason": "Switch to higher-temperature polypropylene labware.",
                }
            )

        if op == "incubate" and proto_dict["kinetic_regime"] != "pcr_thermal_cycling":
            if temp_c > float(reag.t_melt_c):
                violations.append(
                    {
                        "gate": "multiphysics",
                        "code": "THERMAL_DENATURATION",
                        "step_index": idx,
                        "message": (
                            f"Step {idx} incubation at {temp_c:.1f} C exceeds reagent melt limit {reag.t_melt_c:.1f} C."
                        ),
                    }
                )
                suggested_patches.append(
                    {
                        "step_index": idx,
                        "field": "target_temp_c",
                        "value": round(float(reag.t_opt_c), 1),
                        "reason": f"Lower incubation temperature to optimal {reag.t_opt_c:.1f} C.",
                    }
                )

        if op in ("transfer", "dispense"):
            has_dispense = True
            has_mix_or_transfer = True
            raw_well_vol = max(raw_well_vol, raw_well_vol + vol_ul * 0.5)
            raw_mixing = compute_mixing_homogeneity(
                raw_mixing,
                mix_c,
                max(10.0, vol_ul * 0.5),
                max(30.0, raw_well_vol)
            )
        elif op == "mix":
            has_mix_or_transfer = True
            raw_mixing = compute_mixing_homogeneity(
                raw_mixing,
                max(1, mix_c),
                max(20.0, vol_ul or 40.0),
                max(50.0, raw_well_vol or 100.0)
            )

        if dur_s > 0.0 and raw_well_vol > 0.0:
            evap_rate = compute_evaporation_rate_ul_s(
                temp_c,
                raw_well_vol,
                proto_def.plate_format,
                rh=ambient_rh,
                sealed=sealed
            )
            step_evap = evap_rate * dur_s
            raw_evap_ul += step_evap
            step_evap_pct = 100.0 * step_evap / max(10.0, raw_well_vol)
            if not sealed and (step_evap_pct > 4.0 or (op in ("incubate", "heat") and dur_s >= 900.0 and temp_c >= 35.0)):
                bottlenecks.append(
                    {
                        "code": "EVAPORATION_BOTTLENECK",
                        "step_index": idx,
                        "value": round(step_evap_pct, 2),
                        "threshold": th.max_evap_pct,
                        "message": (
                            f"Step {idx} ({op}, {temp_c:.1f} C for {dur_s:.0f} s, unsealed) "
                            f"loses ~{step_evap_pct:.1f}% well volume to evaporation."
                        ),
                    }
                )
                suggested_patches.append(
                    {
                        "step_index": idx,
                        "field": "sealed",
                        "value": True,
                        "reason": "Seal plate during warm/long incubation to suppress Fickian evaporation.",
                    }
                )

    raw_evap_pct = 100.0 * raw_evap_ul / max(20.0, raw_well_vol) if raw_well_vol > 0.0 else 0.0
    effective_evap_pct = max(float(sim_res.total_evap_loss_pct), raw_evap_pct)

    if effective_evap_pct > th.max_evap_pct:
        bottlenecks.append(
            {
                "code": "HIGH_TOTAL_EVAPORATION",
                "step_index": None,
                "value": round(effective_evap_pct, 2),
                "threshold": th.max_evap_pct,
                "message": (
                    f"Total evaporation loss {effective_evap_pct:.2f}% exceeds {th.max_evap_pct:.1f}% threshold."
                ),
            }
        )

    sim_mix_vals = list(sim_res.well_mixing_index.values())
    mean_mixing = float(sum(sim_mix_vals) / len(sim_mix_vals)) if sim_mix_vals else raw_mixing
    effective_mixing = min(mean_mixing, raw_mixing) if has_mix_or_transfer else mean_mixing
    if has_dispense and effective_mixing < th.min_mixing_index:
        mix_target_idx = next(
            (i for i, s in enumerate(proto_dict["steps"]) if s["op"] in ("mix", "transfer", "dispense")),
            0,
        )
        bottlenecks.append(
            {
                "code": "LOW_MIXING_HOMOGENEITY",
                "step_index": mix_target_idx,
                "value": round(effective_mixing, 3),
                "threshold": th.min_mixing_index,
                "message": (
                    f"Mixing homogeneity {effective_mixing:.2f} is below {th.min_mixing_index:.2f} target."
                ),
            }
        )
        suggested_patches.append(
            {
                "step_index": mix_target_idx,
                "field": "mix_cycles",
                "value": max(5, int(proto_dict["steps"][mix_target_idx]["mix_cycles"]) + 3),
                "reason": "Increase pipette mix strokes to raise Peclet jet mixing homogeneity.",
            }
        )

    if float(sim_res.assay_z_prime) < th.min_assay_z_prime:
        bottlenecks.append(
            {
                "code": "LOW_ASSAY_Z_PRIME",
                "step_index": None,
                "value": round(float(sim_res.assay_z_prime), 3),
                "threshold": th.min_assay_z_prime,
                "message": f"Simulated assay Z'={sim_res.assay_z_prime:.3f} is below {th.min_assay_z_prime:.2f}.",
            }
        )

    if float(sim_res.peak_slosh_eta_over_headspace) >= th.max_slosh_ratio:
        bottlenecks.append(
            {
                "code": "SLOSH_OVERFLOW_RISK",
                "step_index": None,
                "value": round(float(sim_res.peak_slosh_eta_over_headspace), 3),
                "threshold": th.max_slosh_ratio,
                "message": (
                    f"Peak slosh ratio {sim_res.peak_slosh_eta_over_headspace:.2f} approaches headspace limit."
                ),
            }
        )

    if float(sim_res.min_zmp_margin_mm) < th.min_zmp_margin_mm:
        bottlenecks.append(
            {
                "code": "LOW_ZMP_STABILITY_MARGIN",
                "step_index": None,
                "value": round(float(sim_res.min_zmp_margin_mm), 2),
                "threshold": th.min_zmp_margin_mm,
                "message": f"Minimum ZMP margin {sim_res.min_zmp_margin_mm:.1f} mm < {th.min_zmp_margin_mm:.1f} mm.",
            }
        )

    # ------------------------------------------------------------------
    # Gate C: LabWorldJEPA Uncertainty & Conformal OOD Gate
    # ------------------------------------------------------------------
    wm_summary = evaluate_protocol_sim2real_rollout(
        proto_def,
        reagent_id=reagent_id,
        ambient_rh=ambient_rh,
        wet_floor_mu=wet_floor_mu,
        domain_gap_scale=domain_gap_scale,
    )
    _, _, _ = encode_protocol_steps_to_wm_arrays(
        proto_def.steps,
        plate_format=proto_def.plate_format,
        reagent_id=reagent_id,
        ambient_rh=ambient_rh,
        wet_floor_mu=wet_floor_mu,
    )

    high_uncertainty_steps: list[dict[str, Any]] = []
    for idx, st in enumerate(proto_dict["steps"]):
        u_i = float(wm_summary.step_uncertainty_trace[idx]) if idx < len(wm_summary.step_uncertainty_trace) else 0.0
        ood_reasons: list[str] = []
        if u_i > th.max_step_uncertainty:
            ood_reasons.append(f"conformal uncertainty {u_i:.4f} > {th.max_step_uncertainty:.4f}")
        if st["op"] not in _KNOWN_OPS:
            ood_reasons.append(f"unfamiliar op '{st['op']}'")
        if float(st["volume_ul"]) > 1000.0:
            ood_reasons.append(f"extreme volume {st['volume_ul']:.1f} uL")
        if float(st["target_temp_c"]) > 105.0 or float(st["target_temp_c"]) < 0.0:
            ood_reasons.append(f"extreme temperature {st['target_temp_c']:.1f} C")
        if float(st["duration_s"]) > 86_400.0:
            ood_reasons.append(f"extreme duration {st['duration_s']:.0f} s")
        if float(st["rpm_or_rcf"]) > 15_000.0:
            ood_reasons.append(f"extreme spin {st['rpm_or_rcf']:.0f} rpm/rcf")
        if ood_reasons:
            high_uncertainty_steps.append(
                {
                    "step_index": idx,
                    "op": st["op"],
                    "step_uncertainty": round(u_i, 5),
                    "reasons": ood_reasons,
                }
            )

    if wm_summary.max_latent_drift > th.max_latent_drift and not high_uncertainty_steps:
        high_uncertainty_steps.append(
            {
                "step_index": len(proto_dict["steps"]) - 1,
                "op": proto_dict["steps"][-1]["op"],
                "step_uncertainty": round(float(wm_summary.step_uncertainty_trace[-1]), 5),
                "reasons": [
                    f"cumulative latent drift {wm_summary.max_latent_drift:.4f} > {th.max_latent_drift:.4f}"
                ],
            }
        )

    world_model_gate = {
        "mean_latent_drift": round(wm_summary.mean_latent_drift, 5),
        "max_latent_drift": round(wm_summary.max_latent_drift, 5),
        "mean_conformal_radius": round(wm_summary.mean_conformal_radius, 5),
        "sim_vs_real_conversion_gap": round(wm_summary.sim_vs_real_conversion_gap, 5),
        "sim_vs_real_temp_bias_c": round(wm_summary.sim_vs_real_temp_bias_c, 4),
        "ood_flagged": len(high_uncertainty_steps) > 0,
    }

    # ------------------------------------------------------------------
    # Gate Decision & Structured Brain Feedback
    # ------------------------------------------------------------------
    has_fixable_issues = len(violations) > 0 or len(bottlenecks) > 0
    if has_fixable_issues:
        gate_decision: GateDecision = "revise"
        passed = False
    elif high_uncertainty_steps:
        gate_decision = "human_review_required"
        passed = False
    elif formal_backend != "lean":
        # Fail-closed: without a live Lean kernel verdict the protocol is not formally verified.
        gate_decision = "human_review_required"
        passed = False
    else:
        gate_decision = "approve_for_wetlab"
        passed = True

    metrics = {
        "assay_z_prime": round(float(sim_res.assay_z_prime), 4),
        "replicate_cv_pct": round(float(sim_res.replicate_cv_pct), 3),
        "total_evap_loss_pct": round(effective_evap_pct, 3),
        "mean_mixing_index": round(effective_mixing, 4),
        "makespan_s": round(float(sim_res.makespan_s), 2),
        "conversion_final": round(float(sim_res.conversion_mean_trace[-1]), 4) if sim_res.conversion_mean_trace else 0.0,
        "peak_slosh_eta_over_headspace": round(float(sim_res.peak_slosh_eta_over_headspace), 4),
        "min_zmp_margin_mm": round(float(sim_res.min_zmp_margin_mm), 2),
        "violation_count": len(violations),
        "bottleneck_count": len(bottlenecks),
    }

    feedback_parts: list[str] = [f"Gate decision: {gate_decision}."]
    if formal_backend != "lean":
        feedback_parts.append(f"Formal verification missing (live Lean kernel required): {fuzzy_reason}")
    if violations:
        feedback_parts.append("Violations: " + "; ".join(v["message"] for v in violations[:5]))
    if bottlenecks:
        feedback_parts.append("Bottlenecks: " + "; ".join(b["message"] for b in bottlenecks[:5]))
    if high_uncertainty_steps:
        feedback_parts.append(
            "High-uncertainty/OOD steps: "
            + "; ".join(
                f"step {u['step_index']} ({u['op']}): {', '.join(u['reasons'])}"
                for u in high_uncertainty_steps[:5]
            )
        )
    if suggested_patches:
        feedback_parts.append(
            "Suggested patches: "
            + "; ".join(
                f"{'protocol' if p['step_index'] is None else 'step ' + str(p['step_index'])}."
                f"{p['field']}={p['value']} ({p['reason']})"
                for p in suggested_patches[:6]
            )
        )
    if gate_decision == "approve_for_wetlab":
        feedback_parts.append(
            f"All physical, formal ({formal_backend}), and world-model conformal gates passed "
            f"(Z'={metrics['assay_z_prime']:.3f}, evap={metrics['total_evap_loss_pct']:.2f}%, "
            f"max_drift={world_model_gate['max_latent_drift']:.4f})."
        )

    return CriticReport(
        passed=passed,
        gate_decision=gate_decision,
        violations=violations,
        bottlenecks=bottlenecks,
        high_uncertainty_steps=high_uncertainty_steps,
        suggested_patches=suggested_patches,
        metrics=metrics,
        formal_verification=formal_verification,
        world_model_gate=world_model_gate,
        feedback_for_brain=" ".join(feedback_parts),
    )


def default_rule_based_reviser(
    protocol_dict: Mapping[str, Any],
    report: CriticReport,
) -> dict[str, Any]:
    """Deterministic offline reviser that applies Critic suggested_patches cleanly."""
    updated = deepcopy(dict(protocol_dict))
    steps = list(updated.get("steps") or [])

    for patch in report.suggested_patches:
        step_idx = patch.get("step_index")
        fld = str(patch.get("field", ""))
        val = patch.get("value")
        if not fld:
            continue
        if step_idx is None:
            updated[fld] = val
        elif 0 <= int(step_idx) < len(steps):
            steps[int(step_idx)][fld] = val

    # If total evaporation is still high without a step-specific patch, seal warm/long steps
    if any(b["code"] == "HIGH_TOTAL_EVAPORATION" for b in report.bottlenecks):
        for st in steps:
            if st.get("op") in ("incubate", "heat", "thermocycle") and float(st.get("duration_s", 0.0)) >= 120.0:
                st["sealed"] = True

    updated["steps"] = steps
    return updated


def run_critic_loop(
    protocol: ProtocolDefinition | Mapping[str, Any] | str,
    *,
    revise_fn: Callable[[dict[str, Any], CriticReport], dict[str, Any]] | None = None,
    max_iters: int = 5,
    thresholds: CriticThresholds | None = None,
    ledger: RolloutLedger | None = None,
    mc_trials: int = 8,
    seed: int = 2026,
) -> CriticLoopResult:
    """Iteratively evaluate and revise a protocol until approved, escalated, or max_iters."""
    reviser = revise_fn or default_rule_based_reviser
    current = protocol_to_dict(protocol)
    history: list[dict[str, Any]] = []
    logged_run_ids: list[str] = []
    parent_run_id: str | None = None

    final_report: CriticReport | None = None
    for it in range(1, max(1, int(max_iters)) + 1):
        report = evaluate_protocol_critic(
            current,
            thresholds=thresholds,
            mc_trials=mc_trials,
            seed=seed,
        )
        final_report = report

        run_id = None
        if ledger is not None:
            rec = ledger.append_rollout(
                protocol_id=current["protocol_id"],
                protocol_name=current["title"],
                protocol_json=current,
                sim_metrics=report.metrics,
                world_model_metrics=report.world_model_gate,
                critic_verdict={
                    "passed": report.passed,
                    "gate_decision": report.gate_decision,
                    "violations": report.violations,
                    "bottlenecks": report.bottlenecks,
                    "formal_verification": report.formal_verification,
                },
                parent_run_id=parent_run_id,
                source="critic_loop",
            )
            run_id = rec.run_id
            logged_run_ids.append(run_id)
            parent_run_id = run_id

        history.append(
            {
                "iteration": it,
                "run_id": run_id,
                "gate_decision": report.gate_decision,
                "passed": report.passed,
                "violation_count": len(report.violations),
                "bottleneck_count": len(report.bottlenecks),
                "high_uncertainty_count": len(report.high_uncertainty_steps),
                "metrics": report.metrics,
                "feedback_for_brain": report.feedback_for_brain,
            }
        )

        if report.gate_decision in ("approve_for_wetlab", "human_review_required"):
            break

        next_proto = protocol_to_dict(reviser(deepcopy(current), report))
        if next_proto == current:
            break
        current = next_proto

    assert final_report is not None
    return CriticLoopResult(
        approved=(final_report.gate_decision == "approve_for_wetlab"),
        final_decision=final_report.gate_decision,
        iterations=len(history),
        final_protocol=current,
        final_report=final_report,
        history=history,
        logged_run_ids=logged_run_ids,
    )

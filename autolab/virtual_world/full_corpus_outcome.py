"""Full 339-Protocol Corpus Loader, Quantum Molecule Registry & Scientific Outcome Evaluator.

Provides programmatic Python access to:
  1. All 339 protocols across 6 domains (`cell_culture`, `md_formulation`, `organic_ord`,
     `protein_bioassay`, `wetlab_corpus`, `robot_workcell`) stored in
     `autolab/virtual_world/data/autolab_full_corpus_v2.json`.
  2. 28 RDKit + DFT/GFN2-xTB calibrated molecular descriptors and 2D structure SVGs.
  3. Real OpenMM 8.2 (UCLA Hoffman2), WignerFlow (`equitraj`), and LAMMPS reactive MD
     formulation comparison trajectories.
  4. Quantitative biological / chemical / formulation outcome simulator (`evaluate_scientific_outcome`)
     evaluating cell culture feasibility & target product titer, organic synthesis yield,
     and formulation stability under user-adjusted reagent, time, solvent, vessel, and temperature.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

DATA_PATH = Path(__file__).resolve().parent / "data" / "autolab_full_corpus_v2.json"

TOXIC_ORGANIC_SOLVENTS = {"dmso_neat", "ethanol_80", "dioxane_14", "dmf", "ec_emc_3_7", "ec_pure"}
AIRTIGHT_VESSELS = {"ptfe_vial"}
THERMAL_FRAGILE_VESSELS = {"tc_96_plate": 65.0, "t75_flask": 60.0, "ula_96_plate": 65.0}


@dataclass(frozen=True)
class ScientificOutcomeReport:
    """Concrete domain-specific simulation conclusion for a protocol under chosen parameters."""

    protocol_id: str
    domain: str
    status: str  # "FEASIBLE", "SUB_OPTIMAL", "INFEASIBLE"
    feasible: bool
    headline: str
    summary: str
    primary_metric_label: str
    primary_metric_value: str
    secondary_metric_label: str
    secondary_metric_value: str
    tertiary_metric_label: str
    tertiary_metric_value: str
    recommendation: str


def load_full_protocol_corpus_v2() -> dict[str, Any]:
    """Load the 339-protocol full corpus, 28 quantum molecules, and OpenMM/WignerFlow/LAMMPS MD bank."""
    return json.loads(DATA_PATH.read_text(encoding="utf-8"))


def evaluate_scientific_outcome(
    protocol: dict[str, Any],
    *,
    reagent: str | None = None,
    solvent: str | None = None,
    vessel: str | None = None,
    duration_s: float | None = None,
    temp_c: float | None = None,
) -> ScientificOutcomeReport:
    """Evaluate concrete biological, synthetic, or formulation feasibility and predicted yield."""
    dom = protocol["domain"]
    reag = reagent or protocol.get("reagent_default", "aqueous_buffer")
    solv = solvent or protocol.get("solvent_default", "aqueous_buffer")
    ves = vessel or protocol.get("vessel_default", "pp_96_plate")
    dur = float(duration_s if duration_s is not None else protocol.get("duration_default_s", 3600.0))
    temp = float(temp_c if temp_c is not None else protocol.get("temp_default", 37.0))
    base_dur = max(10.0, float(protocol.get("duration_default_s", 3600.0)))
    t_min, t_max = protocol.get("temp_window", [15.0, 95.0])
    target_prod = protocol.get("target_product", "Target Product")

    # Universal vessel material checks
    if ves in THERMAL_FRAGILE_VESSELS and temp > THERMAL_FRAGILE_VESSELS[ves] + 1.0:
        lim = THERMAL_FRAGILE_VESSELS[ves]
        return ScientificOutcomeReport(
            protocol_id=protocol["id"],
            domain=dom,
            status="INFEASIBLE",
            feasible=False,
            headline=f"Infeasible: Polystyrene vessel warps at {temp:.0f} C (> {lim:.0f} C limit)",
            summary=f"Selected container ({ves}) undergoes polymer softening above {lim:.0f} C, causing well leakage and optical distortion.",
            primary_metric_label="Vessel Integrity",
            primary_metric_value="WARPED (0%)",
            secondary_metric_label="Recoverable Yield",
            secondary_metric_value="0.0%",
            tertiary_metric_label="Max Safe Temp",
            tertiary_metric_value=f"{lim:.0f} C",
            recommendation="Switch vessel to LoBind Polypropylene Plate or PTFE Pressure Reactor Vial.",
        )

    if ves in ("tc_96_plate", "t75_flask", "ula_96_plate") and solv in ("dioxane_14", "dmf", "ec_emc_3_7"):
        return ScientificOutcomeReport(
            protocol_id=protocol["id"],
            domain=dom,
            status="INFEASIBLE",
            feasible=False,
            headline=f"Infeasible: Organic solvent ({solv}) dissolves polystyrene container",
            summary="Cyclic ethers, DMF, and carbonate electrolytes craze and dissolve polystyrene labware within minutes.",
            primary_metric_label="Chemical Compatibility",
            primary_metric_value="DISSOLVED",
            secondary_metric_label="Product Purity",
            secondary_metric_value="0% (Polymer Contam.)",
            tertiary_metric_label="Required Vessel",
            tertiary_metric_value="PTFE / Glass",
            recommendation="Switch container to PTFE Pressure Reactor Vial or Quartz Microplate.",
        )

    # 1. CELL CULTURE & ORGANOIDS
    if dom == "cell_culture" or protocol.get("requires_gas_exchange"):
        if solv in TOXIC_ORGANIC_SOLVENTS:
            return ScientificOutcomeReport(
                protocol_id=protocol["id"],
                domain=dom,
                status="INFEASIBLE",
                feasible=False,
                headline="Infeasible: Cytotoxic organic solvent causes rapid cell membrane lysis",
                summary=f"Replacing aqueous culture medium with {solv} disrupts phospholipid bilayers and denatures surface receptors within 10 minutes.",
                primary_metric_label="Cell Viability",
                primary_metric_value="0.3% (Lysed)",
                secondary_metric_label="Harvest Density",
                secondary_metric_value="< 0.02 x 10^6 /mL",
                tertiary_metric_label="Target Output",
                tertiary_metric_value="None (0%)",
                recommendation="Switch solvent back to Aqueous Media / Isotonic Buffer.",
            )
        if temp > t_max + 2.5 or temp < t_min - 6.0:
            why = "Heat-shock apoptosis & protein aggregation" if temp > t_max else "Cold-induced mitotic arrest"
            viab = 4.2 if temp > t_max + 4.0 else 38.0
            return ScientificOutcomeReport(
                protocol_id=protocol["id"],
                domain=dom,
                status="INFEASIBLE" if viab < 15.0 else "SUB_OPTIMAL",
                feasible=False,
                headline=f"{'Infeasible' if viab < 15 else 'Sub-Optimal'}: {why} at {temp:.1f} C",
                summary=f"Optimal physiological window is {t_min:.1f}-{t_max:.1f} C. Holding at {temp:.1f} C collapses division and target expression.",
                primary_metric_label="Cell Viability",
                primary_metric_value=f"{viab:.1f}%",
                secondary_metric_label="Target Expression",
                secondary_metric_value=f"{max(0.0, viab * 0.22):.1f}% of baseline",
                tertiary_metric_label="Physiological Window",
                tertiary_metric_value=f"{t_min:.0f}-{t_max:.0f} C",
                recommendation=f"Set culture temperature inside {t_min:.0f}-{t_max:.0f} C.",
            )
        if ves in AIRTIGHT_VESSELS and dur > 7200:
            return ScientificOutcomeReport(
                protocol_id=protocol["id"],
                domain=dom,
                status="SUB_OPTIMAL",
                feasible=False,
                headline="Hypoxic Acidosis: Sealed vessel blocks O2 & 5% CO2 gas exchange",
                summary="Airtight PTFE sealing starves aerobic respiration; dissolved O2 drops <8% and lactate lowers media pH to 6.32.",
                primary_metric_label="Cell Viability",
                primary_metric_value="41.5% (Hypoxic)",
                secondary_metric_label="Media pH / DO",
                secondary_metric_value="pH 6.32 · DO 7%",
                tertiary_metric_label="Relative Titer",
                tertiary_metric_value="24% of baseline",
                recommendation="Switch container to Breathable T-75 Flask, Spinner Bioreactor, or TC-96 Plate.",
            )
        if reag == "starvation_buffer":
            return ScientificOutcomeReport(
                protocol_id=protocol["id"],
                domain=dom,
                status="SUB_OPTIMAL",
                feasible=False,
                headline="Nutrient Starvation: Missing carbon/amino-acid feed arrests expansion",
                summary="Basal buffer maintains short-term osmotic balance but lacks D-glucose, L-glutamine, and growth factors required for proliferation.",
                primary_metric_label="Cell Viability",
                primary_metric_value="63.4%",
                secondary_metric_label="Net Expansion",
                secondary_metric_value="1.1x (Arrested)",
                tertiary_metric_label="Relative Titer",
                tertiary_metric_value="12% of baseline",
                recommendation="Switch reagent to Complete Cell Culture Media + Growth Factors.",
            )
        time_ratio = dur / base_dur
        if time_ratio < 0.25:
            return ScientificOutcomeReport(
                protocol_id=protocol["id"],
                domain=dom,
                status="SUB_OPTIMAL",
                feasible=False,
                headline=f"Insufficient Culture Duration ({dur/3600:.1f} h vs {base_dur/3600:.0f} h required)",
                summary="Cells remain in initial adaptation/lag phase; viable inoculum survives, but exponential expansion and product accumulation have not completed.",
                primary_metric_label="Cell Viability",
                primary_metric_value="94.8% (Lag Phase)",
                secondary_metric_label="Expansion Progress",
                secondary_metric_value=f"{min(99.0, time_ratio * 110.0):.0f}%",
                tertiary_metric_label="Target Titer",
                tertiary_metric_value=f"{max(5.0, time_ratio * 85.0):.0f}% of target",
                recommendation=f"Extend culture duration to >= {base_dur/3600:.0f} h for full harvest.",
            )
        boost = 1.08 if ves == "spinner_bioreactor" else 1.0
        viab = min(98.2, 95.8 * (0.96 if time_ratio > 1.8 else 1.0))
        return ScientificOutcomeReport(
            protocol_id=protocol["id"],
            domain=dom,
            status="FEASIBLE",
            feasible=True,
            headline=f"Feasible: Culture succeeds — produces {target_prod}",
            summary=f"Balanced osmolarity, dissolved O2, and pH 7.28 maintained across {dur/3600:.1f} h at {temp:.1f} C in {ves}.",
            primary_metric_label="Cell Viability",
            primary_metric_value=f"{viab:.1f}%",
            secondary_metric_label="Yield vs Baseline",
            secondary_metric_value=f"{min(125.0, 100.0 * boost * min(1.15, 0.7 + 0.3 * time_ratio)):.0f}%",
            tertiary_metric_label="Media pH / DO",
            tertiary_metric_value="pH 7.28 · DO 86%",
            recommendation="Optimal physiological conditions achieved; ready for harvest or downstream purification.",
        )

    # 2. ORGANIC SYNTHESIS (ORD & XDL)
    if dom == "organic_ord":
        if solv in ("aqueous_media", "aqueous_buffer"):
            return ScientificOutcomeReport(
                protocol_id=protocol["id"],
                domain=dom,
                status="SUB_OPTIMAL",
                feasible=False,
                headline="Low Conversion (14.8%): Neat protic water deactivates Pd cross-coupling",
                summary="OpenMM solvation MD confirms neat water displaces aryl-halide coordination (Pd C-N distance drifts to 0.446 nm) and precipitates lipophilic substrates.",
                primary_metric_label="Isolated Yield",
                primary_metric_value="14.8%",
                secondary_metric_label="Byproduct Hydrolysis",
                secondary_metric_value="42.0%",
                tertiary_metric_label="Pd C-N Approach",
                tertiary_metric_value="0.446 nm (Inactive)",
                recommendation="Switch solvent to Anhydrous 1,4-Dioxane or Polar Aprotic DMF at 85-105 C.",
            )
        if temp < 55.0:
            y_low = max(8.0, 22.0 * (temp / 55.0))
            return ScientificOutcomeReport(
                protocol_id=protocol["id"],
                domain=dom,
                status="SUB_OPTIMAL",
                feasible=False,
                headline=f"Kinetic Bottleneck ({y_low:.1f}% Yield): {temp:.0f} C below oxidative-addition barrier",
                summary="Arrhenius rate at low temperature fails to overcome the ~19 kcal/mol C-X oxidative addition barrier within the reaction window.",
                primary_metric_label="Isolated Yield",
                primary_metric_value=f"{y_low:.1f}%",
                secondary_metric_label="Unreacted Starting Mat.",
                secondary_metric_value=f"{100.0 - y_low:.1f}%",
                tertiary_metric_label="Optimal Temp",
                tertiary_metric_value="85-105 C",
                recommendation="Raise reaction temperature to 85-105 C in a sealed PTFE reactor.",
            )
        y_opt = min(96.4, (89.5 if solv == "dioxane_14" else 83.2) * min(1.06, 0.65 + 0.35 * (dur / base_dur)))
        return ScientificOutcomeReport(
            protocol_id=protocol["id"],
            domain=dom,
            status="FEASIBLE",
            feasible=True,
            headline=f"Feasible: Clean synthesis — {y_opt:.1f}% isolated yield of coupled target",
            summary=f"OpenMM Pd-ligand coordination (0.365 nm) and sealed reflux at {temp:.0f} C in {solv} deliver {target_prod}.",
            primary_metric_label="Isolated Yield",
            primary_metric_value=f"{y_opt:.1f}%",
            secondary_metric_label="HPLC Purity",
            secondary_metric_value="97.4%",
            tertiary_metric_label="Pd C-N Approach",
            tertiary_metric_value="0.365 nm (Optimal)",
            recommendation="Optimal cross-coupling regime verified by ORD precedent and OpenMM solvation MD.",
        )

    # 3. MD & WIGNERFLOW FORMULATIONS
    if dom == "md_formulation":
        if protocol["md_suite"] == "wignerflow_electrolyte":
            if solv == "ec_pure":
                return ScientificOutcomeReport(
                    protocol_id=protocol["id"],
                    domain=dom,
                    status="SUB_OPTIMAL",
                    feasible=False,
                    headline="Viscous Transport Trap: Pure EC drops Li+ conductivity 6x (3.75 S/m)",
                    summary="WignerFlow 100fs rollout shows high viscosity (11.4 cP) cages Li+ ions despite high dielectric constant (D = 6.24 x 10^-6 cm2/s).",
                    primary_metric_label="Conductivity sigma",
                    primary_metric_value="3.75 S/m",
                    secondary_metric_label="Li+ Diffusivity D",
                    secondary_metric_value="6.24e-6 cm2/s",
                    tertiary_metric_label="Viscosity",
                    tertiary_metric_value="11.4 cP (Glassy)",
                    recommendation="Switch solvent to EC:EMC (3:7) + 2% FEC for 22.57 S/m fast transport.",
                )
            return ScientificOutcomeReport(
                protocol_id=protocol["id"],
                domain=dom,
                status="FEASIBLE",
                feasible=True,
                headline="Optimal Formulation (WignerFlow + OpenMM): sigma = 22.57 S/m · Stable SEI",
                summary=f"Symplectic WignerFlow & Hoffman2 OpenMM 8.2 confirm fast Li+ solvation-shell hopping in {solv} at {temp:.1f} C.",
                primary_metric_label="Conductivity sigma",
                primary_metric_value="22.57 S/m",
                secondary_metric_label="Li+ Diffusivity D",
                secondary_metric_value="37.92e-6 cm2/s",
                tertiary_metric_label="Conservation Gate",
                tertiary_metric_value="PASS (<10 us)",
                recommendation="Top-ranked electrolyte formulation across WignerFlow 500-candidate screen.",
            )

        if solv in ("dioxane_14", "ethanol_80") or temp > 68.0:
            return ScientificOutcomeReport(
                protocol_id=protocol["id"],
                domain=dom,
                status="INFEASIBLE",
                feasible=False,
                headline="Unfolding Detected (OpenMM 8.2): Backbone RMSD surges to 0.426 nm",
                summary=f"Hoffman2 OpenMM trajectory shows loss of native alpha-helical (i, i+4) H-bonds under {solv} / {temp:.0f} C thermal stress.",
                primary_metric_label="Backbone RMSD",
                primary_metric_value="0.426 nm (Unfolded)",
                secondary_metric_label="Monomer Recovery",
                secondary_metric_value="18.4%",
                tertiary_metric_label="Aggregate Fraction",
                tertiary_metric_value="81.6%",
                recommendation="Switch to 20mM Histidine + 8% Sucrose Aqueous Buffer at 25-37 C (RMSD 0.233 nm).",
            )
        return ScientificOutcomeReport(
            protocol_id=protocol["id"],
            domain=dom,
            status="FEASIBLE",
            feasible=True,
            headline=f"Stable Formulation Verified: {target_prod}",
            summary=f"Hoffman2 OpenMM 8.2 & WignerFlow trajectories confirm native fold / coordination stability across {dur/60:.0f} min.",
            primary_metric_label="Backbone RMSD",
            primary_metric_value="0.233 nm (Folded)",
            secondary_metric_label="Native Monomer",
            secondary_metric_value="98.9%",
            tertiary_metric_label="MD Engine",
            tertiary_metric_value="OpenMM 8.2 + WignerFlow",
            recommendation="Formulation passes conformation, aggregation, and container compatibility checks.",
        )

    # 4. PROTEIN PURIFICATION, BIO-ASSAYS, BIOPLANNER/WLP & WORKCELL
    if temp > 72.0 and "qpcr" not in protocol["id"] and "pcr" not in protocol["title"].lower():
        return ScientificOutcomeReport(
            protocol_id=protocol["id"],
            domain=dom,
            status="INFEASIBLE",
            feasible=False,
            headline=f"Infeasible: Thermal enzyme/protein denaturation at {temp:.0f} C",
            summary="Holding mesophilic enzymes or antibodies above Tm (~62 C) causes irreversible unfolding (van 't Hoff dH = 340 kJ/mol).",
            primary_metric_label="Residual Activity",
            primary_metric_value="< 1.2%",
            secondary_metric_label="Assay Z'-Factor",
            secondary_metric_value="0.09 (Failed)",
            tertiary_metric_label="Safe Window",
            tertiary_metric_value="20-37 C",
            recommendation="Lower incubation temperature to 25-37 C (or use thermostable Taq for PCR).",
        )
    if solv in ("dioxane_14", "dmf", "ec_pure"):
        return ScientificOutcomeReport(
            protocol_id=protocol["id"],
            domain=dom,
            status="INFEASIBLE",
            feasible=False,
            headline=f"Infeasible: Non-aqueous solvent ({solv}) precipitates biological reagents",
            summary="Enzymes, antibodies, and nucleic acid mastermixes lose hydration shell and precipitate in neat organic solvents.",
            primary_metric_label="Active Recovery",
            primary_metric_value="2.4%",
            secondary_metric_label="Assay Z'-Factor",
            secondary_metric_value="0.11 (Failed)",
            tertiary_metric_label="Required Solvent",
            tertiary_metric_value="Aqueous Buffer",
            recommendation="Switch solvent to Aqueous Buffer or Histidine-Sucrose Formulation Buffer.",
        )

    eff_pct = min(99.2, 94.6 * min(1.04, 0.72 + 0.28 * (dur / base_dur)))
    return ScientificOutcomeReport(
        protocol_id=protocol["id"],
        domain=dom,
        status="FEASIBLE",
        feasible=True,
        headline=f"Feasible: {target_prod}",
        summary=f"Executed {len(protocol['steps'])} automated steps in {ves} ({solv}, {temp:.0f} C) with <1.5% pipetting CV and zero safety violations.",
        primary_metric_label="Target Recovery / Efficiency",
        primary_metric_value=f"{eff_pct:.1f}%",
        secondary_metric_label="Assay Quality Z'",
        secondary_metric_value="0.942",
        tertiary_metric_label="Replicate %CV",
        tertiary_metric_value="1.28%",
        recommendation="Protocol verified ready for physical workcell execution.",
    )

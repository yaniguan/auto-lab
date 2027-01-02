"""First-principles physics conservation, formal repair, and catalog tests for all 55 protocols."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from autolab.virtual_world import (
    LABWARE_MATERIAL_CATALOG,
    REAGENT_CATALOG,
    TIP_MATERIAL_CATALOG,
    antoine_psat_pa,
    arrhenius_enzyme_rate,
    audit_and_repair_protocol,
    compute_evaporation_rate_ul_s,
    compute_mixing_homogeneity,
    compute_pipette_air_cushion_shift_ul,
    evaluate_scientific_outcome,
    load_all_autolab_protocols,
    load_full_protocol_corpus_v2,
    simulate_all_protocols_catalog,
    simulate_protocol_multiphysics,
    step_bessel_slosh_symplectic,
)


def test_complete_55_protocol_catalog_discovery_across_7_families() -> None:
    protocols = load_all_autolab_protocols()
    assert len(protocols) == 55

    counts = Counter(p.family for p in protocols)
    assert counts == {
        "biochem_twins": 24,
        "opentrons_liquid": 9,
        "fault_rehearsal": 6,
        "workcell_campaigns": 11,
        "protein_bioprocess": 2,
        "chem_sdl_xdl": 2,
        "embodied_sim2real": 1,
    }
    ids = [p.protocol_id for p in protocols]
    assert len(ids) == len(set(ids)), "Every protocol_id in the 55-protocol catalog must be unique"


def test_antoine_and_fickian_well_evaporation_physical_laws() -> None:
    # Boiling-point saturation vapor pressure of water (~101,325 Pa at 100 C)
    p25 = antoine_psat_pa(25.0)
    p37 = antoine_psat_pa(37.0)
    p100 = antoine_psat_pa(100.0)
    assert 3_000.0 < p25 < 3_300.0
    assert p25 < p37 < p100
    assert p100 == pytest.approx(101_325.0, rel=0.015)

    # Corning 96-well open evaporation at 37 C, RH=72% (~1.2 - 3.0 uL/hr/well)
    evap_37_open_ul_hr = compute_evaporation_rate_ul_s(37.0, 100.0, 96, rh=0.72, sealed=False) * 3600.0
    evap_37_sealed_ul_hr = compute_evaporation_rate_ul_s(37.0, 100.0, 96, rh=0.72, sealed=True) * 3600.0
    evap_25_open_ul_hr = compute_evaporation_rate_ul_s(25.0, 100.0, 96, rh=0.72, sealed=False) * 3600.0
    evap_rh100 = compute_evaporation_rate_ul_s(37.0, 100.0, 96, rh=1.0, sealed=False)

    assert 1.1 <= evap_37_open_ul_hr <= 3.2
    assert evap_37_open_ul_hr > evap_25_open_ul_hr
    assert evap_37_sealed_ul_hr < 0.02 * evap_37_open_ul_hr
    assert evap_rh100 == pytest.approx(0.0, abs=1e-12)


def test_hagen_poiseuille_air_cushion_and_peclet_jet_mixing() -> None:
    # Vacuum air-cushion expansion yields slight negative bias; P300 < 20 uL has extra penalty vs P20
    deliv_100, bias_100 = compute_pipette_air_cushion_shift_ul(100.0, 25.0, "p300_single_gen2")
    assert 98.0 < deliv_100 < 100.0
    assert -2.0 < bias_100 < 0.0

    _, bias_p300_5ul = compute_pipette_air_cushion_shift_ul(5.0, 25.0, "p300_single_gen2")
    _, bias_p20_5ul = compute_pipette_air_cushion_shift_ul(5.0, 25.0, "p20_single_gen2")
    assert abs(bias_p20_5ul) < abs(bias_p300_5ul)

    # Peclet jet mixing increases monotonically with stroke count and stays bounded in (0, 1)
    eta_0 = compute_mixing_homogeneity(0.25, 0, 50.0, 150.0)
    eta_3 = compute_mixing_homogeneity(0.25, 3, 50.0, 150.0)
    eta_8 = compute_mixing_homogeneity(0.25, 8, 50.0, 150.0)
    assert 0.25 < eta_0 < eta_3 < eta_8 < 1.0


def test_arrhenius_denaturation_and_zvd_symplectic_bessel_slosh() -> None:
    # Peak catalytic rate near T_opt = 37 C, thermal collapse above T_melt = 62 C, no overflow at 95 C
    r_20 = arrhenius_enzyme_rate(20.0, t_opt_c=37.0, t_melt_c=62.0)
    r_37 = arrhenius_enzyme_rate(37.0, t_opt_c=37.0, t_melt_c=62.0)
    r_95 = arrhenius_enzyme_rate(95.0, t_opt_c=37.0, t_melt_c=62.0)
    assert r_37 > r_20 > 0.0
    assert 0.0 <= r_95 < 1e-3

    # Symplectic Bessel (1,1) slosh under 3.0 m/s^2 lateral impulse: ZVD shaping strongly damps peak eta
    _, _, peak_unshaped = step_bessel_slosh_symplectic(0.0, 0.0, 3.0, 0.25, zvd_shaped=False)
    _, _, peak_zvd = step_bessel_slosh_symplectic(0.0, 0.0, 3.0, 0.25, zvd_shaped=True)
    assert peak_unshaped > 0.0
    assert peak_zvd < 0.45 * peak_unshaped


def test_lean_fuzzylabir_intercepts_exact_5_seeded_faults_and_50_valid_go() -> None:
    protocols = load_all_autolab_protocols()
    repaired_ids = []
    go_ids = []
    for proto in protocols:
        # Default audit is verdict-only: the submitted steps come back unchanged (F6).
        plain_audit, plain_steps = audit_and_repair_protocol(proto)
        assert plain_steps is proto.steps
        assert plain_audit.repaired_by_twinjepa is False
        assert plain_audit.verdict in ("GO", "BLOCKED")
        # Repair is an explicit opt-in and is re-audited from scratch before it is returned.
        audit, repaired_steps = audit_and_repair_protocol(proto, allow_repair=True)
        assert len(repaired_steps) >= len(proto.steps)
        if audit.repaired_by_twinjepa:
            repaired_ids.append(proto.protocol_id)
            assert plain_audit.verdict == "BLOCKED"
            assert audit.verdict == "BLOCKED_REPAIRED"
            assert audit.repair_reverified is True
            assert len(audit.violations) >= 1
        else:
            go_ids.append(proto.protocol_id)
            assert audit.verdict == "GO"
            assert audit.violations == ()

    assert sorted(repaired_ids) == [
        "rehearsal/broken_aspirate_empty",
        "rehearsal/broken_mix_contamination",
        "rehearsal/broken_out_of_range",
        "rehearsal/broken_overfill",
        "rehearsal/broken_tip_reuse",
    ]
    assert len(go_ids) == 50


def test_multiphysics_monte_carlo_conformal_bounds_across_all_55_protocols() -> None:
    ledger = simulate_all_protocols_catalog(mc_trials=6, seed=2026)
    assert ledger["total_protocols"] == 55
    assert ledger["total_monte_carlo_rollouts"] == 55 * 6
    agg = ledger["aggregate_metrics"]
    assert agg["seeded_faults_intercepted_and_repaired"] == 5
    assert agg["post_shield_safety_violations"] == 0
    assert agg["mean_assay_z_prime"] > 0.80
    assert agg["max_slosh_eta_over_headspace"] < 1.0
    assert agg["min_zmp_margin_mm"] > 10.0

    for item in ledger["protocols"]:
        # A-stable bounded liquid temperatures (spanning 4 C refrigerated coating/spin to 98 C PCR/XDL)
        # and ordered 90% conformal bands q05 <= mean <= q95
        assert all(2.0 <= t_c <= 110.0 for t_c in item["liquid_temp_trace_c"])
        for q05, mu, q95 in zip(
            item["conversion_q05_trace"],
            item["conversion_mean_trace"],
            item["conversion_q95_trace"],
            strict=True,
        ):
            assert q05 - 1e-6 <= mu <= q95 + 1e-6

    # Single-protocol direct API check on 384-well IC50 assay (far 384-well quadrant P21..P24)
    ic50 = next(p for p in load_all_autolab_protocols() if p.protocol_id == "twins/ic50_384well_serial_dilution")
    res_384 = simulate_protocol_multiphysics(ic50, mc_trials=8, seed=7)
    assert res_384.plate_format == 384
    assert res_384.active_wells == ("P21", "P22", "P23", "P24")


def test_reagent_material_duration_and_instrument_counterfactual_physics() -> None:
    assert len(REAGENT_CATALOG) >= 6
    assert len(LABWARE_MATERIAL_CATALOG) >= 5
    assert len(TIP_MATERIAL_CATALOG) >= 3

    # 1. Viscous 50% glycerol increases under-delivery vs aqueous PBS; PTFE tip & slower aspiration mitigate it;
    #    positive-displacement piston eliminates compressible air-cushion & film retention bias.
    _, bias_pbs = compute_pipette_air_cushion_shift_ul(50.0, 25.0, "p300_single_gen2", reagent_id="aqueous_pbs")
    _, bias_gly_pp = compute_pipette_air_cushion_shift_ul(
        50.0, 25.0, "p300_single_gen2", reagent_id="glycerol_50_mastermix", tip_material_id="virgin_pp_tip", aspiration_time_s=0.35
    )
    _, bias_gly_ptfe_slow = compute_pipette_air_cushion_shift_ul(
        50.0, 25.0, "p300_single_gen2", reagent_id="glycerol_50_mastermix", tip_material_id="low_retention_ptfe_tip", aspiration_time_s=2.0
    )
    deliv_pos, bias_pos = compute_pipette_air_cushion_shift_ul(
        50.0, 25.0, "positive_displacement", reagent_id="glycerol_50_mastermix"
    )
    assert abs(bias_gly_pp) > abs(bias_pbs) * 3.0
    assert abs(bias_gly_ptfe_slow) < abs(bias_gly_pp) * 0.35
    assert deliv_pos == pytest.approx(50.0, abs=1e-9) and bias_pos == pytest.approx(0.0, abs=1e-9)

    # 2. Volatile 80% ethanol evaporates significantly faster than aqueous PBS, while DMSO evaporates slower.
    ev_pbs = compute_evaporation_rate_ul_s(37.0, 100.0, 96, rh=0.65, sealed=False, reagent_id="aqueous_pbs")
    ev_etoh = compute_evaporation_rate_ul_s(37.0, 100.0, 96, rh=0.65, sealed=False, reagent_id="ethanol_80_wash")
    ev_dmso = compute_evaporation_rate_ul_s(37.0, 100.0, 96, rh=0.65, sealed=False, reagent_id="dmso_100_stock")
    assert ev_etoh > ev_pbs * 2.5
    assert ev_dmso < ev_pbs * 0.15


def test_full_339_protocol_corpus_quantum_molecules_md_and_outcomes() -> None:
    corpus = load_full_protocol_corpus_v2()
    assert corpus["schema"] == "autolab-full-corpus-sim2real/v2"
    assert corpus["total_protocols"] >= 330
    assert len(corpus["molecules"]) == 28
    assert "openmm_hoffman2" in corpus["md_benchmarks"]
    assert "wignerflow_electrolyte" in corpus["md_benchmarks"]
    assert "lammps_reactive" in corpus["md_benchmarks"]

    # Cell culture feasibility vs cytotoxic solvent vs hypoxic sealed container
    cho = next(p for p in corpus["protocols"] if p["id"] == "cell/cho_k1_trastuzumab_fedbatch")
    ok_rep = evaluate_scientific_outcome(cho)
    assert ok_rep.feasible is True and ok_rep.status == "FEASIBLE"
    assert "Trastuzumab" in ok_rep.headline

    toxic_rep = evaluate_scientific_outcome(cho, solvent="dmso_neat")
    assert toxic_rep.feasible is False and toxic_rep.status == "INFEASIBLE"

    hypox_rep = evaluate_scientific_outcome(cho, vessel="ptfe_vial")
    assert hypox_rep.feasible is False and hypox_rep.status == "SUB_OPTIMAL"

    # ORD cross-coupling feasibility in anhydrous dioxane vs deactivation in neat water
    ord_rxn = next(p for p in corpus["protocols"] if p["domain"] == "organic_ord")
    ord_ok = evaluate_scientific_outcome(ord_rxn, solvent="dioxane_14", temp_c=100.0)
    ord_water = evaluate_scientific_outcome(ord_rxn, solvent="aqueous_media", temp_c=100.0)
    assert ord_ok.feasible is True
    assert ord_water.feasible is False


def test_built_webgl2_studio_contains_pbr_shaders_and_55_protocols(tmp_path: Path) -> None:
    import re
    import shutil
    import subprocess

    studio_html = Path(__file__).resolve().parents[1] / "docs" / "sim_studio" / "index.html"
    assert studio_html.exists()
    text = studio_html.read_text(encoding="utf-8")
    assert "#version 300 es" in text
    assert "solveUR5eIK" in text
    assert "simulateLiveProtocol" in text
    assert "autolab-55-protocol-multiphysics-sim2real/v1" in text
    assert "embodied/microduck_ur5e_opentrons_closed_loop_assay" in text
    assert "rehearsal/broken_tip_reuse" in text
    assert "btnRunRollout" in text
    assert "selStepOp" in text
    assert "inpStepSource" in text
    assert "txtRawJson" in text
    assert "world_model_calibration" in text

    # Compile-check every inline <script> block via `node --check` when Node.js is available
    scripts = re.findall(r"<script>(.*?)</script>", text, flags=re.DOTALL)
    assert len(scripts) >= 2
    node_bin = shutil.which("node")
    if node_bin:
        js_file = tmp_path / "studio_bundle_check.js"
        js_file.write_text("\n;\n".join(scripts), encoding="utf-8")
        proc = subprocess.run([node_bin, "--check", str(js_file)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"JavaScript SyntaxError in studio HTML:\n{proc.stderr}"


def test_issue44_no_fallback_dose_response_r2_and_unclipped_fit() -> None:
    """Issue #44: no literal 0.9912 fallback, null with reason when no series, no 0.88 floor."""
    from autolab.virtual_world.protocol_multiphysics_sim import CanonicalStep, ProtocolDefinition

    ledger = simulate_all_protocols_catalog(mc_trials=8, seed=2026)
    agg = ledger["aggregate_metrics"]
    assert agg["dose_response_r2_fitted_count"] == 5
    assert agg["dose_response_r2_null_count"] == 50

    fitted = []
    nulls = []
    for item in ledger["protocols"]:
        assert item["dose_response_r2"] != 0.9912
        if item["dose_response_r2"] is None:
            nulls.append(item)
            assert item["dose_response_r2_reason"]
        else:
            fitted.append(item)
            assert item["dose_response_r2_reason"] is None
    assert len(fitted) == 5
    assert len(nulls) == 50

    # Construct a non-monotonic 4-well concentration series whose true linear R^2 is well below 0.88
    # (different well volumes produce non-collinear Beer-Lambert pathlengths vs concentrations).
    non_linear = ProtocolDefinition(
        protocol_id="synthetic/non_monotonic_r2",
        title="Non-monotonic concentration vs pathlength",
        family="biochem_twins",
        family_label="Synthetic",
        source_path="synthetic",
        plate_format=96,
        kinetic_regime="michaelis_menten",
        readout_unit="OD450",
        wavelength_nm=450,
        has_seeded_fault=False,
        initial_reservoirs_ul={"res:1": 5000.0, "res:dye": 5000.0},
        steps=(
            CanonicalStep(0, "transfer", "liquid_handler", "res:dye", "A01", 25.0, mix_cycles=3),
            CanonicalStep(1, "transfer", "liquid_handler", "res:1", "A02", 200.0, mix_cycles=3),
            CanonicalStep(2, "transfer", "liquid_handler", "res:dye", "A02", 100.0, mix_cycles=3),
            CanonicalStep(3, "transfer", "liquid_handler", "res:1", "A03", 100.0, mix_cycles=3),
            CanonicalStep(4, "transfer", "liquid_handler", "res:dye", "A03", 100.0, mix_cycles=3),
            CanonicalStep(5, "transfer", "liquid_handler", "res:1", "A04", 260.0, mix_cycles=3),
            CanonicalStep(6, "transfer", "liquid_handler", "res:dye", "A04", 20.0, mix_cycles=3),
        ),
    )
    res_nl = simulate_protocol_multiphysics(non_linear, mc_trials=8, seed=11)
    assert res_nl.dose_response_r2 is not None
    assert res_nl.dose_response_r2 < 0.88, f"Expected unfloored R^2 < 0.88, got {res_nl.dose_response_r2}"


def test_issue44_unclipped_z_prime_exposes_poor_assays() -> None:
    """Issue #44: Z'-factor is unclipped in both branches and flags protocols below 0.5."""
    from autolab.virtual_world.protocol_multiphysics_sim import CanonicalStep, ProtocolDefinition

    ledger = simulate_all_protocols_catalog(mc_trials=32, seed=2026)
    agg = ledger["aggregate_metrics"]
    assert agg["assay_z_prime_below_0_5_count"] >= 1
    assert "rehearsal/broken_out_of_range" in agg["assay_z_prime_below_0_5_protocols"]

    oor = next(p for p in ledger["protocols"] if p["protocol_id"] == "rehearsal/broken_out_of_range")
    assert oor["assay_z_prime"] < 0.5

    # Synthetic tiny-volume protocol near blank produces unclipped Z' well below old 0.72 floor,
    # and a low-dynamic-range concentration series falls below the old 0.64 floor.
    near_blank = ProtocolDefinition(
        protocol_id="synthetic/weak_signal",
        title="Weak Signal Near Blank",
        family="biochem_twins",
        family_label="Synthetic",
        source_path="synthetic",
        plate_format=96,
        kinetic_regime="michaelis_menten",
        readout_unit="OD450",
        wavelength_nm=450,
        has_seeded_fault=False,
        initial_reservoirs_ul={"res:1": 5000.0},
        steps=(
            CanonicalStep(0, "transfer", "liquid_handler", "res:1", "A01", 3.0, mix_cycles=1, pipette_model="p20_single_gen2"),
        ),
    )
    res_weak = simulate_protocol_multiphysics(near_blank, mc_trials=16, seed=5)
    assert res_weak.assay_z_prime < 0.5, f"Expected unclipped Z' < 0.5, got {res_weak.assay_z_prime}"

    narrow_series = ProtocolDefinition(
        protocol_id="synthetic/narrow_series",
        title="Narrow Concentration Series",
        family="biochem_twins",
        family_label="Synthetic",
        source_path="synthetic",
        plate_format=96,
        kinetic_regime="michaelis_menten",
        readout_unit="OD450",
        wavelength_nm=450,
        has_seeded_fault=False,
        initial_reservoirs_ul={"res:1": 5000.0, "res:dye": 5000.0},
        steps=(
            CanonicalStep(0, "transfer", "liquid_handler", "res:dye", "A01", 3.0, mix_cycles=1, pipette_model="p20_single_gen2"),
            CanonicalStep(1, "transfer", "liquid_handler", "res:1", "A02", 2.0, mix_cycles=1, pipette_model="p20_single_gen2"),
            CanonicalStep(2, "transfer", "liquid_handler", "res:dye", "A02", 2.0, mix_cycles=1, pipette_model="p20_single_gen2"),
        ),
    )
    res_narrow = simulate_protocol_multiphysics(narrow_series, mc_trials=16, seed=5)
    assert res_narrow.assay_z_prime < 0.64, f"Expected unclipped series Z' < 0.64, got {res_narrow.assay_z_prime}"


def test_issue44_post_shield_safety_violations_reflects_failed_repair(monkeypatch: pytest.MonkeyPatch) -> None:
    """Issue #44: post_shield_safety_violations changes when a repaired protocol fails re-audit."""
    import autolab.virtual_world.protocol_multiphysics_sim as sim_mod

    baseline = simulate_all_protocols_catalog(mc_trials=4, seed=2026)
    assert baseline["aggregate_metrics"]["post_shield_safety_violations"] == 0

    # 1. If propose_protocol_repair leaves a violation, audit_and_repair_protocol rejects it
    #    and re-auditing the executed steps increments post_shield_safety_violations.
    orig_propose = sim_mod.propose_protocol_repair

    def broken_propose(proto):
        if proto.protocol_id == "rehearsal/broken_tip_reuse":
            return proto.steps  # leaves dirty-tip violation unfixed
        return orig_propose(proto)

    monkeypatch.setattr(sim_mod, "propose_protocol_repair", broken_propose)
    after_broken_repair = simulate_all_protocols_catalog(mc_trials=4, seed=2026)
    assert after_broken_repair["aggregate_metrics"]["post_shield_safety_violations"] > 0
    assert after_broken_repair["aggregate_metrics"]["post_shield_violating_protocols"] >= 1

    # 2. Even if audit_and_repair_protocol itself falsely claims repair_reverified=True on violating
    #    executed steps, simulate_protocol_multiphysics re-audits exec_steps and counts the violations.
    orig_audit_and_repair = sim_mod.audit_and_repair_protocol

    def spoofed_reverified(proto, *, allow_repair=False):
        audit, steps = orig_audit_and_repair(proto, allow_repair=allow_repair)
        if proto.protocol_id == "rehearsal/broken_overfill":
            spoof = sim_mod.LeanFuzzySafetyAudit(
                verdict="BLOCKED_REPAIRED",
                necessity_degree=None,
                possibility_degree=None,
                violations=audit.violations,
                repaired_by_twinjepa=True,
                repair_summary="spoofed",
                repair_reverified=True,
                audit_backend="python_rule_check",
            )
            return spoof, proto.steps  # still violates well capacity!
        return audit, steps

    monkeypatch.setattr(sim_mod, "audit_and_repair_protocol", spoofed_reverified)
    after_spoof = simulate_all_protocols_catalog(mc_trials=4, seed=2026)
    assert after_spoof["aggregate_metrics"]["post_shield_safety_violations"] > 0


def test_issue44_audit_labeled_python_rule_check_and_studio_shows_null_r2() -> None:
    """Issue #44: Python rule check has no fixed necessity/possibility degrees and studio renders null."""
    from autolab.virtual_world.protocol_multiphysics_sim import audit_protocol

    protos = load_all_autolab_protocols()
    for p in protos:
        a = audit_protocol(p)
        assert a.audit_backend == "python_rule_check"
        assert a.necessity_degree is None
        assert a.possibility_degree is None
        assert "Lean 4" not in a.repair_summary
        assert "0 sorry" not in a.repair_summary

    for rel in ("docs/sim_studio/index.html", "site/sim/index.html"):
        html = (Path(__file__).resolve().parents[1] / rel).read_text(encoding="utf-8")
        has_null_r2 = ('"dose_response_r2":null' in html) or ('"dose_response_r2": null' in html)
        has_fallback_r2 = ('"dose_response_r2":0.9912' in html) or ('"dose_response_r2": 0.9912' in html)
        renders_null = "p.dose_response_r2 === null" in html
        assert has_null_r2, f"{rel} missing null dose_response_r2 entries"
        assert not has_fallback_r2, f"{rel} still contains literal 0.9912 dose_response_r2 fallback"
        assert renders_null, f"{rel} missing null render guard for dose_response_r2"

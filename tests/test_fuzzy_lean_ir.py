"""Tests for `autolab.protocol.fuzzy_lean_ir` and Lean 4 `AutoLabLean.{FuzzyIR,ProtocolDSL,Protocols}`."""

from __future__ import annotations

import os
import random

import pytest

from autolab.catalog import REPO_ROOT
from autolab.protocol.fuzzy_lean_ir import (
    LEXICON,
    CargoFragility,
    FuzzyAgitate,
    FuzzyIncubate,
    FuzzyObserveUntil,
    FuzzyProgram,
    FuzzySeal,
    FuzzyTransfer,
    FuzzyVal,
    FuzzyWellSpec,
    HalAgitate,
    HalIncubate,
    HalSensorGuardedWait,
    HalTransfer,
    Interval,
    WorkcellCapabilities,
    compile_and_verify_fuzzy_ir,
    find_fuzzy_lean_binary,
    find_lake_executable,
    find_min_safe_alpha_permille,
    lean_compile_and_verify_batch,
    lean_compile_and_verify_fuzzy_ir,
    narrow_program_to_alpha,
    py_compile_and_verify_fuzzy_ir,
    render_lean_protocol_module,
    run_at_alpha,
    transpile_natural_language_sop,
    transpile_opentrons_protocol,
    transpile_protocol_to_lean,
    transpile_rehearsal_json,
    transpile_xdl_xml,
    verify_generated_lean_source,
)


def _require_or_skip(available: bool, reason: str) -> None:
    if not available:
        if os.environ.get("AUTOLAB_REQUIRE_LEAN") == "1":
            pytest.fail(f"{reason} (AUTOLAB_REQUIRE_LEAN=1)", pytrace=False)
        pytest.skip(reason)


def _build_wlp106_silver_stain() -> FuzzyProgram:
    return FuzzyProgram(
        name="WLP_106_Pierce_Silver_Stain",
        wells=(
            FuzzyWellSpec(0, "sensitizer_stock", 30_000_000, 500_000, 50_000_000, init_solute_fmol=300_000_000),
            FuzzyWellSpec(1, "developer_stock", 30_000_000, 500_000, 50_000_000, init_solute_fmol=600_000_000),
            FuzzyWellSpec(2, "stop_5pct_AcOH", 30_000_000, 500_000, 50_000_000),
            FuzzyWellSpec(3, "gel_tray", 5_000_000, 100_000, 120_000_000, fragility=CargoFragility.PROTEIN_COMPLEX),
        ),
        steps=(
            FuzzyTransfer(0, 3, FuzzyVal.with_tol(25_000_000, 250_000), pip_tol_nl=50_000),
            FuzzyIncubate(3, LEXICON["roomTemp"], FuzzyVal.trap(58, 60, 60, 62, "exactly_1min"), evap_nl_per_hour=500),
            FuzzyIncubate(
                3,
                LEXICON["roomTemp"],
                FuzzyVal.trap(300, 1800, 1800, 57600, "30min[5m..overnight]"),
                evap_nl_per_hour=500,
            ),
            FuzzyTransfer(
                1,
                3,
                FuzzyVal.crisp(25_000_000),
                pip_tol_nl=0,
                lag_s=LEXICON["immediately"],
                max_quench_lag_s=20,
            ),
            FuzzyObserveUntil(
                3,
                "protein_bands_optimal_intensity",
                "gel_tray_camera_rgb",
                FuzzyVal.trap(30, 120, 180, 180, "bands_2_to_3_min"),
                180,
            ),
            FuzzyTransfer(
                2,
                3,
                FuzzyVal.crisp(25_000_000),
                pip_tol_nl=0,
                lag_s=LEXICON["immediately"],
                max_quench_lag_s=15,
            ),
            FuzzyIncubate(3, LEXICON["roomTemp"], LEXICON["brieflyWash"], evap_nl_per_hour=500),
        ),
    )


def _build_unsealed_overnight_assay() -> FuzzyProgram:
    return FuzzyProgram(
        name="Unsealed_96Well_Overnight_Enzyme_Assay",
        wells=(
            FuzzyWellSpec(
                0,
                "assay_well_A1",
                45_000,
                20_000,
                300_000,
                init_solute_fmol=450_000,
                sealed=False,
                fragility=CargoFragility.PROTEIN_COMPLEX,
            ),
        ),
        steps=(
            FuzzyAgitate(0, LEXICON["gently"], FuzzyVal.trap(3, 4, 5, 6, "3-5_gentle_strokes")),
            FuzzyIncubate(0, LEXICON["body37C"], LEXICON["overnight"], evap_nl_per_hour=1500),
        ),
    )


def test_alpha_cut_antitone_defuzz_and_contextual_meet() -> None:
    """Verify outward-rounded permille `alpha_cut` antitone nesting, `defuzz_core`, and `meet` (`⊓`)."""
    for name, q in LEXICON.items():
        assert q.wf, f"Lexicon entry {name} must be well-formed"
        assert q.alpha_cut(0) == q.support_interval
        assert q.alpha_cut(1000) == q.core_interval
        assert q.core_interval.mem(q.defuzz_core)
        assert q.support_interval.mem(q.defuzz_core)
        cuts = [q.alpha_cut(a) for a in (0, 125, 334, 500, 750, 1000)]
        for earlier, later in zip(cuts, cuts[1:]):
            assert later.subset_of(earlier), f"Antitone violation on {name}: {later} not subset of {earlier}"

    # Contextual meet: WLP-103 "dry pellets briefly (10-15 min)" refines cleanly; "(24 h)" contradicts
    hint_10_15m = FuzzyVal.trap(600, 600, 900, 900, "(10-15min)")
    refined = FuzzyVal.meet(LEXICON["brieflyDry"], hint_10_15m)
    assert refined is not None and refined.wf
    assert refined.core_interval == Interval(600, 900)
    assert "⊓" in refined.to_lean_dsl()

    hint_24h = FuzzyVal.crisp(86_400, "(24h)")
    assert FuzzyVal.meet(LEXICON["brieflyDry"], hint_24h) is None
    contradict_val = FuzzyVal.meet_or_contradict(LEXICON["brieflyDry"], hint_24h)
    assert not contradict_val.wf


def test_four_fuzzy_verdict_branches_and_alpha_star_narrowing() -> None:
    """Verify all 4 `FuzzyVerdict` lattice outcomes, `alpha*` binary search, and HAL lowering."""
    wlp106 = _build_wlp106_silver_stain()

    # Branch 1: EPISTEMIC_SENSOR_REQUIRED on blind workcell
    blind_res = py_compile_and_verify_fuzzy_ir(wlp106, WorkcellCapabilities())
    assert blind_res.verdict == "EPISTEMIC_SENSOR_REQUIRED"
    assert "gel_tray_camera_rgb" in blind_res.reason

    # Branch 2: NECESSARILY_SAFE when RGB camera sensor is mounted (preserves 57,534 s slack)
    cam_caps = WorkcellCapabilities(available_sensors=("gel_tray_camera_rgb",))
    safe_res = py_compile_and_verify_fuzzy_ir(wlp106, cam_caps)
    assert safe_res.verdict == "NECESSARILY_SAFE"
    assert safe_res.scheduling_slack_s == 57_534
    assert safe_res.alpha_star_permille == 0
    assert len(safe_res.hal) == 7
    assert isinstance(safe_res.hal[0], HalTransfer) and safe_res.hal[0].vol_nl == 25_000_000
    assert isinstance(safe_res.hal[4], HalSensorGuardedWait) and safe_res.hal[4].hard_cutoff_s == 180

    # Human watchpoint also discharges epistemic modal obligations
    hum_res = py_compile_and_verify_fuzzy_ir(wlp106, WorkcellCapabilities(human_watchpoint=True))
    assert hum_res.verdict == "NECESSARILY_SAFE"

    # Branch 3: CORE_SAFE_NEEDS_NARROWING on unsealed overnight 96-well assay (exact alpha* = 334 permille)
    overnight_prog = _build_unsealed_overnight_assay()
    nar_res = py_compile_and_verify_fuzzy_ir(overnight_prog)
    assert nar_res.verdict == "CORE_SAFE_NEEDS_NARROWING"
    assert nar_res.alpha_star_permille == 334
    assert "evaporation underflow" in nar_res.reason
    assert len(nar_res.hal) == 2
    assert isinstance(nar_res.hal[0], HalAgitate)
    assert isinstance(nar_res.hal[1], HalIncubate) and nar_res.hal[1].dur_s == 46_800

    # Verify binary-search minimality: 333 permille still underflows, 334 permille is 0-cut safe!
    assert isinstance(run_at_alpha(0, WorkcellCapabilities(), narrow_program_to_alpha(333, overnight_prog)), str)
    st_334 = run_at_alpha(0, WorkcellCapabilities(), narrow_program_to_alpha(334, overnight_prog))
    assert isinstance(st_334, dict)
    assert st_334[0].vol_nl.lo >= 20_000
    # Non-volatile femtomole solute is conserved during unsealed solvent evaporation
    assert st_334[0].solute_fmol == Interval(450_000, 450_000)

    # Branch 4: NECESSARILY_UNSAFE on vigorous genomic DNA vortexing & unsealed >= 80 C boiling
    sheared_dna = FuzzyProgram(
        name="WLP_103_Genomic_DNA_Shear_Failure",
        wells=(
            FuzzyWellSpec(
                0,
                "gdna_tube",
                1_000_000,
                50_000,
                5_000_000,
                fragility=CargoFragility.FRAGILE_GENOMIC_OR_CELL,
            ),
        ),
        steps=(FuzzyAgitate(0, LEXICON["vigorously"], FuzzyVal.crisp(8)),),
    )
    unsafe_res = py_compile_and_verify_fuzzy_ir(sheared_dna)
    assert unsafe_res.verdict == "NECESSARILY_UNSAFE"
    assert "shear damage" in unsafe_res.reason
    assert find_min_safe_alpha_permille(WorkcellCapabilities(), sheared_dna) is None

    unsealed_boil = FuzzyProgram(
        name="Unsealed_95C_PCR_Denaturation",
        wells=(FuzzyWellSpec(0, "pcr_well", 50_000, 5_000, 200_000, sealed=False),),
        steps=(FuzzyIncubate(0, FuzzyVal.with_tol(950, 5), FuzzyVal.crisp(120)),),
    )
    boil_res = py_compile_and_verify_fuzzy_ir(unsealed_boil)
    assert boil_res.verdict == "NECESSARILY_UNSAFE"
    assert "80.0°C" in boil_res.reason

    sealed_boil = FuzzyProgram(
        name="Sealed_95C_PCR_Denaturation",
        wells=unsealed_boil.wells,
        steps=(FuzzySeal(0), *unsealed_boil.steps),
    )
    assert py_compile_and_verify_fuzzy_ir(sealed_boil).verdict == "NECESSARILY_SAFE"


def test_multiformat_transpilation_opentrons_rehearsal_twins_xdl_and_sop() -> None:
    """Transpile real Auto-Lab Opentrons YAML, REHEARSAL JSON, Twin JSON, XDL XML, and SOP prose."""
    # 1. Opentrons YAML (`examples/opentrons/dilution_series.yaml` + `plate_fill.yaml` + `reservoir_mix.yaml`)
    ot_yaml = REPO_ROOT / "examples" / "opentrons" / "dilution_series.yaml"
    ot_prog, ot_lean = transpile_protocol_to_lean(ot_yaml, def_name="otDilutionSeries")
    assert len(ot_prog.wells) == 10
    assert len(ot_prog.steps) == 25
    assert "lab_protocol" in ot_lean and "~gently" in ot_lean and "~roomTemp" in ot_lean
    ot_verdict = compile_and_verify_fuzzy_ir(ot_prog, verify_parity=True)
    assert ot_verdict.verdict == "NECESSARILY_SAFE"
    ot_state = run_at_alpha(0, WorkcellCapabilities(), ot_prog)
    assert isinstance(ot_state, dict)
    # Last serial-dilution well (`plate_A8`, wellId=9) retains positive femtomole dye bounds
    assert ot_state[9].solute_fmol.lo > 0

    for extra_yaml in ("plate_fill.yaml", "reservoir_mix.yaml"):
        p_extra = transpile_opentrons_protocol(REPO_ROOT / "examples" / "opentrons" / extra_yaml)
        assert compile_and_verify_fuzzy_ir(p_extra, verify_parity=True).verdict == "NECESSARILY_SAFE"

    # 2. REHEARSAL JSON (`examples/rehearsal/good_serial_dilution.json`)
    reh_json = REPO_ROOT / "examples" / "rehearsal" / "good_serial_dilution.json"
    reh_prog, reh_lean = transpile_protocol_to_lean(reh_json, def_name="rehearsalGoodDilution")
    assert len(reh_prog.steps) == 23  # 16 paired aspirate/dispense transfers + 7 mixes
    assert "xfer " in reh_lean and "mix_well " in reh_lean
    assert compile_and_verify_fuzzy_ir(reh_prog, verify_parity=True).verdict == "NECESSARILY_SAFE"

    # 3. Twin JSON (`examples/twins/ic50_384well_serial_dilution.json`)
    twin_json = REPO_ROOT / "examples" / "twins" / "ic50_384well_serial_dilution.json"
    twin_prog = transpile_rehearsal_json(twin_json)
    assert compile_and_verify_fuzzy_ir(twin_prog, verify_parity=True).verdict == "EPISTEMIC_SENSOR_REQUIRED"
    lum_caps = WorkcellCapabilities(available_sensors=("plate_reader_luminescence",))
    assert compile_and_verify_fuzzy_ir(twin_prog, lum_caps, verify_parity=True).verdict == "NECESSARILY_SAFE"

    # 4. Chemputer XDL XML preserving dropwise, room temperature, overnight, and contextual meet
    xdl_snippet = """
    <Synthesis>
      <Hardware><Component id="reactor" type="reactor"/></Hardware>
      <Reagents><Reagent name="substrate"/><Reagent name="quench_acid"/></Reagents>
      <Procedure>
        <Add vessel="reactor" reagent="substrate" volume="2 mL" dropwise="true"/>
        <Stir vessel="reactor" speed="gentle" cycles="5"/>
        <HeatChill vessel="reactor" temp="room temperature" time="overnight"/>
        <Dry vessel="reactor" temp="room temperature" time="briefly (10-15 min)"/>
        <Monitor vessel="reactor" phenomenon="uv_vis_conversion_plateau" sensor="inline_uv_vis" window="1-3 min" cutoff_s="240"/>
        <Add vessel="reactor" reagent="quench_acid" volume="0.5 mL" time="immediately"/>
      </Procedure>
    </Synthesis>
    """
    xdl_caps = WorkcellCapabilities(available_sensors=("inline_uv_vis",))
    xdl_direct = transpile_xdl_xml(xdl_snippet, name="XDL_Direct")
    xdl_prog, xdl_lean = transpile_protocol_to_lean(xdl_snippet, def_name="xdlSynthesis", capabilities=xdl_caps)
    assert len(xdl_direct.steps) == len(xdl_prog.steps)
    assert "~dropwise" in xdl_lean
    assert "~overnight" in xdl_lean
    assert "(~brieflyDry ⊓ " in xdl_lean
    assert "~immediately" in xdl_lean
    assert 'observe_until 0 phenom "uv_vis_conversion_plateau"' in xdl_lean
    assert compile_and_verify_fuzzy_ir(xdl_prog, xdl_caps, verify_parity=True).verdict == "NECESSARILY_SAFE"

    # 5. Natural-language wet-lab SOP prose (preserving fuzzy terms & phenomenological guards)
    sop_prose = """
    1. Add 500 uL ethanol wash to Chlorella genomic DNA pellet tube.
    2. Mix gently by inversion 4 times.
    3. Dry pellets briefly (10-15 min) at room temperature.
    4. Add 100 uL TE buffer dropwise to genomic DNA pellet.
    5. Incubate until OD600 reaches 0.6-0.8 (30-60 min).
    """
    od_caps = WorkcellCapabilities(available_sensors=("od600_turbidity_probe",))
    sop_prog, sop_lean = transpile_protocol_to_lean(sop_prose, name="WLP_Prose_SOP", capabilities=od_caps)
    assert sop_prog.wells[0].fragility is CargoFragility.FRAGILE_GENOMIC_OR_CELL
    assert "~gently" in sop_lean and "(~brieflyDry ⊓ " in sop_lean and "~dropwise" in sop_lean
    assert compile_and_verify_fuzzy_ir(sop_prog, WorkcellCapabilities(), verify_parity=True).verdict == "EPISTEMIC_SENSOR_REQUIRED"
    assert compile_and_verify_fuzzy_ir(sop_prog, od_caps, verify_parity=True).verdict == "NECESSARILY_SAFE"

    # Contradictory contextual meet in SOP prose ("briefly (24 hours)") is statically rejected
    contradictory_sop = transpile_natural_language_sop("Dry pellets briefly (24 hours) at room temperature.")
    assert compile_and_verify_fuzzy_ir(contradictory_sop, verify_parity=True).verdict == "NECESSARILY_UNSAFE"


def test_python_vs_compiled_lean_binary_differential_parity() -> None:
    """Verify 100% differential parity between Python mirror and compiled `autolab-lean --batch-tsv`."""
    binary = find_fuzzy_lean_binary()
    _require_or_skip(binary is not None, "Compiled `autolab-lean` binary not found in `lean/.lake/build/bin/`")

    rng = random.Random(20261215)
    batch_cases: list[tuple[FuzzyProgram, WorkcellCapabilities]] = [
        (_build_wlp106_silver_stain(), WorkcellCapabilities()),
        (_build_wlp106_silver_stain(), WorkcellCapabilities(available_sensors=("gel_tray_camera_rgb",))),
        (_build_unsealed_overnight_assay(), WorkcellCapabilities()),
        (transpile_opentrons_protocol(REPO_ROOT / "examples" / "opentrons" / "dilution_series.yaml"), WorkcellCapabilities()),
        (transpile_rehearsal_json(REPO_ROOT / "examples" / "rehearsal" / "good_serial_dilution.json"), WorkcellCapabilities()),
    ]

    fragilities = list(CargoFragility)
    lex_temps = [LEXICON["roomTemp"], LEXICON["coldRoom"], LEXICON["onIce"], LEXICON["body37C"], FuzzyVal.with_tol(880, 10)]
    lex_durs = [LEXICON["brieflyWash"], LEXICON["brieflyDry"], LEXICON["overnight"], FuzzyVal.with_tol(600, 60)]
    lex_shears = [LEXICON["gently"], LEXICON["mixWell"], LEXICON["vigorously"]]

    for i in range(60):
        wells = (
            FuzzyWellSpec(
                0,
                "src_stock",
                rng.randint(100_000, 900_000),
                20_000,
                2_000_000,
                init_solute_fmol=rng.randint(0, 5_000_000),
                fragility=rng.choice(fragilities),
            ),
            FuzzyWellSpec(
                1,
                "dst_well",
                rng.randint(30_000, 120_000),
                20_000,
                rng.randint(150_000, 600_000),
                init_solute_fmol=rng.randint(0, 500_000),
                fragility=rng.choice(fragilities),
            ),
        )
        steps: list[
            FuzzyTransfer | FuzzySeal | FuzzyIncubate | FuzzyAgitate | FuzzyObserveUntil
        ] = []
        for _ in range(rng.randint(2, 5)):
            choice = rng.randint(0, 4)
            if choice == 0:
                v = rng.randint(10_000, 120_000)
                steps.append(
                    FuzzyTransfer(
                        0,
                        1,
                        FuzzyVal.with_tol(v, rng.randint(0, 20_000)),
                        pip_tol_nl=rng.randint(0, 3_000),
                        lag_s=LEXICON["immediately"],
                        max_quench_lag_s=rng.choice([None, 10, 25]),
                    )
                )
            elif choice == 1:
                steps.append(FuzzySeal(1))
            elif choice == 2:
                steps.append(
                    FuzzyIncubate(
                        1,
                        rng.choice(lex_temps),
                        rng.choice(lex_durs),
                        evap_nl_per_hour=rng.choice([0, 500, 1500, 2500]),
                    )
                )
            elif choice == 3:
                steps.append(
                    FuzzyAgitate(
                        1,
                        rng.choice(lex_shears),
                        FuzzyVal.trap(rng.choice([1, 3, 4]), 5, 7, 9, "strokes"),
                    )
                )
            else:
                steps.append(
                    FuzzyObserveUntil(
                        1,
                        "optical_readout",
                        "cam_sensor",
                        FuzzyVal.trap(10, 30, 60, rng.choice([90, 250]), "obs_win"),
                        hard_cutoff_s=180,
                    )
                )
        caps = WorkcellCapabilities(
            available_sensors=("cam_sensor",) if rng.random() < 0.65 else (),
            human_watchpoint=(rng.random() < 0.15),
        )
        batch_cases.append((FuzzyProgram(f"rand_proto_{i}", wells, tuple(steps)), caps))

    lean_results = lean_compile_and_verify_batch(batch_cases, binary_path=binary)
    assert len(lean_results) == len(batch_cases)

    seen_verdicts: set[str] = set()
    for (prog, caps), lean_res in zip(batch_cases, lean_results):
        py_res = py_compile_and_verify_fuzzy_ir(prog, caps)
        seen_verdicts.add(py_res.verdict)
        assert lean_res.verdict == py_res.verdict, f"Verdict mismatch on {prog.name}: py={py_res} vs lean={lean_res}"
        assert lean_res.hal == py_res.hal, f"HAL mismatch on {prog.name}: py={py_res.hal} vs lean={lean_res.hal}"
        assert lean_res.alpha_star_permille == py_res.alpha_star_permille
        assert lean_res.scheduling_slack_s == py_res.scheduling_slack_s

    # All 4 verdict classes must have been exercised in differential parity
    assert seen_verdicts == {
        "NECESSARILY_SAFE",
        "CORE_SAFE_NEEDS_NARROWING",
        "EPISTEMIC_SENSOR_REQUIRED",
        "NECESSARILY_UNSAFE",
    }

    # Single-item helper parity
    single_lean = lean_compile_and_verify_fuzzy_ir(_build_unsealed_overnight_assay(), binary_path=binary)
    assert single_lean.verdict == "CORE_SAFE_NEEDS_NARROWING" and single_lean.alpha_star_permille == 334


def test_generated_lean_protocol_files_compile_in_lean_kernel() -> None:
    """Compile transpiled `.lean` `lab_protocol` modules directly through `lake env lean`."""
    lake_exe = find_lake_executable()
    binary = find_fuzzy_lean_binary()
    _require_or_skip(
        lake_exe is not None and binary is not None,
        "`lake` or prebuilt `AutoLabLean` artifacts not available for live `.lean` typechecking",
    )

    ot_prog = transpile_opentrons_protocol(REPO_ROOT / "examples" / "opentrons" / "dilution_series.yaml")
    reh_prog = transpile_rehearsal_json(REPO_ROOT / "examples" / "rehearsal" / "good_serial_dilution.json")
    overnight_prog = _build_unsealed_overnight_assay()
    wlp106_prog = _build_wlp106_silver_stain()

    combined_lean = render_lean_protocol_module(
        [ot_prog, reh_prog, overnight_prog, wlp106_prog],
        namespace="AutoLabLean.TranspiledCheck",
        def_names=["otDilution", "rehDilution", "overnightAssay", "silverStain"],
        include_guards=True,
        capabilities=WorkcellCapabilities(available_sensors=("gel_tray_camera_rgb",)),
    )
    assert "import AutoLabLean.ProtocolDSL" in combined_lean
    assert "#guard match compileAndVerifyFuzzyIR" in combined_lean

    proc = verify_generated_lean_source(combined_lean)
    assert proc.returncode == 0, f"Generated `.lean` failed Lean 4 kernel check:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

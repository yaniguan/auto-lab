"""Tests for `catalog/fuzzy_lexicon_v1.json`, silent-fallback fixes, and `ProtoIR v1`."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile

import pytest

from autolab.catalog import REPO_ROOT
from autolab.protocol.fuzzy_lean_ir import (
    EXTENDED_LEXICON,
    LEXICON,
    LEXICON_VERSION,
    WorkcellCapabilities,
    parse_fuzzy_duration_strict,
    parse_fuzzy_shear_strict,
    parse_fuzzy_temperature_strict,
)
from autolab.protocol_dag import compile_any_protocol
from autolab.protocol_repair import RepairProgram
from autolab.protoir import from_repair_program
from autolab.protoir_v1 import (
    CargoFragilityV1,
    HoleKindV1,
    NegativeConstraintV1,
    OpCentrifuge,
    OpInc,
    OpMix,
    OpObserveUntil,
    OpReflux,
    OpXfer,
    WellV1,
    classify_protoir_v1,
    compile_nl_to_protoir_v1,
    from_protoir_v0,
    from_render_v1,
    tampered_v1,
    to_lean_v1,
)
from autolab.rehearsal.gate.trust_regime import LEAN_DIR

REFS = REPO_ROOT / "benchmarks" / "results" / "protocol_repair_references.json"


def test_fuzzy_lexicon_codegen_is_in_sync() -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "generate_fuzzy_lexicon.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
    assert LEXICON_VERSION == "fuzzy-lexicon/v1"
    assert LEXICON["overnight"].supp_hi == 64800
    assert EXTENDED_LEXICON["brieflySpin"].supp_hi == 15
    assert EXTENDED_LEXICON["warm"].core_lo == 350


def test_strict_parsers_eliminate_silent_fallbacks_and_fix_asym_window() -> None:
    # No silent fallback to roomTemp / brieflyWash / gently on unknown terms
    assert parse_fuzzy_temperature_strict("elevated mysterious heat") is None
    assert parse_fuzzy_temperature_strict("RT-PCR master mix") is None
    assert parse_fuzzy_temperature_strict("at RT") == LEXICON["roomTemp"]
    assert parse_fuzzy_temperature_strict("reflux in THF") is not None
    assert parse_fuzzy_temperature_strict("warm") == EXTENDED_LEXICON["warm"]

    assert parse_fuzzy_duration_strict("briefly") is None  # unqualified briefly must NOT guess!
    assert parse_fuzzy_duration_strict("briefly dry") == LEXICON["brieflyDry"]
    assert parse_fuzzy_duration_strict("briefly wash") == LEXICON["brieflyWash"]
    assert parse_fuzzy_duration_strict("briefly spin") == EXTENDED_LEXICON["brieflySpin"]
    assert parse_fuzzy_duration_strict("for a mystery epoch") is None

    # Fixed asymmetric window: parses real upper bound and uses LEXICON["overnight"].supp_hi (64800)
    asym_on = parse_fuzzy_duration_strict("30 min (as short as 5 min or as long as overnight)")
    assert asym_on is not None and (asym_on.supp_lo, asym_on.core_lo, asym_on.supp_hi) == (300, 1800, 64800)
    asym_4h = parse_fuzzy_duration_strict("30 min (as short as 5 min or as long as 4 h)")
    assert asym_4h is not None and (asym_4h.supp_lo, asym_4h.core_lo, asym_4h.supp_hi) == (300, 1800, 14400)

    assert parse_fuzzy_shear_strict("telekinetic swirl") is None
    assert parse_fuzzy_shear_strict("mix gently") == LEXICON["gently"]

    # Unknown ops and Chinese vague quantities fail closed in protocol_dag
    _, bad_op_verdict = compile_any_protocol({"steps": [{"op": "teleport_sample", "well": "plate:A1"}]})
    assert bad_op_verdict.passed is False
    _, zh_vague_verdict = compile_any_protocol("Add \u5c11\u8bb8 buffer to A1.")
    assert zh_vague_verdict.passed is False


def test_five_end_to_end_protoir_v1_compilation_examples() -> None:
    # 1. Chinese: gently mix, rest at RT for a moment, quick spin until clear
    zh_sop = "\u8f7b\u8f7b\u6df7\u5300\uff0c\u5ba4\u6e29\u9759\u7f6e\u7247\u523b\uff0c\u77ac\u79bb\u81f3\u4e0a\u6e05\u6f84\u6e05"
    ir_zh = compile_nl_to_protoir_v1(zh_sop, name="zh_demo")
    assert any(isinstance(s.op, OpMix) for s in ir_zh.steps)
    assert any(isinstance(s.op, OpCentrifuge) for s in ir_zh.steps)
    assert any(isinstance(s.op, OpObserveUntil) for s in ir_zh.steps)
    v_zh = classify_protoir_v1(ir_zh)
    assert v_zh.verdict == "BLOCKED_BY_HOLE"  # "moment/pianke" is flagged fail-closed

    # 2. WLP-106 asymmetric window + immediately quench + observeUntil
    wlp106_sop = (
        "Incubate gel for 30 min (as short as 5 min or as long as overnight). "
        "Immediately add 100 uL developer. "
        "Incubate until protein bands appear (2-3 min)."
    )
    ir_106 = compile_nl_to_protoir_v1(
        wlp106_sop,
        name="wlp106",
        caps=WorkcellCapabilities(available_sensors=("gel_tray_camera_rgb",)),
    )
    assert isinstance(ir_106.steps[0].op, OpInc)
    assert ir_106.steps[0].op.dur_s.supp_hi == 64800
    assert isinstance(ir_106.steps[1].op, OpXfer)
    assert ir_106.steps[1].op.max_lag_s == 20
    assert isinstance(ir_106.steps[2].op, OpObserveUntil)
    assert classify_protoir_v1(ir_106).verdict == "NECESSARILY_SAFE"

    # Blind workcell blocks WLP-106 observation
    ir_106_blind = compile_nl_to_protoir_v1(wlp106_sop, name="wlp106_blind")
    assert classify_protoir_v1(ir_106_blind).verdict == "EPISTEMIC_SENSOR_REQUIRED"

    # 3. WLP-103 contextual meet + contradiction + gDNA shear rejection
    ir_103_bad_meet = compile_nl_to_protoir_v1("Dry fragile gDNA pellet briefly (24 h) at RT.")
    assert any(h.kind is HoleKindV1.CONTRADICTION for s in ir_103_bad_meet.steps for h in s.holes)
    assert classify_protoir_v1(ir_103_bad_meet).verdict == "BLOCKED_BY_HOLE"

    ir_103_shear = compile_nl_to_protoir_v1("Vortex fragile gDNA vigorously. Do not vortex and avoid bubbles.")
    assert ir_103_shear.wells[0].fragility is CargoFragilityV1.FRAGILE_GENOMIC_OR_CELL
    assert NegativeConstraintV1.FORBID_VORTEX in ir_103_shear.steps[1].neg_constraints
    assert classify_protoir_v1(ir_103_shear).verdict == "NECESSARILY_UNSAFE"

    # 4. Unquantified trap ("a splash of HCl") + pH titration
    ir_splash = compile_nl_to_protoir_v1("Add a splash of HCl to adjust pH to 7.0.")
    assert classify_protoir_v1(ir_splash).verdict == "BLOCKED_BY_HOLE"

    # 5. Unsealed 45 uL 37 C overnight assay -> CORE_SAFE_NEEDS_NARROWING (alpha* = 334 permille)
    unsealed_well = (
        WellV1(0, "assay_A1", 45_000, 20_000, 300_000, 450_000, False, False, CargoFragilityV1.PROTEIN_COMPLEX),
    )
    ir_on = compile_nl_to_protoir_v1(
        "Incubate unsealed well overnight at 37 C.",
        name="unsealed_overnight",
        wells=unsealed_well,
    )
    v_on = classify_protoir_v1(ir_on)
    assert v_on.verdict == "CORE_SAFE_NEEDS_NARROWING"
    assert v_on.alpha_star_permille == 334

    # 6. Reflux uses solvent boiling point (THF = 66 C = 660 deciC), not hardcoded 100 C
    ir_reflux = compile_nl_to_protoir_v1("Reflux in THF (30 min).")
    assert isinstance(ir_reflux.steps[0].op, OpReflux)
    assert ir_reflux.steps[0].op.temp_deci_c.core_lo == 660


def test_protoir_v0_to_v1_lift_and_live_lean_round_trip() -> None:
    raw_ref = json.loads(REFS.read_text(encoding="utf-8"))["references"][0]
    prog = RepairProgram(
        raw_ref["pip_min"],
        raw_ref["pip_max"],
        raw_ref["proto_hash"],
        tuple(raw_ref["failed_hashes"]),
        tuple(raw_ref["wells"]),
        tuple(tuple(s) for s in raw_ref["steps"]),
    )
    ir0 = from_repair_program(prog, raw_ref["protocol_id"])
    ir1 = from_protoir_v0(ir0)
    assert len(ir1.steps) == len(ir0.steps)

    # Also test a rich fuzzy protocol through live Lean 4 elaboration & renderV1 round-trip
    rich_ir = compile_nl_to_protoir_v1(
        "Incubate gel for 30 min (as short as 5 min or as long as overnight). "
        "Immediately add 100 uL developer. "
        "Incubate until protein bands appear (2-3 min).",
        name="lean_rt_demo",
        caps=WorkcellCapabilities(available_sensors=("gel_tray_camera_rgb",)),
    )
    lean_src = to_lean_v1(rich_ir, module="richDemo")
    assert "import AutoLabLean.ProtoIRv1" in lean_src

    with tempfile.NamedTemporaryFile(mode="w", suffix=".lean", encoding="utf-8", delete=False) as tmp:
        tmp.write(lean_src)
        tmp_path = Path(tmp.name)
    try:
        from autolab.protocol.fuzzy_lean_ir import find_lake_executable

        lake = find_lake_executable()
        if lake is None:
            pytest.skip("lake not installed")
        proc = subprocess.run(
            [lake, "env", "lean", str(tmp_path)],
            cwd=str(LEAN_DIR),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert proc.returncode == 0, f"Lean check failed:\n{proc.stdout}\n{proc.stderr}"
        parsed, verdict = from_render_v1(proc.stdout)
        assert verdict is True
        assert parsed == rich_ir
    finally:
        tmp_path.unlink(missing_ok=True)

    # Tampered variants must be rejected by Python verifier
    for tname, bad in tampered_v1(rich_ir).items():
        v = classify_protoir_v1(bad)
        assert v.verdict in ("BLOCKED_BY_HOLE", "NECESSARILY_UNSAFE"), f"{tname} unexpectedly got {v}"

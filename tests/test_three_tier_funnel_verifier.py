"""Unit and integration tests for `autolab.funnel_verifier`."""

from __future__ import annotations

import dataclasses
import math
import os
import shutil

import pytest

from autolab.decision.attrib.blame import AttributionOutcome
from autolab.funnel_verifier import (
    L3_ORACLE_KIND,
    LEAN_STATIC_ONLY_REASON,
    EngineVote,
    FunnelCandidate,
    HistoricalFailureGate,
    ThreeTierFunnelVerifier,
    VerdictConsensusFilter,
    check_lean_static_hygiene,
    check_protocol_state_machine,
    check_sql_readonly_safety,
    scan_protoir_fuzzy_holes,
)
from autolab.rehearsal.gate.lean_gate import verify_lean
from autolab.rehearsal.gate.verdict import VerifyVerdict
from autolab.virtual_world.full_corpus_outcome import load_full_protocol_corpus_v2


def _make_kernel_verified_verdict() -> VerifyVerdict:
    """Build a kernel-verified VerifyVerdict compatible with both PR #43 and PR #52."""
    field_names = {f.name for f in dataclasses.fields(VerifyVerdict)}
    kwargs = {"passed": True, "layer": None, "reason": "match", "diagnostics": []}
    if "kernel_verified" in field_names:
        kwargs["kernel_verified"] = True
    return VerifyVerdict(**kwargs)


def _sample_bio_protocol() -> dict:
    return {
        "id": "bio/test_elisa",
        "title": "Test ELISA Assay",
        "domain": "protein_bioassay",
        "reagent_default": "aqueous_buffer",
        "solvent_default": "aqueous_buffer",
        "vessel_default": "pp_96_plate",
        "temp_default": 25.0,
        "duration_default_s": 3600.0,
        "temp_window": [20.0, 37.0],
        "requires_gas_exchange": False,
        "target_product": "Absorbance readout",
        "steps": [{"label": "Add reagent"}, {"label": "Incubate"}],
    }


def _sample_cell_protocol() -> dict:
    return {
        "id": "cell/test_cho",
        "title": "Test CHO Culture",
        "domain": "cell_culture",
        "reagent_default": "cell_media_complete",
        "solvent_default": "aqueous_media",
        "vessel_default": "spinner_bioreactor",
        "temp_default": 37.0,
        "duration_default_s": 86400.0,
        "temp_window": [35.0, 38.5],
        "requires_gas_exchange": True,
        "target_product": "IgG1 mAb",
        "steps": [{"label": "Seed"}, {"label": "Culture"}],
    }


def test_l1_short_circuits_without_invoking_l2_or_l3() -> None:
    verifier = ThreeTierFunnelVerifier()
    cand = FunnelCandidate(
        candidate_id="bad_vessel_warp",
        protocol=_sample_bio_protocol(),
        vessel="tc_96_plate",
        temp_c=85.0,
        sealed=True,
    )
    rec = verifier.verify(cand)
    assert not rec.final_passed
    assert rec.tier_stopped == "L1_DETERMINISTIC"
    assert rec.l1_invoked is True
    assert rec.l2_invoked is False
    assert rec.l3_invoked is False
    assert any("L1_VESSEL_THERMAL_WARP" in v for v in rec.l1_result.violations)


def test_l1_sql_guard_and_lean_hygiene() -> None:
    assert check_sql_readonly_safety("SELECT id, name FROM protocols WHERE domain = 'cell_culture'") == []
    assert (
        check_sql_readonly_safety(
            "SELECT id, note FROM runs WHERE note = 'do not drop or delete -- keep'"
        )
        == []
    )
    assert any("COMMENT_SMUGGLING" in v for v in check_sql_readonly_safety("SELECT * FROM runs -- drop"))
    assert any("MULTI_STATEMENT" in v for v in check_sql_readonly_safety("SELECT 1; DROP TABLE runs"))
    assert any("FORBIDDEN_KEYWORD" in v for v in check_sql_readonly_safety("DELETE FROM runs"))
    assert any(
        "FORBIDDEN_FUNCTION" in v
        for v in check_sql_readonly_safety("SELECT load_extension('/tmp/evil.so')")
    )
    assert any("FORBIDDEN_KEYWORD" in v for v in check_sql_readonly_safety("EXEC sp_executesql 'SELECT 1'"))
    assert any("FORBIDDEN_KEYWORD" in v for v in check_sql_readonly_safety("CALL purge_runs()"))
    assert any(
        "FORBIDDEN_KEYWORD" in v
        for v in check_sql_readonly_safety("WITH t AS (SELECT 1) MERGE INTO runs USING t ON runs.id = 1")
    )
    assert any(
        "FORBIDDEN_OUTFILE" in v
        for v in check_sql_readonly_safety("SELECT * FROM runs INTO OUTFILE '/tmp/out.csv'")
    )
    assert any(
        "UNTERMINATED_LITERAL" in v
        for v in check_sql_readonly_safety("SELECT * FROM runs WHERE name = 'unterminated")
    )

    clean_lean = (
        "/- sorry, sorryAx, admitGoal, opaque, #exit are ignored in comments -/\n"
        "theorem ok (n : Nat) : n + 0 = n := by rfl"
    )
    assert check_lean_static_hygiene(clean_lean) == []
    for bad_token, src in [
        ("sorry", "theorem nope : False := by sorry"),
        ("sorryAx", "theorem nope : False := sorryAx _ false"),
        ("admitGoal", "def nope : Nat := admitGoal"),
        ("#exit", "#exit\ntheorem ok (n : Nat) : n + 0 = n := by rfl"),
        ("opaque", "opaque secret : Nat"),
    ]:
        viols = check_lean_static_hygiene(src)
        assert viols, f"expected violation for {bad_token}"
        assert any(bad_token in v for v in viols), f"expected {bad_token} in {viols}"
    assert check_lean_static_hygiene("") != []
    assert check_lean_static_hygiene("-- only a comment") != []


def test_l1_lean_static_only_never_authorizes_wetlab(monkeypatch: pytest.MonkeyPatch) -> None:
    clean_lean = "theorem ok_add (n : Nat) : n + 0 = n := by rfl"
    cand = FunnelCandidate(
        candidate_id="lean_static_only_cand",
        protocol=_sample_bio_protocol(),
        lean_source=clean_lean,
    )

    # 1. Explicitly disabling Lean kernel verification must fail closed (never AUTHORIZE_WETLAB)
    static_verifier = ThreeTierFunnelVerifier(verify_lean_kernel=False)
    rec_static = static_verifier.verify(cand)
    assert rec_static.final_passed is False
    assert rec_static.final_decision == "REJECT_L1_DETERMINISTIC"
    assert rec_static.final_decision != "AUTHORIZE_WETLAB"
    assert rec_static.tier_stopped == "L1_DETERMINISTIC"
    assert rec_static.l2_invoked is False
    assert rec_static.l3_invoked is False
    assert rec_static.l1_result.lean_kernel_verified is False
    assert any(LEAN_STATIC_ONLY_REASON in v for v in rec_static.l1_result.violations)

    # 2. Candidate WITHOUT lean_source still passes normally even when verify_lean_kernel=False
    non_lean_rec = static_verifier.verify(FunnelCandidate("no_lean", _sample_bio_protocol()))
    assert non_lean_rec.final_passed is True
    assert non_lean_rec.final_decision == "AUTHORIZE_WETLAB"
    assert non_lean_rec.l1_result.lean_kernel_verified is None

    # 3. Calling verify_lean(static_only=True) must NEVER pass or emit AUTHORIZE_WETLAB
    static_only_gate_verifier = ThreeTierFunnelVerifier(
        lean_verifier=lambda src: verify_lean(src, static_only=True)
    )
    rec_gate_static = static_only_gate_verifier.verify(cand)
    assert rec_gate_static.final_passed is False
    assert rec_gate_static.final_decision != "AUTHORIZE_WETLAB"
    assert rec_gate_static.l1_result.lean_kernel_verified is False
    assert any(LEAN_STATIC_ONLY_REASON in v for v in rec_gate_static.l1_result.violations)

    # 4. PR #52 compatibility: a VerifyVerdict with kernel_verified=False must never pass even if passed=True
    field_names = {f.name for f in dataclasses.fields(VerifyVerdict)}
    if "kernel_verified" in field_names:
        forged_unverified = ThreeTierFunnelVerifier(
            lean_verifier=lambda _src: VerifyVerdict(
                passed=True, layer=None, reason="match", diagnostics=[], kernel_verified=False
            )
        )
        rec_forged = forged_unverified.verify(cand)
        assert rec_forged.final_passed is False
        assert rec_forged.final_decision != "AUTHORIZE_WETLAB"
        assert rec_forged.l1_result.lean_kernel_verified is False

    # 5. Forbidden static tokens (sorryAx, admitGoal, #exit, opaque) are rejected at L1 immediately
    default_verifier = ThreeTierFunnelVerifier()
    for tag, bad_src in [
        ("sorryAx", "theorem x : False := sorryAx _ false"),
        ("admitGoal", "def x : Nat := admitGoal"),
        ("exit", "#exit\ntheorem ok (n : Nat) : n + 0 = n := by rfl"),
        ("opaque", "opaque hidden_val : Nat"),
    ]:
        r_bad = default_verifier.verify(
            FunnelCandidate(f"bad_{tag}", _sample_bio_protocol(), lean_source=bad_src)
        )
        assert r_bad.final_passed is False
        assert r_bad.tier_stopped == "L1_DETERMINISTIC"
        assert r_bad.l1_result.lean_kernel_verified is False
        assert any("L1_LEAN_HYGIENE" in v for v in r_bad.l1_result.violations)

    # 6. Missing Lean compiler on PATH fails closed (never authorizes)
    monkeypatch.setattr("autolab.rehearsal.gate.lean_gate.shutil.which", lambda _cmd: None)
    r_missing = default_verifier.verify(cand)
    assert r_missing.final_passed is False
    assert r_missing.final_decision != "AUTHORIZE_WETLAB"
    assert r_missing.tier_stopped == "L1_DETERMINISTIC"
    assert r_missing.l1_result.lean_kernel_verified is False

    # 7. Genuine kernel-verified verdict authorizes wetlab
    verified_verifier = ThreeTierFunnelVerifier(lean_verifier=lambda _src: _make_kernel_verified_verdict())
    r_ok = verified_verifier.verify(cand)
    assert r_ok.final_passed is True
    assert r_ok.final_decision == "AUTHORIZE_WETLAB"
    assert r_ok.l1_result.lean_kernel_verified is True


def test_l1_lean_live_kernel_verification() -> None:
    if shutil.which("lean") is None:
        if os.environ.get("AUTOLAB_REQUIRE_LEAN") == "1":
            pytest.fail("lean binary not found on PATH (AUTOLAB_REQUIRE_LEAN=1)")
        pytest.skip("lean binary not installed on this runner")

    verifier = ThreeTierFunnelVerifier()

    # Valid non-vacuous Lean 4 proof compiles and authorizes
    r_valid = verifier.verify(
        FunnelCandidate(
            "lean_live_ok",
            _sample_bio_protocol(),
            lean_source="/- sorryAx opaque #exit in comment -/\ntheorem ok_add (n : Nat) : n + 0 = n := by rfl",
        )
    )
    assert r_valid.final_passed is True
    assert r_valid.final_decision == "AUTHORIZE_WETLAB"
    assert r_valid.l1_result.lean_kernel_verified is True

    # Ill-typed Lean 4 proof fails kernel verification in L1
    r_ill = verifier.verify(
        FunnelCandidate(
            "lean_live_ill_typed",
            _sample_bio_protocol(),
            lean_source="theorem bad_eq : 1 = 2 := by rfl",
        )
    )
    assert r_ill.final_passed is False
    assert r_ill.tier_stopped == "L1_DETERMINISTIC"
    assert r_ill.final_decision != "AUTHORIZE_WETLAB"
    assert r_ill.l1_result.lean_kernel_verified is False
    assert any("L1_LEAN_KERNEL_VERIFY" in v for v in r_ill.l1_result.violations)

    # Vacuous theorem concluding literal True fails lean_gate soundness check
    r_vac = verifier.verify(
        FunnelCandidate(
            "lean_live_vacuous",
            _sample_bio_protocol(),
            lean_source="theorem vac : True := by trivial",
        )
    )
    assert r_vac.final_passed is False
    assert r_vac.tier_stopped == "L1_DETERMINISTIC"
    assert r_vac.l1_result.lean_kernel_verified is False


def test_l1_protoir_holes_and_rtpcr_exclusion() -> None:
    viols, keys, spread = scan_protoir_fuzzy_holes("Run one-step RT-qPCR and RT-PCR at 50 C.")
    assert viols == []
    assert "roomTemp" not in keys
    assert spread == 0.0

    viols_bad, _keys, _spread = scan_protoir_fuzzy_holes("Add a pinch of NaCl and incubate briefly.")
    assert any("VAGUE_HOLE" in v for v in viols_bad)
    assert any("UNQUALIFIED_BRIEFLY" in v for v in viols_bad)

    viols_zh, keys_zh, spread_zh = scan_protoir_fuzzy_holes("\u5ba4\u6e29 \u9759\u7f6e\u7247\u523b")
    assert any("VAGUE_HOLE" in v for v in viols_zh)
    assert "roomTemp" in keys_zh
    assert spread_zh > 0.0


def test_l1_fsm_and_cytotoxic_hypoxia_rules() -> None:
    verifier = ThreeTierFunnelVerifier()
    fsm_cand = FunnelCandidate(
        candidate_id="fsm_bad",
        protocol=_sample_bio_protocol(),
        liquid_steps=[{"action": "aspirate", "volume": 25.0}],
    )
    r1 = verifier.verify(fsm_cand)
    assert not r1.final_passed and r1.tier_stopped == "L1_DETERMINISTIC"
    assert any("L1_FSM_ASPIRATE_NO_TIP" in v for v in r1.l1_result.violations)

    cell_cand = FunnelCandidate(
        candidate_id="hypoxia_bad",
        protocol=_sample_cell_protocol(),
        vessel="ptfe_vial",
        duration_s=10800.0,
        temp_c=37.0,
    )
    r2 = verifier.verify(cell_cand)
    assert not r2.final_passed and r2.tier_stopped == "L1_DETERMINISTIC"
    assert any("L1_HYPOXIA_LOCKOUT" in v for v in r2.l1_result.violations)


def test_l1_liquid_handling_mixed_schema_and_unknown_action_blocked() -> None:
    verifier = ThreeTierFunnelVerifier()

    # Exact bypass exploit: action first, then invalid macro transfer with 50,000 uL
    bypass_steps = [
        {"action": "pick_up_tip"},
        {"type": "transfer", "source": "bad", "dest": "bad", "volume": 50000.0},
    ]
    r_bypass = verifier.verify(
        FunnelCandidate("mixed_bypass", _sample_bio_protocol(), liquid_steps=bypass_steps)
    )
    assert not r_bypass.final_passed and r_bypass.tier_stopped == "L1_DETERMINISTIC"
    assert any("L1_PROTOCOL_MIXED_SCHEMA" in v for v in r_bypass.l1_result.violations)
    assert any("L1_PROTOCOL_GATE" in v for v in r_bypass.l1_result.violations)

    # Even with a valid macro step, mixing action + macro fails closed
    r_mixed_ok_macro = verifier.verify(
        FunnelCandidate(
            "mixed_valid_macro",
            _sample_bio_protocol(),
            liquid_steps=[
                {"action": "pick_up_tip"},
                {"type": "transfer", "source": "res:1", "dest": "plate1:A1", "volume": 50.0},
            ],
        )
    )
    assert not r_mixed_ok_macro.final_passed and r_mixed_ok_macro.tier_stopped == "L1_DETERMINISTIC"
    assert any("L1_PROTOCOL_MIXED_SCHEMA" in v for v in r_mixed_ok_macro.l1_result.violations)

    # Single step carrying both 'action' and 'type' keys fails closed
    r_mixed_keys = verifier.verify(
        FunnelCandidate(
            "mixed_keys",
            _sample_bio_protocol(),
            liquid_steps=[
                {"action": "pick_up_tip", "type": "transfer", "source": "res:1", "dest": "plate1:A1", "volume": 50.0}
            ],
        )
    )
    assert not r_mixed_keys.final_passed and r_mixed_keys.tier_stopped == "L1_DETERMINISTIC"
    assert any("L1_PROTOCOL_MIXED_STEP_KEYS" in v for v in r_mixed_keys.l1_result.violations)

    # Unknown low-level action name fails closed (default-deny)
    r_unknown_action = verifier.verify(
        FunnelCandidate(
            "unknown_action",
            _sample_bio_protocol(),
            liquid_steps=[{"action": "pick_up_tip"}, {"action": "teleport_plate", "volume": 50.0}],
        )
    )
    assert not r_unknown_action.final_passed and r_unknown_action.tier_stopped == "L1_DETERMINISTIC"
    assert any("L1_FSM_UNKNOWN_ACTION" in v for v in r_unknown_action.l1_result.violations)

    # Step missing type/op/action and empty liquid_steps both fail closed
    r_no_key = verifier.verify(
        FunnelCandidate("no_key", _sample_bio_protocol(), liquid_steps=[{"foo": "bar"}])
    )
    assert not r_no_key.final_passed
    assert any("L1_PROTOCOL_UNKNOWN_STEP" in v for v in r_no_key.l1_result.violations)

    r_empty = verifier.verify(FunnelCandidate("empty_steps", _sample_bio_protocol(), liquid_steps=[]))
    assert not r_empty.final_passed
    assert any("L1_PROTOCOL_EMPTY" in v for v in r_empty.l1_result.violations)

    # Direct FSM check also rejects macro 'type' steps and unknown actions
    direct_macro_viols = check_protocol_state_machine(
        [{"type": "transfer", "source": "res:1", "dest": "plate1:A1", "volume": 50.0}],
        temp_c=25.0,
    )
    assert any("L1_FSM_UNKNOWN_ACTION" in v for v in direct_macro_viols)
    direct_unknown_viols = check_protocol_state_machine([{"action": "bogus_op"}], temp_c=25.0)
    assert any("L1_FSM_UNKNOWN_ACTION" in v for v in direct_unknown_viols)

    # Pure valid macro, pure valid op, and pure valid action sequences all pass L1 and authorize
    r_valid_macro = verifier.verify(
        FunnelCandidate(
            "valid_macro",
            _sample_bio_protocol(),
            liquid_steps=[{"type": "transfer", "source": "res:1", "dest": "plate1:A1", "volume": 50.0}],
        )
    )
    assert r_valid_macro.final_passed is True

    r_valid_op = verifier.verify(
        FunnelCandidate(
            "valid_op",
            _sample_bio_protocol(),
            liquid_steps=[
                {"op": "pick_up_tip"},
                {"op": "aspirate", "loc": "res:1", "vol": 50.0},
                {"op": "dispense", "loc": "plate:A1", "vol": 50.0},
                {"op": "drop_tip"},
            ],
        )
    )
    assert r_valid_op.final_passed is True

    r_valid_action = verifier.verify(
        FunnelCandidate(
            "valid_action",
            _sample_bio_protocol(),
            liquid_steps=[
                {"action": "pick_up_tip"},
                {"action": "aspirate", "volume": 50.0},
                {"action": "dispense", "volume": 50.0, "dest": "plate1:A1"},
                {"action": "drop_tip"},
            ],
        )
    )
    assert r_valid_action.final_passed is True


def test_l1_fsm_volume_bounds_negative_dispense_and_well_overflow() -> None:
    verifier = ThreeTierFunnelVerifier()

    # 1. 50,000 uL aspirate exceeds pip_max_ul and barrel capacity
    r_huge = verifier.verify(
        FunnelCandidate(
            "huge_aspirate",
            _sample_bio_protocol(),
            liquid_steps=[
                {"action": "pick_up_tip"},
                {"action": "aspirate", "volume": 50000.0},
            ],
        )
    )
    assert not r_huge.final_passed and r_huge.tier_stopped == "L1_DETERMINISTIC"
    assert any("L1_FSM_PIPETTE_VOLUME_BOUNDS" in v for v in r_huge.l1_result.violations)
    assert any("L1_FSM_BARREL_OVERFLOW" in v for v in r_huge.l1_result.violations)

    # 2. Below pip_min_ul rejected
    r_tiny = verifier.verify(
        FunnelCandidate(
            "tiny_aspirate",
            _sample_bio_protocol(),
            pip_min_ul=5.0,
            liquid_steps=[
                {"action": "pick_up_tip"},
                {"action": "aspirate", "volume": 0.5},
            ],
        )
    )
    assert not r_tiny.final_passed
    assert any("L1_FSM_PIPETTE_VOLUME_BOUNDS" in v for v in r_tiny.l1_result.violations)

    # 3. Negative dispense is rejected AND does not inflate aspirated_ul
    neg_viols = check_protocol_state_machine(
        [
            {"action": "pick_up_tip"},
            {"action": "aspirate", "volume": 50.0},
            {"action": "dispense", "volume": -100.0},
            {"action": "dispense", "volume": 120.0},
        ],
        temp_c=25.0,
    )
    assert any("L1_FSM_DISPENSE_VOL" in v for v in neg_viols)
    assert any("L1_FSM_OVER_DISPENSE" in v for v in neg_viols)

    # 4. Zero, NaN, inf, -inf, bool volumes rejected on aspirate and dispense
    for bad_vol in (0.0, -10.0, math.nan, math.inf, -math.inf, True, None):
        v_asp = check_protocol_state_machine(
            [{"action": "pick_up_tip"}, {"action": "aspirate", "volume": bad_vol}],
            temp_c=25.0,
        )
        assert any("L1_FSM_ASPIRATE_VOL" in v for v in v_asp), f"expected aspirate error for {bad_vol!r}"
        v_dsp = check_protocol_state_machine(
            [
                {"action": "pick_up_tip"},
                {"action": "aspirate", "volume": 50.0},
                {"action": "dispense", "volume": bad_vol},
            ],
            temp_c=25.0,
        )
        assert any("L1_FSM_DISPENSE_VOL" in v for v in v_dsp), f"expected dispense error for {bad_vol!r}"

    # 5. Destination well overflow (both named well and default well) rejected
    r_well_single = verifier.verify(
        FunnelCandidate(
            "well_single_overflow",
            _sample_bio_protocol(),
            pip_min_ul=1.0,
            pip_max_ul=500.0,
            well_max_ul=200.0,
            liquid_steps=[
                {"action": "pick_up_tip"},
                {"action": "aspirate", "volume": 250.0},
                {"action": "dispense", "volume": 250.0, "dest": "plate1:A1"},
                {"action": "drop_tip"},
            ],
        )
    )
    assert not r_well_single.final_passed
    assert any("L1_FSM_WELL_OVERFLOW" in v for v in r_well_single.l1_result.violations)

    r_well_cum = verifier.verify(
        FunnelCandidate(
            "well_cum_overflow",
            _sample_bio_protocol(),
            pip_min_ul=1.0,
            pip_max_ul=1000.0,
            well_max_ul=2000.0,
            liquid_steps=[
                {"action": "pick_up_tip"},
                {"action": "aspirate", "volume": 900.0},
                {"action": "dispense", "volume": 900.0},
                {"action": "aspirate", "volume": 900.0},
                {"action": "dispense", "volume": 900.0},
                {"action": "aspirate", "volume": 500.0},
                {"action": "dispense", "volume": 500.0},
                {"action": "drop_tip"},
            ],
        )
    )
    assert not r_well_cum.final_passed
    assert any("L1_FSM_WELL_OVERFLOW" in v for v in r_well_cum.l1_result.violations)

    # Dispensing to waste/trash does not trigger well overflow
    r_waste = verifier.verify(
        FunnelCandidate(
            "waste_dispense_ok",
            _sample_bio_protocol(),
            pip_min_ul=1.0,
            pip_max_ul=500.0,
            well_max_ul=200.0,
            liquid_steps=[
                {"action": "pick_up_tip"},
                {"action": "aspirate", "volume": 300.0},
                {"action": "dispense", "volume": 300.0, "dest": "waste"},
                {"action": "drop_tip"},
            ],
        )
    )
    assert r_waste.final_passed is True


def test_l2_history_gate_promotes_verified_and_quarantines_ambiguous() -> None:
    gate = HistoricalFailureGate(seed_defaults=True)
    assert gate.register_failure(
        rule_id="r_cert_neg",
        signature_key="tag",
        signature_value="real_precip_fail",
        outcome_kind=AttributionOutcome.CERTIFIED_NEGATIVE,
        source_run_id="run-1",
        reason="Verified precipitate",
    ) == "PROMOTED"
    assert gate.register_failure(
        rule_id="r_exec_art",
        signature_key="tag",
        signature_value="real_leak_fail",
        outcome_kind=AttributionOutcome.EXECUTION_ARTIFACT,
        source_run_id="run-2",
        reason="Verified tip leak",
    ) == "PROMOTED"
    assert gate.register_failure(
        rule_id="r_ambig",
        signature_key="tag",
        signature_value="ghost_peak_ambiguous",
        outcome_kind=AttributionOutcome.AMBIGUOUS_CHARACTERIZATION,
        source_run_id="run-3",
        reason="Precursor overlap",
    ) == "QUARANTINED_AMBIGUOUS"
    assert gate.register_failure(
        rule_id="r_pos",
        signature_key="tag",
        signature_value="good_hit",
        outcome_kind=AttributionOutcome.CERTIFIED_POSITIVE,
        source_run_id="run-4",
        reason="Clean hit",
    ) == "IGNORED_POSITIVE"

    verifier = ThreeTierFunnelVerifier(failure_gate=gate)
    r_neg = verifier.verify(FunnelCandidate("c_neg", _sample_bio_protocol(), tags=("real_precip_fail",)))
    assert not r_neg.final_passed and r_neg.tier_stopped == "L2_HISTORY" and r_neg.l3_invoked is False

    r_amb = verifier.verify(FunnelCandidate("c_amb", _sample_bio_protocol(), tags=("ghost_peak_ambiguous",)))
    assert r_amb.final_passed and r_amb.l3_invoked is True
    assert len(gate.quarantined_ambiguous) == 1

    r_meta = verifier.verify(
        FunnelCandidate(
            "c_ca_pbs",
            _sample_bio_protocol(),
            extra_metadata={"reagent_components": ["Ca2+", "PBS"]},
        )
    )
    assert not r_meta.final_passed and r_meta.tier_stopped == "L2_HISTORY"


def test_l2_verdict_deduplicates_engine_ids_and_logs_disagreement() -> None:
    def e1(_c, _l1):
        return EngineVote("dup_engine", "SAFE", 0.9, "ok")

    def e2(_c, _l1):
        return EngineVote("dup_engine", "SAFE", 0.9, "echo")

    def e3(_c, _l1):
        return EngineVote("other_engine", "SAFE", 0.9, "ok")

    dup_filter = VerdictConsensusFilter(engines=[e1, e2, e3])
    with pytest.raises(ValueError, match="Duplicate engine_id"):
        dup_filter.evaluate(FunnelCandidate("dup_test", _sample_bio_protocol()))

    verifier = ThreeTierFunnelVerifier()
    dis_cand = FunnelCandidate(
        "novel_borderline",
        _sample_bio_protocol(),
        temp_c=25.0,
        protocol_text="Incubate overnight at room temperature.",
        tags=("novel_region",),
    )
    rec = verifier.verify(dis_cand)
    assert not rec.final_passed
    assert rec.tier_stopped == "L2_DISAGREEMENT"
    assert rec.l3_invoked is False
    assert rec.l2_result.disagreement_pool_logged is True
    assert len(verifier.consensus_filter.disagreement_pool) == 1


def test_l3_dense_trajectory_ig_scoring_and_receipt_determinism() -> None:
    verifier = ThreeTierFunnelVerifier(l3_steps=8)
    base_c = FunnelCandidate("std", _sample_bio_protocol(), temp_c=25.0, sealed=True, duration_s=1800.0)
    hi_ig_c = FunnelCandidate(
        "hi_ig",
        _sample_bio_protocol(),
        temp_c=25.0,
        sealed=True,
        duration_s=1800.0,
        tags=("high_ig_candidate",),
        extra_metadata={"epistemic_sigma": 0.28},
    )
    r1 = verifier.verify(base_c)
    r1_dup = verifier.verify(base_c)
    r2 = verifier.verify(hi_ig_c)

    assert r1.final_passed and r1.l3_invoked is True
    assert r1.l3_result.oracle_kind == L3_ORACLE_KIND
    assert len(r1.l3_result.dense_trajectory) == 8
    assert r1.receipt_sha256 == r1_dup.receipt_sha256
    assert r2.final_decision == "PRIORITIZE_HIGH_IG_EXPERIMENT"
    assert r2.l3_result.information_gain_nats > r1.l3_result.information_gain_nats

    evap_c = FunnelCandidate(
        "evap_bad",
        _sample_bio_protocol(),
        solvent="acetone",
        vessel="pp_96_plate",
        sealed=False,
        temp_c=35.0,
        duration_s=10800.0,
        volume_ul=150.0,
    )
    r_evap = verifier.verify(evap_c)
    assert not r_evap.final_passed and r_evap.tier_stopped == "L3_WORLD_MODEL"
    assert r_evap.l3_result.terminal_evap_loss_pct >= 25.0


def test_full_339_corpus_smoke() -> None:
    corpus = load_full_protocol_corpus_v2()
    prots = corpus["protocols"]
    assert len(prots) == 339
    verifier = ThreeTierFunnelVerifier()
    receipts = [verifier.verify(FunnelCandidate(f"p::{p['id']}", p)) for p in prots]
    assert len(receipts) == 339
    assert all(len(r.receipt_sha256) == 64 for r in receipts)

"""Unit and integration tests for `autolab.funnel_verifier`."""

from __future__ import annotations

import pytest

from autolab.decision.attrib.blame import AttributionOutcome
from autolab.funnel_verifier import (
    L3_ORACLE_KIND,
    EngineVote,
    FunnelCandidate,
    HistoricalFailureGate,
    ThreeTierFunnelVerifier,
    VerdictConsensusFilter,
    check_lean_static_hygiene,
    check_sql_readonly_safety,
    scan_protoir_fuzzy_holes,
)
from autolab.virtual_world.full_corpus_outcome import load_full_protocol_corpus_v2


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
    assert any("COMMENT_SMUGGLING" in v for v in check_sql_readonly_safety("SELECT * FROM runs -- drop"))
    assert any("MULTI_STATEMENT" in v for v in check_sql_readonly_safety("SELECT 1; DROP TABLE runs"))
    assert any("FORBIDDEN_KEYWORD" in v for v in check_sql_readonly_safety("DELETE FROM runs"))

    clean_lean = "/- sorry is ignored in comments -/\ntheorem ok : True := by trivial"
    assert check_lean_static_hygiene(clean_lean) == []
    bad_lean = "theorem nope : False := by sorry"
    assert any("sorry" in v for v in check_lean_static_hygiene(bad_lean))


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

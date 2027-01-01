"""Tests for `autolab.lean_reflection_audit` and `results/autolab_15repo_lean_reflection_audit.json`."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from autolab.catalog import CORE_REPO_NAMES, REPO_ROOT
from autolab.lean_reflection_audit import (
    BOOL_HIGH_ILLUSION_ORACLE,
    BOOL_INTERNAL_STATE_BIT,
    BOOL_MECHANICAL_CERT_BIT,
    DEFAULT_AUDIT_OUTPUT,
    DEMO_BIOLOGICAL_PROTOCOL,
    THM_GENUINE_DEDUCTIVE,
    THM_SHALLOW_BOOL_PROJECTION,
    EpistemicProtocolPartitioner,
    analyze_lean_corpus,
    audit_autolab_15_lean_packages,
)
from autolab.lean_reflection_audit import (
    main as reflection_cli_main,
)
from autolab.trust_regime import audit_lean_sources


def test_committed_15repo_audit_json_integrity_and_zero_personal_paths() -> None:
    """Committed `results/autolab_15repo_lean_reflection_audit.json` covers all 15 packages with zero personal paths."""
    assert DEFAULT_AUDIT_OUTPUT.is_file(), f"Missing {DEFAULT_AUDIT_OUTPUT}"
    raw_text = DEFAULT_AUDIT_OUTPUT.read_text(encoding="utf-8")

    personal_re = re.compile(r"C:\\Users\\|/Users/yanig|Users\\\\yanig", re.IGNORECASE)
    assert personal_re.search(raw_text) is None, "Personal machine path leaked into results JSON"

    recorded = json.loads(raw_text)
    assert recorded["schema_version"] == "autolab-lean-reflection-audit/v1"
    assert recorded["audited_package_count"] == 15
    assert [pkg["repo"] for pkg in recorded["packages"]] == list(CORE_REPO_NAMES)

    # Reconcile hub theorem & guard counts with `autolab.trust_regime.audit_lean_sources()`
    base_audit = audit_lean_sources()
    hub = recorded["hub_unified_lean_summary"]
    assert hub["file_count"] == base_audit["file_count"] == 18
    assert hub["guard_witness_count"] == base_audit["guard_count"] == 40
    # 79 unattributed `theorem` lines + 2 `@[simp] theorem` helpers in Basic.lean = 81; +2 new modules = 83;
    # +12 Phase 1 P2/P3 `REHEARSAL_CAP` theorems in L4_TwinAndGate.lean = 95
    assert hub["theorem_count"] == base_audit["theorem_count"] + 2 == 95
    assert (
        hub["genuine_algebraic_or_inductive_theorems"]
        + hub["biconditional_spec_theorems"]
        + hub["shallow_boolean_projection_theorems"]
        + hub["witness_or_counterexample_theorems"]
        == hub["theorem_count"]
    )
    assert (
        hub["high_illusion_bool_oracle_fields"]
        + hub["mechanical_cert_bool_fields"]
        + hub["internal_state_bool_fields"]
        == hub["bool_oracle_field_total"]
    )
    # Hub `L4_TwinAndGate.lean` floor-division & Nat.sub totalizations must be surfaced
    assert hub["unguarded_or_truncating_totalization_risks"] >= 4
    risk_decls = {r["decl"] for r in hub["totalization_risks_detail"]}
    assert "takeFromWell" in risk_decls
    assert "addToWell" in risk_decls

    # Verify standalone 15-repo pinned summary
    st = recorded["standalone_15repo_pinned_summary"]
    assert st is not None
    assert st["package_count"] == 15
    assert st["total_lean_files"] == 21
    assert st["total_theorems"] == 460
    assert (
        st["genuine_algebraic_or_inductive_theorems"]
        + st["biconditional_spec_theorems"]
        + st["shallow_boolean_projection_theorems"]
        + st["witness_or_counterexample_theorems"]
        == st["total_theorems"]
    )
    assert st["total_guard_witnesses"] == 499
    assert recorded["epistemic_boundary_totals"]["surfaced_tacit_physical_assumptions"] >= 25
    assert recorded["epistemic_boundary_totals"]["documented_unformalizable_wetlab_boundaries"] >= 20


def test_live_audit_parity_with_and_without_sibling_clones(tmp_path: Path) -> None:
    """`audit_autolab_15_lean_packages` works identically in hub-only CI (`tmp_path` workspace) and full workspaces."""
    recorded = json.loads(DEFAULT_AUDIT_OUTPUT.read_text(encoding="utf-8"))

    # Simulate hub-only `pytest-cpu` runner where sibling directories are absent
    hub_only = audit_autolab_15_lean_packages(
        workspace_root=tmp_path / "no_siblings_here",
        fallback_recorded_path=DEFAULT_AUDIT_OUTPUT,
    )
    assert hub_only["hub_unified_lean_summary"] == recorded["hub_unified_lean_summary"]
    assert hub_only["standalone_15repo_pinned_summary"] is not None
    assert (
        hub_only["standalone_15repo_pinned_summary"]["total_theorems"]
        == recorded["standalone_15repo_pinned_summary"]["total_theorems"]
    )
    assert all(
        p["standalone_pinned_source"] == "committed_pinned_sha_snapshot"
        for p in hub_only["packages"]
    )

    # Also test live execution against default workspace root
    live = audit_autolab_15_lean_packages()
    assert live["hub_unified_lean_summary"] == recorded["hub_unified_lean_summary"]
    for live_pkg, rec_pkg in zip(live["packages"], recorded["packages"]):
        assert live_pkg["repo"] == rec_pkg["repo"]
        assert live_pkg["hub_section_audit"] == rec_pkg["hub_section_audit"]
        if live_pkg["standalone_pinned_source"] == "live_git_pinned_sha":
            assert live_pkg["standalone_pinned_audit"] == rec_pkg["standalone_pinned_audit"]


def test_analyze_lean_corpus_classifies_theorems_booleans_and_totalizations() -> None:
    """Verify analyzer on a controlled miniature Lean 4 module."""
    sample = {
        "MiniBio.lean": """
        namespace MiniBio
        structure GateInput where
          cellViable : Bool
          hmacAuthentic : Bool
          sealed : Bool
        def dilute (sol v vol : Nat) : Nat := (sol * v) / vol - 1
        def checkGate (g : GateInput) : Bool := g.cellViable && g.hmacAuthentic && g.sealed
        theorem dead_rejected (g : GateInput) (h : g.cellViable = false) :
            checkGate g = false := by
          simp [checkGate, h]
        def sumVol : List Nat → Nat
          | [] => 0
          | x :: xs => x + sumVol xs
        theorem sumVol_append (a b : List Nat) : sumVol (a ++ b) = sumVol a + sumVol b := by
          induction a with
          | nil => simp [sumVol]
          | cons x xs ih => simp [sumVol, ih]; omega
        #guard sumVol [10, 20] == 30
        end MiniBio
        """
    }
    res = analyze_lean_corpus(sample)
    assert res["theorem_count"] == 2
    assert res["theorem_names_by_class"][THM_SHALLOW_BOOL_PROJECTION] == ["dead_rejected"]
    assert res["theorem_names_by_class"][THM_GENUINE_DEDUCTIVE] == ["sumVol_append"]
    assert res["inductive_multi_step_theorems"] == 1
    assert res["bool_oracle_field_total"] == 3
    assert res["high_illusion_bool_oracle_fields"] == 1
    assert res["mechanical_cert_bool_fields"] == 1
    assert res["internal_state_bool_fields"] == 1
    assert res["unguarded_or_truncating_totalization_risks"] == 2
    assert res["guard_witness_count"] == 1
    assert BOOL_HIGH_ILLUSION_ORACLE != BOOL_MECHANICAL_CERT_BIT != BOOL_INTERNAL_STATE_BIT


def test_epistemic_protocol_partitioner_biological_and_chemical_protocols() -> None:
    """`EpistemicProtocolPartitioner` cleanly separates Lean obligations, tacit assumptions, and empirical oracles."""
    partitioner = EpistemicProtocolPartitioner()
    bio_part = partitioner.partition(DEMO_BIOLOGICAL_PROTOCOL)

    assert bio_part.step_count == 4
    assert bio_part.total_formal_lean_obligations >= 10
    assert bio_part.total_explicit_tacit_assumptions >= 6
    assert bio_part.total_unformalizable_empirical_oracles >= 5
    assert bio_part.deductive_only_badge_would_mislead is True

    # Step 1: HEK293T + RNase-free lysis buffer at RT with 3 mix strokes
    s0 = bio_part.steps[0]
    s0_ora = " ".join(o.phenomenon for o in s0.unformalizable_empirical_oracles).lower()
    assert "lysis" in s0_ora and "rnase" in s0_ora
    assert any("22 +- 3 C" in a.statement for a in s0.explicit_tacit_assumptions)

    # Step 2: 80% glycerol enzyme master mix into 384-well plate (Bo < 5) with only 2 mix strokes
    s1 = bio_part.steps[1]
    s1_ora = " ".join(o.phenomenon for o in s1.unformalizable_empirical_oracles).lower()
    assert "glycerol" in s1_ora
    assert "bo < 5" in s1_ora
    assert "enzyme" in s1_ora or "folding" in s1_ora
    assert any("only 2 mix stroke" in a.statement for a in s1.explicit_tacit_assumptions)

    # Step 3: Parallel ("Meanwhile") serial dilution -> DAG Bernstein obligation + ideal volume additivity
    s2 = bio_part.steps[2]
    assert any(
        ob.category == "dag_acyclicity_and_confluence" for ob in s2.formal_lean_obligations
    )
    assert any("volume additivity" in a.statement for a in s2.explicit_tacit_assumptions)

    # Step 4: Seal & 85 C incubation + robotic arm transport -> seal assumption + kinematic clearance
    s3 = bio_part.steps[3]
    assert any("vapor-tight" in a.statement for a in s3.explicit_tacit_assumptions)
    assert any(ob.target_repo == "lab-hands" for ob in s3.formal_lean_obligations)

    # Also verify ProtocolDAG dict input with chemical synthesis + biphasic extraction + XRD
    dag_protocol = {
        "title": "suzuki_biphasic_xrd_dag",
        "nodes": [
            {
                "id": "n1",
                "op": "couple",
                "text": "Run Suzuki coupling of aryl bromide and boronic acid (1.1 molar equiv) at 80 C.",
            },
            {
                "id": "n2",
                "op": "extract",
                "text": "Perform biphasic ethyl acetate / aqueous phase separation and aspirate organic layer.",
            },
            {
                "id": "n3",
                "op": "characterize",
                "text": "Crystallize product and verify conversion yield by powder XRD and LC-MS.",
            },
        ],
        "edges": [["n1", "n2"], ["n2", "n3"]],
    }
    chem_part = partitioner.partition(dag_protocol)
    assert chem_part.step_count == 3
    assert any(
        ob.category == "elemental_conservation"
        for ob in chem_part.steps[0].formal_lean_obligations
    )
    assert any(
        "emulsion" in o.phenomenon.lower()
        for o in chem_part.steps[1].unformalizable_empirical_oracles
    )
    assert any(
        "ghost-peak" in o.phenomenon.lower()
        for o in chem_part.steps[2].unformalizable_empirical_oracles
    )


def test_reflection_cli_json_and_doc_sync(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """CLI `python -m autolab.lean_reflection_audit` writes valid JSON and docs match audit totals."""
    out_file = tmp_path / "audit_out.json"
    rc = reflection_cli_main(["--write-json", str(out_file), "--json"])
    assert rc == 0
    stdout_payload = json.loads(capsys.readouterr().out)
    disk_payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert stdout_payload == disk_payload
    assert stdout_payload["audited_package_count"] == 15

    doc_path = REPO_ROOT / "docs" / "WHAT_CAN_AND_CANNOT_BE_FORMALIZED_IN_LEAN.md"
    assert doc_path.is_file()
    doc_txt = doc_path.read_text(encoding="utf-8")
    assert "460" in doc_txt and "332" in doc_txt and "12,382" in doc_txt

    with pytest.raises(ValueError, match="zero parseable steps"):
        EpistemicProtocolPartitioner().partition("   \n  ")

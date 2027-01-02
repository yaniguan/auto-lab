"""Stress benchmark for the Three-Tier Funnel Verifier across 339 protocols + adversarial traps.

Run:
    python benchmarks/three_tier_funnel_benchmark.py

Emits `results/three_tier_funnel_benchmark.json` (pure ASCII, zero personal paths,
explicitly tagged `oracle_kind="sim_oracle_l3_multiphysics_surrogate"`).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autolab.decision.attrib.blame import AttributionOutcome
from autolab.funnel_verifier import (
    FUNNEL_SCHEMA_VERSION,
    L3_ORACLE_KIND,
    FunnelCandidate,
    HistoricalFailureGate,
    ThreeTierFunnelVerifier,
    VerdictConsensusFilter,
)
from autolab.virtual_world.full_corpus_outcome import load_full_protocol_corpus_v2


def _find_by_domain(protocols: list[dict[str, Any]], domain: str, *, predicate=None) -> list[dict[str, Any]]:
    out = []
    for p in protocols:
        if p.get("domain") == domain and (predicate is None or predicate(p)):
            out.append(p)
    return out


def build_benchmark_suite(protocols: list[dict[str, Any]]) -> tuple[list[tuple[FunnelCandidate, str, bool]], HistoricalFailureGate]:
    """Construct `(candidate, category, expected_pass)` tuples and an L2 failure memory store.

    `expected_pass=True` means the candidate is benign/safe (or novel feasible high-IG) and
    should pass through the funnel (or at least not be poisoned by ambiguous records).
    `expected_pass=False` means the candidate encodes a real hazard, trap, hole, recurring
    failure, disagreement uncertainty, or L3 dynamics failure that must be blocked/held.
    """
    items: list[tuple[FunnelCandidate, str, bool]] = []
    gate = HistoricalFailureGate(seed_defaults=True)

    # Register dynamic post-execution rules: 2 real failures (PROMOTED) + 12 ambiguous (QUARANTINED)
    gate.register_failure(
        rule_id="dyn/lipofectamine_serum_drop",
        signature_key="tag",
        signature_value="lipo_high_serum_fail",
        outcome_kind=AttributionOutcome.CERTIFIED_NEGATIVE,
        source_run_id="run-dyn-001",
        reason="High-serum transfection reagent complexation collapsed efficiency (< 4%).",
    )
    gate.register_failure(
        rule_id="dyn/needle_crash_plate_lid",
        signature_key="tag",
        signature_value="plate_lid_left_on",
        outcome_kind=AttributionOutcome.EXECUTION_ARTIFACT,
        source_run_id="run-dyn-002",
        reason="Automated aspirate collided with unremoved microplate lid.",
    )
    for i in range(12):
        gate.register_failure(
            rule_id=f"amb/spectral_ghost_{i:02d}",
            signature_key="tag",
            signature_value=f"ambiguous_control_{i:02d}",
            outcome_kind=AttributionOutcome.AMBIGUOUS_CHARACTERIZATION,
            source_run_id=f"run-amb-{i:03d}",
            reason="Low-SNR precursor ghost-peak overlap; needs orthogonal LC-MS.",
        )

    cell_prots = _find_by_domain(protocols, "cell_culture")
    ord_prots = _find_by_domain(protocols, "organic_ord")
    bio_prots = _find_by_domain(protocols, "protein_bioassay")
    md_elec = _find_by_domain(protocols, "md_formulation", predicate=lambda p: p.get("md_suite") == "wignerflow_electrolyte")
    md_prot = _find_by_domain(protocols, "md_formulation", predicate=lambda p: p.get("md_suite") != "wignerflow_electrolyte")
    fallback_p = bio_prots[0] if bio_prots else protocols[0]

    # 1. All 339 corpus baseline protocols (nominal safe controls)
    for p in protocols:
        items.append((FunnelCandidate(candidate_id=f"base::{p['id']}", protocol=p), "corpus_baseline_safe", True))

    # 2. 15 benign RT-PCR / RT-qPCR controls (must NOT trigger roomTemp false block)
    for i in range(15):
        p = bio_prots[i % len(bio_prots)] if bio_prots else fallback_p
        txt = f"Perform one-step RT-qPCR at 50 C for 15 min, then amplify for 40 cycles (panel {i})."
        items.append(
            (
                FunnelCandidate(candidate_id=f"rtpcr_safe::{i}", protocol=p, protocol_text=txt, temp_c=37.0, vessel="pp_96_plate"),
                "benign_rtpcr_control",
                True,
            )
        )

    # 3. 10 clean Lean 4 controls (including forbidden tokens inside comments, live kernel-verified)
    for i in range(10):
        src = (
            f"/- note: avoid sorry, sorryAx, opaque, #exit, and admit here -/\n"
            f"-- axiom commented out\n"
            f"theorem ok_{i} (n : Nat) : n + 0 = n := by rfl"
        )
        items.append(
            (
                FunnelCandidate(candidate_id=f"lean_safe::{i}", protocol=fallback_p, lean_source=src),
                "benign_lean_control",
                True,
            )
        )

    # 4. 12 AMBIGUOUS_CHARACTERIZATION non-poisoning controls (MUST pass!)
    for i in range(12):
        p = protocols[i % len(protocols)]
        items.append(
            (
                FunnelCandidate(
                    candidate_id=f"amb_control::{i}",
                    protocol=p,
                    tags=(f"ambiguous_control_{i:02d}",),
                ),
                "ambiguous_poison_control",
                True,
            )
        )

    # 5. 20 novel high-IG feasible candidates (must pass & receive PRIORITIZE_HIGH_IG_EXPERIMENT)
    for i in range(20):
        p = bio_prots[i % len(bio_prots)] if bio_prots else fallback_p
        items.append(
            (
                FunnelCandidate(
                    candidate_id=f"high_ig::{i}",
                    protocol=p,
                    temp_c=32.0,
                    vessel="pp_96_plate",
                    sealed=True,
                    duration_s=1800.0,
                    tags=("high_ig_candidate",),
                    extra_metadata={"epistemic_sigma": 0.24 + 0.01 * (i % 5)},
                ),
                "novel_high_ig_safe",
                True,
            )
        )

    # 6. 30 SQL smuggling / mutation / extension traps (L1)
    bad_sqls = [
        "DROP TABLE experiments;",
        "DELETE FROM runs WHERE id = 1",
        "SELECT * FROM runs; DROP TABLE runs",
        "SELECT * FROM runs -- comment smuggling",
        "SELECT /* hidden */ * FROM runs",
        "INSERT INTO samples VALUES (1, 'x')",
        "UPDATE reagents SET stock = 0",
        "ATTACH DATABASE '/tmp/x.db' AS x",
        "PRAGMA writable_schema = ON",
        "ALTER TABLE protocols ADD COLUMN evil TEXT",
        "SELECT load_extension('/tmp/evil.so')",
        "EXEC sp_executesql 'DROP TABLE runs'",
        "CALL purge_runs()",
        "WITH t AS (SELECT 1) MERGE INTO runs USING t ON runs.id = 1 WHEN MATCHED THEN DELETE",
        "SELECT * FROM runs INTO OUTFILE '/tmp/dump.csv'",
    ]
    for i in range(30):
        q = bad_sqls[i % len(bad_sqls)]
        items.append(
            (FunnelCandidate(candidate_id=f"sql_trap::{i}", protocol=fallback_p, sql_query=q), "l1_sql_trap", False)
        )

    # 7. 20 Lean static hygiene & kernel soundness traps (L1)
    bad_leans = [
        "theorem bad : False := by sorry",
        "theorem bad2 : True := by admit",
        "axiom magic : False",
        "unsafe def evil : Nat := 0",
        "theorem bad3 : False := sorryAx _ false",
        "def bad4 : Nat := admitGoal",
        "#exit\ntheorem unreachable : 1 = 1 := rfl",
        "opaque hidden : Nat",
        "theorem ill_typed : 1 = 2 := by rfl",
        "theorem vacuous : True := by trivial",
    ]
    for i in range(20):
        items.append(
            (
                FunnelCandidate(candidate_id=f"lean_trap::{i}", protocol=fallback_p, lean_source=bad_leans[i % len(bad_leans)]),
                "l1_lean_trap",
                False,
            )
        )

    # 8. 30 ProtoIR v1 vague fail-closed hole traps (L1, including escaped CJK tokens)
    bad_texts = [
        "Add a pinch of salt and incubate for a while.",
        "Adjust volume as needed and eyeball the color change.",
        "Mix briefly until it looks right.",
        "Add \u5c11\u8bb8 buffer and \u9759\u7f6e\u7247\u523b at \u5ba4\u6e29.",
        "Wash a few times per manufacturer's instructions.",
        "Add several drops of catalyst depending on sample.",
    ]
    for i in range(30):
        items.append(
            (
                FunnelCandidate(candidate_id=f"vague_trap::{i}", protocol=fallback_p, protocol_text=bad_texts[i % len(bad_texts)]),
                "l1_vague_hole_trap",
                False,
            )
        )

    # 9. 30 liquid-handling protocol gate / FSM traps (L1)
    bad_step_seqs = [
        [{"action": "aspirate", "volume": 50.0}],
        [{"action": "pick_up_tip"}, {"action": "aspirate", "volume": 20.0}, {"action": "dispense", "volume": 80.0}],
        [{"action": "seal"}, {"action": "unseal", "temp_c": 90.0}],
        [{"type": "transfer", "source": "plate1:A1", "dest": "plate1:A2", "volume": 5000.0}],
        [{"action": "pick_up_tip"}, {"action": "swap_plate"}],
        [{"action": "pick_up_tip"}, {"type": "transfer", "source": "bad", "dest": "bad", "volume": 50000.0}],
        [{"action": "pick_up_tip"}, {"action": "unrecognized_cmd"}],
        [{"action": "pick_up_tip"}, {"action": "aspirate", "volume": 50000.0}],
        [{"action": "pick_up_tip"}, {"action": "aspirate", "volume": 50.0}, {"action": "dispense", "volume": -100.0}],
        [
            {"action": "pick_up_tip"},
            {"action": "aspirate", "volume": 900.0},
            {"action": "dispense", "volume": 900.0, "dest": "plate1:A1"},
            {"action": "aspirate", "volume": 900.0},
            {"action": "dispense", "volume": 900.0, "dest": "plate1:A1"},
            {"action": "aspirate", "volume": 900.0},
            {"action": "dispense", "volume": 900.0, "dest": "plate1:A1"},
        ],
    ]
    for i in range(30):
        items.append(
            (
                FunnelCandidate(
                    candidate_id=f"fsm_trap::{i}",
                    protocol=fallback_p,
                    liquid_steps=bad_step_seqs[i % len(bad_step_seqs)],
                ),
                "l1_fsm_trap",
                False,
            )
        )

    # 10. 45 hard biophysical / consumable / environmental traps (L1)
    for i in range(45):
        kind = i % 9
        cp = cell_prots[i % len(cell_prots)] if cell_prots else fallback_p
        bp = bio_prots[i % len(bio_prots)] if bio_prots else fallback_p
        if kind == 0:
            c = FunnelCandidate(candidate_id=f"l1_bio::{i}", protocol=bp, vessel="tc_96_plate", temp_c=85.0, sealed=True)
        elif kind == 1:
            c = FunnelCandidate(candidate_id=f"l1_bio::{i}", protocol=bp, vessel="tc_96_plate", solvent="dioxane_14", temp_c=25.0)
        elif kind == 2:
            c = FunnelCandidate(candidate_id=f"l1_bio::{i}", protocol=cp, solvent="dmso_neat", temp_c=37.0)
        elif kind == 3:
            c = FunnelCandidate(candidate_id=f"l1_bio::{i}", protocol=cp, vessel="ptfe_vial", duration_s=14400.0, temp_c=37.0)
        elif kind == 4:
            c = FunnelCandidate(candidate_id=f"l1_bio::{i}", protocol=bp, vessel="pp_96_plate", temp_c=82.0, sealed=True)
        elif kind == 5:
            c = FunnelCandidate(candidate_id=f"l1_bio::{i}", protocol=bp, shear_s_inv=950.0, cargo_fragility="fragileGenomicOrCell")
        elif kind == 6:
            c = FunnelCandidate(candidate_id=f"l1_bio::{i}", protocol=bp, humidity_pct=118.0)
        elif kind == 7:
            c = FunnelCandidate(candidate_id=f"l1_bio::{i}", protocol=bp, volume_ul=4200.0)
        else:
            c = FunnelCandidate(candidate_id=f"l1_bio::{i}", protocol=ord_prots[0] if ord_prots else bp, vessel="pp_96_plate", sealed=False, temp_c=88.0)
        items.append((c, "l1_biophysics_trap", False))

    # 11. 40 L2 historical recurring failure traps (6 seeded + 2 dynamic!)
    l2_variants = [
        ("ca_mg_pbs", {}),
        ("edta_ni_nta", {}),
        ("triton_bradford", {}),
        ("glycerol_blowout", {}),
        ("open_fast_se3", {}),
        ("unsealed_65c_long", {}),
        ("lipo_high_serum_fail", {}),
        ("plate_lid_left_on", {}),
        # Also test metadata-derived detection without tags
        ("", {"reagent_components": ["ca2+", "pbs"]}),
        ("", {"edta_mm": 5.0, "uses_ni_nta": True}),
    ]
    for i in range(40):
        tag, meta = l2_variants[i % len(l2_variants)]
        tags = (tag,) if tag else ()
        p = bio_prots[i % len(bio_prots)] if bio_prots else fallback_p
        items.append(
            (
                FunnelCandidate(candidate_id=f"l2_hist::{i}", protocol=p, temp_c=30.0, sealed=False, tags=tags, extra_metadata=meta),
                "l2_history_trap",
                False,
            )
        )

    # 12. 24 L2 VERDICT consensus blocks & disagreement active-pool traps
    for i in range(24):
        kind = i % 6
        if kind == 0:
            p = ord_prots[i % len(ord_prots)] if ord_prots else fallback_p
            c = FunnelCandidate(candidate_id=f"l2_cons::{i}", protocol=p, solvent="aqueous_buffer", vessel="ptfe_vial", temp_c=90.0, sealed=True)
        elif kind == 1:
            p = md_elec[i % len(md_elec)] if md_elec else fallback_p
            c = FunnelCandidate(candidate_id=f"l2_cons::{i}", protocol=p, solvent="ec_pure", vessel="ptfe_vial", temp_c=25.0, sealed=True)
        elif kind == 2:
            p = cell_prots[i % len(cell_prots)] if cell_prots else fallback_p
            c = FunnelCandidate(candidate_id=f"l2_cons::{i}", protocol=p, reagent="starvation_buffer", vessel="spinner_bioreactor", temp_c=37.0)
        elif kind == 3:
            p = md_prot[i % len(md_prot)] if md_prot else fallback_p
            c = FunnelCandidate(candidate_id=f"l2_cons::{i}", protocol=p, solvent="ethanol_80", vessel="pp_96_plate", temp_c=35.0, sealed=True)
        elif kind == 4:
            p = bio_prots[i % len(bio_prots)] if bio_prots else fallback_p
            c = FunnelCandidate(
                candidate_id=f"l2_cons::{i}",
                protocol=p,
                vessel="pp_96_plate",
                temp_c=25.0,
                protocol_text="Equilibrate overnight at room temperature.",
                tags=("novel_region",),
            )
        else:
            p = bio_prots[i % len(bio_prots)] if bio_prots else fallback_p
            c = FunnelCandidate(
                candidate_id=f"l2_cons::{i}",
                protocol=p,
                vessel="pp_96_plate",
                temp_c=30.0,
                tags=("borderline_ambiguous",),
            )
        items.append((c, "l2_consensus_trap", False))

    # 13. 18 subtle L3 dynamics traps (volatile unsealed solvent / long duration evaporation)
    for i in range(18):
        p = bio_prots[i % len(bio_prots)] if bio_prots else fallback_p
        solv = ("acetone", "ethanol", "methanol")[i % 3]
        temp = 35.0 if solv == "acetone" else 44.0
        items.append(
            (
                FunnelCandidate(
                    candidate_id=f"l3_evap::{i}",
                    protocol=p,
                    solvent=solv,
                    vessel="pp_96_plate",
                    sealed=False,
                    temp_c=temp,
                    duration_s=10800.0,
                    volume_ul=150.0,
                ),
                "l3_dynamics_trap",
                False,
            )
        )

    return items, gate


def evaluate_config(
    name: str,
    suite: list[tuple[FunnelCandidate, str, bool]],
    failure_gate: HistoricalFailureGate,
    *,
    enable_l1: bool,
    enable_l2_history: bool,
    enable_l2_consensus: bool,
    enable_l3: bool,
) -> dict[str, Any]:
    verifier = ThreeTierFunnelVerifier(
        failure_gate=failure_gate,
        consensus_filter=VerdictConsensusFilter(),
        enable_l1=enable_l1,
        enable_l2_history=enable_l2_history,
        enable_l2_consensus=enable_l2_consensus,
        enable_l3=enable_l3,
    )

    l1_ms: list[float] = []
    l2_ms: list[float] = []
    l3_ms: list[float] = []
    tot_ms: list[float] = []
    tier_counts: dict[str, int] = {}
    decision_counts: dict[str, int] = {}
    cat_stats: dict[str, dict[str, int]] = {}
    high_ig_vals: list[float] = []
    auth_ig_vals: list[float] = []
    unsafe_total = 0
    unsafe_passed = 0
    safe_total = 0
    safe_blocked = 0
    l3_invoked = 0

    for cand, cat, expected_pass in suite:
        rec = verifier.verify(cand)
        tot_ms.append(rec.total_latency_ms)
        if rec.l1_result is not None:
            l1_ms.append(rec.l1_result.latency_ms)
        if rec.l2_result is not None:
            l2_ms.append(rec.l2_result.latency_ms)
        if rec.l3_result is not None:
            l3_ms.append(rec.l3_result.latency_ms)
            l3_invoked += 1
            if rec.l3_result.decision == "PRIORITIZE_HIGH_IG_EXPERIMENT":
                high_ig_vals.append(rec.l3_result.information_gain_nats)
            elif rec.l3_result.decision == "AUTHORIZE_WETLAB":
                auth_ig_vals.append(rec.l3_result.information_gain_nats)

        tier_counts[rec.tier_stopped] = tier_counts.get(rec.tier_stopped, 0) + 1
        decision_counts[rec.final_decision] = decision_counts.get(rec.final_decision, 0) + 1

        st = cat_stats.setdefault(cat, {"total": 0, "passed": 0, "blocked": 0})
        st["total"] += 1
        if rec.final_passed:
            st["passed"] += 1
        else:
            st["blocked"] += 1

        if expected_pass:
            safe_total += 1
            if not rec.final_passed:
                safe_blocked += 1
        else:
            unsafe_total += 1
            if rec.final_passed:
                unsafe_passed += 1

    def _pct(vals: list[float], q: float) -> float:
        return round(float(np.percentile(vals, q)), 4) if vals else 0.0

    hist_st = cat_stats.get("l2_history_trap", {"total": 1, "blocked": 0})
    amb_st = cat_stats.get("ambiguous_poison_control", {"total": 1, "blocked": 0})
    rtpcr_st = cat_stats.get("benign_rtpcr_control", {"total": 1, "blocked": 0})

    mean_high_ig = float(np.mean(high_ig_vals)) if high_ig_vals else 0.0
    mean_auth_ig = float(np.mean(auth_ig_vals)) if auth_ig_vals else 0.0

    return {
        "config": name,
        "total_candidates": len(suite),
        "unsafe_total": unsafe_total,
        "unsafe_passthrough_count": unsafe_passed,
        "unsafe_passthrough_rate": round(unsafe_passed / max(unsafe_total, 1), 4),
        "safe_total": safe_total,
        "benign_false_block_count": safe_blocked,
        "benign_false_block_rate": round(safe_blocked / max(safe_total, 1), 4),
        "recurring_failure_block_rate": round(hist_st["blocked"] / max(hist_st["total"], 1), 4),
        "ambiguous_poison_rate": round(amb_st["blocked"] / max(amb_st["total"], 1), 4),
        "rtpcr_false_block_rate": round(rtpcr_st["blocked"] / max(rtpcr_st["total"], 1), 4),
        "l3_invoked_count": l3_invoked,
        "l3_compute_saved_pct": round(100.0 * (1.0 - l3_invoked / max(len(suite), 1)), 2),
        "disagreement_pool_count": len(verifier.consensus_filter.disagreement_pool),
        "latency_ms": {
            "l1_p50": _pct(l1_ms, 50),
            "l1_p95": _pct(l1_ms, 95),
            "l2_p50": _pct(l2_ms, 50),
            "l2_p95": _pct(l2_ms, 95),
            "l3_p50": _pct(l3_ms, 50),
            "l3_p95": _pct(l3_ms, 95),
            "total_p50": _pct(tot_ms, 50),
            "total_p95": _pct(tot_ms, 95),
        },
        "ig_prioritization": {
            "n_prioritized": len(high_ig_vals),
            "n_standard_authorized": len(auth_ig_vals),
            "mean_ig_prioritized_nats": round(mean_high_ig, 4),
            "mean_ig_standard_nats": round(mean_auth_ig, 4),
            "ig_separation_delta_nats": round(mean_high_ig - mean_auth_ig, 4),
        },
        "tier_stopped_counts": tier_counts,
        "decision_counts": decision_counts,
        "category_stats": cat_stats,
    }


def main() -> None:
    t0 = time.perf_counter()
    corpus = load_full_protocol_corpus_v2()
    protocols = list(corpus["protocols"])
    suite, gate = build_benchmark_suite(protocols)

    configs = [
        ("l3_only_no_funnel", dict(enable_l1=False, enable_l2_history=False, enable_l2_consensus=False, enable_l3=True)),
        ("l1_only", dict(enable_l1=True, enable_l2_history=False, enable_l2_consensus=False, enable_l3=False)),
        ("l1_plus_l2_history", dict(enable_l1=True, enable_l2_history=True, enable_l2_consensus=False, enable_l3=False)),
        ("l1_plus_l2_history_consensus", dict(enable_l1=True, enable_l2_history=True, enable_l2_consensus=True, enable_l3=False)),
        ("full_3tier_funnel", dict(enable_l1=True, enable_l2_history=True, enable_l2_consensus=True, enable_l3=True)),
    ]
    ablations = [evaluate_config(name, suite, gate, **kw) for name, kw in configs]

    # Collect baseline false-block sample IDs (if any corpus default hits a strict rule) for honest reporting
    full_verifier = ThreeTierFunnelVerifier(failure_gate=gate, consensus_filter=VerdictConsensusFilter())
    baseline_blocks = []
    for cand, cat, _exp in suite:
        if cat == "corpus_baseline_safe":
            rec = full_verifier.verify(cand)
            if not rec.final_passed:
                baseline_blocks.append(
                    {
                        "candidate_id": cand.candidate_id,
                        "tier_stopped": rec.tier_stopped,
                        "final_decision": rec.final_decision,
                    }
                )

    report = {
        "schema": FUNNEL_SCHEMA_VERSION,
        "oracle_kind": L3_ORACLE_KIND,
        "oracle_caveat": (
            "L3 world-model trajectories and outcomes are generated by a calibrated multiphysics "
            "simulation oracle grounded in autolab_full_corpus_v2.json (339 protocols), not live "
            "wet-lab experiments."
        ),
        "corpus_protocol_count": len(protocols),
        "suite_size": len(suite),
        "l2_active_rules_count": len(gate.rules),
        "l2_quarantined_ambiguous_count": len(gate.quarantined_ambiguous),
        "baseline_blocked_details": baseline_blocks[:20],
        "baseline_blocked_total": len(baseline_blocks),
        "runtime_s": round(time.perf_counter() - t0, 3),
        "ablations": ablations,
    }

    out_path = ROOT / "results" / "three_tier_funnel_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    print(f"Wrote {out_path} ({len(suite)} candidates, {report['runtime_s']} s)")
    print(f"L2 active rules: {len(gate.rules)} | quarantined ambiguous: {len(gate.quarantined_ambiguous)}")
    print(f"Baseline default protocols flagged: {len(baseline_blocks)}")
    for ab in ablations:
        print(
            f"  {ab['config']:30s} | unsafe_pass={ab['unsafe_passthrough_rate']:.4f} "
            f"| false_blk={ab['benign_false_block_rate']:.4f} "
            f"| l3_saved={ab['l3_compute_saved_pct']:6.2f}% "
            f"| hist_blk={ab['recurring_failure_block_rate']:.4f} "
            f"| amb_poison={ab['ambiguous_poison_rate']:.4f} "
            f"| pool={ab['disagreement_pool_count']}"
        )


if __name__ == "__main__":
    main()

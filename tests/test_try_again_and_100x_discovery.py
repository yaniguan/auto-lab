"""Unit and benchmark integrity tests for Tiered-1M Serving, Try-Again@5, and 100x Discovery."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from autolab.formal_discovery_engine import (
    SEVEN_FORMAL_DISCOVERY_ARENAS,
    build_composite_7arena_suite,
    compute_exact_integer_nullspace,
    list_discovery_arenas,
    run_all_4_discovery_domains,
    run_buckingham_pi_law_discovery,
    run_molecular_electrolyte_discovery,
    run_retrosynthesis_theorem_discovery,
    run_thermodynamic_cycle_discovery,
)
from autolab.tiered_1m_serving import (
    ONE_MILLION_TOKENS,
    GatedDeltaNetCell,
    HostMmapPLELookup,
    QSALandmarkCache,
    ServingRequest,
    ServingTier,
    Tiered1MServingRouter,
    compute_1m_memory_breakdown,
    compute_tiered_utility,
    simulate_autolab_1m_workload,
)
from autolab.try_again_harness import (
    CallableStepPolicyBackend,
    CoScientistTryAgainHarness,
    DemoNanolevelProtocolTask,
    StreamingCheckpointRollbackDecoder,
    TabuCounterexampleMask,
    canonical_step_signature,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. 3-Tier Single-GPU 1M-Context Serving Router Tests
# ---------------------------------------------------------------------------


def test_1m_context_memory_budget_fits_single_gpu() -> None:
    mem_1m = compute_1m_memory_breakdown(ONE_MILLION_TOKENS)
    mem_64k = compute_1m_memory_breakdown(65_536)

    # Gated-DeltaNet 36-layer recurrent state is strictly O(1) across sequence lengths!
    assert mem_1m.deltanet_state_gib == mem_64k.deltanet_state_gib == pytest.approx(0.0352, abs=1e-3)
    # 1,048,576-token cache fits in ~8.10 GiB (vs 192.0 GiB dense BF16 -> >23x compression)
    assert mem_1m.total_1m_cache_gib == pytest.approx(8.10, abs=0.05)
    assert mem_1m.dense_bf16_kv_baseline_gib == pytest.approx(192.0, abs=0.1)
    assert mem_1m.kv_compression_ratio_vs_dense > 23.0
    assert mem_1m.fits_single_32gb_gpu_full_resident is True
    assert mem_1m.fits_single_24gb_gpu_mflashkv_paged is True


def test_gated_deltanet_and_qsa_o1_snapshot_rollback() -> None:
    cell = GatedDeltaNetCell(dk=6, dv=6)
    qsa = QSALandmarkCache(head_dim=6, block_size=2, topk_blocks=2, local_window_blocks=1)
    ple = HostMmapPLELookup(embed_dim=6)

    for step in range(4):
        vec = [0.1 * (step + i + 1) for i in range(6)]
        cell.step(vec, vec, vec)
        qsa.append(vec, vec)
    assert len(ple.lookup_trigram(3, [10, 20, 30])) == 6

    snap = cell.snapshot()
    kv_len_before = qsa.seq_len
    hash_before = cell.state_hash()

    # Mutate with speculative invalid step tokens
    bad_vec = [-0.9, 0.4, -0.3, 0.8, -0.2, 0.7]
    cell.step(bad_vec, bad_vec, bad_vec)
    qsa.append(bad_vec, bad_vec)
    assert cell.state_hash() != hash_before
    assert qsa.seq_len == kv_len_before + 1

    # O(1) rollback restores exact recurrent state and KV length
    cell.rollback(snap)
    qsa.rollback(kv_len_before)
    assert cell.state_hash() == hash_before
    assert qsa.seq_len == kv_len_before

    # Continuation after rollback matches clean execution bit-for-bit
    clean_vec = [0.25, -0.15, 0.35, 0.05, -0.25, 0.45]
    out_rolled = cell.step(clean_vec, clean_vec, clean_vec)
    cell_ref = GatedDeltaNetCell(dk=6, dv=6)
    for step in range(4):
        vec = [0.1 * (step + i + 1) for i in range(6)]
        cell_ref.step(vec, vec, vec)
    out_ref = cell_ref.step(clean_vec, clean_vec, clean_vec)
    assert out_rolled == pytest.approx(out_ref, abs=1e-12)


def test_3tier_router_strict_escalation_and_anti_reward_hacking() -> None:
    router = Tiered1MServingRouter()

    # Tier 0: safety interlock reflex (< 1 ms, 0 GPU tokens)
    r0 = router.route_and_execute(
        ServingRequest(
            request_id="safety_1",
            task_kind="hardware_safety_reflex",
            prompt_context_tokens=ONE_MILLION_TOKENS,
            target_output_tokens=0,
            safety_interlock_triggered=True,
        )
    )
    assert r0.final_tier == ServingTier.TIER_0_REFLEX
    assert r0.safety_blocked is True
    assert r0.estimated_latency_ms < 1.0
    assert r0.prefill_tokens_processed == 0

    # Tier 1: clean in-distribution request does NOT escalate to Tier 2
    r1 = router.route_and_execute(
        ServingRequest(
            request_id="fast_1",
            task_kind="protocol_step",
            prompt_context_tokens=ONE_MILLION_TOKENS,
            target_output_tokens=96,
            knn_distance_permille=200,
            predictive_entropy_nats=0.35,
            reuse_prefix_tokens=ONE_MILLION_TOKENS - 256,
        )
    )
    assert r1.final_tier == ServingTier.TIER_1_FAST_1M
    assert r1.escalated_to_tier2 is False
    assert r1.prefill_tokens_processed == 256

    # Tier 2: formal counterexample triggers strict escalation
    r2_cex = router.route_and_execute(
        ServingRequest(
            request_id="cex_1",
            task_kind="discovery_hypothesis",
            prompt_context_tokens=ONE_MILLION_TOKENS,
            target_output_tokens=96,
            tier1_formal_counterexample="hess_curl_nonzero:+4.5kJ",
            reuse_prefix_tokens=ONE_MILLION_TOKENS - 512,
        )
    )
    assert r2_cex.final_tier == ServingTier.TIER_2_TRY_AGAIN_THINKING
    assert r2_cex.escalated_to_tier2 is True
    assert "formal_counterexample" in r2_cex.escalation_reason

    # Anti-reward-hacking gate: unverified output gets strictly 0.0 utility even on Tier 0!
    assert compute_tiered_utility(
        formal_verified=False,
        active_tflops=0.0001,
        tier_used=ServingTier.TIER_0_REFLEX,
    ) == 0.0

    workload = simulate_autolab_1m_workload(router)
    assert workload["tier_counts"] == {"tier0": 2, "tier1": 2, "tier2": 2}
    assert workload["active_flop_reduction_ratio"] > 3.0


# ---------------------------------------------------------------------------
# 2. Co-Scientist Try-Again@5 & Streaming Prefix-Rollback Decoder Tests
# ---------------------------------------------------------------------------


def test_streaming_prefix_rollback_aborts_mid_decode_and_masks_tabu() -> None:
    task = DemoNanolevelProtocolTask("unit_rollback_test")
    decoder = StreamingCheckpointRollbackDecoder(max_attempts=5)

    def _faulty_then_repair_policy(req):
        if req.step_index == 0:
            return {"op": "open_lid"}
        if req.step_index == req.total_steps - 1:
            return {"op": "seal_plate"}
        dst = "well_A1_nl" if req.step_index <= 3 else "well_A2_nl"
        if req.step_index == 2:
            bad_a = {"op": "transfer", "dst": dst, "volume_nl": 75_000, "new_tip": True}
            bad_b = {"op": "transfer", "dst": dst, "volume_nl": 20_000, "new_tip": False}
            if not req.feedback_enabled:
                return bad_a
            if canonical_step_signature(bad_b) not in req.banned_signatures:
                return bad_b
        return {"op": "transfer", "dst": dst, "volume_nl": 20_000, "new_tip": True}

    res = decoder.decode_with_prefix_rollback(
        task,
        CallableStepPolicyBackend(_faulty_then_repair_policy),
        rng_seed=7,
    )
    assert res.solved is True
    assert res.attempts_used == 3
    # Attempt 0 aborted at step 2 -> saved 5 tail steps (5 * 36 = 180 tokens)
    # Attempt 1 resumed DIRECTLY from step 2 (`0` re-prefill, `0` re-decode of steps 0..1) and aborted at step 2 -> saved 180 tokens!
    assert res.attempt_traces[0].aborted_at_step == 2
    assert res.attempt_traces[1].resumed_from_step == 2
    assert res.attempt_traces[1].prefill_tokens_this_attempt == 0
    assert res.attempt_traces[2].resumed_from_step == 2
    assert res.wasted_tail_tokens_saved == 360
    assert res.prefix_rollbacks_performed == 2
    assert res.tabu_bans_recorded == 2

    mask = TabuCounterexampleMask()
    assert mask.total_bans_recorded == 0


def test_composite_7arena_try_again_lift_and_5x_9x_token_efficiency() -> None:
    tasks, policy = build_composite_7arena_suite(tasks_per_arena=8, base_seed=101)
    assert len(tasks) == 56
    harness = CoScientistTryAgainHarness(max_attempts=5)
    report = harness.evaluate_all_modes(tasks, policy, rng_seed=101)

    comp = report["comparisons"]
    assert comp["pass_at_1_pct"] >= 40.0
    assert comp["coscientist_prefix_rollback_at_k_pct"] > 85.0
    assert comp["relative_accuracy_lift_over_pass1_pct"] > 50.0
    assert 5.0 <= comp["overall_decode_step_reduction_vs_full_redecode_x"] <= 9.0
    assert 5.0 <= comp["repaired_subset_decode_step_reduction_x"] <= 9.0


# ---------------------------------------------------------------------------
# 3. 7-Arena Catalog & >100x Formal Discovery Engine Tests
# ---------------------------------------------------------------------------


def test_seven_formal_arenas_complete_and_buckingham_nullspace_exact() -> None:
    arenas = list_discovery_arenas()
    assert len(arenas) == len(SEVEN_FORMAL_DISCOVERY_ARENAS) == 7
    assert [a["arena_index"] for a in arenas] == [1, 2, 3, 4, 5, 6, 7]

    # Check exact integer nullspace D * v == 0 for [v, V_max, [S], K_M, [I], E_a, R*T]
    d_mat = [
        [0, 0, 0, 0, 0, 1, 1],
        [-3, -3, -3, -3, -3, 2, 2],
        [-1, -1, 0, 0, 0, -2, -2],
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, -1, -1],
        [0, 0, 0, 0, 0, 0, 0],
    ]
    basis = compute_exact_integer_nullspace(d_mat)
    assert len(basis) == 4
    for vec in basis:
        for row in d_mat:
            assert sum(r * v for r, v in zip(row, vec)) == 0


def test_all_4_discovery_domains_exceed_100x_with_zero_false_negatives() -> None:
    d1 = run_molecular_electrolyte_discovery(seed=101)
    d2 = run_retrosynthesis_theorem_discovery(seed=101)
    d3 = run_thermodynamic_cycle_discovery(seed=101)
    d4 = run_buckingham_pi_law_discovery(seed=101)

    for dom in (d1, d2, d3, d4):
        assert dom.global_optima_count >= 1
        assert dom.formal_false_negatives == 0
        assert dom.formal_recall_pct == 100.0
        assert dom.oracle_eval_speedup_x > 100.0, f"{dom.domain_id} oracle speedup={dom.oracle_eval_speedup_x}"
        assert dom.wall_clock_speedup_x > 80.0, f"{dom.domain_id} wall speedup={dom.wall_clock_speedup_x}"

    agg = run_all_4_discovery_domains(seed=202)["aggregate"]
    assert agg["total_formal_false_negatives"] == 0
    assert agg["geometric_mean_oracle_speedup_x"] > 100.0
    assert agg["geometric_mean_wall_clock_speedup_x"] > 100.0


def test_committed_results_json_and_cli_entrypoints() -> None:
    res_path = REPO_ROOT / "results" / "autonomous_100x_discovery_results.json"
    assert res_path.is_file(), f"Missing {res_path}"
    data = json.loads(res_path.read_text(encoding="utf-8"))

    assert len(data["seven_formal_discovery_arenas"]) == 7
    ta = data["try_again_at_5_study"]
    assert ta["meets_gt_50pct_relative_lift"] is True
    assert ta["meets_5x_to_9x_decode_reduction"] is True
    assert ta["relative_accuracy_lift_over_pass1_pct"] > 50.0

    disc = data["formal_100x_discovery_study"]
    assert disc["total_formal_false_negatives_all_seeds"] == 0
    assert disc["geometric_mean_oracle_speedup_x"] > 100.0
    assert disc["geometric_mean_wall_clock_speedup_x"] > 100.0

    # Smoke-test all 3 module CLIs via subprocess
    for mod_args in (
        ["-m", "autolab.tiered_1m_serving", "--json"],
        ["-m", "autolab.try_again_harness", "--demo-episodes", "4", "--json"],
        ["-m", "autolab.formal_discovery_engine", "--catalog", "--json"],
    ):
        proc = subprocess.run(
            [sys.executable, *mod_args],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        parsed = json.loads(proc.stdout)
        assert isinstance(parsed, dict)

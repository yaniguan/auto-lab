"""Reproducible Multi-Seed Benchmark: CoScientist `Try-Again@5` & `>100x` Discovery.

Executes and writes `results/autonomous_100x_discovery_results.json` measuring:
  (A) 3-Tier Single-GPU 1M-Context Serving Profile (`Qwen4-35B-A3B` + `MiniMax-M4`):
      exact 1,048,576-token cache budget (~8.10 GiB vs 192.0 GiB dense BF16) and
      3-tier cascade FLOP reduction.
  (B) Multi-seed (`5` seeds x `56` composite 10-step scientific tasks = `280` episodes)
      evaluation of `Pass@1` vs `NaiveResampling@5` vs `FullRedecode Try-Again@5` vs
      `CoScientist Prefix-Rollback Try-Again@5` across all 7 formal Auto-Lab arenas,
      verifying `> +50%` relative accuracy lift AND `5x-9x` decode/latency reduction.
  (C) Multi-seed (`3` seeds) Formal-Kernel-Guided Discovery vs Unguided Search across
      molecular/electrolyte formulation, retrosynthesis, Wegscheider-Hess thermodynamic
      cycle networks, and Buckingham-Pi physical law discovery, verifying `> 100x`
      oracle-evaluation and wall-clock discovery speedups with `0` false negatives.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from autolab.formal_discovery_engine import (
    build_composite_7arena_suite,
    list_discovery_arenas,
    run_all_4_discovery_domains,
)
from autolab.tiered_1m_serving import (
    ONE_MILLION_TOKENS,
    Tiered1MServingRouter,
    simulate_autolab_1m_workload,
)
from autolab.try_again_harness import CoScientistTryAgainHarness

DEFAULT_OUTPUT_PATH = REPO_ROOT / "results" / "autonomous_100x_discovery_results.json"


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / max(1, len(xs))


def _std(xs: Sequence[float]) -> float:
    if len(xs) <= 1:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def run_master_benchmark(
    *,
    try_again_seeds: Sequence[int] = (101, 202, 303, 404, 505),
    discovery_seeds: Sequence[int] = (101, 202, 303),
    tasks_per_arena: int = 8,
    max_attempts: int = 5,
) -> dict[str, Any]:
    """Run all three benchmark arms and return the consolidated JSON-serializable report."""
    t_start = time.perf_counter()

    # Part A: 3-Tier Single-GPU 1M-Context Serving Router Profile
    router = Tiered1MServingRouter()
    serving_report = simulate_autolab_1m_workload(router)

    # Part B: Multi-Seed CoScientist Try-Again@5 with Prefix-Rollback across all 7 Arenas
    harness = CoScientistTryAgainHarness(max_attempts=max_attempts, router=router)
    seed_runs_try_again: list[dict[str, Any]] = []
    for seed in try_again_seeds:
        tasks, policy = build_composite_7arena_suite(
            tasks_per_arena=tasks_per_arena,
            base_seed=seed,
        )
        eval_res = harness.evaluate_all_modes(tasks, policy, rng_seed=seed)
        seed_runs_try_again.append(
            {
                "seed": seed,
                "n_tasks": len(tasks),
                "regimes": eval_res["regimes"],
                "comparisons": eval_res["comparisons"],
            }
        )

    p1_rates = [r["comparisons"]["pass_at_1_pct"] for r in seed_runs_try_again]
    naive_rates = [r["comparisons"]["naive_resampling_at_k_pct"] for r in seed_runs_try_again]
    full_rates = [r["comparisons"]["full_redecode_try_again_at_k_pct"] for r in seed_runs_try_again]
    fast_rates = [r["comparisons"]["coscientist_prefix_rollback_at_k_pct"] for r in seed_runs_try_again]
    rel_lifts = [r["comparisons"]["relative_accuracy_lift_over_pass1_pct"] for r in seed_runs_try_again]
    decode_reds = [
        r["comparisons"]["overall_decode_step_reduction_vs_full_redecode_x"]
        for r in seed_runs_try_again
    ]
    repaired_decode_reds = [
        r["comparisons"]["repaired_subset_decode_step_reduction_x"]
        for r in seed_runs_try_again
    ]
    gpu_lat_reds = [
        r["comparisons"]["overall_gpu_latency_reduction_vs_full_redecode_x"]
        for r in seed_runs_try_again
    ]

    mean_p1 = round(_mean(p1_rates), 2)
    mean_fast = round(_mean(fast_rates), 2)
    mean_rel_lift = round(((mean_fast - mean_p1) / max(1e-6, mean_p1)) * 100.0, 2)
    mean_decode_red = round(_mean(decode_reds), 2)
    mean_repaired_decode_red = round(_mean(repaired_decode_reds), 2)
    mean_gpu_lat_red = round(_mean(gpu_lat_reds), 2)

    try_again_aggregate = {
        "n_seeds": len(try_again_seeds),
        "seeds": list(try_again_seeds),
        "tasks_per_seed": 7 * tasks_per_arena,
        "total_task_episodes": len(try_again_seeds) * 7 * tasks_per_arena,
        "max_attempts": max_attempts,
        "pass_at_1_mean_pct": mean_p1,
        "pass_at_1_std_pct": round(_std(p1_rates), 2),
        "naive_resampling_at_5_mean_pct": round(_mean(naive_rates), 2),
        "full_redecode_try_again_at_5_mean_pct": round(_mean(full_rates), 2),
        "coscientist_prefix_rollback_at_5_mean_pct": mean_fast,
        "coscientist_prefix_rollback_at_5_std_pct": round(_std(fast_rates), 2),
        "relative_accuracy_lift_over_pass1_pct": mean_rel_lift,
        "per_seed_relative_lift_mean_pct": round(_mean(rel_lifts), 2),
        "overall_decode_step_reduction_vs_full_redecode_x": mean_decode_red,
        "repaired_subset_decode_step_reduction_x": mean_repaired_decode_red,
        "overall_gpu_latency_reduction_vs_full_redecode_x": mean_gpu_lat_red,
        "total_wasted_tail_tokens_saved": sum(
            r["regimes"]["coscientist_prefix_rollback_at_k"]["total_wasted_tail_tokens_saved"]
            for r in seed_runs_try_again
        ),
        "total_prefix_rollbacks": sum(
            r["regimes"]["coscientist_prefix_rollback_at_k"]["total_prefix_rollbacks"]
            for r in seed_runs_try_again
        ),
        "total_tabu_bans": sum(
            r["regimes"]["coscientist_prefix_rollback_at_k"]["total_tabu_bans"]
            for r in seed_runs_try_again
        ),
        "meets_gt_50pct_relative_lift": mean_rel_lift > 50.0,
        "meets_5x_to_9x_decode_reduction": (5.0 <= mean_decode_red <= 9.0)
        and (5.0 <= mean_repaired_decode_red <= 9.0),
        "per_seed": seed_runs_try_again,
    }

    # Part C: Multi-Seed >100x Formal-Kernel-Guided Discovery Study across 4 Domains
    discovery_seed_runs: list[dict[str, Any]] = []
    for d_seed in discovery_seeds:
        discovery_seed_runs.append(run_all_4_discovery_domains(seed=d_seed))

    domain_keys = (
        "molecular_formulation",
        "retrosynthesis",
        "thermodynamic_cycle_networks",
        "buckingham_pi_law_discovery",
    )
    domain_means: dict[str, dict[str, Any]] = {}
    for d_key in domain_keys:
        o_spds = [run["domains"][d_key]["oracle_eval_speedup_x"] for run in discovery_seed_runs]
        w_spds = [run["domains"][d_key]["wall_clock_speedup_x"] for run in discovery_seed_runs]
        f_negs = [run["domains"][d_key]["formal_false_negatives"] for run in discovery_seed_runs]
        recalls = [run["domains"][d_key]["formal_recall_pct"] for run in discovery_seed_runs]
        rep = discovery_seed_runs[0]["domains"][d_key]
        domain_means[d_key] = {
            "arena_id": rep["arena_id"],
            "total_search_space": rep["total_search_space"],
            "global_optima_count": rep["global_optima_count"],
            "mean_oracle_eval_speedup_x": round(_mean(o_spds), 2),
            "mean_wall_clock_speedup_x": round(_mean(w_spds), 2),
            "std_wall_clock_speedup_x": round(_std(w_spds), 2),
            "formal_prune_fraction_pct": rep["formal_prune_fraction_pct"],
            "mean_formal_recall_pct": round(_mean(recalls), 2),
            "total_formal_false_negatives": sum(f_negs),
            "best_discovered_artifact": rep["best_discovered_artifact"],
        }

    geo_oracle = math.exp(
        sum(math.log(domain_means[k]["mean_oracle_eval_speedup_x"]) for k in domain_keys)
        / len(domain_keys)
    )
    geo_wall = math.exp(
        sum(math.log(domain_means[k]["mean_wall_clock_speedup_x"]) for k in domain_keys)
        / len(domain_keys)
    )

    discovery_aggregate = {
        "n_seeds": len(discovery_seeds),
        "seeds": list(discovery_seeds),
        "domains": domain_means,
        "geometric_mean_oracle_speedup_x": round(geo_oracle, 2),
        "geometric_mean_wall_clock_speedup_x": round(geo_wall, 2),
        "min_domain_oracle_speedup_x": round(
            min(domain_means[k]["mean_oracle_eval_speedup_x"] for k in domain_keys), 2
        ),
        "min_domain_wall_clock_speedup_x": round(
            min(domain_means[k]["mean_wall_clock_speedup_x"] for k in domain_keys), 2
        ),
        "total_formal_false_negatives_all_seeds": sum(
            domain_means[k]["total_formal_false_negatives"] for k in domain_keys
        ),
        "all_domains_exceed_100x_oracle_and_wall_speedup": all(
            domain_means[k]["mean_oracle_eval_speedup_x"] > 100.0
            and domain_means[k]["mean_wall_clock_speedup_x"] > 100.0
            for k in domain_keys
        ),
        "per_seed": discovery_seed_runs,
    }

    total_elapsed_s = time.perf_counter() - t_start
    return {
        "schema": "autolab-coscientist-100x-study/v1",
        "provenance": {
            "basis": "simulation_and_exact_formal_kernel_execution",
            "context_window_modeled_tokens": ONE_MILLION_TOKENS,
            "zero_external_dependencies": True,
            "total_benchmark_wall_clock_s": round(total_elapsed_s, 3),
        },
        "seven_formal_discovery_arenas": list_discovery_arenas(),
        "tiered_1m_serving": serving_report,
        "try_again_at_5_study": try_again_aggregate,
        "formal_100x_discovery_study": discovery_aggregate,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python benchmarks/autonomous_100x_discovery_study.py",
        description="Run reproducible multi-seed Try-Again@5 and >100x formal discovery benchmark.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output JSON path (default: results/autonomous_100x_discovery_results.json).",
    )
    args = parser.parse_args(argv)

    report = run_master_benchmark()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    ta = report["try_again_at_5_study"]
    disc = report["formal_100x_discovery_study"]
    mem = report["tiered_1m_serving"]["memory_1m_profile"]
    print(f"Wrote benchmark report to {args.output.relative_to(REPO_ROOT) if args.output.is_relative_to(REPO_ROOT) else args.output}")
    print(
        f"  [1M Serving] 1,048,576-token cache = {mem['total_1m_cache_gib']:.3f} GiB "
        f"(vs {mem['dense_bf16_kv_baseline_gib']:.1f} GiB dense BF16, {mem['kv_compression_ratio_vs_dense']:.2f}x smaller)"
    )
    print(
        f"  [Try-Again@5] Pass@1={ta['pass_at_1_mean_pct']:.2f}% -> Naive@5={ta['naive_resampling_at_5_mean_pct']:.2f}% -> "
        f"Prefix-Rollback Try-Again@5={ta['coscientist_prefix_rollback_at_5_mean_pct']:.2f}% "
        f"(+{ta['relative_accuracy_lift_over_pass1_pct']:.2f}% relative lift | "
        f"{ta['overall_decode_step_reduction_vs_full_redecode_x']:.2f}x overall / "
        f"{ta['repaired_subset_decode_step_reduction_x']:.2f}x repaired decode reduction | "
        f"{ta['overall_gpu_latency_reduction_vs_full_redecode_x']:.2f}x GPU latency reduction)"
    )
    print(
        f"  [100x Discovery] GeoMean Oracle Speedup={disc['geometric_mean_oracle_speedup_x']:.2f}x | "
        f"GeoMean Wall-Clock Speedup={disc['geometric_mean_wall_clock_speedup_x']:.2f}x | "
        f"Min Domain Wall Speedup={disc['min_domain_wall_clock_speedup_x']:.2f}x | "
        f"False Negatives={disc['total_formal_false_negatives_all_seeds']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

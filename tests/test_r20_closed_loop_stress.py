"""Unit and stress tests for Round 20 (R20) 15-repo + Physical HAL closed-loop orchestrator."""

from __future__ import annotations

import pytest

from benchmarks.fifteen_repo_wire_check import all_sibling_wires_present
from benchmarks.r20_closed_loop_1000_cycle_stress import run_r20_closed_loop_benchmark


@pytest.mark.skipif(
    not all_sibling_wires_present(),
    reason="Requires sibling 15-repo workspace checkout for live wire integration",
)
def test_r20_closed_loop_stress_zero_drift_and_100pct_fault_catch() -> None:
    report = run_r20_closed_loop_benchmark(n_nominal=120, n_faults=60, n_baseline_sample=20)
    assert report["nominal_passed"] == 120
    assert report["nominal_pass_rate_pct"] == 100.0
    assert report["adversarial_faults_caught"] == 60
    assert report["adversarial_catch_rate_pct"] == 100.0
    assert report["nominal_volume_drift_nl"] == 0
    assert report["dryrun_sha256_chain_intact"] is True
    assert report["dryrun_sha256_ledger_entries_verified"] >= 600

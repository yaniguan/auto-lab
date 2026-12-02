"""Tests for stdlib lower bounds (#36), planted tier & paired stats (#37), LNS, PyJobShop, and open benchmarks."""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest

from autolab.schedule.solve import collect_instance_paths
from autolab.schedule.bounds import makespan_lower_bound, makespan_lower_bound_components
from autolab.schedule.checker import check_schedule
from autolab.schedule.generator import generate_planted_instance
from autolab.schedule.greedy import solve_greedy, solve_greedy_repair
from autolab.schedule.lns import solve_lns
from autolab.schedule.metrics import compute_metrics
from autolab.schedule.models import Instance, Job, Operation, Schedule

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCHMARKS_DIR = Path(__file__).resolve().parent / "instances"
PLANTED_DIR = BENCHMARKS_DIR / "planted"
PLANTED_WITNESS_DIR = BENCHMARKS_DIR / "planted_witnesses"


def test_makespan_lower_bound_medium_00_large_05_and_robot_arm() -> None:
    med_00 = Instance.load_json(BENCHMARKS_DIR / "medium_00.json")
    lrg_05 = Instance.load_json(BENCHMARKS_DIR / "large_05.json")

    assert makespan_lower_bound(med_00) >= 122
    assert makespan_lower_bound(med_00) == 122
    assert makespan_lower_bound(lrg_05) >= 125

    # Robot arm energetic bottleneck test: 4 jobs each needing a 6m arm transfer
    arm_bottleneck = Instance(
        name="arm_energetic",
        capacities={"liquid_handler": 4, "plate_reader": 4, "robot_arm": 1},
        jobs=tuple(
            Job(
                job_id=f"j{i}",
                release=2,
                ops=(
                    Operation("prep", "liquid_handler", duration=5),
                    Operation("read", "plate_reader", duration=4, transfer_time=6),
                ),
            )
            for i in range(4)
        ),
    )
    comps = makespan_lower_bound_components(arm_bottleneck)
    # Chain = 2 + 5 + 6 + 4 = 17; arm head=7, 4*6=24 work on cap=1, tail=4 => 7 + 24 + 4 = 35
    assert comps["chain_bound"] == 17
    assert comps["robot_arm_bound"] == 35
    assert comps["lower_bound"] == 35
    lns_sched = solve_lns(arm_bottleneck, time_limit=0.5, seed=0)
    assert check_schedule(arm_bottleneck, lns_sched).feasible
    assert compute_metrics(arm_bottleneck, lns_sched).makespan == 35


def test_stdlib_solvers_makespan_ge_lower_bound_across_all_committed_suites() -> None:
    all_paths = collect_instance_paths(BENCHMARKS_DIR) + collect_instance_paths(PLANTED_DIR)
    assert len(all_paths) == 50

    for path in all_paths:
        inst = Instance.load_json(path)
        lb = makespan_lower_bound(inst)
        assert lb > 0

        for sched in (solve_greedy(inst), solve_greedy_repair(inst)):
            m = compute_metrics(inst, sched)
            assert m.makespan is not None
            assert m.makespan >= lb
            assert m.lower_bound == lb
            assert m.best_bound == float(lb)
            assert m.gap_pct is not None and m.gap_pct >= 0.0


def test_cpsat_makespan_ge_lower_bound_across_30_v1_instances() -> None:
    pytest.importorskip("ortools")
    from autolab.schedule.cpsat import solve_cpsat

    for path in collect_instance_paths(BENCHMARKS_DIR):
        inst = Instance.load_json(path)
        lb = makespan_lower_bound(inst)
        sched = solve_cpsat(inst, time_limit=1.5, num_workers=2, seed=0)
        m = compute_metrics(inst, sched)
        assert m.feasible
        assert m.makespan is not None
        assert m.makespan >= lb
        assert m.best_bound is not None and m.best_bound >= float(lb)
        assert m.gap_pct is not None and m.gap_pct >= 0.0




def test_planted_50_instances_valid_witness_and_seed_determinism() -> None:
    presets = ("small", "medium", "large", "hard")
    for idx in range(50):
        preset = presets[idx % len(presets)]
        inst, witness = generate_planted_instance(preset=preset, seed=5000 + idx)
        chk = check_schedule(inst, witness)
        assert chk.feasible, f"Planted witness failed for {preset} seed {5000 + idx}: {chk.violations}"
        m = compute_metrics(inst, witness, check=chk)
        assert m.makespan is not None
        assert m.makespan >= makespan_lower_bound(inst)

    # Seed determinism
    inst_a, wit_a = generate_planted_instance(preset="medium", seed=2103)
    inst_b, wit_b = generate_planted_instance(preset="medium", seed=2103)
    assert inst_a == inst_b
    assert wit_a == wit_b


def test_committed_planted_suite_witnesses_and_solver_separation() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        paths = collect_instance_paths(PLANTED_DIR)
    assert len(caught) == 0
    assert len(paths) == 20

    greedy_feas = 0
    repair_feas = 0
    lns_feas = 0

    for p in paths:
        inst = Instance.load_json(p)
        wit_path = PLANTED_WITNESS_DIR / f"{inst.name}.schedule.json"
        assert wit_path.exists()
        witness = Schedule.load_json(wit_path)
        assert check_schedule(inst, witness).feasible

        if check_schedule(inst, solve_greedy(inst)).feasible:
            greedy_feas += 1
        if check_schedule(inst, solve_greedy_repair(inst)).feasible:
            repair_feas += 1
        if check_schedule(inst, solve_lns(inst, time_limit=1.0, seed=0)).feasible:
            lns_feas += 1

    assert greedy_feas <= 2
    assert repair_feas < 12
    assert lns_feas > repair_feas


def test_cpsat_solves_all_20_committed_planted_instances() -> None:
    pytest.importorskip("ortools")
    from autolab.schedule.cpsat import solve_cpsat

    paths = collect_instance_paths(PLANTED_DIR)
    assert len(paths) == 20
    for p in paths:
        inst = Instance.load_json(p)
        sched = solve_cpsat(inst, time_limit=5.0, num_workers=4, seed=0)
        assert check_schedule(inst, sched).feasible, f"CP-SAT missed {inst.name}"







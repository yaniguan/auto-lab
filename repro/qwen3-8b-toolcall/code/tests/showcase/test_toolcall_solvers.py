"""Regression tests for design/recovery solver tools and tool-calling harness."""
from __future__ import annotations

import copy

from labpt.showcase.skill2_recovery.generator import generate_skill2_item
from labpt.showcase.skill3_design.generator import generate_skill3_item
from labpt.showcase.tools import solve_design, solve_recovery
from labpt.showcase.tools.harness import _TOOL_CACHE, execute_tool
from labpt.showcase.tools.recovery_solver import search_recovery


def test_tools_package_exports_both_solvers() -> None:
    assert callable(solve_design)
    assert callable(solve_recovery)


def test_design_solver_handles_missing_seed_for_both_families() -> None:
    seen: set[str] = set()
    for seed in range(3000000, 3000040):
        item = generate_skill3_item(seed, split="dev")
        kind = item["input"]["model"]["kind"]
        if kind in seen:
            continue
        seen.add(kind)
        pub_no_seed = {
            "id": item["id"],
            "skill": item["skill"],
            "split": item["split"],
            "input": copy.deepcopy(item["input"]),
        }
        ans = solve_design(pub_no_seed)
        assert ans.get("next_batch")
        if len(seen) >= 2:
            break
    assert len(seen) == 2


def test_search_recovery_honors_max_faults() -> None:
    multi = None
    for seed in range(2000000, 2000030):
        item = generate_skill2_item(seed, split="dev")
        if len(item["gold"]["diagnosis"]) >= 2:
            multi = item
            break
    assert multi is not None
    f0, _ = search_recovery(multi, max_faults=0)
    f1, _ = search_recovery(multi, max_faults=1)
    assert len(f0) == 0
    assert len(f1) <= 1


def test_execute_tool_cache_distinguishes_input_and_v2_observables() -> None:
    item = generate_skill2_item(2000001, split="dev")
    _TOOL_CACHE.clear()
    row1 = {"id": item["id"], "skill": "recovery", "split": "dev", "input": copy.deepcopy(item["input"])}
    row2 = copy.deepcopy(row1)
    row2["input"]["v2_observables"] = {"version": "synthetic_cache_check"}
    execute_tool(row1, {"name": "solve_recovery", "arguments": {}})
    execute_tool(row2, {"name": "solve_recovery", "arguments": {}})
    assert len(_TOOL_CACHE) == 2

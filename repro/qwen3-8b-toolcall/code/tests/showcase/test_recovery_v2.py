"""Tests for Recovery Benchmark v2 public observables and v1/v2 recovery solver."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

from labpt.showcase.skill2_recovery.generator import generate_skill2_item
from labpt.showcase.skill2_recovery.v2_observables import add_v2_observables
from labpt.showcase.skill2_recovery.verifier import verify_skill2
from labpt.showcase.tools.recovery_solver import GaussianModel, search_recovery, solve_recovery


def _load_eval_module():
    path = Path(__file__).resolve().parents[2] / "scripts/showcase/eval_recovery_v2.py"
    spec = importlib.util.spec_from_file_location("eval_recovery_v2_mod", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_v2_observables_preserve_v1_byte_identical() -> None:
    for seed in (2000001, 2000002, 2000003, 2000004, 2000005):
        item = generate_skill2_item(seed, split="dev")
        v2 = add_v2_observables(item)
        assert "v2_observables" in v2["input"]
        obs = v2["input"]["v2_observables"]
        assert set(obs.keys()) == {"version", "stock_assays", "evap_blank", "pipette_cal_check", "physical_constants"}
        assert obs["version"] == "recovery_v2"
        stripped = copy.deepcopy(v2)
        del stripped["input"]["v2_observables"]
        assert json.dumps(stripped, sort_keys=True) == json.dumps(item, sort_keys=True)
        v2_again = add_v2_observables(copy.deepcopy(item))
        assert json.dumps(v2, sort_keys=True) == json.dumps(v2_again, sort_keys=True)


def test_v2_observables_present_for_all_stocks_and_pipettes() -> None:
    item = generate_skill2_item(2000010, split="dev")
    v2 = add_v2_observables(item)
    obs = v2["input"]["v2_observables"]
    for mount in item["input"]["deck_initial"]["pipettes"]:
        assert mount in obs["pipette_cal_check"]
        assert len(obs["pipette_cal_check"][mount]["grav_mg"]) == 3
    eb = obs["evap_blank"]
    assert all(k in eb for k in ("mass_pre_mg", "mass_start_mg", "mass_end_mg", "n_wells"))
    assert len(obs["stock_assays"]) >= 1


def test_recovery_solver_handles_v1_and_v2() -> None:
    eval_mod = _load_eval_module()
    item = generate_skill2_item(2000001, split="dev")
    ans_v1 = solve_recovery(eval_mod.strip_to_public(item))
    res_v1 = verify_skill2(item, json.dumps(ans_v1))
    assert res_v1["parsed"] is True

    v2 = add_v2_observables(item)
    ans_v2 = solve_recovery(eval_mod.strip_to_public(v2))
    res_v2 = verify_skill2(item, json.dumps(ans_v2))
    assert res_v2["parsed"] is True
    assert res_v2["strict_pass"] is True


def test_eval_strip_to_public_removes_non_public_fields() -> None:
    eval_mod = _load_eval_module()
    item = add_v2_observables(generate_skill2_item(2000001, split="dev"))
    stripped = eval_mod.strip_to_public(item)
    assert set(stripped.keys()) == {"id", "skill", "split", "seed", "input"}
    for forbidden in ("hidden", "gold", "targets", "oracle_output", "fault_set", "red_herring", "task_family", "tight_limits", "ood_axis"):
        assert forbidden not in stripped


def test_recovery_solver_strictly_input_only_no_leakage() -> None:
    # Verify family inference from public well_targets across 20 dev seeds covering both families.
    seen_fams: set[str] = set()
    for seed in range(2000000, 2000020):
        it = generate_skill2_item(seed, split="dev")
        seen_fams.add(it["task_family"])
        m_stripped = GaussianModel({"input": copy.deepcopy(it["input"])})
        poisoned_meta = {
            "input": copy.deepcopy(it["input"]),
            "task_family": "buffer" if it["task_family"] == "standard_curve" else "standard_curve",
        }
        m_poisoned = GaussianModel(poisoned_meta)
        assert m_stripped.family == it["task_family"]
        assert m_poisoned.family == it["task_family"]
    assert seen_fams == {"standard_curve", "buffer"}

    # End-to-end bit-identical solve_recovery on seed=4 (standard_curve with reader_saturation)
    # and seed=2000003 (buffer), across v1 and v2, with all non-input fields stripped or poisoned.
    for seed in (4, 2000003):
        base_item = generate_skill2_item(seed, split="dev")
        for bench_item in (base_item, add_v2_observables(base_item)):
            input_only = {"input": copy.deepcopy(bench_item["input"])}
            poisoned = copy.deepcopy(bench_item)
            poisoned["task_family"] = "buffer" if base_item["task_family"] == "standard_curve" else "standard_curve"
            poisoned["hidden"] = {"faults": [{"fault": "temp_drift", "offset_c": 99.0}]}
            poisoned["gold"] = {"diagnosis": [], "affected_wells": []}
            poisoned["targets"] = {}
            poisoned["oracle_output"] = {"diagnosis": [], "affected_wells": [], "recovery": []}
            poisoned["fault_set"] = ["bogus_fault"]
            poisoned["red_herring"] = {"kind": "bogus"}

            ans_full = json.dumps(solve_recovery(bench_item), sort_keys=True)
            ans_input = json.dumps(solve_recovery(input_only), sort_keys=True)
            ans_poisoned = json.dumps(solve_recovery(poisoned), sort_keys=True)
            assert ans_input == ans_full
            assert ans_poisoned == ans_full


def test_search_recovery_v5_api_max_faults_and_budget() -> None:
    multi = None
    for seed in range(2000000, 2000030):
        it = generate_skill2_item(seed, split="dev")
        if len(it["gold"]["diagnosis"]) >= 2:
            multi = it
            break
    assert multi is not None
    v2 = add_v2_observables(multi)
    f0, _ = search_recovery(v2, max_faults=0)
    f1, _ = search_recovery(v2, max_faults=1, max_sim_calls=50000)
    f2, _ = search_recovery(v2, max_faults=2, max_sim_calls=50000)
    assert len(f0) == 0
    assert len(f1) <= 1
    assert len(f2) <= 2

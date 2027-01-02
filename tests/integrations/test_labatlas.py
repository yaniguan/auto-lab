"""Tests for `autolab.integrations.labatlas` (CPU only, no LabAtlas install required).

Tests that need the external checkout or the published runs read ``LABATLAS_ROOT`` /
``LABATLAS_RUNS`` and skip when they are unset.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from autolab.catalog import REPO_ROOT
from autolab.integrations.labatlas import checkout as la_checkout
from autolab.integrations.labatlas.autolab_eval import evaluate_committed_examples, score_step_outcomes
from autolab.integrations.labatlas.classification import (
    EVIDENCE_TYPES,
    check_against_tasks,
    compare_with_paper,
    criterion_labels,
    label_totals,
    load_classification,
)
from autolab.integrations.labatlas.cli import main as cli_main, render_markdown
from autolab.integrations.labatlas.harness import (
    build_run_command,
    check_prerequisites,
    find_published_evidence,
    ready,
    run_trial,
    score_evidence_file,
)
from autolab.integrations.labatlas.pin import (
    EXPECTED_CRITERIA,
    EXPECTED_TASKS,
    LABATLAS_COMMIT,
    PAPER_EVIDENCE_TYPE_COUNTS,
)
from autolab.integrations.labatlas.planner import numbered_steps, plan_instruction, summarize_coverage
from autolab.integrations.labatlas.scoring import (
    TrialRecord,
    aggregate,
    load_published_runs,
    parse_trial,
    score_records,
    score_trial,
)

RESULTS_JSON = REPO_ROOT / "results" / "labatlas_execution_evidence.json"
RESULTS_MD = REPO_ROOT / "results" / "labatlas_execution_evidence.md"


def _checkout_or_skip() -> Path:
    root = la_checkout.find_checkout()
    if root is None:
        pytest.skip("LABATLAS_ROOT not set to a LabAtlas checkout")
    return root


def _runs_or_skip() -> Path:
    raw = os.environ.get("LABATLAS_RUNS", "")
    if not raw or not Path(raw).is_dir():
        pytest.skip("LABATLAS_RUNS not set to the published runs directory")
    return Path(raw)


# --------------------------------------------------------------------------------------------
# Fixture checkout written for these tests (two invented tasks, not LabAtlas content).
# --------------------------------------------------------------------------------------------

FAKE_INSTRUCTION = """# Fixture task

A short invented protocol used only by the auto-lab tests.

1. Add 50 uL of buffer to the tube.
2. Pick up the brass weight and hang it on the hook.
3. Observe until the solution is clear (30 s).

## Cameras and readings

1. This numbered line is outside the protocol section and must be ignored.
"""


def _write_fake_checkout(root: Path, *, test_points: int = 2) -> Path:
    config = {
        "901_fixture_alpha": {"id": "901", "name": "Fixture alpha", "task_id": "alpha", "discipline": "Testing", "test_points": test_points},
        "902_fixture_beta": {"id": "902", "name": "Fixture beta", "task_id": "beta", "discipline": "Testing", "test_points": 1},
    }
    (root / "simbench" / "config").mkdir(parents=True)
    (root / "simbench" / "config" / "atlas_tasks.json").write_text(json.dumps(config), encoding="utf-8")
    criteria = {
        "901_fixture_alpha": [{"id": "grab", "description": "Grab it."}, {"id": "look", "description": "Look at it."}],
        "902_fixture_beta": [{"id": "pour", "description": "Pour it."}],
    }
    for key, crit in criteria.items():
        sim = root / "tasks" / key / "environment" / "sim"
        sim.mkdir(parents=True)
        (sim / "benchmark.json").write_text(json.dumps({"scoring": {"criteria": crit}}), encoding="utf-8")
        (root / "tasks" / key / "instruction.md").write_text(FAKE_INSTRUCTION, encoding="utf-8")
    return root


def test_package_import_is_lazy() -> None:
    code = (
        "import sys, autolab.integrations.labatlas as m\n"
        "heavy = [n for n in ('autolab.protoir_v1', 'autolab.llm_dag_parser', 'autolab.integrations.labatlas.scoring',"
        " 'autolab.integrations.labatlas.planner') if n in sys.modules]\n"
        "assert not heavy, heavy\n"
        "assert m.LABATLAS_COMMIT\n"
        "assert 'autolab.integrations.labatlas.pin' in sys.modules\n"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr


# --------------------------------------------------------------------------------------------
# Checkout loading and pin verification
# --------------------------------------------------------------------------------------------


def test_load_tasks_from_fixture_checkout(tmp_path: Path) -> None:
    root = _write_fake_checkout(tmp_path)
    assert la_checkout.locate_checkout(root) == root.resolve()
    tasks = la_checkout.load_tasks(root, validate_counts=False)
    assert [t.key for t in tasks] == ["901_fixture_alpha", "902_fixture_beta"]
    assert tasks[0].criterion_ids == ("grab", "look")
    assert tasks[0].discipline == "Testing" and "Add 50 uL" in tasks[0].instruction
    assert la_checkout.resolve_task(tasks, "902").key == "902_fixture_beta"
    assert la_checkout.resolve_task(tasks, "Fixture alpha").id == "901"
    with pytest.raises(la_checkout.LabAtlasCheckoutError, match="Expected 45 tasks"):
        la_checkout.load_tasks(root)


def test_load_tasks_rejects_test_point_mismatch(tmp_path: Path) -> None:
    root = _write_fake_checkout(tmp_path, test_points=3)
    with pytest.raises(la_checkout.LabAtlasCheckoutError, match="test_points=3"):
        la_checkout.load_tasks(root, validate_counts=False)


def test_locate_checkout_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LABATLAS_ROOT", raising=False)
    with pytest.raises(la_checkout.LabAtlasCheckoutError, match="LABATLAS_ROOT"):
        la_checkout.locate_checkout()
    with pytest.raises(la_checkout.LabAtlasCheckoutError, match="not a LabAtlas checkout"):
        la_checkout.locate_checkout(tmp_path)
    assert la_checkout.find_checkout(tmp_path) is None


def test_verify_pin_rejects_unknown_commit(tmp_path: Path) -> None:
    root = _write_fake_checkout(tmp_path)
    with pytest.raises(la_checkout.LabAtlasCheckoutError, match=LABATLAS_COMMIT):
        la_checkout.verify_pin(root)
    info = la_checkout.verify_pin(root, allow_unpinned=True)
    assert info["pinned"] is False


def test_verify_pin_reads_git_head_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _write_fake_checkout(tmp_path)
    (root / ".git" / "refs" / "heads").mkdir(parents=True)
    (root / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (root / ".git" / "refs" / "heads" / "main").write_text(LABATLAS_COMMIT + "\n", encoding="utf-8")
    monkeypatch.setattr(la_checkout.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(OSError("no git")))
    assert la_checkout.verify_pin(root)["pinned"] is True


def test_real_checkout_is_pinned_and_complete() -> None:
    root = _checkout_or_skip()
    assert la_checkout.verify_pin(root)["commit"] == LABATLAS_COMMIT
    tasks = la_checkout.load_tasks(root)
    assert len(tasks) == EXPECTED_TASKS
    assert sum(len(t.criteria) for t in tasks) == EXPECTED_CRITERIA
    assert len({t.discipline for t in tasks}) == 8


# --------------------------------------------------------------------------------------------
# Classification
# --------------------------------------------------------------------------------------------


def test_classification_labels_every_criterion_once() -> None:
    doc = load_classification()
    assert "NOT the official LabAtlas labels" in doc["status"]
    assert doc["labatlas_commit"] == LABATLAS_COMMIT
    assert len(doc["tasks"]) == EXPECTED_TASKS
    total = 0
    for task, entries in doc["tasks"].items():
        ids = [e["id"] for e in entries]
        assert len(ids) == len(set(ids)), task
        for e in entries:
            assert e["label"] in EVIDENCE_TYPES, (task, e)
            assert e["rationale"].strip(), (task, e["id"])
            assert all(ord(ch) < 128 for ch in e["rationale"])
        total += len(entries)
    assert total == EXPECTED_CRITERIA
    assert sum(label_totals().values()) == EXPECTED_CRITERIA


def test_classification_comparison_with_paper_is_reported_not_forced() -> None:
    cmp = compare_with_paper()
    assert sum(r["paper"] for r in cmp["by_type"].values()) == EXPECTED_CRITERIA
    assert {t: r["paper"] for t, r in cmp["by_type"].items()} == PAPER_EVIDENCE_TYPE_COUNTS
    assert cmp["observation_total"]["paper"] == 95
    assert cmp["exact_match"] == all(r["difference"] == 0 for r in cmp["by_type"].values())
    assert cmp["max_possible_agreement"] <= EXPECTED_CRITERIA


def test_check_against_tasks_reports_mismatches() -> None:
    labels = criterion_labels()
    good = {k: list(v) for k, v in labels.items()}
    assert check_against_tasks(good) == []
    bad = dict(good)
    bad["003_lever_balance"] = list(reversed(good["003_lever_balance"]))
    bad.pop("045_anther_and_stigma_under_a_stereo_microscope")
    problems = check_against_tasks(bad)
    assert any(p.startswith("003_lever_balance") for p in problems)
    assert any(p.startswith("045_") and "absent" in p for p in problems)


def test_classification_matches_real_checkout() -> None:
    root = _checkout_or_skip()
    tasks = la_checkout.load_tasks(root)
    assert check_against_tasks({t.key: t.criterion_ids for t in tasks}) == []


# --------------------------------------------------------------------------------------------
# Result parsing and execution-vs-evidence scoring
# --------------------------------------------------------------------------------------------

LABELS = {
    "grab": "object_handling",
    "knob": "apparatus_control",
    "pour": "sample_processing",
    "watch": "process_response",
    "read": "quantitative_readout",
}


def _record(outcomes: dict[str, str], task: str = "t", model: str = "m") -> TrialRecord:
    return TrialRecord(task_key=task, model=model, outcomes=tuple(outcomes.items()), discipline="d")


def test_parse_dataset_result_json() -> None:
    doc = {
        "task_id": "003", "task_name": "Lever", "discipline": "Mechanics", "model": "Model A", "succeeded": False,
        "checkpoints": [{"id": "grab", "outcome": "passed"}, {"id": "read", "outcome": "blocked"}],
    }
    rec = parse_trial(doc, task_key="003_x")
    assert rec.task_key == "003_x" and rec.model == "Model A" and rec.discipline == "Mechanics"
    assert rec.outcomes == (("grab", "passed"), ("read", "blocked"))
    assert rec.met() == {"grab": True, "read": False}
    assert rec.reported_success is False


def test_parse_verifier_and_published_scoring_evidence() -> None:
    checks = {
        "grab": {"passed": True, "evidence": {"status": "passed"}},
        "read": {"passed": False, "evidence": {"status": "blocked"}},
        "watch": {"passed": False, "evidence": {"status": "failed"}},
    }
    rec = parse_trial(checks, task_key="t")
    assert dict(rec.outcomes) == {"grab": "passed", "read": "blocked", "watch": "failed"}
    pub = parse_trial({"reward": 1 / 3, "scoring_checks": checks}, task_key="t")
    assert pub.outcomes == rec.outcomes and pub.reported_success is False
    with pytest.raises(ValueError):
        parse_trial({"x": {"passed": "yes"}})
    with pytest.raises(ValueError):
        parse_trial({"checkpoints": [{"id": "a", "outcome": "maybe"}]})


def test_score_trial_splits_execution_and_observation() -> None:
    all_pass = score_trial(_record({k: "passed" for k in LABELS}), LABELS)
    assert all_pass.complete_success and all_pass.execution_success and all_pass.observation_success
    assert not all_pass.gap_execution

    gap = score_trial(_record({"grab": "passed", "knob": "passed", "pour": "passed", "watch": "passed", "read": "failed"}), LABELS)
    assert gap.execution_success and gap.handling_control_success
    assert gap.observation_success is False and not gap.complete_success
    assert gap.gap_handling_control and gap.gap_execution
    assert gap.met_by_type["quantitative_readout"] == 0 and gap.total_by_type["quantitative_readout"] == 1

    sp_fail = score_trial(_record({"grab": "passed", "knob": "passed", "pour": "blocked", "watch": "passed", "read": "failed"}), LABELS)
    assert sp_fail.handling_control_success and not sp_fail.execution_success
    assert sp_fail.gap_handling_control and not sp_fail.gap_execution

    missing = score_trial(_record({"grab": "passed"}), LABELS)  # absent criteria count as not met
    assert not missing.execution_success and missing.observation_success is False

    with pytest.raises(ValueError, match="without a label"):
        score_trial(_record({"other": "passed"}), LABELS)


def test_score_trial_without_observation_criteria_is_out_of_gap_scope() -> None:
    labels = {"grab": "object_handling", "pour": "sample_processing"}
    s = score_trial(_record({"grab": "passed", "pour": "passed"}), labels)
    assert s.observation_success is None and not s.in_gap_scope and not s.gap_execution
    assert s.complete_success


def test_aggregate_counts_and_gap_rates() -> None:
    rows = [
        {k: "passed" for k in LABELS},
        {"grab": "passed", "knob": "passed", "pour": "passed", "watch": "passed", "read": "failed"},
        {"grab": "passed", "knob": "passed", "pour": "failed", "watch": "failed", "read": "failed"},
        {"grab": "failed", "knob": "passed", "pour": "passed", "watch": "passed", "read": "passed"},
    ]
    agg = aggregate([score_trial(_record(r), LABELS) for r in rows])
    assert agg["trials"] == 4
    assert agg["complete_success"]["count"] == 1
    assert agg["handling_control_success"]["count"] == 3
    assert agg["execution_success"]["count"] == 2
    assert agg["observation_success"] == {"count": 2, "trials_with_observation_criteria": 4, "rate": 0.5}
    assert agg["gap"]["handling_control"] == {"met": 3, "missing_observation": 2, "rate": 0.6667}
    assert agg["gap"]["handling_control_sample_processing"] == {"met": 2, "missing_observation": 1, "rate": 0.5}
    assert agg["criteria_fraction"]["observation"] == {"met": 5, "total": 8, "fraction": 0.625}
    assert agg["criteria_fraction"]["all"]["total"] == 20


def test_score_records_groups_by_model_and_checks_reported_success() -> None:
    labels = {"t": LABELS}
    a = TrialRecord("t", "A", tuple((k, "passed") for k in LABELS), reported_success=True, discipline="d1")
    b = TrialRecord("t", "B", tuple((k, "failed") for k in LABELS), reported_success=False, discipline="d2")
    out = score_records([a, b], labels)
    assert set(out["by_model"]) == {"A", "B"} and set(out["by_discipline"]) == {"d1", "d2"}
    assert out["reported_success_consistency"] == {"checked": 2, "consistent": 2}
    with pytest.raises(ValueError, match="No classification"):
        score_records([TrialRecord("zzz", "A", ())], labels)


def test_load_published_runs_layout(tmp_path: Path) -> None:
    run = tmp_path / "003_lever_balance" / "model-a"
    run.mkdir(parents=True)
    ids = list(criterion_labels()["003_lever_balance"])
    doc = {"task_id": "003", "model": "Model A", "succeeded": True, "discipline": "Mechanics and waves",
           "checkpoints": [{"id": i, "outcome": "passed"} for i in ids]}
    (run / "result.json").write_text(json.dumps(doc), encoding="utf-8")
    records = load_published_runs(tmp_path)
    assert len(records) == 1 and records[0].task_key == "003_lever_balance"
    out = score_records(records, criterion_labels())
    assert out["overall"]["complete_success"]["count"] == 1
    with pytest.raises(FileNotFoundError):
        load_published_runs(tmp_path / "empty")


# --------------------------------------------------------------------------------------------
# Committed results
# --------------------------------------------------------------------------------------------


def test_committed_results_are_internally_consistent() -> None:
    rep = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    pub = rep["published_runs"]
    assert pub["overall"]["trials"] == 405 and len(pub["by_model"]) == 9
    for key in ("complete_success", "handling_control_success", "execution_success"):
        assert sum(m[key]["count"] for m in pub["by_model"].values()) == pub["overall"][key]["count"]
        assert sum(d[key]["count"] for d in pub["by_discipline"].values()) == pub["overall"][key]["count"]
    for name in ("handling_control", "handling_control_sample_processing", "handling_control_nonvacuous"):
        gap = pub["overall"]["gap"][name]
        assert gap["missing_observation"] <= gap["met"]
    assert pub["overall"]["criteria_fraction"]["all"]["total"] == 9 * EXPECTED_CRITERIA
    assert pub["reported_success_consistency"] == {"checked": 405, "consistent": 405}
    by_type = rep["classification"]["comparison_with_paper"]["by_type"]
    assert {t: r["autolab"] for t, r in by_type.items()} == label_totals()
    assert rep["planner_coverage"]["summary"]["instructions"] == EXPECTED_TASKS
    assert RESULTS_MD.read_text(encoding="utf-8") == render_markdown(rep)


def test_committed_results_match_published_runs() -> None:
    runs = _runs_or_skip()
    fresh = score_records(load_published_runs(runs), criterion_labels())
    rep = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    assert fresh["overall"] == rep["published_runs"]["overall"]
    assert fresh["by_model"] == rep["published_runs"]["by_model"]
    assert fresh["by_discipline"] == rep["published_runs"]["by_discipline"]


def test_committed_planner_coverage_matches_checkout() -> None:
    root = _checkout_or_skip()
    from autolab.integrations.labatlas.planner import requires_observation

    labels = criterion_labels()
    reports = [
        plan_instruction(t.instruction, task_key=t.key, requires_observation=requires_observation(labels[t.key]))
        for t in la_checkout.load_tasks(root)
    ]
    rep = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    assert summarize_coverage(reports) == rep["planner_coverage"]["summary"]


# --------------------------------------------------------------------------------------------
# Planner adapter
# --------------------------------------------------------------------------------------------


def test_numbered_steps_stop_at_first_section_heading() -> None:
    steps = numbered_steps(FAKE_INSTRUCTION)
    assert [n for n, _ in steps] == [1, 2, 3]
    assert steps[1][1].startswith("Pick up the brass weight")


def test_plan_instruction_reports_recognized_unparsed_and_observation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "set-but-must-not-be-used")
    rep = plan_instruction(FAKE_INSTRUCTION, task_key="fixture", requires_observation=True)
    status = [s.status for s in rep.steps]
    assert status[0] == "recognized" and rep.steps[0].clauses[0].op == "xfer"
    assert status[1] == "unparsed" and rep.steps[1].clauses[0].op == "manualTacit"
    assert any(c.op == "observeUntil" and c.observation for c in rep.steps[2].clauses)
    cov = rep.coverage
    assert cov["instruction_steps"] == 3 and cov["steps_unparsed"] == 1
    assert cov["plan_has_observation_step"] and cov["requires_observation"]
    assert rep.dag is not None and rep.dag.backend == "hybrid-discourse-offline"
    assert rep.dag.nodes == rep.dag.recognized_nodes + rep.dag.defaulted_nodes
    assert sum(rep.quantities.values()) >= 1
    json.dumps(rep.to_dict())


def test_plan_instruction_without_numbered_steps() -> None:
    rep = plan_instruction("# Title\n\nNo steps here.\n", with_dag=True)
    assert rep.steps == () and rep.dag is None
    assert summarize_coverage([rep])["instruction_steps"] == 0


def test_plan_real_instruction() -> None:
    root = _checkout_or_skip()
    task = la_checkout.resolve_task(la_checkout.load_tasks(root), "027")
    rep = plan_instruction(task.instruction, task_key=task.key)
    assert rep.coverage["instruction_steps"] == len(task.criteria)


# --------------------------------------------------------------------------------------------
# Execution harness (dry run and prerequisite checks)
# --------------------------------------------------------------------------------------------


def _stage(root: Path, key: str) -> None:
    (root / "tasks" / key / "environment" / "sim" / "scene").mkdir(parents=True)
    (root / "tasks" / key / "solution").mkdir(parents=True)
    (root / "tasks" / key / "solution" / "actions.npz").write_bytes(b"")
    venv = root / ".tools" / "harbor-0.23.0" / "venv" / "bin"
    venv.mkdir(parents=True)
    for name in ("harbor", "labatlas"):
        (venv / name).write_text("#!/bin/sh\n", encoding="utf-8")
        (venv / name).chmod(0o755)


def _fake_runner(calls: list):
    def run(cmd):
        calls.append(list(cmd))
        joined = " ".join(cmd)
        if "nvidia-smi" in joined:
            return 0, "NVIDIA GeForce RTX 4090"
        if "cdi list" in joined:
            return 0, "INFO Found 1 CDI devices\nnvidia.com/gpu=0\nnvidia.com/gpu=all"
        if "images" in cmd and "--format" in cmd and "inspect" not in cmd:
            return 0, "labatlas-agent:codex-0.171.0\nubuntu:24.04"
        return 0, "ok"
    return run


GOOD_ENV = {"LABATLAS_GPU_DEVICE": "nvidia.com/gpu=0", "LABATLAS_ACCEPT_ISAAC_EULA": "Y"}


def test_prerequisites_all_missing_on_cpu_host() -> None:
    checks = check_prerequisites(None, which=lambda _: None, runner=lambda _: (127, ""), env={},
                                 machine="x86_64", system="Linux")
    by = {c.name: c for c in checks}
    assert by["docker"].status == "fail" and by["isaac_image"].status == "skip"
    assert by["nvidia_gpu"].status == "fail" and "RT cores" in by["nvidia_gpu"].detail
    assert by["LABATLAS_ACCEPT_ISAAC_EULA"].status == "fail"
    assert not ready(checks)


def test_prerequisites_ready_when_everything_present(tmp_path: Path) -> None:
    _stage(tmp_path, "003_lever_balance")
    calls: list = []
    checks = check_prerequisites(tmp_path, task_key="003_lever_balance", which=lambda n: f"/usr/bin/{n}",
                                 runner=_fake_runner(calls), env=GOOD_ENV, machine="x86_64", system="Linux")
    assert ready(checks), [c for c in checks if c.status not in ("ok", "warn")]
    assert any("labatlas-isaac:6.2.0" in c for call in calls for c in call)


def test_prerequisites_warn_on_gpu_without_confirmed_rt_cores(tmp_path: Path) -> None:
    def runner(cmd):
        return (0, "NVIDIA H100 80GB HBM3") if "nvidia-smi" in " ".join(cmd) else _fake_runner([])(cmd)

    checks = check_prerequisites(None, which=lambda n: f"/usr/bin/{n}", runner=runner, env=GOOD_ENV,
                                 machine="x86_64", system="Linux")
    assert {c.name: c.status for c in checks}["nvidia_gpu"] == "warn"


def test_build_run_command_variants() -> None:
    assert build_run_command("003") == ["labatlas", "run", "-t", "003", "-a", "oracle"]
    assert build_run_command("003", agent="codex", model="openai/x", reasoning_effort="high") == [
        "labatlas", "run", "-t", "003", "-m", "openai/x", "-r", "high"]
    assert build_run_command("003", agent="custom-agent", model="m", task_key="003_lever_balance") == [
        "labatlas", "run", "-p", "tasks/003_lever_balance", "-e", "docker", "-a", "custom-agent", "-m", "m"]
    with pytest.raises(ValueError):
        build_run_command("003", agent="codex", model="openai/x")
    with pytest.raises(ValueError):
        build_run_command("003", agent="codex")


def test_run_trial_dry_run_never_launches(tmp_path: Path) -> None:
    calls: list = []
    plan = run_trial(tmp_path, "003_lever_balance", "003", dry_run=True, which=lambda _: None,
                     runner=_fake_runner(calls), env={})
    assert plan["command"][-4:] == ["-t", "003", "-a", "oracle"]
    assert plan["executed"] is False and plan["ready"] is False
    assert not any("run" in c for c in calls)
    with pytest.raises(RuntimeError, match="prerequisites not met"):
        run_trial(tmp_path, "003_lever_balance", "003", dry_run=False, which=lambda _: None,
                  runner=_fake_runner([]), env={})


def test_collect_and_score_published_evidence(tmp_path: Path) -> None:
    ids = list(criterion_labels()["003_lever_balance"])
    checks = {i: {"passed": i != "observe_free_balance", "evidence": {"status": "passed" if i != "observe_free_balance" else "failed"}} for i in ids}
    pub = tmp_path / "output" / "harbor" / "003_lever_balance" / "expert" / "2026-01-01_00-00-00" / "published"
    pub.mkdir(parents=True)
    (pub / "scoring_evidence.json").write_text(json.dumps({"reward": 6 / 7, "scoring_checks": checks}), encoding="utf-8")
    found = find_published_evidence(tmp_path, "003_lever_balance")
    assert found is not None and found.name == "scoring_evidence.json"
    out = score_evidence_file(found, "003_lever_balance")
    score = out["score"]
    assert score["execution_success"] and score["observation_success"] is False
    assert score["gap_execution"] and not score["complete_success"]
    assert find_published_evidence(tmp_path, "004_maxwells_wheel") is None


def test_cli_dry_run_without_checkout(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.delenv("LABATLAS_ROOT", raising=False)
    assert cli_main(["run", "3", "--dry-run", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["command"][1:] == ["run", "-t", "003", "-a", "oracle"]
    assert out["executed"] is False
    assert cli_main(["list"]) == 2


# --------------------------------------------------------------------------------------------
# Auto-Lab's own evaluation
# --------------------------------------------------------------------------------------------


def test_score_step_outcomes() -> None:
    steps = [{"type": "transfer"}, {"type": "mix"}, {"type": "read"}]
    full = score_step_outcomes(steps, [True, True, True])
    assert full.complete_success and not full.gap
    gap = score_step_outcomes(steps, [True, True, None])
    assert gap.execution_success and gap.observation_success is False and gap.gap
    assert gap.observation_not_evaluated == 1
    no_obs = score_step_outcomes([{"op": "aspirate"}], [True])
    assert no_obs.observation_success is None and no_obs.complete_success
    with pytest.raises(ValueError):
        score_step_outcomes(steps, [True])


def test_autolab_own_evaluation_matches_committed_results() -> None:
    fresh = evaluate_committed_examples()
    rep = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    assert fresh == rep["autolab_own_evaluation"]
    tw = fresh["twins"]
    assert tw["clean"]["protocols"] == 24
    d = tw["single_step_deletions"]
    assert d["observation_step"]["gap"] == d["observation_step"]["variants"]
    assert d["operation_step"]["gap"] == 0
    assert fresh["rehearsal"]["protocols_with_observation_steps"] == 0

def _labatlas_run(root: Path, stamp: str, *, published: str = "direct", reward: float = 1.0) -> Path:
    run = root / "output" / "harbor" / "003_lever_balance" / "expert" / stamp
    (run / "harbor").mkdir(parents=True)
    ids = list(criterion_labels()["003_lever_balance"])
    checks = {i: {"passed": True, "evidence": {"status": "passed"}} for i in ids}
    if published == "direct":
        (run / "published").mkdir()
        (run / "published" / "scoring_evidence.json").write_text(
            json.dumps({"reward": reward, "scoring_checks": checks}), encoding="utf-8")
    elif published == "subdir":
        sub = run / "published" / "003_lever_balance__abc"
        sub.mkdir(parents=True)
        (sub / "scoring_evidence.json").write_text(
            json.dumps({"reward": reward, "scoring_checks": checks}), encoding="utf-8")
    verifier = run / "harbor" / "003_lever_balance__abc" / "verifier"
    verifier.mkdir(parents=True)
    (verifier / "scoring_evidence.json").write_text(json.dumps(checks), encoding="utf-8")
    (verifier / "reward.json").write_text(json.dumps({"reward": reward}), encoding="utf-8")
    return run


def test_locate_evidence_in_published_directory(tmp_path: Path) -> None:
    from autolab.integrations.labatlas.harness import find_trial_evidence, locate_trial_evidence

    run = _labatlas_run(tmp_path, "2026-01-01_00-00-00")
    found = locate_trial_evidence(run)
    assert found is not None
    assert found.source == "published"
    assert found.path == run / "published" / "scoring_evidence.json"
    assert found.reward == 1.0
    assert find_trial_evidence(tmp_path, "003_lever_balance") == found


def test_locate_evidence_in_published_trial_subdirectory(tmp_path: Path) -> None:
    from autolab.integrations.labatlas.harness import locate_trial_evidence

    run = _labatlas_run(tmp_path, "2026-01-01_00-00-00", published="subdir")
    found = locate_trial_evidence(run)
    assert found is not None and found.source == "published_subdir" and found.reward == 1.0
    assert find_published_evidence(tmp_path, "003_lever_balance") == found.path


def test_locate_evidence_falls_back_to_harbor_verifier(tmp_path: Path) -> None:
    from autolab.integrations.labatlas.harness import find_trial_evidence, locate_trial_evidence

    run = _labatlas_run(tmp_path, "2026-01-01_00-00-00", published="none")
    found = locate_trial_evidence(run)
    assert found is not None and found.source == "harbor_verifier" and found.reward == 1.0
    assert find_published_evidence(tmp_path, "003_lever_balance") is None
    scored = score_evidence_file(found.path, "003_lever_balance")
    assert scored["score"]["complete_success"]
    assert find_trial_evidence(tmp_path, "003_lever_balance", include_verifier=False) is None


def test_newer_run_without_evidence_does_not_hide_older_published_run(tmp_path: Path) -> None:
    old = _labatlas_run(tmp_path, "2026-01-01_00-00-00")
    failed = _labatlas_run(tmp_path, "2026-01-02_00-00-00", published="none")
    os.utime(old, (1_000_000, 1_000_000))
    os.utime(failed, (2_000_000, 2_000_000))
    found = find_published_evidence(tmp_path, "003_lever_balance")
    assert found == old / "published" / "scoring_evidence.json"


def test_older_run_with_config_json_does_not_hide_newer_run_without_config_json(tmp_path: Path) -> None:
    from autolab.integrations.labatlas.harness import find_trial_evidence

    old = _labatlas_run(tmp_path, "2026-01-01_00-00-00", reward=0.5)
    (old / "config.json").write_text("{}", encoding="utf-8")
    new = _labatlas_run(tmp_path, "2026-01-02_00-00-00", reward=1.0)
    os.utime(old / "published" / "scoring_evidence.json", (1_000_000, 1_000_000))
    os.utime(old, (1_000_000, 1_000_000))
    os.utime(new / "published" / "scoring_evidence.json", (2_000_000, 2_000_000))
    os.utime(new, (2_000_000, 2_000_000))

    found = find_trial_evidence(tmp_path, "003_lever_balance")
    assert found is not None
    assert found.path == new / "published" / "scoring_evidence.json"
    assert found.reward == 1.0
    assert find_published_evidence(tmp_path, "003_lever_balance") == new / "published" / "scoring_evidence.json"


def test_newer_than_uses_evidence_mtime_when_parent_run_dir_is_older(tmp_path: Path) -> None:
    from autolab.integrations.labatlas.harness import find_trial_evidence

    old = _labatlas_run(tmp_path, "2026-01-01_00-00-00", reward=0.5)
    os.utime(old / "published" / "scoring_evidence.json", (1_000_000, 1_000_000))
    os.utime(old, (1_200_000, 1_200_000))

    # Simulate a run whose parent directory predates `started`, while evidence is written later.
    current = _labatlas_run(tmp_path, "2026-01-02_00-00-00", reward=1.0)
    ev = current / "published" / "scoring_evidence.json"
    os.utime(ev, (2_000_000, 2_000_000))
    os.utime(current, (1_000_000, 1_000_000))

    found = find_trial_evidence(tmp_path, "003_lever_balance", newer_than=1_500_000)
    assert found is not None
    assert found.path == ev
    assert found.reward == 1.0
    # Without `newer_than`, the newer evidence file still beats an older run with a newer dir mtime.
    latest = find_trial_evidence(tmp_path, "003_lever_balance")
    assert latest is not None and latest.path == ev

    # Verify the same behavior for the Harbor verifier fallback layout.
    verifier_only = _labatlas_run(tmp_path, "2026-01-03_00-00-00", published="none", reward=0.75)
    ver_ev = verifier_only / "harbor" / "003_lever_balance__abc" / "verifier" / "scoring_evidence.json"
    os.utime(ver_ev, (3_000_000, 3_000_000))
    os.utime(verifier_only, (1_000_000, 1_000_000))

    found_ver = find_trial_evidence(tmp_path, "003_lever_balance", newer_than=2_500_000)
    assert found_ver is not None
    assert found_ver.source == "harbor_verifier"
    assert found_ver.path == ver_ev
    assert found_ver.reward == 0.75
    assert find_trial_evidence(tmp_path, "003_lever_balance", newer_than=3_500_000) is None


def test_locate_trial_evidence_sorts_multiple_trial_dirs_by_mtime_desc(tmp_path: Path) -> None:
    from autolab.integrations.labatlas.harness import locate_trial_evidence

    run = _labatlas_run(tmp_path, "2026-01-01_00-00-00", published="none", reward=0.25)
    ids = list(criterion_labels()["003_lever_balance"])
    checks = {i: {"passed": True, "evidence": {"status": "passed"}} for i in ids}

    # Multiple Harbor verifier trial directories: newer mtime wins even if lexicographically later.
    ver_old = run / "harbor" / "003_lever_balance__abc" / "verifier" / "scoring_evidence.json"
    ver_new_dir = run / "harbor" / "003_lever_balance__zzz" / "verifier"
    ver_new_dir.mkdir(parents=True)
    ver_new = ver_new_dir / "scoring_evidence.json"
    ver_new.write_text(json.dumps(checks), encoding="utf-8")
    (ver_new_dir / "reward.json").write_text(json.dumps({"reward": 1.0}), encoding="utf-8")
    os.utime(ver_old, (1_000_000, 1_000_000))
    os.utime(ver_new, (2_000_000, 2_000_000))

    found_ver = locate_trial_evidence(run)
    assert found_ver is not None and found_ver.source == "harbor_verifier"
    assert found_ver.path == ver_new and found_ver.reward == 1.0

    # Equal mtime breaks ties deterministically by path.
    os.utime(ver_old, (2_000_000, 2_000_000))
    found_ver_tie = locate_trial_evidence(run)
    assert found_ver_tie is not None and found_ver_tie.path == ver_old

    # Multiple published_subdir trial directories: newer mtime wins, tie-broken by path.
    pub_a = run / "published" / "003_lever_balance__aaa"
    pub_z = run / "published" / "003_lever_balance__zzz"
    pub_a.mkdir(parents=True)
    pub_z.mkdir(parents=True)
    ev_a = pub_a / "scoring_evidence.json"
    ev_z = pub_z / "scoring_evidence.json"
    ev_a.write_text(json.dumps({"reward": 0.5, "scoring_checks": checks}), encoding="utf-8")
    ev_z.write_text(json.dumps({"reward": 1.0, "scoring_checks": checks}), encoding="utf-8")
    os.utime(ev_a, (1_000_000, 1_000_000))
    os.utime(ev_z, (2_000_000, 2_000_000))

    found_pub = locate_trial_evidence(run)
    assert found_pub is not None and found_pub.source == "published_subdir"
    assert found_pub.path == ev_z and found_pub.reward == 1.0

    os.utime(ev_a, (2_000_000, 2_000_000))
    found_pub_tie = locate_trial_evidence(run)
    assert found_pub_tie is not None and found_pub_tie.path == ev_a


# --------------------------------------------------------------------------------------------
# Issue #47: NVIDIA driver version, CDI Vulkan mounts, and container vkCreateInstance probe
# --------------------------------------------------------------------------------------------


def test_vulkan_probe_script_is_valid_python() -> None:
    from autolab.integrations.labatlas.harness import VULKAN_CONTAINER_PROBE_SCRIPT

    compile(VULKAN_CONTAINER_PROBE_SCRIPT, "<vulkan_probe>", "exec")


def test_prerequisites_driver_580_warns_and_fails_when_cdi_lacks_vulkan_libs(tmp_path: Path) -> None:
    _stage(tmp_path, "003_lever_balance")
    cdi_spec = tmp_path / "nvidia.yaml"
    cdi_spec.write_text(
        "cdiVersion: 0.5.0\nkind: nvidia.com/gpu\ncontainerEdits:\n  mounts:\n    - hostPath: /usr/lib/x86_64-linux-gnu/libcuda.so.580.105.08\n",
        encoding="utf-8",
    )

    def runner(cmd):
        joined = " ".join(cmd)
        if "--query-gpu=driver_version" in joined:
            return 0, "580.105.08"
        if "--query-gpu=name" in joined:
            return 0, "NVIDIA RTX A6000"
        return _fake_runner([])(cmd)

    checks = check_prerequisites(
        tmp_path,
        task_key="003_lever_balance",
        which=lambda n: f"/usr/bin/{n}",
        runner=runner,
        env=GOOD_ENV,
        machine="x86_64",
        system="Linux",
        cdi_paths=(cdi_spec,),
    )
    by = {c.name: c for c in checks}
    assert by["nvidia_driver"].status == "warn"
    assert "580.105.08" in by["nvidia_driver"].detail
    assert "libnvidia-gl-580-server" in by["nvidia_driver"].detail
    assert by["nvidia_vulkan_cdi"].status == "fail"
    assert "nvidia_icd.json" in by["nvidia_vulkan_cdi"].detail
    assert "libnvidia-gl-580-server" in by["nvidia_vulkan_cdi"].detail
    assert "nvidia-ctk cdi generate" in by["nvidia_vulkan_cdi"].detail
    assert not ready(checks)


def test_prerequisites_driver_580_ready_when_cdi_mounts_vulkan_and_gl(tmp_path: Path) -> None:
    _stage(tmp_path, "003_lever_balance")
    cdi_spec = tmp_path / "nvidia.yaml"
    cdi_spec.write_text(
        "cdiVersion: 0.5.0\nkind: nvidia.com/gpu\ncontainerEdits:\n  mounts:\n"
        "    - hostPath: /usr/share/vulkan/icd.d/nvidia_icd.json\n"
        "    - hostPath: /usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.580.105.08\n",
        encoding="utf-8",
    )

    def runner(cmd):
        joined = " ".join(cmd)
        if "--query-gpu=driver_version" in joined:
            return 0, "580.105.08"
        if "--query-gpu=name" in joined:
            return 0, "NVIDIA RTX A6000"
        return _fake_runner([])(cmd)

    checks = check_prerequisites(
        tmp_path,
        task_key="003_lever_balance",
        which=lambda n: f"/usr/bin/{n}",
        runner=runner,
        env=GOOD_ENV,
        machine="x86_64",
        system="Linux",
        cdi_paths=(cdi_spec,),
    )
    by = {c.name: c for c in checks}
    assert by["nvidia_driver"].status == "warn"
    assert by["nvidia_vulkan_cdi"].status == "ok"
    assert ready(checks)


def test_prerequisites_driver_595_is_ok(tmp_path: Path) -> None:
    _stage(tmp_path, "003_lever_balance")

    def runner(cmd):
        joined = " ".join(cmd)
        if "--query-gpu=driver_version" in joined:
            return 0, "595.58.03"
        if "--query-gpu=name" in joined:
            return 0, "NVIDIA RTX A6000"
        return _fake_runner([])(cmd)

    checks = check_prerequisites(
        tmp_path,
        task_key="003_lever_balance",
        which=lambda n: f"/usr/bin/{n}",
        runner=runner,
        env=GOOD_ENV,
        machine="x86_64",
        system="Linux",
        cdi_paths=(),
    )
    by = {c.name: c for c in checks}
    assert by["nvidia_driver"].status == "ok"
    assert ready(checks)


def test_prerequisites_container_vulkan_probe_fail_and_pass(tmp_path: Path) -> None:
    _stage(tmp_path, "003_lever_balance")
    calls: list[list[str]] = []

    def make_runner(probe_rc: int, probe_out: str):
        def runner(cmd):
            calls.append(list(cmd))
            joined = " ".join(cmd)
            if "--query-gpu=driver_version" in joined:
                return 0, "580.105.08"
            if "--query-gpu=name" in joined:
                return 0, "NVIDIA RTX A6000"
            if "run" in cmd and "--device" in cmd:
                return probe_rc, probe_out
            return _fake_runner([])(cmd)

        return runner

    failed_checks = check_prerequisites(
        tmp_path,
        task_key="003_lever_balance",
        which=lambda n: f"/usr/bin/{n}",
        runner=make_runner(1, "FAIL vkCreateInstance VkResult=-9 (ERROR_INCOMPATIBLE_DRIVER)"),
        env=GOOD_ENV,
        machine="x86_64",
        system="Linux",
        probe_vulkan=True,
        cdi_paths=(),
    )
    by_fail = {c.name: c for c in failed_checks}
    assert by_fail["container_vulkan"].status == "fail"
    assert "ERROR_INCOMPATIBLE_DRIVER" in by_fail["container_vulkan"].detail
    assert "libnvidia-gl-580-server" in by_fail["container_vulkan"].detail
    assert not ready(failed_checks)
    assert any("run" in c and "--device" in c and "nvidia.com/gpu=0" in c for c in calls)

    ok_checks = check_prerequisites(
        tmp_path,
        task_key="003_lever_balance",
        which=lambda n: f"/usr/bin/{n}",
        runner=make_runner(0, "OK Vulkan 1.1 vkCreateInstance succeeded"),
        env=GOOD_ENV,
        machine="x86_64",
        system="Linux",
        probe_vulkan=True,
        cdi_paths=(),
    )
    by_ok = {c.name: c for c in ok_checks}
    assert by_ok["container_vulkan"].status == "ok"
    assert ready(ok_checks)


def test_cli_dry_run_accepts_probe_vulkan_flag(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("LABATLAS_ROOT", raising=False)
    assert cli_main(["run", "003", "--dry-run", "--probe-vulkan", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    names = [c["name"] for c in out["prerequisites"]]
    assert "container_vulkan" in names
    assert out["executed"] is False


# --------------------------------------------------------------------------------------------
# Issue #48: Phase-timing profiler and concurrent/Nsight replay planner
# --------------------------------------------------------------------------------------------


def test_profile_committed_a2_results_dir_exact_phase_breakdown() -> None:
    from autolab.integrations.labatlas.profiling import analyze_results_dir, format_profile_summary

    a2_dir = REPO_ROOT / "results" / "labatlas_a6000_a2"
    rep = analyze_results_dir(a2_dir)
    assert rep["tasks_analyzed"] == 44
    assert rep["tasks_with_wall_time"] == 44
    totals = rep["totals"]
    assert totals["wall_s"] == pytest.approx(76582.0, abs=0.5)
    assert totals["setup_teardown_overhead_s"] + totals["sim_non_render_s"] + totals["render_s"] == pytest.approx(
        totals["wall_s"], abs=2.0
    )
    assert rep["wall_shares"]["render_frac"] < 0.01
    assert rep["wall_shares"]["setup_teardown_overhead_frac"] > 0.30
    assert rep["wall_shares"]["sim_non_render_frac"] > 0.60
    assert sorted(rep["tasks_with_render_time"]) == ["014", "021"]
    assert "013" in rep["zero_step_anomaly_tasks"]
    assert len(rep["sub_1_0_tasks"]) == 8
    assert rep["concurrency_profile"]["concurrency"] == 3
    assert rep["concurrency_profile"]["wall_speedup_vs_sequential"] == pytest.approx(2.84, abs=0.05)

    text = format_profile_summary(rep)
    assert "44 task(s)" in text
    assert "013" in text


def test_profile_single_evidence_and_cli_subcommand(capsys: pytest.CaptureFixture[str]) -> None:
    from autolab.integrations.labatlas.profiling import analyze_trial_evidence

    sample = {
        "reward": 1.0,
        "trial": {
            "task_id": "003",
            "trial_name": "003_lever_balance__test",
            "simulator_usage": {
                "physics_steps": 24000,
                "action_rows": 24000,
                "images": 0,
                "elapsed_s": 1200.0,
                "render_seconds": 0.0,
                "measured_render_seconds": 0.0,
            },
        },
        "artifacts": {"trajectory": {"physics_hz": 240}},
    }
    b = analyze_trial_evidence(sample, task="003", wall_s=1800.0)
    assert b.setup_teardown_overhead_s == 600.0
    assert b.sim_non_render_s == 1200.0
    assert b.effective_physics_hz == 20.0
    assert b.zero_step_anomaly is False

    a2_dir = REPO_ROOT / "results" / "labatlas_a6000_a2"
    assert cli_main(["profile", "--results-dir", str(a2_dir), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["tasks_analyzed"] == 44
    assert out["totals"]["images"] == 1


def test_build_concurrent_replay_plan_and_nsys_mode(tmp_path: Path) -> None:
    from autolab.integrations.labatlas.harness import build_concurrent_replay_plan

    seq_plan = build_concurrent_replay_plan(["13", "21", "19"], concurrency=1, record_video=False)
    assert seq_plan["task_ids"] == ["013", "021", "019"]
    assert seq_plan["concurrency"] == 1
    assert seq_plan["env"]["LABATLAS_RECORD_VIDEO"] == "0"
    assert seq_plan["commands"][0] == ["labatlas", "run", "-t", "013", "-a", "oracle"]

    nsys_plan = build_concurrent_replay_plan(
        ["003"],
        concurrency=1,
        profile_nsys=True,
        sitecustomize_dir=tmp_path,
        nsys_output_prefix="a2_task",
    )
    assert nsys_plan["env"]["PYTHONPATH"] == str(tmp_path)
    assert nsys_plan["commands"][0][:5] == ["nsys", "profile", "--trace=cuda,nvtx,osrt", "-o", "a2_task_003"]
    with pytest.raises(ValueError):
        build_concurrent_replay_plan([], concurrency=1)
    with pytest.raises(ValueError):
        build_concurrent_replay_plan(["003"], concurrency=0)

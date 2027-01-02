"""Command line for the LabAtlas integration.

    python -m autolab.integrations.labatlas list
    python -m autolab.integrations.labatlas plan 003 [--json]
    python -m autolab.integrations.labatlas plan --all
    python -m autolab.integrations.labatlas classify
    python -m autolab.integrations.labatlas score --runs /path/to/labatlas_runs
    python -m autolab.integrations.labatlas score --evidence scoring_evidence.json --task 003
    python -m autolab.integrations.labatlas run 003 --dry-run
    python -m autolab.integrations.labatlas autolab-eval
    python -m autolab.integrations.labatlas report --runs /path/to/labatlas_runs

The checkout comes from ``--labatlas-root`` or ``$LABATLAS_ROOT``; published runs from ``--runs``
or ``$LABATLAS_RUNS``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Sequence


def _checkout(args: argparse.Namespace, *, required: bool = True):
    from autolab.integrations.labatlas.checkout import LabAtlasCheckoutError, locate_checkout, verify_pin

    try:
        root = locate_checkout(args.labatlas_root)
    except LabAtlasCheckoutError:
        if required:
            raise
        return None, None
    return root, verify_pin(root, allow_unpinned=args.allow_unpinned)


def _tasks(args: argparse.Namespace):
    from autolab.integrations.labatlas.checkout import load_tasks

    root, pin = _checkout(args)
    return root, pin, load_tasks(root)


def _print(obj: Any) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=True))


def _cmd_list(args: argparse.Namespace) -> int:
    _, pin, tasks = _tasks(args)
    if args.json:
        _print({"pin": pin, "tasks": [
            {"key": t.key, "id": t.id, "name": t.name, "discipline": t.discipline,
             "criteria": [{"id": c.id, "description": c.description} for c in t.criteria]} for t in tasks
        ]})
        return 0
    for t in tasks:
        print(f"{t.id}  {t.discipline:38s} {len(t.criteria):2d} criteria  {t.name}")
    print(f"{len(tasks)} tasks, {sum(len(t.criteria) for t in tasks)} criteria (checkout {pin['commit']})")
    return 0


def _plan_reports(tasks, selected) -> list:
    from autolab.integrations.labatlas.classification import criterion_labels
    from autolab.integrations.labatlas.planner import plan_instruction, requires_observation

    labels = criterion_labels()
    return [
        plan_instruction(t.instruction, task_key=t.key,
                         requires_observation=requires_observation(labels[t.key]) if t.key in labels else None)
        for t in selected
    ]


def _cmd_plan(args: argparse.Namespace) -> int:
    from autolab.integrations.labatlas.checkout import resolve_task
    from autolab.integrations.labatlas.planner import summarize_coverage

    _, _, tasks = _tasks(args)
    if args.all:
        selected = tasks
    elif args.task:
        selected = [resolve_task(tasks, args.task)]
    else:
        print("plan: give a task id or --all", file=sys.stderr)
        return 2
    reports = _plan_reports(tasks, selected)
    if args.json:
        _print({"summary": summarize_coverage(reports), "plans": [r.to_dict() for r in reports]} if args.all
               else reports[0].to_dict())
        return 0
    for rep in reports:
        cov = rep.coverage
        print(f"[{rep.task_key}] steps {cov['instruction_steps']}: recognized {cov['steps_recognized']}, "
              f"partial {cov['steps_partial']}, unparsed {cov['steps_unparsed']}; "
              f"plan observation step: {cov['plan_has_observation_step']}; "
              f"criteria require observation: {cov['requires_observation']}")
        if not args.all:
            for step in rep.steps:
                ops = ", ".join(f"{c.op}{'(' + c.detail + ')' if c.detail else ''}" for c in step.clauses)
                print(f"  {step.index:2d}. [{step.status}] {ops}")
            if rep.dag:
                print(f"  DAG ({rep.dag.backend}): passed={rep.dag.passed} nodes={rep.dag.nodes} ops={rep.dag.op_counts}")
    if args.all:
        _print(summarize_coverage(reports))
    return 0


def _classification_report(args: argparse.Namespace) -> dict[str, Any]:
    from autolab.integrations.labatlas.classification import check_against_tasks, compare_with_paper, load_classification

    doc = load_classification()
    report: dict[str, Any] = {"status": doc["status"], "comparison_with_paper": compare_with_paper()}
    root, _ = _checkout(args, required=False)
    if root is not None:
        from autolab.integrations.labatlas.checkout import load_tasks

        problems = check_against_tasks({t.key: t.criterion_ids for t in load_tasks(root)})
        report["checkout_match"] = {"problems": problems, "complete": not problems}
    return report


def _cmd_classify(args: argparse.Namespace) -> int:
    report = _classification_report(args)
    _print(report)
    return 0 if report.get("checkout_match", {}).get("complete", True) else 1


def _runs_dir(args: argparse.Namespace) -> Path:
    from autolab.integrations.labatlas.pin import ENV_RUNS

    raw = args.runs or os.environ.get(ENV_RUNS, "")
    if not raw:
        raise SystemExit(f"Give --runs or set {ENV_RUNS} to the directory of published <task>/<model>/result.json files.")
    return Path(raw).expanduser()


def _score_published(runs: Path) -> dict[str, Any]:
    from autolab.integrations.labatlas.classification import criterion_labels
    from autolab.integrations.labatlas.scoring import load_published_runs, score_records

    return score_records(load_published_runs(runs), criterion_labels())


def _cmd_score(args: argparse.Namespace) -> int:
    if args.evidence:
        from autolab.integrations.labatlas.harness import score_evidence_file

        if not args.task:
            raise SystemExit("--evidence needs --task (directory name, e.g. 003_lever_balance)")
        _print(score_evidence_file(Path(args.evidence), args.task))
        return 0
    result = _score_published(_runs_dir(args))
    if not args.trials:
        result.pop("trials")
    _print(result)
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    from autolab.integrations.labatlas.checkout import LabAtlasCheckoutError, load_tasks, resolve_task
    from autolab.integrations.labatlas.harness import run_trial

    root, pin = _checkout(args, required=not args.dry_run)
    if root is not None:
        task = resolve_task(load_tasks(root), args.task)
        key, tid = task.key, task.id
    else:
        from autolab.integrations.labatlas.classification import criterion_labels

        matches = [k for k in criterion_labels() if k.split("_", 1)[0] == args.task.zfill(3) or k == args.task]
        if not matches:
            raise LabAtlasCheckoutError(f"No LabAtlas task matches {args.task!r}.")
        key, tid = matches[0], matches[0].split("_", 1)[0]
    plan = run_trial(
        root,
        key,
        tid,
        agent=args.agent,
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        dry_run=args.dry_run,
        probe_vulkan=True if getattr(args, "probe_vulkan", False) else None,
    )
    plan["pin"] = pin
    if args.json:
        _print(plan)
    else:
        print("command: " + " ".join(plan["command"]))
        print(f"cwd: {plan['cwd']}")
        for c in plan["prerequisites"]:
            print(f"  [{c['status']:4s}] {c['name']}: {c['detail']}")
        print(f"ready: {plan['ready']}  executed: {plan['executed']}")
        if plan.get("evidence"):
            _print(plan["evidence"])
    return 0 if (args.dry_run or plan.get("returncode") == 0) else 1


def _cmd_autolab_eval(args: argparse.Namespace) -> int:
    from autolab.integrations.labatlas.autolab_eval import evaluate_committed_examples

    _print(evaluate_committed_examples())
    return 0


def _cmd_profile(args: argparse.Namespace) -> int:
    from autolab.integrations.labatlas.profiling import (
        analyze_results_dir,
        analyze_trial_evidence,
        format_profile_summary,
        summarize_phase_breakdowns,
    )

    if args.evidence:
        ev_path = Path(args.evidence)
        doc = json.loads(ev_path.read_text(encoding="utf-8"))
        item = analyze_trial_evidence(doc, task=args.task or ev_path.parent.name, wall_s=args.wall_s)
        rep = summarize_phase_breakdowns([item])
    else:
        rep = analyze_results_dir(Path(args.results_dir))
    if args.json:
        _print(rep)
    else:
        print(format_profile_summary(rep))
    return 0


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    """Assemble the committed results document from the checkout, published runs and examples."""
    from autolab.integrations.labatlas.autolab_eval import evaluate_committed_examples
    from autolab.integrations.labatlas.pin import (
        LABATLAS_COMMIT,
        LABATLAS_DATASET_ID,
        LABATLAS_DATASET_REVISION,
        LABATLAS_TAG,
        PAPER_GAP,
    )
    from autolab.integrations.labatlas.planner import summarize_coverage

    _, _, tasks = _tasks(args)
    published = _score_published(_runs_dir(args))
    published.pop("trials")
    reports = _plan_reports(tasks, tasks)
    return {
        "schema": "autolab-labatlas-execution-evidence/v1",
        "labatlas": {"tag": LABATLAS_TAG, "commit": LABATLAS_COMMIT,
                     "dataset": LABATLAS_DATASET_ID, "dataset_revision": LABATLAS_DATASET_REVISION},
        "command": "python -m autolab.integrations.labatlas report --runs <labatlas_runs>",
        "classification": _classification_report(args),
        "published_runs": {**published, "paper_gap": PAPER_GAP},
        "planner_coverage": {
            "summary": summarize_coverage(reports),
            "per_task": {r.task_key: {k: v for k, v in r.coverage.items() if k != "protoir_op_counts"} for r in reports},
        },
        "autolab_own_evaluation": evaluate_committed_examples(),
    }


def _pct(rate: float | None) -> str:
    return "n/a" if rate is None else f"{100 * rate:.1f}%"


def render_markdown(rep: dict[str, Any]) -> str:
    cls = rep["classification"]["comparison_with_paper"]
    pub = rep["published_runs"]
    ov = pub["overall"]
    cov = rep["planner_coverage"]["summary"]
    own = rep["autolab_own_evaluation"]
    lines = [
        "# LabAtlas execution-vs-evidence results",
        "",
        f"Generated by `{rep['command']}` against LabAtlas {rep['labatlas']['tag']} "
        f"(`{rep['labatlas']['commit']}`) and the published trials in `{rep['labatlas']['dataset']}` "
        f"revision `{rep['labatlas']['dataset_revision']}`. See `docs/LABATLAS_INTEGRATION.md`.",
        "",
        "**Caveat:** the evidence-type labels are a classification made in this repository "
        "(`autolab/integrations/labatlas/data/criterion_classification.json`), not the official LabAtlas labels, "
        "which are unpublished. Every number below depends on that classification.",
        "",
        "## Classification totals vs the paper",
        "",
        "| Evidence type | This repository | Paper | Difference |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for t, row in cls["by_type"].items():
        lines.append(f"| {t} | {row['autolab']} | {row['paper']} | {row['difference']:+d} |")
    obs = cls["observation_total"]
    lines += [
        f"| observation (process response + quantitative readout) | {obs['autolab']} | {obs['paper']} | {obs['difference']:+d} |",
        "",
        f"The totals do not match the paper. From the totals alone, at most {cls['max_possible_agreement']} of 353 "
        "criteria can carry the same label as the official classification.",
        "",
        "## Published trials (9 systems x 45 tasks = 405 trials)",
        "",
        "| System | Complete success | Execution success (H+C) | Execution success (H+C+SP) | Evidence success | Gap (H+C) | Gap (H+C+SP) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def row(name: str, a: dict[str, Any]) -> str:
        g = a["gap"]
        return (
            f"| {name} | {a['complete_success']['count']}/{a['trials']} ({_pct(a['complete_success']['rate'])}) "
            f"| {a['handling_control_success']['count']}/{a['trials']} ({_pct(a['handling_control_success']['rate'])}) "
            f"| {a['execution_success']['count']}/{a['trials']} ({_pct(a['execution_success']['rate'])}) "
            f"| {a['observation_success']['count']}/{a['observation_success']['trials_with_observation_criteria']} "
            f"({_pct(a['observation_success']['rate'])}) "
            f"| {g['handling_control']['missing_observation']}/{g['handling_control']['met']} ({_pct(g['handling_control']['rate'])}) "
            f"| {g['handling_control_sample_processing']['missing_observation']}/{g['handling_control_sample_processing']['met']} "
            f"({_pct(g['handling_control_sample_processing']['rate'])}) |"
        )

    for model, agg in pub["by_model"].items():
        lines.append(row(model, agg))
    lines.append(row("**All systems**", ov))
    pg = pub["paper_gap"]
    g = ov["gap"]
    lines += [
        "",
        "H = object handling, C = apparatus control, SP = sample processing. Evidence success is over trials of tasks "
        "with at least one observation criterion. Gap = trials that met every execution criterion of the stated kind but "
        "missed at least one observation criterion, among trials on protocols with both execution and observation criteria.",
        "",
        "| Gap definition | This repository | Paper |",
        "| :--- | ---: | ---: |",
        f"| Protocols with both execution and observation criteria | {g['scope_protocols']} | {pg['protocols_with_operation_and_observation']} |",
        f"| Met all handling + control, missing an observation | {g['handling_control']['missing_observation']}/{g['handling_control']['met']} "
        f"({_pct(g['handling_control']['rate'])}) | {pg['handling_control']['missing_observation']}/{pg['handling_control']['met']} "
        f"({_pct(pg['handling_control']['rate'])}) |",
        f"| Also met all sample processing, missing an observation | {g['handling_control_sample_processing']['missing_observation']}/"
        f"{g['handling_control_sample_processing']['met']} ({_pct(g['handling_control_sample_processing']['rate'])}) | "
        f"{pg['handling_control_sample_processing']['missing_observation']}/{pg['handling_control_sample_processing']['met']} "
        f"({_pct(pg['handling_control_sample_processing']['rate'])}) |",
        f"| Handling + control variant excluding protocols with no H/C criteria | "
        f"{g['handling_control_nonvacuous']['missing_observation']}/{g['handling_control_nonvacuous']['met']} "
        f"({_pct(g['handling_control_nonvacuous']['rate'])}) | not reported |",
        "",
        "Criterion pass fractions over all 405 trials:",
        "",
        "| Group | Met / total | Fraction |",
        "| :--- | ---: | ---: |",
    ]
    cf = ov["criteria_fraction"]
    for name, val in list(cf["by_type"].items()) + [("execution", cf["execution"]), ("observation", cf["observation"]), ("all", cf["all"])]:
        lines.append(f"| {name} | {val['met']}/{val['total']} | {_pct(val['fraction'])} |")
    lines += [
        "",
        "### By discipline (all systems)",
        "",
        "| Discipline | Complete success | Execution success (H+C+SP) | Evidence success | Gap (H+C+SP) |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for disc, a in pub["by_discipline"].items():
        gg = a["gap"]["handling_control_sample_processing"]
        lines.append(
            f"| {disc} | {a['complete_success']['count']}/{a['trials']} | {a['execution_success']['count']}/{a['trials']} "
            f"| {a['observation_success']['count']}/{a['observation_success']['trials_with_observation_criteria']} "
            f"| {gg['missing_observation']}/{gg['met']} |"
        )
    cons = pub["reported_success_consistency"]
    lines += [
        "",
        f"Complete success recomputed from per-criterion outcomes agrees with the published `succeeded` flag "
        f"in {cons['consistent']}/{cons['checked']} trials.",
        "",
        "## Auto-Lab planner coverage on the 45 instructions",
        "",
        "Deterministic offline parsers only (ProtoIR v1 NL compiler per numbered step; ProtocolDAG with the offline "
        "hybrid backend). Nothing is executed; Auto-Lab has no Isaac Sim robot controller.",
        "",
        "| Measure | Value |",
        "| :--- | ---: |",
        f"| Numbered instruction steps | {cov['instruction_steps']} |",
        f"| Steps fully recognized (every clause a known ProtoIR op) | {cov['steps_recognized']} |",
        f"| Steps partially recognized | {cov['steps_partial']} |",
        f"| Steps left unparsed (every clause `manualTacit`) | {cov['steps_unparsed']} |",
        f"| Clauses recognized / total | {cov['clauses_recognized']}/{cov['clauses']} |",
        f"| Instruction steps with an observation cue (observe, record, read, measure, ...) | {cov['instruction_steps_with_observation_cue']} |",
        f"| Tasks whose criteria require observation (repository classification) | {cov['tasks_requiring_observation']} |",
        f"| ...of which the plan has an explicit observation/measurement step | {cov['tasks_requiring_observation_with_plan_observation_step']} |",
        f"| DAG parses that verified | {cov['dag']['passed']}/{cov['instructions']} |",
        f"| DAG nodes with a recognized op / defaulted to incubate | {cov['dag']['recognized_nodes']} / {cov['dag']['defaulted_nodes']} |",
        f"| DAG measure nodes | {cov['dag']['observation_nodes']} |",
        "",
        f"ProtoIR v1 op counts: `{json.dumps(cov['protoir_op_counts'])}`. DAG op counts: `{json.dumps(cov['dag']['op_counts'])}`.",
        "",
        "## Auto-Lab's own evaluation split into execution and evidence",
        "",
    ]
    tw = own["twins"]
    d = tw["single_step_deletions"]
    lines += [
        f"`{tw['source']}` with `{tw['evaluator']}`: {tw['clean']['protocols']} clean protocols, "
        f"{tw['clean']['execution_success']} with execution success and {tw['clean']['observation_success']} with evidence "
        f"success; the verifier flags {tw['clean']['verifier_flagged']} of them.",
        "",
        "| Single-step deletion | Variants | Ground-truth gap (execution met, evidence missing) | Flagged by verifier |",
        "| :--- | ---: | ---: | ---: |",
        f"| `read` step deleted | {d['observation_step']['variants']} | {d['observation_step']['gap']} | "
        f"{d['observation_step']['verifier_flagged']} ({_pct(d['observation_step']['verifier_detection_rate'])}) |",
        f"| operation step deleted | {d['operation_step']['variants']} | {d['operation_step']['gap']} | "
        f"{d['operation_step']['verifier_flagged']} ({_pct(d['operation_step']['verifier_detection_rate'])}) |",
        "",
        "Unflagged observation deletions: "
        + (", ".join(f"`{m['protocol']}` step {m['deleted_step']}" for m in tw["observation_deletions_not_flagged"]) or "none")
        + ".",
        "",
    ]
    rh = own["rehearsal"]
    lines += [
        f"`{rh['source']}` with `{rh['evaluator']}`: {rh['protocols']} protocols, {rh['approved']} approved, "
        f"{rh['execution_success']} with execution success, {rh['protocols_with_observation_steps']} containing any "
        "observation step. The deck-state rehearsal records no observation evidence: these examples have no "
        "`read`/`measure` step, and `autolab.rehearsal.adapters.from_twinstep` drops `read` steps.",
        "",
    ]
    return "\n".join(lines)


def _cmd_report(args: argparse.Namespace) -> int:
    rep = build_report(args)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "labatlas_execution_evidence.json").write_text(json.dumps(rep, indent=1, ensure_ascii=True) + "\n", encoding="utf-8")
    (out / "labatlas_execution_evidence.md").write_text(render_markdown(rep), encoding="utf-8")
    print(f"wrote {out / 'labatlas_execution_evidence.json'} and {out / 'labatlas_execution_evidence.md'}")
    return 0


def _cmd_policy_command(args: argparse.Namespace) -> int:
    from autolab.integrations.labatlas.checkout import LabAtlasCheckoutError
    from autolab.integrations.labatlas.policy import build_policy_command

    root, pin = _checkout(args, required=False)
    if root is not None:
        from autolab.integrations.labatlas.checkout import load_tasks, resolve_task

        keys = [t.key for t in load_tasks(root)]
        if args.task != "all":
            keys = [resolve_task(load_tasks(root), args.task).key]
    else:
        from autolab.integrations.labatlas.classification import criterion_labels

        keys = sorted(criterion_labels())
        if args.task != "all":
            matches = [k for k in keys if k.split("_", 1)[0] == args.task.zfill(3) or k == args.task]
            if not matches:
                raise LabAtlasCheckoutError(f"No LabAtlas task matches {args.task!r}.")
            keys = matches
    plans = []
    for key in keys:
        plan = build_policy_command(key, model=args.model, base_url=args.base_url, vision=args.vision,
                                    max_calls=args.max_calls)
        plan["task"] = key
        plan["task_id"] = key.split("_", 1)[0]
        plans.append(plan)
    repo = Path(__file__).resolve().parents[3]
    out = {"agent": plans[0]["command"][plans[0]["command"].index("-a") + 1], "pin": pin, "plans": plans,
           "shell": ["PYTHONPATH=" + str(repo) + " " + " ".join(f"{k}={v}" for k, v in p["env"].items()) + " "
                     + " ".join(p["command"]) for p in plans]}
    if args.json:
        _print(out)
    else:
        for line in out["shell"]:
            print(line)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m autolab.integrations.labatlas", description=__doc__.split("\n\n")[0])
    parser.add_argument("--labatlas-root", help="LabAtlas checkout (default: $LABATLAS_ROOT)")
    parser.add_argument("--allow-unpinned", action="store_true", help="Accept a checkout at another commit")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("list", help="List the 45 tasks and their criteria counts")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_list)

    p = sub.add_parser("plan", help="Run Auto-Lab's offline parsers on instructions and report coverage")
    p.add_argument("task", nargs="?", help="Task id (003), directory name or display name")
    p.add_argument("--all", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_plan)

    p = sub.add_parser("classify", help="Check the criterion classification against the paper and the checkout")
    p.set_defaults(func=_cmd_classify)

    p = sub.add_parser("score", help="Execution-vs-evidence scoring of published runs or one evidence file")
    p.add_argument("--runs", help="Directory of <task>/<model>/result.json (default: $LABATLAS_RUNS)")
    p.add_argument("--evidence", help="A scoring_evidence.json from a local run")
    p.add_argument("--task", help="Task directory name for --evidence")
    p.add_argument("--trials", action="store_true", help="Include per-trial rows")
    p.set_defaults(func=_cmd_score)

    p = sub.add_parser("run", help="Launch a LabAtlas trial through the external labatlas CLI")
    p.add_argument("task")
    p.add_argument("-a", "--agent", default="oracle", help="oracle (default), codex, or another Harbor agent")
    p.add_argument("-m", "--model")
    p.add_argument("-r", "--reasoning-effort")
    p.add_argument("--dry-run", action="store_true", help="Print the command and check prerequisites only")
    p.add_argument(
        "--probe-vulkan",
        action="store_true",
        help="Start a short GPU container to verify Vulkan 1.1 vkCreateInstance inside labatlas-isaac:6.2.0",
    )
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_run)

    p = sub.add_parser("policy-command", help="Print the Harbor command that runs the OpenAI-compatible policy agent")
    p.add_argument("task", help="Task id (003), directory name, or all")
    p.add_argument("--model", required=True, help="Model name served by the endpoint")
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="OpenAI-compatible base URL")
    p.add_argument("--vision", action="store_true", help="Attach camera images (vision-language model)")
    p.add_argument("--max-calls", type=int, default=None)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_policy_command)

    p = sub.add_parser("autolab-eval", help="Execution-vs-evidence split of Auto-Lab's own committed examples")
    p.set_defaults(func=_cmd_autolab_eval)

    p = sub.add_parser("profile", help="Break down LabAtlas trial wall time into setup/overhead, sim, and render phases")
    p.add_argument("--results-dir", default="results/labatlas_a6000_a2", help="Results directory with per_trial_results.jsonl and evidence/")
    p.add_argument("--evidence", help="Single scoring_evidence.json file to analyze")
    p.add_argument("--task", help="Task identifier label when using --evidence")
    p.add_argument("--wall-s", type=float, default=None, help="Measured trial wall time in seconds when using --evidence")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_profile)

    p = sub.add_parser("report", help="Write results/labatlas_execution_evidence.{json,md}")
    p.add_argument("--runs", help="Directory of <task>/<model>/result.json (default: $LABATLAS_RUNS)")
    p.add_argument("--out-dir", default="results")
    p.set_defaults(func=_cmd_report)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    from autolab.integrations.labatlas.checkout import LabAtlasCheckoutError

    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except LabAtlasCheckoutError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

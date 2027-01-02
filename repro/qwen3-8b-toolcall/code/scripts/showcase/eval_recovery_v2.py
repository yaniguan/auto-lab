"""Evaluate recovery benchmark v1 or v2 on CPU without changing the scoring rule."""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

PUBLIC_FIELDS = ("id", "skill", "split", "seed", "input")


def strip_to_public(item: Mapping[str, Any]) -> dict[str, Any]:
    """Return a deep copy containing only public fields (no hidden/gold/targets/task_family)."""
    return {k: copy.deepcopy(item[k]) for k in PUBLIC_FIELDS if k in item}


def evaluate(args):
    line, bench, baseline_file = args
    from labpt.showcase.skill2_recovery.v2_observables import add_v2_observables
    from labpt.showcase.skill2_recovery.verifier import verify_skill2

    item = json.loads(line)
    enriched = add_v2_observables(item) if bench == "v2" else item
    public_item = strip_to_public(enriched)
    if baseline_file:
        name = "labpt.showcase.tools._saved_baseline"
        import sys
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(name, baseline_file)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
        solve = sys.modules[name].solve_recovery
    else:
        from labpt.showcase.tools.recovery_solver import solve_recovery as solve
    answer = solve(public_item)
    result = verify_skill2(item, json.dumps(answer))
    return {
        "id": item["id"],
        "strict_pass": bool(result["strict_pass"]),
        "diag_exact": result.get("components", {}).get("r_diag", 0) >= 0.999999,
        "true_faults": [d["fault"] for d in item["gold"]["diagnosis"]],
        "pred_faults": [d["fault"] for d in answer.get("diagnosis", [])],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--benchmark", choices=["v1", "v2"], required=True)
    ap.add_argument("--split", choices=["dev", "test_id", "test_ood"], required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--data-dir", type=Path, help="Optional directory containing <split>.jsonl")
    ap.add_argument("--solver-file", type=Path, help="Optional saved recovery solver from an earlier commit")
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[2]
    data_dir = args.data_dir or (root / "data/showcase/recovery")
    tag = args.solver_file.stem if args.solver_file else "v5"
    output = args.output or Path(f"recovery_{args.benchmark}_{args.split}_{tag}.jsonl")
    lines = (data_dir / f"{args.split}.jsonl").read_text().splitlines()
    if args.limit:
        lines = lines[:args.limit]
    done = {}
    if output.exists():
        for line in output.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["id"]] = row
    solver_file = str(args.solver_file.resolve()) if args.solver_file else None
    todo = [(line, args.benchmark, solver_file) for line in lines if line.strip() and json.loads(line)["id"] not in done]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a") as f, ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(evaluate, task) for task in todo]
        for future in as_completed(futures):
            row = future.result()
            done[row["id"]] = row
            f.write(json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())
    ids = [json.loads(line)["id"] for line in lines if line.strip()]
    n = len(ids)
    strict = sum(done[i]["strict_pass"] for i in ids)
    exact = sum(done[i]["diag_exact"] for i in ids)
    if n == 0:
        print(f"{args.benchmark} {args.split}: n=0 (no items)")
    else:
        print(f"{args.benchmark} {args.split}: strict={strict}/{n} ({100*strict/n:.2f}%), exact diagnosis={exact}/{n} ({100*exact/n:.2f}%)")


if __name__ == "__main__":
    main()

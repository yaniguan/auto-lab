#!/usr/bin/env python3
"""Compare a fresh A1 run directory against reference/a1_summary.json."""
from __future__ import annotations
import argparse, sys
from pathlib import Path

JOB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(JOB_DIR.parent / "common"))
import repro_lib as rl


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    args = ap.parse_args()
    ref = rl.load_json(JOB_DIR / "reference" / "a1_summary.json")
    got = rl.load_json(args.run_dir / "a1_summary.json")
    rep = rl.Report("a1-labatlas-setup:verify")
    def check_task():
        if got.get("task_id") != ref["task_id"]:
            raise rl.CheckFailure(f"task_id={got.get('task_id')} expected {ref['task_id']}")
        return f"task_id={got['task_id']}"
    def check_reward():
        r = float(got.get("reward", -1.0))
        if abs(r - float(ref["reward"])) > 1e-6:
            raise rl.CheckFailure(f"reward={r} expected {ref['reward']}")
        return f"reward={r}"
    def check_status():
        if got.get("status") != "passed":
            raise rl.CheckFailure(f"status={got.get('status')} expected passed")
        return "status=passed"
    rep.check("task_id", check_task)
    rep.check("reward", check_reward)
    rep.check("status", check_status)
    return rep.finish()


if __name__ == "__main__":
    raise SystemExit(main())

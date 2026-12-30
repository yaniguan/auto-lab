#!/usr/bin/env python3
"""Compare a fresh A2 run directory against reference/a2_summary.json."""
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
    ref = rl.load_json(JOB_DIR / "reference" / "a2_summary.json")
    got = rl.load_json(args.run_dir / "a2_summary.json")
    rep = rl.Report("a2-labatlas-oracle-replay:verify")
    def check_counts():
        if got.get("tasks_scored") != ref["tasks_scored"]:
            raise rl.CheckFailure(f"tasks_scored={got.get('tasks_scored')} expected {ref['tasks_scored']}")
        if abs(int(got.get("reward_1_count", 0)) - int(ref["reward_1_count"])) > 2:
            raise rl.CheckFailure(f"reward_1_count={got.get('reward_1_count')} expected {ref['reward_1_count']} +/- 2")
        return f"scored={got['tasks_scored']}/44 reward_1={got['reward_1_count']}"
    def check_mean():
        m = float(got.get("mean_reward_scored", -1.0))
        ref_m = float(ref["mean_reward_scored"])
        if abs(m - ref_m) > 0.03:
            raise rl.CheckFailure(f"mean_reward_scored={m:.4f} outside {ref_m:.4f} +/- 0.03")
        return f"mean_reward={m:.4f} (ref {ref_m:.4f})"
    rep.check("task_counts", check_counts)
    rep.check("mean_reward", check_mean)
    return rep.finish()


if __name__ == "__main__":
    raise SystemExit(main())

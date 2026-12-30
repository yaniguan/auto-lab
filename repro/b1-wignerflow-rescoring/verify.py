#!/usr/bin/env python3
"""Compare a fresh B1 WignerFlow rescoring run against reference/b1_summary.json.

Supports --mode full (default, checks >=17/24 rows + 3 headline priority rows, requires --inputs-tar)
and --mode public (checks the 2 publicly reproducible cpu_reduced rows without private inputs).
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path

JOB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(JOB_DIR.parent / "common"))
import repro_lib as rl


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--mode", choices=["full", "public"], default="full")
    args = ap.parse_args()
    ref = rl.load_json(JOB_DIR / "reference" / "b1_summary.json")
    got = rl.load_json(args.run_dir / "b1_summary.json")
    rep = rl.Report(f"b1-wignerflow-rescoring:verify({args.mode})")

    if args.mode == "public":
        def check_public():
            comp = set(got.get("completed", []))
            need = ["cpu_reduced/v0", "cpu_reduced/v1"]
            missing = [r for r in need if r not in comp]
            if missing:
                raise rl.CheckFailure(f"missing public rows: {missing}")
            return "public rows cpu_reduced/v0 and cpu_reduced/v1 completed"
        rep.check("public_rows", check_public)
        return rep.finish()

    def check_completed():
        c = int(got.get("completed_count", 0))
        if c < 17:
            raise rl.CheckFailure(f"completed_count={c} expected >= 17")
        return f"completed_count={c}/{got.get('total_count', 24)}"

    def check_priority():
        comp = set(got.get("completed", []))
        missing = [r for r in ref["headline_priority"] if r not in comp]
        if missing:
            raise rl.CheckFailure(f"missing headline priority rows: {missing}")
        return f"all {len(ref['headline_priority'])} headline priority rows present"

    rep.check("completed_count", check_completed)
    rep.check("headline_priority", check_priority)
    return rep.finish()


if __name__ == "__main__":
    raise SystemExit(main())

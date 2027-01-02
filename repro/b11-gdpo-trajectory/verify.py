#!/usr/bin/env python3
"""Compare a fresh B11 run directory against reference/summary.json."""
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
    ref = rl.load_json(JOB_DIR / "reference" / "summary.json")
    got = rl.load_json(args.run_dir / "summary.json")
    rep = rl.Report("b11-gdpo-trajectory:verify")

    def check_split_guard():
        rs = ref["corpus_stats"]["split_guard_signature"]
        gs = got.get("corpus_stats", {}).get("split_guard_signature")
        if gs != rs:
            raise rl.CheckFailure(f"split_guard_signature={gs} expected {rs}")
        return f"split_guard_signature={gs}"

    def check_seeds():
        if got.get("seeds") != [0, 1, 2]:
            raise rl.CheckFailure(f"seeds={got.get('seeds')} expected [0, 1, 2]")
        return "seeds=[0, 1, 2]"

    def check_metrics():
        ref_nll = float(ref["base_eval"]["val_trajectory_nll"])
        got_nll = float(got.get("base_eval", {}).get("val_trajectory_nll", -1.0))
        if abs(got_nll - ref_nll) > 0.05:
            raise rl.CheckFailure(f"base val_trajectory_nll={got_nll:.4f} expected {ref_nll:.4f} +/- 0.05")
        if not got.get("aggregated"):
            raise rl.CheckFailure("missing aggregated metrics in summary.json")
        return f"base_nll={got_nll:.4f} (ref {ref_nll:.4f}), aggregated arms={len(got['aggregated'])}"

    rep.check("split_guard", check_split_guard)
    rep.check("seeds", check_seeds)
    rep.check("metrics", check_metrics)
    return rep.finish()


if __name__ == "__main__":
    raise SystemExit(main())

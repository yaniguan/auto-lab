#!/usr/bin/env python3
"""Verify Ouroboros-OCSR evaluation output against reference/C-selected-report.json."""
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
    ref = rl.load_json(JOB_DIR / "reference" / "C-selected-report.json")
    got = rl.load_json(args.run_dir / "C-selected-report.json")
    rep = rl.Report("ouroboros-ocsr-steerable:verify")

    def check_metrics():
        # Compare top-level numeric summary metrics within +/- 0.02
        checked = 0
        for k, v in ref.items():
            if isinstance(v, (int, float)) and k in got and isinstance(got[k], (int, float)):
                if abs(float(got[k]) - float(v)) > 0.02 * max(1.0, abs(float(v))):
                    raise rl.CheckFailure(f"{k}={got[k]} expected {v} (+/- 2%)")
                checked += 1
        if checked == 0:
            if got != ref:
                raise rl.CheckFailure("report differs from reference")
        return f"verified {checked} numeric fields"

    rep.check("report_metrics", check_metrics)
    return rep.finish()


if __name__ == "__main__":
    raise SystemExit(main())

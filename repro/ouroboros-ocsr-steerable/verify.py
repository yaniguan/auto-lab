#!/usr/bin/env python3
"""Verify Ouroboros-OCSR parameter-matched 24-angle ablation against reference/param_matched_summary.json."""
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
    ref = rl.load_json(JOB_DIR / "reference" / "param_matched_summary.json")
    got = rl.load_json(args.run_dir / "param_matched_summary.json")
    rep = rl.Report("ouroboros-ocsr-steerable:verify")

    def check_arms():
        for arm in ("A", "B", "C", "Cplus"):
            r_arm = ref["arms"][arm]["sweep_24_angles"]
            g_arm = got.get("arms", {}).get(arm, {}).get("sweep_24_angles", {})
            # Compare overall 24-angle mean if present, else upright_0_exact
            key = "mean_24_angles_exact" if "mean_24_angles_exact" in r_arm else "upright_0_exact"
            rv = float(r_arm[key]["mean"])
            gv = float(g_arm.get(key, {}).get("mean", -1.0))
            if abs(gv - rv) > 0.03:
                raise rl.CheckFailure(f"Arm {arm} {key}={gv:.4f} expected {rv:.4f} +/- 0.03")
        return "Arms A, B, C, C+ within +/- 0.03 of reference 24-angle ablation"

    rep.check("param_matched_arms", check_arms)
    return rep.finish()


if __name__ == "__main__":
    raise SystemExit(main())

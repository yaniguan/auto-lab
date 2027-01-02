#!/usr/bin/env python3
"""Compare a fresh A3 LabDojo run directory against reference/summary.json."""
from __future__ import annotations
import argparse, sys
from pathlib import Path

JOB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(JOB_DIR.parent / "common"))
import repro_lib as rl


def _tot_strict(summary: dict, key: str) -> tuple[int, int]:
    passed = 0
    total = 0
    for row in summary.get("per_seed", []):
        ev = row.get("evaluation", {}).get(key, {})
        passed += int(ev.get("strict_pass", 0))
        total += int(ev.get("episodes", 0))
    return passed, total


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    args = ap.parse_args()
    ref = rl.load_json(JOB_DIR / "reference" / "summary.json")
    got = rl.load_json(args.run_dir / "summary.json")
    rep = rl.Report("a3-labdojo-qwen3-lora:verify")

    def check_pin():
        if got.get("labdojo", {}).get("commit") != ref["labdojo"]["commit"]:
            raise rl.CheckFailure(f"labdojo commit mismatch: {got.get('labdojo', {}).get('commit')}")
        return "labdojo commit matches pin"

    def check_sft():
        gp, gt = _tot_strict(got, "heldout_after_sft")
        rp, rt = _tot_strict(ref, "heldout_after_sft")
        if gt != rt or abs(gp - rp) > 3:
            raise rl.CheckFailure(f"after_sft={gp}/{gt} expected {rp}/{rt} +/- 3")
        return f"after_sft={gp}/{gt} (ref {rp}/{rt})"

    def check_grpo():
        gp, gt = _tot_strict(got, "heldout_after_grpo")
        rp, rt = _tot_strict(ref, "heldout_after_grpo")
        if gt != rt or abs(gp - rp) > 3:
            raise rl.CheckFailure(f"after_grpo={gp}/{gt} expected {rp}/{rt} +/- 3")
        return f"after_grpo={gp}/{gt} (ref {rp}/{rt})"

    rep.check("labdojo_pin", check_pin)
    rep.check("heldout_after_sft", check_sft)
    rep.check("heldout_after_grpo", check_grpo)
    return rep.finish()


if __name__ == "__main__":
    raise SystemExit(main())

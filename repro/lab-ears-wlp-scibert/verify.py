#!/usr/bin/env python3
"""Compare a fresh Lab-Ears WLP SciBERT+CRF GPU run against reference/wlp_neural_gpu.json."""
from __future__ import annotations
import argparse, sys
from pathlib import Path

JOB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(JOB_DIR.parent / "common"))
import repro_lib as rl

LABELS = ["Amount", "Temperature", "Time", "Speed"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    args = ap.parse_args()
    ref = rl.load_json(JOB_DIR / "reference" / "wlp_neural_gpu.json")
    got = rl.load_json(args.run_dir / "wlp_neural_gpu.json")
    rep = rl.Report("lab-ears-wlp-scibert:verify")

    def check_test_f1():
        r_m = ref["scibert_bioes_crf_summary"]["test"]["metrics"]
        g_m = got["scibert_bioes_crf_summary"]["test"]["metrics"]
        for lbl in LABELS:
            rf = float(r_m[lbl]["F1_exact"]["mean"])
            gf = float(g_m[lbl]["F1_exact"]["mean"])
            if abs(gf - rf) > 0.05:
                raise rl.CheckFailure(f"test {lbl} F1_exact={gf:.4f} vs ref={rf:.4f} (tol 0.05)")
        return "WLP/test exact F1 within 0.05 across Amount, Temperature, Time, Speed"

    def check_seeds():
        seeds = got.get("hyperparameters", {}).get("seeds", [])
        if seeds != [0, 1, 2]:
            raise rl.CheckFailure(f"seeds={seeds} expected [0, 1, 2]")
        return "3-seed evaluation verified"

    rep.check("seeds", check_seeds)
    rep.check("test_exact_f1", check_test_f1)
    return rep.finish()


if __name__ == "__main__":
    raise SystemExit(main())

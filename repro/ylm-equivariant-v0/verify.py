#!/usr/bin/env python3
"""Compare a fresh YLM v0 evaluation results.json against reference/results.json."""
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
    ref = rl.load_json(JOB_DIR / "reference" / "results.json")
    got = rl.load_json(args.run_dir / "results.json")
    rep = rl.Report("ylm-equivariant-v0:verify")

    def check_matscibert():
        rm = ref["ylm_matscibert_s0"]["test"]
        gm = got["ylm_matscibert_s0"]["test"]
        if abs(gm["dipole"]["mae"] - rm["dipole"]["mae"]) > 0.01:
            raise rl.CheckFailure(f"dipole mae={gm['dipole']['mae']} expected {rm['dipole']['mae']} +/- 0.01")
        if abs(gm["force"]["mae"] - rm["force"]["mae"]) > 0.002:
            raise rl.CheckFailure(f"force mae={gm['force']['mae']} expected {rm['force']['mae']} +/- 0.002")
        if gm["force"]["eq_err_mean"] > 1e-4:
            raise rl.CheckFailure(f"force eq_err_mean={gm['force']['eq_err_mean']} > 1e-4")
        return f"dipole_mae={gm['dipole']['mae']:.4f}, force_mae={gm['force']['mae']:.5f}, atom_acc={gm['force']['atom_acc']:.4f}"

    rep.check("ylm_matscibert_s0", check_matscibert)
    return rep.finish()


if __name__ == "__main__":
    raise SystemExit(main())

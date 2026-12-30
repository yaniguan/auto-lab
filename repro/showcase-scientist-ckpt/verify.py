#!/usr/bin/env python3
"""Verify Showcase dataset checksums and run directory structure."""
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
    rep = rl.Report("showcase-scientist-ckpt:verify")

    def check_manifest():
        ref = rl.load_json(JOB_DIR / "reference" / "dataset_manifest.json")
        got_path = args.run_dir / "dataset_manifest.json"
        if not got_path.is_file():
            raise rl.CheckFailure(f"missing {got_path}")
        got = rl.load_json(got_path)
        if got != ref:
            raise rl.CheckFailure("dataset_manifest.json differs from reference")
        return "dataset_manifest.json matches reference exactly"

    rep.check("dataset_manifest", check_manifest)
    return rep.finish()


if __name__ == "__main__":
    raise SystemExit(main())

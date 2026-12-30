#!/usr/bin/env python3
"""Compare a fresh Twinstep protocol-packing GPU run against reference/protocol_packing_vs_padding_gpu.json."""
from __future__ import annotations
import argparse, sys
from pathlib import Path

JOB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(JOB_DIR.parent / "common"))
import repro_lib as rl

REQUIRED_ARMS = [
    "naive_global_pad",
    "naive_dynamic_pad",
    "length_bucketed_pad",
    "naive_concat_unmasked",
    "protocol_pack_tok_norm",
    "protocol_pack_protocol_norm",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    args = ap.parse_args()
    ref = rl.load_json(JOB_DIR / "reference" / "protocol_packing_vs_padding_gpu.json")
    got = rl.load_json(args.run_dir / "protocol_packing_vs_padding_gpu.json")
    rep = rl.Report("twinstep-protocol-packing:verify")

    def check_suites():
        for suite in ["structured_multistage", "open_protocols", "all_protocols_heterogeneous"]:
            if suite not in got.get("suites", {}):
                raise rl.CheckFailure(f"missing suite {suite}")
            summary = got["suites"][suite].get("iso_epoch", {}).get("summary", {})
            missing = [a for a in REQUIRED_ARMS if a not in summary]
            if missing:
                raise rl.CheckFailure(f"{suite} missing arms: {missing}")
        return "all 3 suites and 6 arms present"

    def check_f1_tolerance():
        ref_sm = ref["suites"]["structured_multistage"]["iso_epoch"]["summary"]
        got_sm = got["suites"]["structured_multistage"]["iso_epoch"]["summary"]
        for arm in REQUIRED_ARMS:
            r_f1 = float(ref_sm[arm]["macro_f1_7way_mean"])
            g_f1 = float(got_sm[arm]["macro_f1_7way_mean"])
            if abs(g_f1 - r_f1) > 0.08:
                raise rl.CheckFailure(f"structured_multistage {arm} macro_f1={g_f1:.4f} vs ref={r_f1:.4f} (tol 0.08)")
        return f"structured_multistage macro_f1 within 0.08 across all {len(REQUIRED_ARMS)} arms"

    rep.check("suites_and_arms", check_suites)
    rep.check("macro_f1_tolerance", check_f1_tolerance)
    return rep.finish()


if __name__ == "__main__":
    raise SystemExit(main())

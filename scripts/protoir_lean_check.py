"""Per-instance Lean check and round trip for ProtoIR v0 over the 35 protocol-repair references.

For each reference: build ProtoIR (spans, environment-owned expect), lower it to a Lean module under
lean/ProtoIRInstances/, elaborate it with Lean, read back Lean's rendering of the elaborated term, and
require (1) from_lean(to_lean(ir)) == ir, (2) the Lean rendering == ir, (3) check == true, except for a
reference with no wells, which the environment marks as vacuous and which must fail the check. Tampered
variants (empty, truncated, relabeled resource, reordered dependent transfers) are written to a
scratch directory and must give check == false. Exit code 1 on any failure.

    python scripts/protoir_lean_check.py [--write-only] [--skip-tampered]
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from dataclasses import replace  # noqa: E402

from autolab.protoir import (Hole, Span, from_lean, from_render, from_repair_program, lean_eval,  # noqa: E402
                             tampered, to_lean)
from autolab.protocol_repair import RepairProgram  # noqa: E402

REFS = REPO / "benchmarks" / "results" / "protocol_repair_references.json"
LEAN = REPO / "lean"
INST = LEAN / "ProtoIRInstances"
OUT = REPO / "benchmarks" / "results" / "protoir_lean_check.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-only", action="store_true")
    ap.add_argument("--skip-tampered", action="store_true")
    args = ap.parse_args()
    refs = json.loads(REFS.read_text())["references"]
    INST.mkdir(exist_ok=True)
    rows, ok_all = [], True
    scratch = Path(tempfile.mkdtemp(prefix="protoir_", dir=LEAN))
    t_all = time.perf_counter()
    try:
        for k, r in enumerate(refs):
            prog = RepairProgram(r["pip_min"], r["pip_max"], r["proto_hash"], tuple(r["failed_hashes"]),
                                 tuple(r["wells"]), tuple(tuple(s) for s in r["steps"]))
            ir = from_repair_program(prog, r["protocol_id"])
            if k == 0:
                # One reference also carries a typed endpoint hole, so hole handling is checked end to end.
                ir = replace(ir, holes=(Hole("endpoint", "turbidity_below_threshold", 300, Span(0, 4)),))
            text = to_lean(ir)
            f = INST / f"Ref{k:02d}.lean"
            f.write_text(text)
            expected = bool(ir.expect)  # the environment marks a reference with no wells as vacuous
            row = {"protocol_id": r["protocol_id"], "steps": len(ir.steps), "wells": len(ir.wells),
                   "holes": len(ir.holes), "expected_check": expected,
                   "syntactic_round_trip": from_lean(text) == ir}
            if args.write_only:
                rows.append(row)
                continue
            t0 = time.perf_counter()
            out, err, rc = lean_eval(f, LEAN)
            row["lean_seconds"] = round(time.perf_counter() - t0, 2)
            back, verdict = from_render(out)
            row["lean_rc"] = rc
            row["lean_round_trip"] = back == ir
            row["check"] = verdict
            if rc != 0:
                row["lean_error"] = err[-500:] or out[-500:]
            if not args.skip_tampered:
                row["tampered"] = {}
                for name, bad in tampered(ir).items():
                    tf = scratch / f"T{k:02d}_{name}.lean"
                    tf.write_text(to_lean(bad, "bad"))
                    o2, e2, rc2 = lean_eval(tf, LEAN)
                    row["tampered"][name] = from_render(o2)[1] if rc2 == 0 else f"lean_error: {e2[-200:]}"
            good = row["syntactic_round_trip"] and row["lean_round_trip"] and row["check"] is expected and all(
                v is False for v in row.get("tampered", {}).values())
            row["pass"] = good
            ok_all &= good
            rows.append(row)
            print(json.dumps({k2: v for k2, v in row.items() if k2 != "lean_error"}), flush=True)
    finally:
        for p in scratch.glob("*"):
            p.unlink()
        scratch.rmdir()
    summary = {"n_references": len(rows),
               "syntactic_round_trip": sum(r["syntactic_round_trip"] for r in rows),
               "lean_round_trip": sum(bool(r.get("lean_round_trip")) for r in rows),
               "check_true": sum(r.get("check") is True for r in rows),
               "check_as_expected": sum(r.get("check") is r["expected_check"] for r in rows),
               "vacuous_references": [r["protocol_id"] for r in rows if not r["expected_check"]],
               "tampered_total": sum(len(r.get("tampered", {})) for r in rows),
               "tampered_rejected": sum(v is False for r in rows for v in r.get("tampered", {}).values()),
               "tampered_by_kind": {},
               "total_steps": sum(r["steps"] for r in rows),
               "wall_seconds": round(time.perf_counter() - t_all, 1)}
    for r in rows:
        for name, v in r.get("tampered", {}).items():
            d = summary["tampered_by_kind"].setdefault(name, [0, 0])
            d[0] += int(v is False)
            d[1] += 1
    if not args.write_only:
        OUT.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    return 0 if (ok_all or args.write_only) else 1


if __name__ == "__main__":
    raise SystemExit(main())

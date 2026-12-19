"""Adjacent-swap study for `reference_equivalent` over the 35 protocol-repair references.

For every reference it applies (a) every adjacent swap of two steps and (b) every adjacent swap of
two tip blocks (pick ... drop), then records whether the gate allows the swapped program and
whether `reference_equivalent` calls it equivalent. A swap is non-commuting when the two steps
(or blocks) touch a common well with a liquid operation, except two transfers along the same
route, whose volumes add. Output:
benchmarks/results/reference_swap_study.json.

    python benchmarks/reference_swap_study.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from autolab.protocol_repair import (  # noqa: E402
    _TRACE_OPS,
    _FLOW_OPS,
    RepairProgram,
    final_volumes,
    liquid_flow,
    reference_equivalent,
)

REFS = REPO_ROOT / "benchmarks" / "results" / "protocol_repair_references.json"
OUT = REPO_ROOT / "benchmarks" / "results" / "reference_swap_study.json"


def load_refs() -> list[tuple[str, RepairProgram]]:
    d = json.loads(REFS.read_text())
    out = []
    for r in d["references"]:
        out.append((r["protocol_id"], RepairProgram(r["pip_min"], r["pip_max"], r["proto_hash"],
                                                    tuple(r["failed_hashes"]), tuple(r["wells"]),
                                                    tuple(tuple(s) for s in r["steps"]))))
    return out


def wells_of(steps) -> set:
    w = set()
    for st in steps:
        if st[0] in _FLOW_OPS:
            w |= {st[1], st[2]}
        elif st[0] in _TRACE_OPS:
            w.add(st[1])
    return w


def same_route(a, b) -> bool:
    """Two single transfers along the same src -> dst route commute (their volumes add)."""
    return (len(a) == 1 and len(b) == 1 and a[0][0] in _FLOW_OPS and b[0][0] in _FLOW_OPS
            and a[0][:3] == b[0][:3])


def legacy_equivalent(a: RepairProgram, b: RepairProgram) -> bool:
    return liquid_flow(a.steps) == liquid_flow(b.steps) and final_volumes(a) == final_volumes(b)


def blocks(steps):
    out, cur = [], []
    for st in steps:
        cur.append(st)
        if st[0] == "drop":
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def main() -> int:
    t0 = time.perf_counter()
    res = {"n_references": 0}
    for level in ("step", "block"):
        c = {"swaps": 0, "identical_after_swap": 0, "commuting": 0, "noncommuting": 0,
             "noncommuting_allowed": 0, "noncommuting_equivalent_new": 0, "noncommuting_equivalent_legacy": 0,
             "noncommuting_allowed_equivalent_legacy": 0, "commuting_equivalent_new": 0}
        for pid, ref in load_refs():
            units = [[s] for s in ref.steps] if level == "step" else blocks(ref.steps)
            for i in range(len(units) - 1):
                a, b = units[i], units[i + 1]
                if a == b:
                    c["identical_after_swap"] += 1
                    continue
                new_units = units[:i] + [b, a] + units[i + 2:]
                prog = ref.with_steps([s for u in new_units for s in u])
                c["swaps"] += 1
                shared = bool(wells_of(a) & wells_of(b)) and not same_route(a, b)
                new_eq = reference_equivalent(prog, ref)
                if shared:
                    c["noncommuting"] += 1
                    allowed = prog.check().allowed
                    leg = legacy_equivalent(prog, ref)
                    c["noncommuting_allowed"] += int(allowed)
                    c["noncommuting_equivalent_new"] += int(new_eq)
                    c["noncommuting_equivalent_legacy"] += int(leg)
                    c["noncommuting_allowed_equivalent_legacy"] += int(allowed and leg)
                else:
                    c["commuting"] += 1
                    c["commuting_equivalent_new"] += int(new_eq)
        res[level] = c
    res["n_references"] = len(load_refs())
    res["runtime_sec"] = round(time.perf_counter() - t0, 2)
    OUT.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(json.dumps(res, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

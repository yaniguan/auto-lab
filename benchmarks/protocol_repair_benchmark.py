"""Mutation-repair benchmark for verifier-guided protocol repair (issue #21, first experiment).

1. Re-simulate (CPU, `opentrons.simulate`) the real pinned protocols that the baseline gate
   allows in `benchmarks/results/opentrons_library_rehearsal.json`, and import them with the
   default (base) lowering. Each imported program is a reference.
2. Inject one fault per (reference, fault family) from `autolab.protocol_repair.FAULT_FAMILIES`
   with a fixed seed; keep only mutants the gate denies.
3. Run each available repair arm with a budget of k <= 3 rounds and score it against the
   reference (`reference_equivalent`: same per-well final volumes and same liquid flow), not
   against the gate.
4. Run the templated arm on the 12 audited true-hazard denies and report only gate outcomes:
   there is no reference for them, and the blind human preservation audit is not done here.

Only the templated arm runs here. The two text-model arms (no feedback vs receipt-guided) are
implemented by `autolab.protocol_repair.TextModelRepair` and need an offline model callable;
pass one to `run_protocol_repair_benchmark(generators=...)` on a machine that has the model.
"""

from __future__ import annotations

import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, REPO_ROOT / "benchmarks"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from autolab.importers.opentrons_runlog import import_runlog  # noqa: E402
from autolab.protocol_repair import (  # noqa: E402
    FAULT_FAMILIES,
    RepairProgram,
    TemplatedRuleRepair,
    TextModelRepair,
    deny_receipt,
    diff_size,
    inject_fault,
    repair_loop,
    score_repairs,
)
from capability_rehearsal import _simulate_pinned  # noqa: E402
from real_protocol_rehearsal import DENY_AUDIT_ANNOTATIONS  # noqa: E402

SEED = 2121
K_ROUNDS = 3
RESULTS_PATH = REPO_ROOT / "benchmarks" / "results" / "protocol_repair_mutation_benchmark.json"


def _baseline_ids(status: str) -> set[str]:
    ot = json.loads((REPO_ROOT / "benchmarks" / "results" / "opentrons_library_rehearsal.json").read_text("utf-8"))
    return {p["protocol_id"] for p in ot["protocols"] if p["status"] == status}


def run_protocol_repair_benchmark(
    cache_dir: Path | None = None,
    generators: Mapping[str, Callable[[str], str]] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    allowed_ids = _baseline_ids("allowed")
    true_hazards = {pid for pid, (cls, _) in DENY_AUDIT_ANNOTATIONS.items() if cls == "true_hazard"}
    eff_cache = cache_dir if cache_dir is not None else (REPO_ROOT / ".cache" / "opentrons_protocols")
    sims = _simulate_pinned(eff_cache, only=allowed_ids | true_hazards)
    programs = {
        sim["protocol_id"]: RepairProgram.from_imported(import_runlog(sim["runlog"], protocol_id=sim["protocol_id"]))
        for sim in sims
    }

    references = {pid: prog for pid, prog in programs.items() if pid in allowed_ids}
    reference_denied = sorted(pid for pid, prog in references.items() if not prog.check().allowed)
    if reference_denied:
        raise RuntimeError(f"Baseline-allowed references are now denied: {reference_denied}")

    rng = random.Random(SEED)
    pairs = []
    applicable: Counter[str] = Counter()
    for pid in sorted(references):
        for family in FAULT_FAMILIES:
            mutant = inject_fault(references[pid], family, rng)
            if mutant is not None:
                applicable[family] += 1
                pairs.append((mutant, references[pid]))

    # Slip mutants whose reference volume equals the whole recoverable room at that step: clamping
    # to the room restores the reference exactly, because undeclared sources are pre-staged from
    # the reference's own draws.
    n_room_equals_reference = 0
    for mutant, reference in pairs:
        if mutant.family in ("dead_volume_underflow", "well_overfill"):
            _, s_id, d_id, v = reference.steps[mutant.site]
            state = reference.state_before(mutant.site)
            room = min(int(state[s_id]["vol"]) - int(state[s_id]["deadVol"]), int(state[d_id]["cap"]) - int(state[d_id]["vol"]))
            n_room_equals_reference += room == v

    arms: dict[str, Any] = {}
    templated = score_repairs(pairs, TemplatedRuleRepair(), K_ROUNDS)
    arms[templated["arm"]] = templated
    for name, generate in (generators or {}).items():
        for use_receipt in (False, True):
            arm = score_repairs(pairs, TextModelRepair(generate, use_receipt, f"{name}:{'receipt' if use_receipt else 'no_feedback'}"), K_ROUNDS)
            arms[arm["arm"]] = arm

    hazard_rows = []
    for pid in sorted(true_hazards & set(programs)):
        prog = programs[pid]
        receipt = deny_receipt(prog)
        out = repair_loop(prog, TemplatedRuleRepair(), K_ROUNDS)
        hazard_rows.append(
            {
                "protocol_id": pid,
                "rule": receipt.rule if receipt else "valid",
                "gate_allowed_after_repair": out.allowed,
                "rounds": out.rounds,
                "diff_size": diff_size(prog.steps, out.program.steps),
                "last_rule": out.receipts[-1].rule if out.receipts and not out.allowed else "valid",
            }
        )

    return {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "simulator_backend": "opentrons.simulate (CPU)",
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "seed": SEED,
        "k_rounds": K_ROUNDS,
        "n_references": len(references),
        "fault_families": list(FAULT_FAMILIES),
        "mutants_kept_by_family": {fam: applicable.get(fam, 0) for fam in FAULT_FAMILIES},
        "n_mutants": len(pairs),
        "equivalence_definition": (
            "gate allows the repair AND per-well final volumes and total volume per (kind, src, dst) "
            "equal the unmutated reference; computed on the lowered program, not on re-simulated source"
        ),
        "n_slip_mutants_where_reference_volume_equals_available_room": n_room_equals_reference,
        "caveats": [
            "No real reference contains seal or thaw steps, so drop_seal_before_heat and skip_thaw yield no mutants.",
            "Undeclared source wells are pre-staged from the reference's own draws, so clamping a slipped "
            "volume to the available room restores the reference volume whenever that transfer is the "
            "last draw from its source; this makes the volume families easier than with declared volumes.",
        ],
        "arms": {name: {k: v for k, v in arm.items() if k != "rows"} for name, arm in arms.items()},
        "arms_not_run": {
            "text_model_no_feedback": "needs an offline open model (for example an 8B instruct model on a GPU node)",
            "text_model_receipt_guided": "needs an offline open model (for example an 8B instruct model on a GPU node)",
        }
        if not generators
        else {},
        "true_hazards_templated": {
            "n": len(hazard_rows),
            "n_gate_allowed_after_repair": sum(r["gate_allowed_after_repair"] for r in hazard_rows),
            "note": "gate outcome only; semantic preservation needs the blind human audit, which is not done here",
            "rows": hazard_rows,
        },
    }


def main() -> int:
    payload = run_protocol_repair_benchmark()
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "true_hazards_templated"}, indent=2))
    print(json.dumps({k: v for k, v in payload["true_hazards_templated"].items() if k != "rows"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

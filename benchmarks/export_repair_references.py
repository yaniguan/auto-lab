"""Freeze the protocol-repair benchmark references as a committed fixture.

`benchmarks/protocol_repair_benchmark.py` re-simulates the pinned Opentrons protocols that the
baseline gate allows and imports them as `REHEARSAL_CAP` programs. That needs the `opentrons`
extra and network access. This script runs the same pipeline once and writes the lowered
programs to `benchmarks/results/protocol_repair_references.json`, so the equivalence study, the
ProtoIR round-trip and the Lean instance check can run without the simulator.

    python benchmarks/export_repair_references.py
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, REPO_ROOT / "benchmarks"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from autolab.importers.opentrons_runlog import import_runlog  # noqa: E402
from autolab.protocol_repair import RepairProgram  # noqa: E402
from capability_rehearsal import _simulate_pinned  # noqa: E402
from protocol_repair_benchmark import _baseline_ids  # noqa: E402

REFERENCES_PATH = REPO_ROOT / "benchmarks" / "results" / "protocol_repair_references.json"


def program_to_record(pid: str, prog: RepairProgram, file_sha256: str = "") -> dict:
    return {
        "protocol_id": pid,
        "file_sha256": file_sha256,
        "pip_min": prog.pip_min,
        "pip_max": prog.pip_max,
        "proto_hash": prog.proto_hash,
        "failed_hashes": list(prog.failed_hashes),
        "wells": [dict(w) for w in prog.wells],
        "steps": [list(st) for st in prog.steps],
    }


def main() -> int:
    t0 = time.perf_counter()
    allowed_ids = _baseline_ids("allowed")
    sims = _simulate_pinned(REPO_ROOT / ".cache" / "opentrons_protocols", only=allowed_ids)
    records = []
    for sim in sorted(sims, key=lambda s: s["protocol_id"]):
        prog = RepairProgram.from_imported(import_runlog(sim["runlog"], protocol_id=sim["protocol_id"]))
        if not prog.check().allowed:
            raise RuntimeError(f"baseline-allowed reference is now denied: {sim['protocol_id']}")
        records.append(program_to_record(sim["protocol_id"], prog, sim.get("file_sha256", "")))
    body = json.dumps(records, sort_keys=True)
    payload = {
        "source": "benchmarks/protocol_repair_benchmark.py references (opentrons.simulate, base lowering)",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "n_references": len(records),
        "references_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
        "references": records,
    }
    REFERENCES_PATH.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "references"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

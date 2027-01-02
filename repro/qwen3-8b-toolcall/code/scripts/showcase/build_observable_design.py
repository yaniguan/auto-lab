"""Rewrite design SFT references with the observable solver ``solve_design``.

Round 2 replaced 4,873 of the 6,000 design ``train_sft`` references with the
privileged ``oracle_output`` (hidden parameters and true optimum). This script
keeps every row's prompt and item fields and replaces only the target fields
with the output of the observable solver, which reads ``public_item(item)`` only.

Changed fields per row: ``sft_target``, ``reference``, ``reference_source``
(set to ``observable_solver``), ``reference_check`` (rescored with the
verifier). Prompts, ids, splits and leakage keys are unchanged.

    PYTHONPATH=.:src python scripts/showcase/build_observable_design.py \
        --data data/showcase --splits train_sft --workers 7
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from labpt.showcase.common.budget import approx_token_count
from labpt.showcase.datasets import completion_text, read_jsonl, write_jsonl
from labpt.showcase.skill3_design.verifier import verify_skill3
from labpt.showcase.tools.design_solver import DEFAULT_K, DEFAULT_TOL, solve_design

SOURCE = "observable_solver"


def _work(row: dict) -> dict:
    target = solve_design(row)
    check = verify_skill3(row, target)
    out = dict(row)
    out["sft_target"] = target
    out["reference"] = completion_text(target)
    out["reference_source"] = SOURCE
    out["reference_check"] = {"total": float(check["total"]), "strict_pass": bool(check["strict_pass"])}
    return out


def _pct(values):
    arr = np.asarray(values, dtype=float)
    return {"p50": float(np.percentile(arr, 50)), "p99": float(np.percentile(arr, 99)), "max": float(arr.max())}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/showcase")
    ap.add_argument("--splits", nargs="+", default=["train_sft"])
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--limit", type=int, default=None, help="only rewrite the first N rows (debug)")
    args = ap.parse_args(argv)
    data = Path(args.data)
    manifest_path = data / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for split in args.splits:
        path = data / "design" / f"{split}.jsonl"
        rows = read_jsonl(path)
        if args.limit:
            rows = rows[: args.limit]
        before = sha256_file(path)
        t0 = time.time()
        with mp.get_context("fork").Pool(args.workers) as pool:
            new_rows = pool.map(_work, rows, chunksize=4)
        # prompts must be unchanged
        for a, b in zip(rows, new_rows):
            assert a["messages"] == b["messages"] and a["prompt_hash"] == b["prompt_hash"] and a["id"] == b["id"]
        write_jsonl(path, new_rows)
        dt = time.time() - t0
        entry = manifest["skills"]["design"].setdefault(split, {})
        entry.update({
            "n": len(new_rows),
            "path": str(path),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
            "reference_source": dict(Counter(r["reference_source"] for r in new_rows)),
            "reference_strict_rate": float(np.mean([r["reference_check"]["strict_pass"] for r in new_rows])),
            "reference_mean_total": float(np.mean([r["reference_check"]["total"] for r in new_rows])),
            "reference_tokens_approx": _pct([approx_token_count(r["reference"]) for r in new_rows]),
            "rewrite": {
                "script": "scripts/showcase/build_observable_design.py",
                "solver": "labpt.showcase.tools.design_solver.solve_design",
                "solver_inputs": "public_item(item) only",
                "K": DEFAULT_K,
                "tol": DEFAULT_TOL,
                "previous_sha256": before,
                "rewrite_s": round(dt, 1),
                "workers": args.workers,
            },
        })
        by_land = Counter()
        ok_land = Counter()
        for r in new_rows:
            land = r["input"]["landscape"]
            by_land[land] += 1
            ok_land[land] += bool(r["reference_check"]["strict_pass"])
        entry["reference_strict_by_landscape"] = {k: ok_land[k] / by_land[k] for k in sorted(by_land)}
        print(f"design/{split}: {len(new_rows)} rows rewritten in {dt:.0f}s; strict {entry['reference_strict_rate']:.4f}; sha256 {entry['sha256']}", flush=True)
    manifest_path.write_text(json.dumps(manifest, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

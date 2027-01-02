"""Build tool-calling SFT and GRPO data for the design and recovery skills.

For every row of ``data/showcase/<skill>/<split>.jsonl`` this writes a row to
``data/showcase/toolcall/<skill>/<split>.jsonl`` with:

* ``messages``: the original chat prompt, with the tool description for the
  skill appended to the system message (see ``labpt.showcase.tools.harness``);
* ``reference``: the tool call the policy should emit, for example
  ``<tool_call>\n{"name": "solve_design", "arguments": {}}\n</tool_call>``;
* ``tool_result``: the answer object returned by the tool on this row;
* ``tool_result_check``: the verifier score of that tool result;
* ``copy_reference``: the same tool result as compact JSON, the target of the
  optional second turn in ``copy`` mode.

The tool reads only the public part of the row. The stored ``reference`` of the
source row is not used.

    PYTHONPATH=.:src python scripts/showcase/build_toolcall_data.py --workers 6
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

from labpt.showcase.common.budget import approx_token_count
from labpt.showcase.datasets import completion_text, read_jsonl, write_jsonl
from labpt.showcase.env import verify_item
from labpt.showcase.tools.harness import TOOL_FOR_SKILL, execute_tool, tool_call_text, tool_messages

DEFAULT_SPLITS = ("train_sft", "train_grpo", "dev", "test_id", "test_ood")


_EXECUTE = True


def _work(row: dict) -> dict:
    skill = row["skill"]
    name = TOOL_FOR_SKILL[skill]
    out = {
        "id": row["id"],
        "skill": skill,
        "split": row["split"],
        "source_prompt_hash": row["prompt_hash"],
        "messages": tool_messages(row),
        "reference": tool_call_text(skill),
        "tool": name,
    }
    if not _EXECUTE:
        return out
    result = execute_tool(row, {"name": name, "arguments": {}})
    check = verify_item(row, result)
    out["tool_result"] = result
    out["tool_result_check"] = {"total": float(check["total"]), "strict_pass": bool(check["strict_pass"])}
    out["copy_reference"] = completion_text(result)
    return out


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/showcase")
    ap.add_argument("--out", default="data/showcase/toolcall")
    ap.add_argument("--skills", nargs="+", default=["design", "recovery"])
    ap.add_argument("--splits", nargs="+", default=list(DEFAULT_SPLITS))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--skip-tool-result", action="store_true",
                    help="write the tool-call trajectories without running the solver")
    args = ap.parse_args(argv)
    global _EXECUTE
    _EXECUTE = not args.skip_tool_result
    out_root = Path(args.out)
    manifest_path = out_root / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        manifest.setdefault("skills", {})
    else:
        manifest = {"format": "toolcall-v1", "skills": {}}
    with mp.get_context("fork").Pool(args.workers) as pool:
        for skill in args.skills:
            manifest["skills"].setdefault(skill, {})
            for split in args.splits:
                src = Path(args.data) / skill / f"{split}.jsonl"
                rows = read_jsonl(src)
                t0 = time.time()
                built = pool.map(_work, rows, chunksize=2)
                dst = out_root / skill / f"{split}.jsonl"
                write_jsonl(dst, built)
                dt = time.time() - t0
                strict = [b["tool_result_check"]["strict_pass"] for b in built] if _EXECUTE else []
                manifest["skills"][skill][split] = {
                    "n": len(built),
                    "path": str(dst),
                    "sha256": sha256_file(dst),
                    "bytes": dst.stat().st_size,
                    "source_path": str(src),
                    "source_sha256": sha256_file(src),
                    "tool": TOOL_FOR_SKILL[skill],
                    "tool_result_strict_rate": float(np.mean(strict)) if strict else None,
                    "tool_result_mean_total": float(np.mean([b["tool_result_check"]["total"] for b in built])) if built and _EXECUTE else None,
                    "prompt_tokens_approx": {
                        "p50": float(np.median([approx_token_count("\n".join(m["content"] for m in b["messages"])) for b in built])),
                        "max": float(max(approx_token_count("\n".join(m["content"] for m in b["messages"])) for b in built)),
                    },
                    "tool_result_tokens_approx": None if not _EXECUTE else {
                        "p50": float(np.median([approx_token_count(b["copy_reference"]) for b in built])),
                        "max": float(max(approx_token_count(b["copy_reference"]) for b in built)),
                    },
                    "tool_result_computed": bool(_EXECUTE),
                    "build_s": round(dt, 1),
                }
                e = manifest["skills"][skill][split]
                rate = e["tool_result_strict_rate"]
                rate_s = "skipped" if rate is None else f"{rate:.4f}"
                print(f"{skill}/{split}: {len(built)} rows in {dt:.0f}s; tool strict {rate_s}; sha256 {e['sha256']}", flush=True)
    manifest_path.write_text(json.dumps(manifest, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Evaluate a tool-calling policy on the design and recovery skills.

The policy gets the tool-calling prompt and generates up to ``--max-new-tokens``
tokens. The harness executes a valid tool call and the tool result is scored by
the unchanged verifier; a completion without a tool call is scored as the
answer itself.

``--oracle-caller`` skips the model and scores the tool result on every item.
It measures the ceiling of a policy that always calls the right tool.

    PYTHONPATH=.:src python scripts/showcase/eval_tool.py --oracle-caller --split dev
    PYTHONPATH=.:src python scripts/showcase/eval_tool.py --model runs/toolcall/sft/hf --split dev --engine vllm
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any

from labpt.showcase.datasets import load_split, write_jsonl
from labpt.showcase.env import verify_item
from labpt.showcase.evaluation import render_chat, summarize
from labpt.showcase.tools.harness import TOOL_FOR_SKILL, execute_tool, resolve_answer, tool_messages


def _oracle_item(row: dict) -> dict:
    skill = row["skill"]
    t0 = time.time()
    result = execute_tool(row, {"name": TOOL_FOR_SKILL[skill], "arguments": {}})
    v = verify_item(row, result)
    return {"id": row["id"], "skill": skill, "split": row["split"], "used_tool": True, "tool": TOOL_FOR_SKILL[skill],
            "strict_pass": bool(v["strict_pass"]), "total": float(v["total"]), "parsed": bool(v.get("parsed", True)),
            "tool_s": round(time.time() - t0, 3)}


def _score(row: dict, text: str) -> dict:
    res = resolve_answer(row, text, mode="tool_result")
    answer = res["answer"]
    v = verify_item(row, answer)
    return {"id": row["id"], "skill": row["skill"], "split": row["split"], "completion": text,
            "used_tool": bool(res["used_tool"]), "tool": res["tool"], "tool_error": res["error"],
            "strict_pass": bool(v["strict_pass"]), "total": float(v["total"]), "parsed": bool(v.get("parsed", True))}


def _score_pair(pair: tuple[dict, str]) -> dict:
    return _score(pair[0], pair[1])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None)
    ap.add_argument("--oracle-caller", action="store_true")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--data", default="data/showcase")
    ap.add_argument("--skills", nargs="+", default=["design", "recovery"])
    ap.add_argument("--splits", nargs="+", default=["dev"])
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--engine", default="auto")
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="results/showcase/toolcall_eval")
    args = ap.parse_args(argv)
    if bool(args.model) == bool(args.oracle_caller):
        ap.error("give exactly one of --model or --oracle-caller")
    tag = args.tag or ("oracle_caller" if args.oracle_caller else Path(args.model.rstrip("/")).name)
    model = tok = gen = None
    if args.model:
        from labpt.showcase.gen_engine import load_for_engine

        score_pool = mp.get_context('fork').Pool(args.workers)
        loaded = load_for_engine(args.model, args.engine)
        model, tok = loaded[0], loaded[1]
        gen = loaded[2] if len(loaded) > 2 else None
    report: dict[str, Any] = {"tag": tag, "model": args.model, "results": {}}
    for split in args.splits:
        for skill in args.skills:
            rows = load_split(args.data, skill, split, args.n)
            t0 = time.time()
            if args.oracle_caller:
                with mp.get_context("fork").Pool(args.workers) as pool:
                    recs = pool.map(_oracle_item, rows, chunksize=2)
            else:
                prompts = [render_chat(tok, tool_messages(r)) for r in rows]
                if gen is None:
                    from labpt.showcase.gen_engine import FastGenerator

                    gen = FastGenerator(model, tok, engine=args.engine, model_path=args.model, max_context=8192)
                outs = gen.generate(prompts, args.max_new_tokens, temperature=0.0, batch_size=args.batch_size)
                from labpt.showcase.gen_engine import engine_report

                status = engine_report()
                if args.engine == "vllm" and (status.get("used") != "vllm" or status.get("fallbacks")):
                    raise RuntimeError(f"evaluation did not use vLLM: {status}")
                if any(o[0].get("prompt_truncated") for o in outs):
                    raise RuntimeError(f"evaluation truncated prompts in {skill}/{split}")
                recs = score_pool.map(_score_pair, [(r, o[0]["text"]) for r, o in zip(rows, outs)], chunksize=2)
            path = Path(args.out) / tag / skill / f"{split}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            write_jsonl(path, recs)
            strict = sum(r["strict_pass"] for r in recs) / max(1, len(recs))
            calls = sum(r["used_tool"] for r in recs) / max(1, len(recs))
            report["results"][f"{skill}/{split}"] = {"n": len(recs), "strict": strict, "tool_call_rate": calls,
                                                     "mean_total": sum(r["total"] for r in recs) / max(1, len(recs)),
                                                     "wall_s": round(time.time() - t0, 1), "path": str(path)}
            print(f"{tag} {skill}/{split}: strict={strict:.4f} tool_call_rate={calls:.3f} n={len(recs)}", flush=True)
    if args.model:
        from labpt.showcase.gen_engine import close_engines, engine_report

        score_pool.close()
        score_pool.join()
        close_engines()
        report["engine_status"] = engine_report()
    outp = Path(args.out) / tag / "summary.json"
    outp.write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

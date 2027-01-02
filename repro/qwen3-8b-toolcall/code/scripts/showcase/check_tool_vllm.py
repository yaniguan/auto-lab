"""Start vLLM and generate from tool-calling prompts; fail if vLLM is unavailable."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from labpt.showcase.datasets import load_split
from labpt.showcase.evaluation import render_chat
from labpt.showcase.tools.harness import parse_tool_call, tool_messages


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu-mem", type=float, default=0.40)
    args = ap.parse_args()
    os.environ["LABPT_REQUIRE_VLLM"] = "1"

    from transformers import AutoTokenizer

    from labpt.showcase.gen_engine import VLLMCore

    tok = AutoTokenizer.from_pretrained(args.model)
    prompts = []
    for skill in ("design", "recovery"):
        for row in load_split("data/showcase", skill, "dev", 2):
            prompts.append(tok.encode(render_chat(tok, tool_messages(row)), add_special_tokens=False))
    t0 = time.time()
    core = VLLMCore(args.model, max_model_len=8192, gpu_memory_utilization=args.gpu_mem)
    try:
        out = core.generate(prompts, 96, temperature=0.0)
    finally:
        core.close()
    texts = [tok.decode(o[0]["ids"], skip_special_tokens=True) for o in out]
    report = {"model": args.model, "engine": "vllm", "ok": True, "wall_s": round(time.time() - t0, 2),
              "prompt_tokens": [len(p) for p in prompts], "completions": texts,
              "tool_calls": [parse_tool_call(t) is not None for t in texts]}
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

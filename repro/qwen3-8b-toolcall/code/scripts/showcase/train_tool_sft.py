"""Tool-calling SFT cold start for the design and recovery skills.

Same trainer as ``scripts/showcase/train_sft.py`` (completion-only loss, LoRA),
but the data comes from ``data/showcase/toolcall`` built by
``scripts/showcase/build_toolcall_data.py``: the prompt carries the tool
description and the completion is the tool call. The adapter is saved every
``--save-every`` steps.

    PYTHONPATH=.:src python scripts/showcase/train_tool_sft.py --model openai/gpt-oss-20b \
        --out runs/toolcall/sft --steps 400 --batch-size 16 --micro-batch-size 1 --lora --lr 2e-4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_sft import load_policy, nvtx_context  # noqa: E402

from labpt.showcase.tools.periodic_save import PeriodicAdapterSaver  # noqa: E402
from labpt.showcase.training import SFTTelemetry, load_chat_examples, peft_available, save_hf  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="data/showcase/toolcall")
    ap.add_argument("--skills", nargs="+", default=["design", "recovery"])
    ap.add_argument("--split", default="train_sft")
    ap.add_argument("--n-per-skill", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--micro-batch-size", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--max-length", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--lora", action="store_true")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--gradient-checkpointing", action="store_true")
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--nvtx", action="store_true")
    ap.add_argument("--tiny", action="store_true")
    args = ap.parse_args(argv)
    if args.lora and not peft_available():
        ap.error("--lora needs peft")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch

    from posttrain.sft import train_sft

    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model, tok = load_policy(args)
    examples = load_chat_examples(args.data, args.skills, args.split, tok, args.n_per_skill, args.seed)
    print(f"tool sft examples: {len(examples)} from {args.skills}", flush=True)
    profiler = None
    if args.profile:
        from labpt.profiling import make_torch_profiler

        profiler = make_torch_profiler(out / "profile")
        profiler.__enter__()
    meta = {"stage": "tool_sft", "model": args.model, "data": args.data, "skills": args.skills, "n_examples": len(examples),
            "steps": args.steps, "batch_size": args.batch_size, "micro_batch_size": args.micro_batch_size, "lr": args.lr,
            "max_length": args.max_length, "lora": args.lora, "lora_r": args.lora_r, "lora_alpha": args.lora_alpha,
            "save_every": args.save_every, "seed": args.seed}
    logger = SFTTelemetry(out / "steps.jsonl", examples, tok, batch_size=args.batch_size, seed=args.seed,
                          max_length=args.max_length, lr=args.lr, profiler=profiler, run_meta=meta)
    saver = PeriodicAdapterSaver(logger, model, tok, out, args.save_every)
    t0 = time.time()
    try:
        with nvtx_context(model, args.nvtx):
            res = train_sft(
                examples, steps=args.steps, batch_size=args.batch_size, micro_batch_size=args.micro_batch_size,
                lr=args.lr, warmup_ratio=args.warmup_ratio, lr_schedule="cosine", max_grad_norm=1.0,
                use_lora=args.lora, lora_r=args.lora_r, lora_alpha=args.lora_alpha, seed=args.seed,
                max_length=args.max_length, model=model, tokenizer=tok, checkpoint_path=str(out / "trainer.pt"),
                logger=saver,
            )
    finally:
        if profiler is not None:
            profiler.__exit__(None, None, None)
        logger.out.close()
    saver.model = res["model"]
    hf_dir = save_hf(res["model"], tok, out / "hf", adapter_dir=out / "adapter" if args.lora else None)
    summary = {**meta, "final_loss": res["final_loss"], "first_loss": res["losses"][0], "wall_s": round(time.time() - t0, 1),
               "hf_dir": str(hf_dir), "checkpoints": saver.saved}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"tool sft done: loss {summary['first_loss']:.4f} -> {summary['final_loss']:.4f} in {summary['wall_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

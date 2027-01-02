"""Tool-calling GRPO for the design and recovery skills.

Same trainer as ``scripts/showcase/train_grpo.py``. Differences:

* prompts are the tool-calling prompts from ``data/showcase/toolcall`` (built by
  ``scripts/showcase/build_toolcall_data.py``), while the verifier still scores
  against the original rows in ``data/showcase`` (same ids);
* a completion that is a valid tool call is executed by the harness, and the
  reward is the verifier score of the tool result; any other completion is
  scored as the answer itself;
* generation stops at the end of a tool call is not required: the completion is
  short (about 20 tokens), so ``--max-new-tokens`` defaults to 96;
* the adapter is saved every ``--save-every`` steps.

    PYTHONPATH=.:src python scripts/showcase/train_tool_grpo.py --sft runs/toolcall/sft/hf \
        --init-adapter runs/toolcall/sft/adapter --lora --out runs/toolcall/grpo_s0 --steps 100
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_grpo import load_adapter_policy, load_policy  # noqa: E402

from labpt.showcase.datasets import load_split  # noqa: E402
from labpt.showcase.evaluation import render_chat  # noqa: E402
from labpt.showcase.gen_engine import CLI_ENGINES, engine_report  # noqa: E402
from labpt.showcase.telemetry import ZeroVarianceMonitor  # noqa: E402
from labpt.showcase.tools.harness import resolve_answer, tool_messages  # noqa: E402
from labpt.showcase.tools.periodic_save import PeriodicAdapterSaver  # noqa: E402
from labpt.showcase.training import GRPOTelemetry, RewardRecorder, ZeroVarianceAbort, make_reward_fn, save_hf  # noqa: E402


def load_tool_prompts(data: str, tool_data: str, skills: list[str], tok: Any, split: str, n_per_skill: int | None, seed: int):
    out = []
    for skill in skills:
        rows = {r["id"]: r for r in load_split(data, skill, split)}
        trows = load_split(tool_data, skill, split)
        if n_per_skill:
            trows = trows[:n_per_skill]
        for t in trows:
            row = rows[t["id"]]
            out.append({"prompt": render_chat(tok, tool_messages(row)), "row": row, "skill": skill, "id": row["id"]})
    random.Random(f"toolcall-grpo:{seed}").shuffle(out)
    return out


def make_tool_reward_fn(reward: str, recorder: RewardRecorder, stats: dict[str, int]):
    base = make_reward_fn(reward, recorder)

    def reward_fn(prompt: str, completion: str, meta):
        res = resolve_answer(meta["row"], completion, mode="tool_result")
        stats["tool_calls"] = stats.get("tool_calls", 0) + int(res["used_tool"])
        stats["completions"] = stats.get("completions", 0) + 1
        answer = res["answer"]
        if not isinstance(answer, str):
            answer = json.dumps(answer, separators=(",", ":"))
        return base(prompt, answer, meta)

    return reward_fn


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sft", required=True, help="merged SFT checkpoint (HF format)")
    ap.add_argument("--init-adapter", default=None)
    ap.add_argument("--lora", action="store_true")
    ap.add_argument("--lora-r", type=int, default=None)
    ap.add_argument("--lora-alpha", type=int, default=None)
    ap.add_argument("--data", default="data/showcase")
    ap.add_argument("--tool-data", default="data/showcase/toolcall")
    ap.add_argument("--skills", nargs="+", default=["design", "recovery"])
    ap.add_argument("--split", default="train_grpo")
    ap.add_argument("--n-per-skill", type=int, default=None)
    ap.add_argument("--reward", default="true", choices=("true", "format"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--prompts-per-step", type=int, default=8)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--kl-coef", type=float, default=0.01)
    ap.add_argument("--micro-batch-size", type=int, default=1)
    ap.add_argument("--engine", default="auto", choices=CLI_ENGINES)
    ap.add_argument("--vllm-gpu-mem", type=float, default=0.30)
    ap.add_argument("--rollout-max-context", type=int, default=8192)
    ap.add_argument("--rollout-batch-tokens", type=int, default=16384)
    ap.add_argument("--resample-rounds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--gradient-checkpointing", action="store_true")
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--tiny", action="store_true")
    args = ap.parse_args(argv)

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch

    import posttrain.rl_common as rl_common
    from posttrain.grpo import train_grpo

    rl_common.ROLLOUT_MAX_CONTEXT = int(args.rollout_max_context)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    import labpt.showcase.tools.parallel_tools as parallel_tools
    workers = int(os.environ.get("LABPT_TOOL_WORKERS", "0"))
    if workers > 0:
        parallel_tools.install(workers)
    if args.lora and args.init_adapter:
        model, tok = load_adapter_policy(args)
    else:
        model, tok = load_policy(args)
        if args.lora:
            from posttrain.batching import maybe_lora

            model = maybe_lora(model, True, r=args.lora_r, lora_alpha=args.lora_alpha)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    engine = None
    if args.engine != "legacy":
        from labpt.showcase.gen_engine import install_rollout_engine

        engine = install_rollout_engine(args.engine, model_path=args.sft, gpu_memory_utilization=args.vllm_gpu_mem,
                                        max_batch_tokens=args.rollout_batch_tokens)
    prompts = load_tool_prompts(args.data, args.tool_data, args.skills, tok, args.split, args.n_per_skill, args.seed)
    if not prompts:
        raise SystemExit("no GRPO prompts selected")
    recorder = RewardRecorder()
    stats: dict[str, int] = {}
    reward_fn = make_tool_reward_fn(args.reward, recorder, stats)
    profiler = None
    if args.profile:
        from labpt.profiling import make_torch_profiler

        profiler = make_torch_profiler(out / "profile")
        profiler.__enter__()
    meta = {"stage": "tool_grpo", "sft": args.sft, "reward": args.reward, "skills": args.skills, "n_prompts": len(prompts),
            "steps": args.steps, "prompts_per_step": args.prompts_per_step, "group_size": args.group_size,
            "max_new_tokens": args.max_new_tokens, "lr": args.lr, "kl_coef": args.kl_coef, "lora": args.lora,
            "init_adapter": args.init_adapter, "save_every": args.save_every, "seed": args.seed,
            "engine": engine.engine if engine is not None else "legacy"}
    monitor = ZeroVarianceMonitor(0.30, 20)
    logger = GRPOTelemetry(out / "steps.jsonl", recorder, group_size=args.group_size, max_new_tokens=args.max_new_tokens,
                           monitor=monitor, profiler=profiler, run_meta=meta)
    saver = PeriodicAdapterSaver(logger, model, tok, out, args.save_every)
    t0 = time.time()
    status, res = "completed", None
    try:
        with logger.patch_trainer():
            res = train_grpo(
                prompts, reward_fn,
                kl_coef=args.kl_coef, group_size=args.group_size, prompts_per_step=args.prompts_per_step,
                dynamic_sampling=True, dynamic_sampling_max_rounds=args.resample_rounds,
                micro_batch_size=args.micro_batch_size,
                max_new_tokens=args.max_new_tokens, temperature=args.temperature, steps=args.steps, lr=args.lr,
                seed=args.seed, model=model, tokenizer=tok, checkpoint_path=str(out / "trainer.pt"), logger=saver,
            )
    except ZeroVarianceAbort as exc:
        status = f"aborted: {exc}"
    finally:
        if profiler is not None:
            profiler.__exit__(None, None, None)
        logger.out.close()
    if workers > 0:
        parallel_tools.close()
    if engine is not None:
        engine.close()
    final_model = res["model"] if res else model
    hf_dir = save_hf(final_model, tok, out / "hf", adapter_dir=out / "adapter" if args.lora else None)
    summary = {**meta, "status": status, "wall_s": round(time.time() - t0, 1), "hf_dir": str(hf_dir),
               "tool_call_stats": stats, "checkpoints": saver.saved, "engine_status": engine_report()}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"tool grpo {status}: {summary['wall_s']}s; tool calls {stats}", flush=True)
    return 0 if status == "completed" else 3


if __name__ == "__main__":
    sys.exit(main())

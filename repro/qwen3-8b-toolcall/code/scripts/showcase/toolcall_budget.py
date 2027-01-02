"""Project the cost of the remaining tool-calling round from measured step times."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

RES = Path("results/showcase/toolcall")
RUNS = Path("runs/showcase/toolcall")


def steps(name: str) -> list[dict]:
    p = RUNS / name / "steps.jsonl"
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if d.get("type") != "run_meta" and d.get("step") is not None:
            out.append(d)
    return out


def duration(name: str) -> float | None:
    p = RUNS / name / "steps.jsonl"
    rows = steps(name)
    if not rows:
        return None
    # Use the recorded wall clock of the corresponding stage when available,
    # otherwise sum per-step times.
    stage = {"sft": "tool_sft", "grpo_s0": "tool_grpo_s0", "grpo_s1": "tool_grpo_s1"}.get(name)
    if stage:
        a = RES / "stages" / (stage + ".started")
        b = RES / "stages" / (stage + ".done")
        if a.exists() and b.exists():
            return (float(b.read_text()) - float(a.read_text())) / len(rows)
    vals = []
    for d in rows[1:] or rows:
        if isinstance(d.get("step_time_s"), (int, float)):
            vals.append(float(d["step_time_s"]))
        elif d.get("stage") == "sft" and isinstance(d.get("train_s"), (int, float)):
            vals.append(float(d["train_s"]))
    return statistics.median(vals) if vals else None


def stage_wall(stage: str) -> float | None:
    a = RES / "stages" / (stage + ".started")
    b = RES / "stages" / (stage + ".done")
    if a.exists() and b.exists():
        return float(b.read_text()) - float(a.read_text())
    return None


def finished(stage: str) -> bool:
    return (RES / "stages" / (stage + ".done")).exists() or (RES / "stages" / (stage + ".skipped")).exists()


def projection(include_second: bool = True) -> dict:
    price = float(os.environ.get("PRICE_PER_HOUR", "4.89"))
    start_file = RES / "stages" / "JOB_START"
    start = float(os.environ.get("JOB_START_EPOCH") or (start_file.read_text() if start_file.exists() else time.time()))
    spent = (time.time() - start) / 3600 * price
    g = duration("grpo_s0") or duration("profile_grpo_torch") or duration("profile_grpo") or 135.0
    ev = stage_wall("tool_sft_eval") or 1200.0
    remaining = 300.0  # final backup margin
    parts = {}
    if not finished("tool_sft"):
        n = len(steps("sft"))
        parts["tool_sft"] = max(0, 300 - n) * (duration("sft") or 16.5)
    if not finished("tool_sft_eval"):
        parts["tool_sft_eval"] = ev
    if not finished("profile"):
        p = 1500.0
        if (RES / "stages" / "profile.started").exists():
            p = max(300.0, p - (time.time() - float((RES / "stages" / "profile.started").read_text())))
        parts["profile"] = p
    for seed in (0, 1):
        if seed == 1 and not include_second:
            continue
        train = f"tool_grpo_s{seed}"
        if not finished(train):
            n = len(steps(f"grpo_s{seed}"))
            parts[train] = max(0, 100 - n) * g + 180.0
        if not finished(f"tool_grpo_s{seed}_eval"):
            parts[f"tool_grpo_s{seed}_eval"] = ev
    remaining += sum(parts.values())
    return {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "spent_usd": round(spent, 2),
            "grpo_seconds_per_step": round(g, 2),
            "remaining_hours": {k: round(v / 3600, 3) for k, v in parts.items()},
            "projected_total_usd": round(spent + remaining / 3600 * price, 2)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--decide-second-seed", action="store_true")
    ap.add_argument("--limit-usd", type=float, default=55.0)
    args = ap.parse_args()
    both = projection(True)
    one = projection(False)
    drop = both["projected_total_usd"] > args.limit_usd
    out = {"with_second_seed": both, "without_second_seed": one, "limit_usd": args.limit_usd,
           "drop_second_seed": drop}
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "budget_projection.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    if args.decide_second_seed and drop:
        return 10
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

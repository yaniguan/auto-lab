#!/usr/bin/env python3
"""1 Hz nvidia-smi sampler (the same fields the original runs recorded), written as JSON lines.

    python3 repro/common/gpu_monitor.py --out runs/x/profile/nvidia_smi.jsonl [--interval 1.0]
    python3 repro/common/gpu_monitor.py --summarize runs/x/profile/nvidia_smi.jsonl

Stops on SIGTERM. --summarize prints sample count, mean/max utilization and peak memory.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time


def sample() -> dict | None:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--id=0", "--query-gpu=utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return None
    parts = [p.strip() for p in r.stdout.strip().split(",")]
    if len(parts) < 3:
        return None
    try:
        return {"utilization_pct": float(parts[0]), "memory_used_mib": float(parts[1]),
                "memory_total_mib": float(parts[2])}
    except ValueError:
        return None


def summarize(path: str) -> dict:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        return {"samples": 0}
    util = [r["utilization_pct"] for r in rows]
    return {"samples": len(rows), "gpu_util_mean_pct": round(sum(util) / len(util), 2),
            "gpu_util_max_pct": max(util), "gpu_mem_peak_mib": max(r["memory_used_mib"] for r in rows),
            "duration_s": rows[-1]["t_s"] - rows[0]["t_s"]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out")
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--summarize")
    args = ap.parse_args()
    if args.summarize:
        print(json.dumps(summarize(args.summarize), indent=2))
        return 0
    if not args.out:
        ap.error("--out is required")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))
    t0 = time.perf_counter()
    with open(args.out, "a", encoding="utf-8") as fh:
        while not stop["flag"]:
            rec = sample()
            if rec is not None:
                rec = {"t_s": round(time.perf_counter() - t0, 3), "epoch": round(time.time(), 1), **rec}
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
            time.sleep(args.interval)
    return 0


if __name__ == "__main__":
    sys.exit(main())

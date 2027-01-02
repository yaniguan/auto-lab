#!/usr/bin/env python3
import json, os, runpy, sys, time
from pathlib import Path
import torch
from labpt import profiling

def reduced_profiler(out_dir, **kwargs):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cpu_only = os.environ.get("PROFILE_CPU_ONLY") == "1"
    activities = [torch.profiler.ProfilerActivity.CPU]
    if torch.cuda.is_available() and not cpu_only:
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    def save(p):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        print("short profiler: saving trace", flush=True)
        (out_dir / "top_ops.txt").write_text(
            p.key_averages().table(sort_by="self_cpu_time_total", row_limit=25))
        p.export_chrome_trace(str(out_dir / "trace.json"))
        (out_dir / "capture.json").write_text(json.dumps({
            "activities": [str(a) for a in activities],
            "record_shapes": False, "profile_memory": False, "with_stack": False,
            "nvtx": False, "wait": int(os.environ.get("PROFILE_WAIT", "1")),
            "warmup": 0, "active": 1, "torch": torch.__version__,
            "cuda": torch.version.cuda, "command": sys.argv
        }, indent=2) + "\n")
        print("short profiler: trace saved", flush=True)

    wait = int(os.environ.get("PROFILE_WAIT", "1"))
    return torch.profiler.profile(
        activities=activities,
        schedule=torch.profiler.schedule(wait=wait, warmup=0, active=1, repeat=1),
        on_trace_ready=save, record_shapes=False, profile_memory=False, with_stack=False)

if __name__ == "__main__":
    profiling.make_torch_profiler = reduced_profiler
    script = sys.argv[1]
    sys.argv = [script] + sys.argv[2:]
    sys.path.insert(0, str(Path(script).resolve().parent))
    runpy.run_path(script, run_name="__main__")

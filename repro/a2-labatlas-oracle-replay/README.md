# Job A2: LabAtlas 44-Task Full Oracle Replay

## Summary
Runs the complete 44-task LabAtlas oracle replay suite inside NVIDIA Isaac Sim 6.2.0 via Harbor 0.23.0 on a single RTX A6000 GPU.

- **Hardware**: 1x NVIDIA RTX A6000 (48 GB VRAM)
- **Wall time**: 7.48 hours with 3 tasks running concurrently (`reference/a2_summary.json`: `concurrency: 3`, mean trial wall time 1740.5 s). `run.sh` replays one task at a time by default; pass `--concurrency 3` to match the recorded setting (44 sequential trials at the recorded mean take about 21.3 h).
- **Headline result**: 44/44 tasks scored, 36/44 at reward = 1.0, mean reward = 0.9113

## Pinned Sources and Licenses
- yaniguan/auto-lab (MIT): commit fa42c35b2bf7b6542103c2bd621420d587020196 (PR #46 at a4c810c)
- CSU-JPG/LabAtlas (Apache-2.0): commit 18bf059d4edd5a1cf1ab28050ed727d0aee459bd (cloned automatically by run.sh)
- labatlas-isaac:6.2.0 (NVIDIA Isaac Sim license; not redistributed)

## Commands
    python3 repro/a2-labatlas-oracle-replay/check_cpu.py
    bash repro/a2-labatlas-oracle-replay/run.sh --dry-run
    bash repro/a2-labatlas-oracle-replay/run.sh --out repro/a2-labatlas-oracle-replay/runs/repro
    python3 repro/a2-labatlas-oracle-replay/verify.py --run-dir repro/a2-labatlas-oracle-replay/runs/repro

## Known Gaps and Differences from Original Run
1. **Nsight Systems capture crash fixed**: In the original A2 run, optional Nsight capture failed with NameError (name '_annotate' is not defined) in sitecustomize.py. code/sitecustomize.py defines _annotate() cleanly with safe ctypes NVTX loading and try/except guards, and is verified by check_cpu.py.
2. **Evidence lookup**: Uses code/find_evidence.py (same fix as Job A1).

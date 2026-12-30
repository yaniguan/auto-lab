# Job A1: LabAtlas Setup Check and Task 003 Oracle Replay

## Summary
Verifies the NVIDIA Isaac Sim 6.2.0 + Harbor 0.23.0 + LabAtlas container stack on a single RTX A6000 GPU and runs the oracle replay on task 003.

- **Hardware**: 1x NVIDIA RTX A6000 (48 GB VRAM), Ubuntu 22.04, NVIDIA driver 580.105.08
- **Wall time**: 35m 12s (2112 s)
- **Estimated cost**: $1.20 on Lambda Cloud
- **Headline result**: Task 003 oracle replay passed with reward = 1.0

## Pinned Sources and Licenses
- yaniguan/auto-lab (MIT): commit fa42c35b2bf7b6542103c2bd621420d587020196 (PR #46 fix at a4c810c)
- CSU-JPG/LabAtlas (Apache-2.0): commit 18bf059d4edd5a1cf1ab28050ed727d0aee459bd (cloned automatically by run.sh)
- labatlas-isaac:6.2.0 (NVIDIA Isaac Sim license; not redistributed)
- Harbor 0.23.0

## Commands
    python3 repro/a1-labatlas-setup/check_cpu.py
    bash repro/a1-labatlas-setup/run.sh --dry-run
    bash repro/a1-labatlas-setup/run.sh --out repro/a1-labatlas-setup/runs/repro
    python3 repro/a1-labatlas-setup/verify.py --run-dir repro/a1-labatlas-setup/runs/repro

## Known Gaps and Differences from Original Run
1. **Vulkan driver mismatch**: On NVIDIA driver 580.105.08, Isaac Sim failed with VK_ERROR_INCOMPATIBLE_DRIVER until libnvidia-gl-580-server was installed and /etc/cdi/nvidia.yaml was regenerated. run.sh checks for this package up front.
2. **Evidence lookup glob**: The original script missed nested Harbor output directories. code/find_evidence.py uses recursive rglob("reward.txt").

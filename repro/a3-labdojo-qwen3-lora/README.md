# Job A3: LabDojo Qwen3-1.7B LoRA SFT -> Multi-Turn GRPO

## Summary
Trains Qwen/Qwen3-1.7B with LoRA (r=16, alpha=32) on 20 replay-verified LabDojo dev demonstrations (65 SFT rows, seeds 0-3), followed by 50 steps of multi-turn GRPO across 3 training seeds (0, 1, 2) on a single RTX A6000 GPU.

- **Hardware**: 1x NVIDIA RTX A6000 (48 GB VRAM), PyTorch 2.11.0+cu128, Python 3.12.16
- **Headline result**: Held-out strict pass (30 episodes across 3 seeds): **9/30** before SFT -> **14/30** after SFT -> **14/30** after GRPO (245/300 zero-variance GRPO groups).

## Pinned Sources and Licenses
- yaniguan/labbench-posttrain (MIT): commit ebef2451c74972ce6aed12d3fe2df6260899c941 (vendored in code/)
- ZIRAN-Intelligence/LabDojo (PolyForm Noncommercial 1.0.0 software; CC BY-NC 4.0 docs/3D assets): commit 840ac363757a082421c2ea2e1c584ecc3aaf1286 -- **NOT vendored**; cloned automatically by run.sh
- Qwen/Qwen3-1.7B (Apache-2.0): downloaded from Hugging Face on demand

## Commands
    python3 repro/a3-labdojo-qwen3-lora/check_cpu.py
    bash repro/a3-labdojo-qwen3-lora/run.sh --dry-run
    bash repro/a3-labdojo-qwen3-lora/run.sh --out repro/a3-labdojo-qwen3-lora/runs/repro
    python3 repro/a3-labdojo-qwen3-lora/verify.py --run-dir repro/a3-labdojo-qwen3-lora/runs/repro

## Known Gaps
1. **Original LoRA adapter weights not preserved**: The 3 trained adapter_model.safetensors files (69.8 MB each) were not downloaded before instance termination. Re-running run.sh trains fresh LoRA weights from the exact same pinned commits, seeds, and hyperparameters.
2. **Non-commercial dependency**: LabDojo is PolyForm Noncommercial 1.0.0 / CC BY-NC 4.0 and is therefore never vendored in this MIT repository.

## Environment
- `env/requirements.txt` pins `torch==2.11.0+cu128`, the build recorded in `reference/summary.json` (CUDA 12.8; compiled for sm_75 to sm_120, which covers the RTX A6000; V100 is not supported). `make_venv` fails if the installed build differs.
- `code/posttrain/rewards.py` imports `bioenvs` (not vendored) only inside `BioEnvReward.__init__`; A3 scores rollouts with `LabDojoVerifiedReward` (`code/posttrain/labdojo_bridge.py`) and never creates a `BioEnvReward`. This exception is recorded in `repro/common/check_entrypoints.py` (`OPTIONAL`).

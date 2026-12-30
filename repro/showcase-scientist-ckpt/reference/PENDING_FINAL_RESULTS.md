# Pending Final Reference Results

The live H100 SXM 80GB 4B retry (`labbench-posttrain@4c614ef`, `Qwen/Qwen3-4B`, `pilot_cap_usd=35`, `total_cap_usd=100`) is currently running `pilot_sft` (`$13.86` cumulative spend as of 2026-12-30 14:48 PST).

Snapshot contents included now:
- Vendored MIT code from `labbench-posttrain@4c614ef38f5030664ea0c41510e34342711db7fc` (`feat/autolab-scientist-checkpoints`)
- `configs/pilot.yaml` and `configs/full.yaml` (Qwen3-4B LoRA SFT + GRPO)
- `configs/hf_revisions.json` pinning `Qwen/Qwen3-4B@1cfa9a7`, `Qwen/Qwen3-8B@b968826`, and `Qwen/Qwen2.5-7B-Instruct@a09a354`
- `env/requirements-lock.txt` and `reference/pip_freeze_and_hardware.txt`
- `reference/dataset_sha256.txt` matching `showcase_data_v1.tgz` on Release `repro-gpu-v1`

Final pilot/full SFT and GRPO metrics will be added once the live H100 run completes.

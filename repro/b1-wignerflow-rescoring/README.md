# Job B1: WignerFlow Argon Rescoring under PR #128 System-Aware Overlap Rule

## Summary
Rescores WignerFlow Lennard-Jones argon checkpoints under the PR #128 system-aware overlap rule on a single RTX A6000 GPU.

- **Hardware**: 1x NVIDIA RTX A6000 (48 GB VRAM)
- **Wall time**: Graceful stop before 18-hour cap (exit code 75)
- **Estimated cost**: $18.04 on Lambda Cloud
- **Headline result**: **17/24** rows completed with 0 overlap crashes; headline priority rows (h100_v1/eval, B_S3a_seed3/eval, B_S3a_seed4/eval) all pass.

## Pinned Sources and Licenses
- yaniguan/WignerFlow (Apache-2.0): commit 7ef3d9a878778907537ba85cbf9cb6221ef5faf8 (code, configs, and scripts vendored in code/)
- Release asset wignerflow_b1_ckpts_local.tar.gz (48 MB, Apache-2.0): staged on GitHub Release repro-gpu-v1

## Commands
    python3 repro/b1-wignerflow-rescoring/check_cpu.py
    bash repro/b1-wignerflow-rescoring/run.sh --dry-run
    bash repro/b1-wignerflow-rescoring/run.sh --out repro/b1-wignerflow-rescoring/runs/repro [--inputs-tar wf_b1_inputs.tar]
    python3 repro/b1-wignerflow-rescoring/verify.py --run-dir repro/b1-wignerflow-rescoring/runs/repro

## Known Gaps
1. **7/24 rows unrun**: Hit the graceful 18-hour cap (exit code 75). Remaining rows: B_S3a_seed1/eval_step10000_gpu_energy, B_S3a_seed2/eval, B_S3a_seed5/eval, B_S3a_stable_ft/eval, distill_1step/eval, distill_2step/eval, distill_4step_teacher/eval.
2. **Checkpoint archive gap**: The 3 locally staged checkpoints (48 MB compressed) are published on GitHub Release repro-gpu-v1. The full 1.61 GB wf_b1_inputs.tar archive (containing all 17+ historical checkpoints and traj_008.h5 / traj_009.h5) is not yet mirrored to the public release; supply it via --inputs-tar or regenerate argon trajectories with code/scripts/gen_argon.py and retrain via code/scripts/train.py.
3. **cpu_reduced checksum mismatch**: Recorded in reference/checkpoint_checks.json.

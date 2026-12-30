# Job B1: WignerFlow Argon Rescoring under PR #128 System-Aware Overlap Rule

## Summary
Rescores WignerFlow Lennard-Jones argon checkpoints under the PR #128 system-aware overlap rule on a single RTX A6000 GPU.

- **Hardware**: 1x NVIDIA RTX A6000 (48 GB VRAM)
- **Wall time**: Graceful stop before 18-hour cap (exit code 75)
- **Estimated cost**: $18.04 on Lambda Cloud
- **Headline result**: **17/24** rows completed with 0 overlap crashes; headline priority rows (h100_v1/eval, B_S3a_seed3/eval, B_S3a_seed4/eval) all pass.

## Pinned Sources and Licenses
- yaniguan/WignerFlow (Apache-2.0): commit 7ef3d9a878778907537ba85cbf9cb6221ef5faf8 (code, configs, and scripts vendored in code/)
- Public checkpoints (argon_flow_v0.pt and argon_flow_v1_cpu_reduced.pt, Apache-2.0): fetched automatically from yaniguan/WignerFlow@7ef3d9a via configs/public_ckpts_manifest.json with SHA-256 verification.
- Release asset wignerflow_b1_ckpts_local.tar.gz (48 MB, Apache-2.0): staged on GitHub Release repro-gpu-v1 (note: these 3 locally staged snapshots are earlier checkpoints whose SHA-256s differ from checkpoint_checks.json).

## Commands
    python3 repro/b1-wignerflow-rescoring/check_cpu.py
    bash repro/b1-wignerflow-rescoring/run.sh --dry-run
    bash repro/b1-wignerflow-rescoring/run.sh --out repro/b1-wignerflow-rescoring/runs/repro [--inputs-tar wf_b1_inputs.tar]
    python3 repro/b1-wignerflow-rescoring/verify.py --run-dir repro/b1-wignerflow-rescoring/runs/repro --mode public  # or --mode full with --inputs-tar

## Checkpoint Verification and Known Gaps
1. **cpu_reduced checkpoints verified (no checksum mismatch)**: Both checkpoints/argon_flow_v0.pt (4c8e035e...) and checkpoints/argon_flow_v1_cpu_reduced.pt (ff3d4cf1...) passed sha256_ok=true in reference/checkpoint_checks.json and match yaniguan/WignerFlow@7ef3d9a exactly. The row cpu_reduced/v1 has verdict=fail on the physics evaluation criteria (it is a 1000-step CPU-reduced checkpoint), not a checksum mismatch.
2. **7/24 rows unrun**: Hit the graceful 18-hour cap (exit code 75). Remaining rows: B_S3a_seed1/eval_step10000_gpu_energy, B_S3a_seed2/eval, B_S3a_seed5/eval, B_S3a_stable_ft/eval, distill_1step/eval, distill_2step/eval, distill_4step_teacher/eval.
3. **wf_b1_inputs.tar (1.61 GB) archive gap**: The full 1.61 GB tarball containing the remaining 14 completed rows' historical checkpoints and data/argon/{traj_008.h5,traj_009.h5} currently resides on private cloud storage above the 100 MB automated transfer cap and has not yet been uploaded to GitHub Release repro-gpu-v1. Supply it via --inputs-tar wf_b1_inputs.tar once uploaded, or regenerate argon trajectories with code/scripts/gen_data.py and retrain via code/equitraj/train.py.

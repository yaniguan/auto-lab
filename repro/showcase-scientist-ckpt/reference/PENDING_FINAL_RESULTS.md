# Final H100 Results: Pending

As of 2026-12-30, the H100 SXM5 showcase run (commit 85e6693c8a9ef441a23cbf258941c41e90f1117c, branch feat/autolab-scientist-checkpoints) is actively executing in the pilot_sft stage on 1x NVIDIA H100 80GB HBM3.

Everything needed to reproduce the run identically is already captured here:
- Exact MIT code snapshot (code/)
- Exact YAML configs (configs/pilot.yaml, configs/full.yaml)
- Exact Python package lockfile and hardware spec (env/requirements-lock.txt, env/pip_freeze_and_hardware.txt)
- Exact dataset sha256 checksums (reference/dataset_sha256.txt), dataset manifest (reference/dataset_manifest.json), deterministic generator (code/scripts/showcase/build_datasets.py), and prebuilt archive showcase_data_v1.tgz on GitHub Release repro-gpu-v1.

Once the H100 run completes, place final summary JSONs and evaluation tables in this reference/ directory and extend verify.py with the final metric tolerances.

# Job B1: WignerFlow Argon r109 Rescoring

## Summary
Rescoring of 24 WignerFlow argon checkpoints under the PR #128 system-aware overlap rule (`yaniguan/WignerFlow@7ef3d9a`, Apache-2.0 license). On 1x RTX A6000 (18 h graceful cap, `rc=75`, `$18.04`), 17/24 rows completed with 0 overlap crashes, including all 3 headline priority rows (`h100_v1/eval`, `B_S3a_seed3/eval`, `B_S3a_seed4/eval`).

## Quickstart
```bash
# CPU-only check (syntax, manifests, config schema, README hash consistency, secret scan)
python3 repro/b1-wignerflow-rescoring/check_cpu.py

# Dry run (prints every command without executing)
bash repro/b1-wignerflow-rescoring/run.sh --dry-run

# Public-checkpoint smoke check (no private archive; evaluates the 2 public checkpoints on regenerated synthetic argon data)
# NOTE: This smoke check verifies environment, code, and the 2 public checkpoints; it does NOT reproduce the 17 historical B1 rows.
bash repro/b1-wignerflow-rescoring/run.sh --out repro/b1-wignerflow-rescoring/runs/smoke
python3 repro/b1-wignerflow-rescoring/verify.py --run-dir repro/b1-wignerflow-rescoring/runs/smoke --mode public-smoke

# Full 17/24-row reproduction (requires wf_b1_inputs.tar, 1.61 GB -- see Remaining Input Gap below)
bash repro/b1-wignerflow-rescoring/run.sh --inputs-tar /path/to/wf_b1_inputs.tar --out repro/b1-wignerflow-rescoring/runs/full
python3 repro/b1-wignerflow-rescoring/verify.py --run-dir repro/b1-wignerflow-rescoring/runs/full --mode full
```

## Checksum Verification Note (`cpu_reduced`)
Both public checkpoints fetched by `configs/public_ckpts_manifest.json` from `yaniguan/WignerFlow@7ef3d9a` match `reference/checkpoint_checks.json` with `sha256_ok: true`:
- `checkpoints/argon_flow_v0.pt` (`4c8e035ee177bb8ad7d9abe45a95d047b5e5d49996ad8a38bff9ae9619ec3372`)
- `checkpoints/argon_flow_v1_cpu_reduced.pt` (`ff3d4cf1552e1ae4a6851c661adbe7007f292e32c5392b5518e1f81837e8717f`)

`cpu_reduced/v1` failed the physics stability verdict in B1, not a checksum check. Separately, three local checkpoint snapshots staged outside `wf_b1_inputs.tar` had different SHA-256 digests than `checkpoint_checks.json` and are excluded from this reproducibility bundle.

## Remaining Input Gap (`wf_b1_inputs.tar`)
Full 17/24-row B1 reproduction requires `wf_b1_inputs.tar` (1.61 GB), which bundles the historical checkpoints for the remaining 14 completed rows plus the reference trajectories `data/argon/traj_008.h5` and `data/argon/traj_009.h5`.
- **Origin**: UCLA Hoffman2 project and scratch storage.
- **Current location**: Private Google Drive (`wf_b1_inputs.tar`, 1.61 GB).
- **Why not mirrored yet**: Automated Drive transfer is capped at 100 MB per file, no SSH key to Hoffman2 is present on the build host, and the owner's computer is offline. Once `wf_b1_inputs.tar` is uploaded (split under 2 GB if needed) to GitHub Release `repro-gpu-v1` or supplied via `--inputs-tar`, full 17/24-row rescoring runs end-to-end.

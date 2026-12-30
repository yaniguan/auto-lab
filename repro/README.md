# Reproducible GPU Jobs Bundle (auto-lab/repro)

Self-contained reproducibility bundle for the GPU experiments in the `auto-lab` ecosystem. Every job below has a single entry script (`run.sh`), a CPU-only verification script (`check_cpu.py`), a post-run comparison script (`verify.py`), pinned dependencies, exact commit hashes, and sanitized reference outputs.

## Quick Start (CPU-Only Verification, No GPU or Network Required)

Run from either the repository root or inside `repro/`:

```bash
bash repro/common/check_all_cpu.sh
```

This checks:
1. `bash -n` on every shell script and Python byte-compilation on every `.py` file under `repro/`.
2. `check_cpu.py` for all 8 jobs (file `SHA256SUMS`, headline metric recomputation from `reference/`, `verify.py` accept/reject self-tests, and `run.sh --dry-run` from both the repo root and `repro/`).
3. `repro/common/scan_secrets.py` (secrets, private paths, IPs, instance IDs, emails, non-ASCII text, file size limits, and forbidden binary artifacts).

## Job Matrix

| Job | Directory | GPU & VRAM | Wall Time | Est. Cost | Status | Headline Result | Entry Command |
|---|---|---|---|---|---|---|---|
| **A1** | `repro/a1-labatlas-setup/` | 1x RTX A6000 (48 GB) | 35m 12s | $1.20 | Complete | Task 003 oracle replay passed (`reward = 1.0`) | `bash repro/a1-labatlas-setup/run.sh` |
| **A2** | `repro/a2-labatlas-oracle-replay/` | 1x RTX A6000 (48 GB) | 7.48 h | $8.20 | Complete | 44/44 scored, 36/44 at 1.0, mean reward `0.9113` | `bash repro/a2-labatlas-oracle-replay/run.sh` |
| **A3** | `repro/a3-labdojo-qwen3-lora/` | 1x RTX A6000 (48 GB) | ~2.5 h | ~$3.00 | Complete | Held-out strict pass (3 seeds): 9/30 base -> 14/30 SFT -> 14/30 GRPO | `bash repro/a3-labdojo-qwen3-lora/run.sh` |
| **B1** | `repro/b1-wignerflow-rescoring/` | 1x RTX A6000 (48 GB) | 18 h cap | $18.04 | 17/24 rows (rc=75) | 0 overlap crashes; headline rows (`h100_v1`, `B_S3a_seed3/4`) pass | `bash repro/b1-wignerflow-rescoring/run.sh` |
| **B11** | `repro/b11-gdpo-trajectory/` | 1x RTX A6000 (48 GB) | ~6 h | ~$7.00 | Complete + 1792 reeval | 3 seeds x 3 arms; 9 checkpoints published on release `repro-gpu-v1` | `bash repro/b11-gdpo-trajectory/run.sh` |
| **Showcase** | `repro/showcase-scientist-ckpt/` | 1x H100 80GB HBM3 | In progress | Budget $94 | Running (`pilot_sft`) | Full code, configs, lockfile, and dataset checksums pinned; final metrics pending | `bash repro/showcase-scientist-ckpt/run.sh` |

| **Ouroboros-OCSR** | `repro/ouroboros-ocsr-steerable/` | 1x V100 / A6000 | ~2 h / arm | ~$3 | Complete | C8 steerable CNN: 43.9% (C), 46.2% (C+) vs 30.4% (B), 12.6% (A) | `bash repro/ouroboros-ocsr-steerable/run.sh` |
| **YLM v0** | `repro/ylm-equivariant-v0/` | 1x V100 / A6000 | ~35m / seed | ~$1 | Complete | MatSciBERT dipole MAE 0.0856, force atom_acc 94.16%, eq_err 2.1e-6 | `bash repro/ylm-equivariant-v0/run.sh` |

## Large Binary Artifacts (GitHub Release `repro-gpu-v1`)

No binary file larger than 5 MB is committed to git. Large artifacts are hosted on the public GitHub Release `repro-gpu-v1` of `yaniguan/auto-lab` and fetched with automatic SHA-256 verification by `repro/common/fetch_release_asset.py`:

- `b11_checkpoints.tar.gz` (555 MB): All 9 original B11 checkpoints (3 seeds x 3 arms).
- `wignerflow_b1_ckpts_local.tar.gz` (48 MB): 3 locally staged WignerFlow checkpoints + configs.
- `showcase_data_v1.tgz` (82 MB): Exact `data/showcase/` snapshot matching `showcase-scientist-ckpt/reference/dataset_sha256.txt` (also regenerable deterministically via `--build-data`).

List or download assets manually:

```bash
python3 repro/common/fetch_release_asset.py --list
python3 repro/common/fetch_release_asset.py b11_checkpoints.tar.gz --dest /tmp/assets --extract /tmp/b11_ckpts
```

## Licensing Boundaries

Because `yaniguan/auto-lab` is a public **MIT** repository, third-party code and data with non-commercial or share-alike licenses are **never vendored** into git. Instead, they are pinned by exact commit hash and SHA-256 manifest and fetched on demand at runtime. See [LICENSES.md](LICENSES.md) for the complete matrix.

## Honest Known Gaps and Fixes Applied vs. Original Runs

1. **A1 (Vulkan driver & evidence glob)**: Original host hit `VK_ERROR_INCOMPATIBLE_DRIVER` on NVIDIA driver 580.105.08 (resolved by installing `libnvidia-gl-580-server` and regenerating `/etc/cdi/nvidia.yaml`) and used a flat evidence glob. `a1-labatlas-setup/run.sh` checks the Vulkan package and uses recursive `code/find_evidence.py`.
2. **A2 (Nsight Systems `sitecustomize_a2.py` fix)**: Original A2 Nsight profiling crashed with `NameError: name '_annotate' is not defined`. `a2-labatlas-oracle-replay/code/sitecustomize_a2.py` defines `_annotate()` cleanly with defensive NVTX guards.
3. **A3 (LoRA adapter weights)**: The 3 trained LoRA adapter files (69.8 MB each) were not downloaded before instance termination and are lost. Running `a3-labdojo-qwen3-lora/run.sh` retrains them from the exact pinned commits, seeds, and hyperparameters.
4. **B1 (7 unrun rows & full checkpoint tarball)**: B1 hit its graceful 18-hour cap after 17/24 rows (`rc=75`), while both `cpu_reduced/v0` and `cpu_reduced/v1` passed `sha256_ok=true` in `reference/checkpoint_checks.json` (`cpu_reduced/v1` failed the physics verdict, not a checksum; only the 3 locally staged snapshots in `wignerflow_b1_ckpts_local.tar.gz` differ from `checkpoint_checks.json`). Only the 3 locally staged checkpoints (48 MB) are on Release `repro-gpu-v1`; the full 1.61 GB `wf_b1_inputs.tar` archive is not yet mirrored publicly (pass `--inputs-tar` if available, or regenerate argon data via `code/scripts/gen_argon.py` and retrain via `code/scripts/train.py`).
5. **B11 (PR #107 eval budget fix & 1024-token discrepancy)**: The original run at `da5cda6` evaluated both SFT arms at 1024 tokens instead of 1792 (issue #106), then re-scored all 6 SFT checkpoints at 1792. `b11-gdpo-trajectory/run.sh` applies `patches/pr107_sft_eval_budget.patch` by default (pass `--no-pr107` for unpatched behavior). A 1024-token reproduction check on seed 0 padded SFT yielded `parse_rate = 0.4444` vs `0.5278` recorded originally (3/36 trajectories).
6. **Showcase (actively running)**: The H100 SXM5 run is currently in `pilot_sft`. Final results will be added to `showcase-scientist-ckpt/reference/` when it completes.

## Troubleshooting

- **`VK_ERROR_INCOMPATIBLE_DRIVER` in Isaac Sim (A1/A2)**: Install `libnvidia-gl-580-server` (matching your host driver major version) and run `sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`.
- **Hugging Face model download rate limits (A3/B11/Showcase)**: Export `HF_TOKEN` before running `run.sh`.
- **Offline/local cache testing**: Set `REPRO_LOCAL_CACHE=/path/to/dir` containing downloaded release tarballs to skip network downloads in `fetch_release_asset.py`.
- **Full sub-repo GPU inventory**: See [INVENTORY.md](INVENTORY.md) for all 19 `auto-lab` sub-repositories.

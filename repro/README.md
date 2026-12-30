# Reproducible GPU Jobs Bundle (auto-lab/repro)

Self-contained reproducibility bundle for the GPU experiments in the `auto-lab` ecosystem. Every job below has a single entry script (`run.sh`), a CPU-only verification script (`check_cpu.py`), a post-run comparison script (`verify.py`), pinned dependencies, exact commit hashes, and sanitized reference outputs.

## Quick Start (CPU-Only Verification, No GPU or Network Required)

Run from either the repository root or inside `repro/`:

```bash
bash repro/common/check_all_cpu.sh
```

This checks:
1. `bash -n` on every shell script and Python byte-compilation on every `.py` file under `repro/`.
2. `check_cpu.py` for all 10 packaged jobs (file checksums, headline metric recomputation from `reference/`, `verify.py` self-tests, and `run.sh --dry-run`).
3. `repro/common/scan_secrets.py` (secrets, private paths, IPs, instance IDs, emails, non-ASCII text, file size limits, and forbidden binary artifacts).

## Job Matrix (10 Packaged Jobs)

| Job | Directory | GPU & VRAM | Wall Time | Est. Cost | Status | Headline Result | Entry Command |
|---|---|---|---|---|---|---|---|
| **A1** | `repro/a1-labatlas-setup/` | 1x RTX A6000 (48 GB) | 35m 12s | $1.20 | Complete | Task 003 oracle replay passed (`reward = 1.0`) | `bash repro/a1-labatlas-setup/run.sh` |
| **A2** | `repro/a2-labatlas-oracle-replay/` | 1x RTX A6000 (48 GB) | 7.48 h | $8.20 | Complete | 44/44 scored, 36/44 at 1.0, mean reward `0.9113` | `bash repro/a2-labatlas-oracle-replay/run.sh` |
| **A3** | `repro/a3-labdojo-qwen3-lora/` | 1x RTX A6000 (48 GB) | ~2.5 h | ~$3.00 | Complete | Held-out strict pass (3 seeds): 9/30 base -> 14/30 SFT -> 14/30 GRPO | `bash repro/a3-labdojo-qwen3-lora/run.sh` |
| **B1** | `repro/b1-wignerflow-rescoring/` | 1x RTX A6000 (48 GB) | 18 h cap | $18.04 | 17/24 rows (rc=75) | 0 overlap crashes; headline rows pass (needs `wf_b1_inputs.tar` for full 17/24) | `bash repro/b1-wignerflow-rescoring/run.sh` |
| **B11** | `repro/b11-gdpo-trajectory/` | 1x RTX A6000 (48 GB) | ~6 h | ~$7.00 | Complete + 1792 reeval | 3 seeds x 3 arms; 9 checkpoints published on Release `repro-gpu-v1` | `bash repro/b11-gdpo-trajectory/run.sh` |
| **Showcase** | `repro/showcase-scientist-ckpt/` | 1x H100 80GB HBM3 | In progress | Budget $94 | Running (`pilot_sft`, Qwen3-4B) | `labbench-posttrain@4c614ef`, Qwen3-4B pinned; final metrics pending | `bash repro/showcase-scientist-ckpt/run.sh` |
| **Ouroboros-OCSR** | `repro/ouroboros-ocsr-steerable/` | 1x V100 / A6000 | ~2 h / arm | ~$3 | Complete | C8 steerable CNN: 43.9% (C), 46.2% (C+) vs 30.4% (B), 12.6% (A) | `bash repro/ouroboros-ocsr-steerable/run.sh` |
| **YLM v0** | `repro/ylm-equivariant-v0/` | 1x V100 / A6000 | ~35m / seed | ~$1 | Complete | MatSciBERT dipole MAE 0.0856, force atom_acc 94.16%, eq_err 2.1e-6 | `bash repro/ylm-equivariant-v0/run.sh` |
| **Twinstep** | `repro/twinstep-protocol-packing/` | 1x RTX 2080 Ti (11 GB) | 58m 45s | ~$1 | Complete | 6 packing/padding arms x 3 seeds x 3 suites (structured_multistage F1 0.710-0.756) | `bash repro/twinstep-protocol-packing/run.sh` |
| **Lab-Ears WLP** | `repro/lab-ears-wlp-scibert/` | 1x NVIDIA L40S (48 GB) | 5m 15s | ~$0.20 | Complete | SciBERT + 17-state BIOES CRF on WLP (dev micro-F1 exact `0.8822`, 3 seeds) | `bash repro/lab-ears-wlp-scibert/run.sh` |

## Large Binary Artifacts (GitHub Release `repro-gpu-v1`)

No binary file larger than 5 MB is committed to git. Large artifacts are hosted on the public GitHub Release `repro-gpu-v1` of `yaniguan/auto-lab` and fetched with automatic SHA-256 verification by `repro/common/fetch_release_asset.py`:

- `b11_checkpoints.tar.gz` (555 MB): All 9 original B11 checkpoints (3 seeds x 3 arms).
- `showcase_data_v1.tgz` (82 MB): Exact `data/showcase/` snapshot matching `showcase-scientist-ckpt/reference/dataset_sha256.txt` (the only supported path for exact Showcase dataset reproduction).

## Licensing Boundaries

Because `yaniguan/auto-lab` is a public **MIT** repository, third-party code and data with non-commercial or share-alike licenses are **never vendored** into git. Instead, they are pinned by exact commit hash and SHA-256 manifest and fetched on demand at runtime. See [LICENSES.md](LICENSES.md) for the complete matrix.

## Honest Known Gaps and Fixes Applied vs. Original Runs

1. **A1 (Vulkan driver & evidence glob)**: Original host hit `VK_ERROR_INCOMPATIBLE_DRIVER` on NVIDIA driver 580.105.08 (resolved by installing `libnvidia-gl-580-server` and regenerating `/etc/cdi/nvidia.yaml`) and used a flat evidence glob. `a1-labatlas-setup/run.sh` checks the Vulkan package and uses recursive `code/find_evidence.py`.
2. **A2 (Nsight Systems `sitecustomize.py` fix)**: Original A2 Nsight profiling crashed with `NameError: name '_annotate' is not defined`. `a2-labatlas-oracle-replay/code/sitecustomize.py` defines `_annotate()` cleanly with defensive NVTX guards.
3. **A3 (LoRA adapter weights)**: The 3 trained LoRA adapter files (69.8 MB each) were not downloaded before instance termination and are lost. Running `a3-labdojo-qwen3-lora/run.sh` retrains them from the exact pinned commits, seeds, and hyperparameters.
4. **B1 (7 unrun rows & `wf_b1_inputs.tar` gap)**: B1 hit its graceful 18-hour cap after 17/24 rows (`rc=75`). Both public checkpoints (`argon_flow_v0.pt` and `argon_flow_v1_cpu_reduced.pt`) passed `sha256_ok=true` in `reference/checkpoint_checks.json` (`cpu_reduced/v1` failed the physics verdict, not a checksum). Full 17/24-row reproduction requires `wf_b1_inputs.tar` (1.61 GB, originating from Hoffman2 UCLA Hoffman2 project and scratch storage, currently on private Google Drive above the 100 MB automated transfer cap). Running without `--inputs-tar` executes a public-checkpoint smoke evaluation on regenerated synthetic argon data (does not reproduce the 17 historical B1 rows).
5. **B11 (PR #107 eval budget fix & 1024-token discrepancy)**: Original run at `da5cda6` evaluated both SFT arms at 1024 tokens instead of 1792 (issue #106), then re-scored all 6 SFT checkpoints at 1792. `b11-gdpo-trajectory/run.sh` applies `patches/pr107_sft_eval_budget.patch` by default (pass `--no-pr107` for unpatched behavior).
6. **Showcase (actively running 4B retry & archive-only dataset policy)**: The live H100 SXM5 4B retry (`labbench-posttrain@4c614ef`, `Qwen/Qwen3-4B`) is currently in `pilot_sft`; final metrics are pending. Exact dataset reproduction requires `showcase_data_v1.tgz` from Release `repro-gpu-v1` because re-running `build_datasets.py` across different CPU/SciPy/BLAS stacks produces 1-ULP float diffs in `protocol`/`recovery`, nonlinear solver diffs in `design`, omits `protocol/latent_novel.json` (written by `check_leakage.py`), and records wall-clock `generation_s` in `manifest.json`.

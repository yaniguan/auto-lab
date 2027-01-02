# Reproducible GPU Jobs Bundle (auto-lab/repro)

Self-contained reproducibility bundle for the GPU experiments in the `auto-lab` ecosystem. Every job has one entry script (`run.sh`), a CPU-only check (`check_cpu.py`), a post-run comparison (`verify.py`), pinned dependencies with an exact torch/CUDA build, exact commit hashes, vendored code snapshots, and sanitized reference outputs.

## Prerequisites

- Linux x86_64 with `bash`, `git`, `curl`, `tar`, `patch` and `python3` (3.10 or newer for the CPU checks; they use only the standard library).
- For GPU runs: Python 3.12 with `venv` and headers. `common/lib.sh` installs `python3.12`, `python3.12-venv`, `python3.12-dev` and `gcc` with `sudo apt-get` when they are missing (Ubuntu 22.04/24.04; the deadsnakes PPA is used as a fallback).
- An NVIDIA GPU and driver that support the job's torch build (see [GPU architectures and drivers](#gpu-architectures-and-drivers)).
- A1 and A2 only: Docker with the NVIDIA Container Toolkit and CDI (`/etc/cdi/nvidia.yaml`), to build and run the `labatlas-isaac:6.2.0` Isaac Sim image.
- Network access to GitHub, Hugging Face, PyPI and `download.pytorch.org`. No credentials are needed: every repository, Hugging Face model and release asset used here is public.
- Disk: each job builds its own venv under `<job>/work/` (several GB with the CUDA wheels) plus model downloads (Qwen3-4B, Qwen3-8B and Qwen2.5-7B-Instruct for the Showcase are tens of GB).

## Quick Start (CPU-Only Verification, No GPU or Network Required)

Run from either the repository root or inside `repro/`:

```bash
bash repro/common/check_all_cpu.sh
```

This checks:
1. `bash -n` on every shell script and Python byte-compilation on every `.py` file under `repro/`.
2. `check_cpu.py` for all 10 packaged jobs (file checksums, headline metric recomputation from `reference/`, `verify.py` self-tests, and `run.sh --dry-run`).
3. The wiring between every `run.sh` and the vendored code (`common/check_entrypoints.py`), for every `run.sh` mode: each command printed by `--dry-run` is parsed back into its argv; each script must exist, each flag must be an exact argparse option of that script (argparse prefix abbreviations such as `--data` for `--data_dir` are errors), required options and literal `choices` must be satisfied, every module imported by the reachable bundled code (including imports inside functions) must be vendored, standard library or a pinned requirement, files loaded by path (`spec_from_file_location`, `Path(__file__)`-relative configs, subprocess argv lists) must exist, and every checkpoint passed on a command line must be produced by a fetch step. A self-test with planted defects runs first. Then `common/check_env_pins.py` checks that every job pins an exact torch build that supports its documented GPUs.
4. `common/scan_secrets.py` (secrets, private paths, IPs, instance IDs, emails, non-ASCII text, file size limits, and forbidden binary artifacts).

The checks are static: they do not import the vendored code, so they need neither the job venvs nor a GPU. Exceptions where bundled code imports an optional module that the packaged commands never execute are listed, with the reason, in `OPTIONAL` in `common/check_entrypoints.py`.

## Job Matrix (10 Packaged Jobs)

| Job | Directory | Recorded GPU | torch build | Recorded wall time | Status | Headline result |
|---|---|---|---|---|---|---|
| **A1** | `a1-labatlas-setup/` | 1x RTX A6000 (48 GB) | LabAtlas container | 35m 12s | Complete | Task 003 oracle replay passed (`reward = 1.0`) |
| **A2** | `a2-labatlas-oracle-replay/` | 1x RTX A6000 (48 GB) | LabAtlas container | 7.48 h with 3 concurrent tasks | Complete | 44/44 scored, 36/44 at 1.0, mean reward `0.9113` |
| **A3** | `a3-labdojo-qwen3-lora/` | 1x RTX A6000 (48 GB) | `2.11.0+cu128` (recorded) | not recorded | Complete | Held-out strict pass (3 seeds): 9/30 base -> 14/30 SFT -> 14/30 GRPO |
| **B1** | `b1-wignerflow-rescoring/` | 1x RTX A6000 (48 GB) | `2.14.0+cu126` | 18 h cap (`rc=75`) | 17/24 rows | 3 crashed rollouts out of 167; 3 headline priority rows pass; full 17/24 needs `wf_b1_inputs.tar` (unavailable) |
| **B11** | `b11-gdpo-trajectory/` | 1x RTX A6000 (48 GB) | `2.11.0+cu128` (recorded) | not recorded | Complete + 1792 reeval | 3 seeds x 3 arms; 9 checkpoints on Release `repro-gpu-v1` |
| **Showcase** | `showcase-scientist-ckpt/` | 1x H100 80GB HBM3 | `2.14.0+cu130` (recorded lock) | in progress | Running (`pilot_sft`, Qwen3-4B) | `labbench-posttrain@4c614ef`; final metrics pending |
| **Ouroboros-OCSR** | `ouroboros-ocsr-steerable/` | 1x V100 or A6000 (evaluation) | `2.14.0+cu126` | not recorded | Complete | C8 steerable CNN: 43.9% (C), 46.2% (C+) vs 30.4% (B), 12.6% (A) |
| **YLM v0** | `ylm-equivariant-v0/` | 1x V100 or A6000 | `2.14.0+cu126` | ~35 min per checkpoint training on one V100 (upstream `checkpoints/v0/README.md`) | Complete | MatSciBERT dipole MAE 0.0856, force atom_acc 94.16%, eq_err 2.1e-6 |
| **Twinstep** | `twinstep-protocol-packing/` | 1x RTX 2080 Ti (11 GB) | `2.11.0+cu128` (recorded) | 3,524.8 s | Complete | 6 packing/padding arms x 3 seeds x 3 suites (structured_multistage F1 0.710-0.756) |
| **Lab-Ears WLP** | `lab-ears-wlp-scibert/` | 1x NVIDIA L40S (48 GB) | `2.14.0+cu126` | 314.7 s | Complete | SciBERT + 17-state BIOES CRF on WLP (best dev micro-F1 exact `0.8822` from hyperparameter search; trained with 3 seeds) |

"(recorded)" means the reference outputs record that exact torch build. For B1, Ouroboros, YLM and Lab-Ears the original torch build was not recorded; they use the CUDA 12.6 build of the same torch release because it covers every GPU named above.

### Run and verify commands

Each `run.sh` accepts `--dry-run` (print every command, change nothing), `--work DIR` (scratch: clones, venv, data; default `<job>/work`) and `--out DIR` (results; default `<job>/runs/latest`). Run from the repository root:

| Job | Run | Verify |
|---|---|---|
| A1 | `bash repro/a1-labatlas-setup/run.sh --out OUT` | `python3 repro/a1-labatlas-setup/verify.py --run-dir OUT` |
| A2 | `bash repro/a2-labatlas-oracle-replay/run.sh --concurrency 3 --out OUT` | `python3 repro/a2-labatlas-oracle-replay/verify.py --run-dir OUT` |
| A3 | `bash repro/a3-labdojo-qwen3-lora/run.sh --out OUT` | `python3 repro/a3-labdojo-qwen3-lora/verify.py --run-dir OUT` |
| B1 (public smoke) | `bash repro/b1-wignerflow-rescoring/run.sh --out OUT` | `python3 repro/b1-wignerflow-rescoring/verify.py --run-dir OUT --mode public-smoke` |
| B1 (full) | `bash repro/b1-wignerflow-rescoring/run.sh --inputs-tar wf_b1_inputs.tar --out OUT` | `python3 repro/b1-wignerflow-rescoring/verify.py --run-dir OUT --mode full` |
| B11 | `bash repro/b11-gdpo-trajectory/run.sh --out OUT` | `python3 repro/b11-gdpo-trajectory/verify.py --run-dir OUT` |
| Showcase | `bash repro/showcase-scientist-ckpt/run.sh --out OUT` | `python3 repro/showcase-scientist-ckpt/verify.py --run-dir OUT` |
| Ouroboros-OCSR | `bash repro/ouroboros-ocsr-steerable/run.sh --out OUT` | `python3 repro/ouroboros-ocsr-steerable/verify.py --run-dir OUT` |
| YLM v0 (evaluate) | `bash repro/ylm-equivariant-v0/run.sh --out OUT` | `python3 repro/ylm-equivariant-v0/verify.py --run-dir OUT` |
| YLM v0 (retrain) | `bash repro/ylm-equivariant-v0/run.sh --train --out OUT` | `python3 repro/ylm-equivariant-v0/verify.py --run-dir OUT` |
| Twinstep | `bash repro/twinstep-protocol-packing/run.sh --out OUT` | `python3 repro/twinstep-protocol-packing/verify.py --run-dir OUT` |
| Lab-Ears WLP | `bash repro/lab-ears-wlp-scibert/run.sh --out OUT` | `python3 repro/lab-ears-wlp-scibert/verify.py --run-dir OUT` |

The B1 public smoke evaluates the two public checkpoints on CPU (`--device cpu` in `run.sh`); it takes more than 1 hour per checkpoint on a CPU and does not reproduce the 17 historical rows.

### Tolerances, not bitwise identity

GPU kernels (cuBLAS/cuDNN algorithm selection, atomics, bf16/fp16 autocast) and different GPU models change floating-point results, and sampling-based training amplifies such differences. `verify.py` therefore compares against `reference/` with stated tolerances (printed with every comparison), and exact equality is required only for counts, hashes, split signatures and configuration values. Bitwise-identical outputs are not claimed.

## GPU Architectures and Drivers

`common/lib.sh` (`make_venv`) installs the exact torch build pinned in the job's requirements file (for example `torch==2.14.0+cu126`, which exists only on `https://download.pytorch.org/whl/cu126`), then runs `common/check_torch_build.py`: the venv must report exactly that `torch.__version__` and CUDA version, a pinned `torchvision` must be the matching CUDA build, and on a GPU machine the GPU's compute capability must be compiled into the build. Any mismatch stops `run.sh`. The Showcase lock pins the PyPI wheel `torch==2.14.0`, which is the CUDA 13.0 build (`2.14.0+cu130`), as recorded on the H100 run.

Compiled architectures were measured with `torch._C._cuda_getArchFlags()` on the installed wheels:

| torch build | CUDA | Compiled architectures | Supported GPUs (examples) | Not supported | Minimum NVIDIA driver (Linux) | Jobs |
|---|---|---|---|---|---|---|
| `2.14.0+cu126` | 12.6 | sm_50 sm_60 sm_70 sm_75 sm_80 sm_86 sm_90 | V100, RTX 2080 Ti, T4, A100, RTX A6000, L40S, H100 | Blackwell (sm_100, sm_120) | 560.28.03 (CUDA 12.6 release driver); 525.60.13 with CUDA 12.x minor-version compatibility | B1, Ouroboros, YLM, Lab-Ears |
| `2.11.0+cu128` | 12.8 | sm_75 sm_80 sm_86 sm_90 sm_100 sm_120 | RTX 2080 Ti, T4, A100, RTX A6000, L40S, H100, B200, RTX PRO 6000 Blackwell | V100 and older (sm_70) | 570.26 (CUDA 12.8 release driver); 525.60.13 with CUDA 12.x minor-version compatibility | A3, B11, Twinstep |
| `2.14.0+cu130` | 13.0 | sm_75 sm_80 sm_86 sm_90 sm_100 sm_120 | RTX 2080 Ti, T4, A100, RTX A6000, L40S, H100, B200, RTX PRO 6000 Blackwell | V100 and older (sm_70) | 580.65.06 (CUDA 13.0 release driver; CUDA 13.x needs the r580 driver branch or newer) | Showcase |

Driver minimums are those NVIDIA lists for the CUDA toolkit versions in its CUDA release notes; check `nvidia-smi` before a run. The Showcase stage script (`code/scripts/showcase/run_lambda.sh`, upstream code) switches to `torch==2.14.0+cu126` by itself when the driver is older than 580. A1 and A2 run inside the LabAtlas Isaac Sim container and were recorded on driver 580.105.08 (see the A1 Vulkan note below).

## Release Assets and Download Settings

No binary file larger than 5 MB is committed to git. Large artifacts are on the public GitHub Release `repro-gpu-v1` of `yaniguan/auto-lab` (listed with every member's sha256 in `common/release_assets.json`) and fetched with `common/fetch_release_asset.py`, which verifies the archive and each extracted member:

- `showcase_data_v1.tgz` (82 MB): exact `data/showcase/` snapshot matching `showcase-scientist-ckpt/reference/dataset_sha256.txt` (the only supported path for exact Showcase dataset reproduction; used by `run.sh`).
- `b11_checkpoints.tar.gz` (555 MB): the 9 original B11 checkpoints (3 seeds x 3 arms). `run.sh` retrains instead of using them; download them for inspection with `python3 repro/common/fetch_release_asset.py b11_checkpoints.tar.gz --extract DIR`.
- `wignerflow_b1_ckpts_local.tar.gz` (47 MB): three locally staged WignerFlow checkpoints, published for transparency only. Their sha256 values do not match the checkpoints used by the completed B1 rows, so `run.sh` does not use them.

Environment variables:

| Variable | Read by | Effect |
|---|---|---|
| `REPRO_LOCAL_CACHE=DIR` | `run.sh` (`lib.sh` passes `--local-cache DIR`) | Use `DIR/<asset>` when it exists (a mirror or an earlier download) instead of the network; the sha256 is still verified. |
| `REPRO_DOWNLOADS=DIR` | `run.sh` (`lib.sh`) | Where downloaded archives are stored (default `<work>/downloads`). |
| `REPRO_RELEASE_BASE_URL=URL` | `fetch_release_asset.py` | Download from a mirror instead of the GitHub Release (the asset name is appended). |
| `REPRO_OFFLINE=1` | `fetch_release_asset.py` | Never touch the network; fail if the asset is not already in `--dest` or the local cache. |

Download one asset by hand: `python3 repro/common/fetch_release_asset.py showcase_data_v1.tgz --dest DIR --extract DIR` (`--list` prints all assets, `--print-url` the URL).

## Licensing Boundaries

Because `yaniguan/auto-lab` is a public **MIT** repository, third-party code and data with non-commercial or share-alike licenses are **never vendored** into git. Instead, they are pinned by exact commit hash and SHA-256 manifest and fetched on demand at runtime. See [LICENSES.md](LICENSES.md) for the complete matrix.

## Vendored Code and Disclosed Differences

Each `<job>/code/` is a byte-identical copy of files from the pinned upstream commit (with the upstream `LICENSE`), except for the files listed here:

- `twinstep-protocol-packing/code/benchmarks/run_protocol_packing_vs_padding.py`: one line differs from `twinstep@14de91e` (line 347): a private scratch path in the upstream default was replaced. The rest of the file is identical.
- `ouroboros-ocsr-steerable/code/scripts/prepare_and_aggregate_eval.py`: written for this bundle (not in `ouroboros-ocsr`); it turns a released checkpoint into an evaluation run directory and aggregates the 24-angle sweeps.
- `b11-gdpo-trajectory/code/scripts/ingest_messy.py` and `b11-gdpo-trajectory/code/scripts/build_dataset.py`: one comment line each differs from `labbench-posttrain@da5cda6`; a tool name in the comment was replaced by neutral wording. Neither script is called by `run.sh`.
- `b11-gdpo-trajectory/code/src/labpt/schema.py` and `showcase-scientist-ckpt/code/src/labpt/schema.py`: one comment example in line 42 differs from the upstream commits; a tool name was replaced by a placeholder.
- `b11-gdpo-trajectory/code/scripts/annotate_llm.py`: present upstream at `labbench-posttrain@da5cda6` but not vendored. It is an optional annotation helper that drives an external command-line tool, and no packaged command uses it.
- `a1-labatlas-setup/code/find_evidence.py`, `a2-labatlas-oracle-replay/code/find_evidence.py` and `a2-labatlas-oracle-replay/code/sitecustomize.py`: written for this bundle (see Known Gaps 1 and 2).

Files added to the snapshots in this revision, all byte-identical to the pinned upstream commit:
- B11 (`labbench-posttrain@da5cda6`): `scientist/` (7 files), `autolab_wire.py`, `configs/audit_thresholds.yaml`.
- Showcase (`labbench-posttrain@4c614ef`): `autolab_wire.py`, `bioenvs/` (14 files), `common/__init__.py`, `common/run_meta.py`, `labeval/` (8), `scientist/` (7), `scripts/posttrain/pass_rate_filter.py`, `configs/audit_thresholds.yaml`.
- YLM (`YLM@8d929ac`): `scripts/06b_unpack_release.py`, `lab/__init__.py`, `recipes/__init__.py`, `recipes/coscientist_posttrain/__init__.py`.
- Twinstep (`twinstep@14de91e`): `community_extensions/` (2 files).

Not vendored on purpose (B11 and Showcase): `common/llm.py`, an HTTP client for hosted LLM APIs that only the LAB-Bench transfer evaluation imports, and `scripts/posttrain/run_nemo_rl.py`, which is imported only when NeMo RL is installed. Neither job executes those paths; the reasons are recorded in `OPTIONAL` in `common/check_entrypoints.py`.

## Honest Known Gaps and Fixes Applied vs. Original Runs

1. **A1 (Vulkan driver & evidence glob)**: Original host hit `VK_ERROR_INCOMPATIBLE_DRIVER` on NVIDIA driver 580.105.08 (resolved by installing `libnvidia-gl-580-server` and regenerating `/etc/cdi/nvidia.yaml`) and used a flat evidence glob. `a1-labatlas-setup/run.sh` checks the Vulkan package and uses recursive `code/find_evidence.py`.
2. **A2 (Nsight Systems `sitecustomize.py` fix; concurrency)**: Original A2 Nsight profiling crashed with `NameError: name '_annotate' is not defined`. `a2-labatlas-oracle-replay/code/sitecustomize.py` defines `_annotate()` cleanly with defensive NVTX guards. The recorded 7.48 h replay ran 3 tasks at a time (`reference/a2_summary.json`: `concurrency: 3`, mean trial wall time 1740.5 s). `run.sh` replays one task at a time unless `--concurrency 3` is given; at the recorded mean, 44 sequential trials take about 44 x 1740.5 s = 21.3 h.
3. **A3 (LoRA adapter weights)**: The 3 trained LoRA adapter files (69.8 MB each) were not downloaded before instance termination and are lost. Running `a3-labdojo-qwen3-lora/run.sh` retrains them from the exact pinned commits, seeds, and hyperparameters.
4. **B1 (7 unrun rows & `wf_b1_inputs.tar` gap)**: B1 hit its graceful 18-hour cap after 17/24 rows (`rc=75`). Both public checkpoints (`argon_flow_v0.pt` and `argon_flow_v1_cpu_reduced.pt`) passed `sha256_ok=true` in `reference/checkpoint_checks.json` (`cpu_reduced/v1` failed the physics verdict, not a checksum). Full 17/24-row reproduction requires `wf_b1_inputs.tar` (1.61 GB, from UCLA Hoffman2 project and scratch storage, currently on private Google Drive above the 100 MB automated transfer cap); it is still unavailable. Running without `--inputs-tar` executes a public-checkpoint smoke evaluation on regenerated synthetic argon data (does not reproduce the 17 historical B1 rows). `e3nn` is pinned to 0.5.9 to satisfy the upstream requirement `e3nn>=0.4.4,<0.6` (WignerFlow `pyproject.toml` and `environment.yml`); the e3nn version of the original B1 run was not recorded.
5. **B11 (PR #107 eval budget fix & 1024-token discrepancy)**: Original run at `da5cda6` evaluated both SFT arms at 1024 tokens instead of 1792 (issue #106), then re-scored all 6 SFT checkpoints at 1792. `b11-gdpo-trajectory/run.sh` applies `patches/pr107_sft_eval_budget.patch` by default (pass `--no-pr107` for unpatched behavior). `verify.py` checks the split guard, seeds and base NLL, not every per-arm metric.
6. **Showcase (actively running 4B retry & archive-only dataset policy)**: The live H100 SXM5 4B retry (`labbench-posttrain@4c614ef`, `Qwen/Qwen3-4B`) is currently in `pilot_sft`; final metrics are pending. Exact dataset reproduction requires `showcase_data_v1.tgz` from Release `repro-gpu-v1` because re-running `build_datasets.py` across different CPU/SciPy/BLAS stacks produces 1-ULP float diffs in `protocol`/`recovery`, nonlinear solver diffs in `design`, omits `protocol/latent_novel.json` (written by `check_leakage.py`), and records wall-clock `generation_s` in `manifest.json`.
7. **Ouroboros-OCSR (dataset sizes)**: `run.sh` evaluates the released v0.2.0-mit checkpoints (`ouroboros-pm-*.pt`) on the first 500 test drawings per angle of shards built with the recorded recipe (ZINC250k, `--mirror-pairs`, seed 0). The exact `build_dataset.py` command behind the recorded 36,342 train / 1,455 val drawings was not recorded upstream; see `ouroboros-ocsr-steerable/README.md`.
8. **Twinstep (open protocol corpus)**: the `structured_multistage` suite is reproduced exactly (record counts match the reference). The `open_protocols` and `all_protocols_heterogeneous` suites depend on the contents of `data/open_protocols/`, and `scripts/fetch_open_protocols.py` at `twinstep@14de91e` downloads only sample slices; see `twinstep-protocol-packing/README.md`.

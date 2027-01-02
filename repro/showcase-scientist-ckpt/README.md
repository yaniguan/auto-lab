# Showcase: Auto-Lab Scientist Checkpoints (`Qwen3-4B`)

## Summary
End-to-end post-training pipeline for three verified scientific lab skills (`protocol`, `recovery`, `design`) using `Qwen/Qwen3-4B` LoRA SFT followed by GRPO on 1x H100 SXM 80GB, snapshotted read-only from the live 4B retry (`yaniguan/labbench-posttrain@4c614ef38f5030664ea0c41510e34342711db7fc`, branch `feat/autolab-scientist-checkpoints`, MIT license).

## Quickstart
```bash
# CPU-only check (syntax, configs, manifest, secret scan)
python3 repro/showcase-scientist-ckpt/check_cpu.py

# Dry run (prints every command without executing)
bash repro/showcase-scientist-ckpt/run.sh --dry-run

# Full GPU run (1x H100 SXM 80GB, ~$4.89/h)
bash repro/showcase-scientist-ckpt/run.sh --out repro/showcase-scientist-ckpt/runs/repro
python3 repro/showcase-scientist-ckpt/verify.py --run-dir repro/showcase-scientist-ckpt/runs/repro
```

## Dataset Reproduction & Archive-Only Policy
Exact dataset reproduction uses **only** `showcase_data_v1.tgz` from GitHub Release `repro-gpu-v1` (verified against `reference/dataset_sha256.txt`). Re-running `code/scripts/showcase/build_datasets.py` directly on a different CPU/SciPy/BLAS stack is **not** bit-identical to `showcase_data_v1.tgz`:
- `protocol/*.jsonl` and `recovery/*.jsonl`: 1-ULP floating-point differences (`1.1e-16` to `5.5e-16`) in `reference_check.total` across BLAS/libm builds (0 non-float diffs; exact same row counts).
- `design/*.jsonl`: nonlinear least-squares solver convergence differences in `.reference` (`est_params`, `max_fdiff ~ 2.2e2` across 110-1,484 rows per split).
- `data/showcase/protocol/latent_novel.json`: written by `scripts/showcase/check_leakage.py` (`compute_latent_novel`), not by `build_datasets.py`.
- `data/showcase/manifest.json`: records wall-clock `generation_s` and the `--out` path string.

Because of these verified differences, `run.sh` always fetches and SHA-256-verifies `showcase_data_v1.tgz` from Release `repro-gpu-v1`.

## Pinned Hugging Face Models
All three Hugging Face models are fetched at pinned 40-hex commit SHAs via `repro/common/fetch_hf_snapshot.py` (see `configs/hf_revisions.json`):
- `Qwen/Qwen3-4B@1cfa9a7208912126459214e8b04321603b3df60c`
- `Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218`
- `Qwen/Qwen2.5-7B-Instruct@a09a35458c702b33eeacc393d103063234e8bc28`

## Status
The H100 run finished. Final reference metrics, the selected grpo_s1 adapter checksums, and limitations are in reference/PENDING_FINAL_RESULTS.md and reference/final/. The selected adapter archive is showcase_grpo_s1_adapter.tar.gz on Release repro-gpu-v1.

## Final results
Recovery and design were trained. Protocol was excluded after its pilot SFT strict score rose from 0% to 10%, below the +15 point gate. The selected export is grpo_s1.

| Arm | Recovery dev / test_id / test_ood strict | Design dev / test_id / test_ood strict |
|---|---|---|
| Base Qwen3-4B, 3-shot (dev only, n=100) | 0.000 / - / - | 0.030 / - / - |
| SFT | 0.386 / 0.339 / 0.160 | 0.646 / 0.606 / 0.252 |
| GRPO s0 | 0.524 / 0.500 / 0.237 | 0.650 / 0.635 / 0.258 |
| GRPO s1 | 0.542 / 0.489 / 0.237 | 0.662 / 0.629 / 0.269 |
| GRPO format-only s0 (aborted) | 0.374 / 0.332 / 0.159 | 0.618 / 0.574 / 0.274 |

GRPO improves recovery on both seeds and all splits. The design gain is small. The closed-loop demo accepted 0 of 5 trained rounds. See reference/final/analysis.md.

## Environment
`run.sh` builds the venv from `env/requirements-lock.txt`, the lock of the recorded H100 run (`env/pip_freeze_and_hardware.txt`: driver 580.105.08, CUDA 13.0 packages). It pins the PyPI wheel `torch==2.14.0`, which is the CUDA 13.0 build; `make_venv` requires the installed torch to report exactly `2.14.0+cu130` and needs an NVIDIA driver >= 580. The upstream stage script `scripts/showcase/run_lambda.sh` (`setup` stage) installs `torch==2.14.0+cu126` instead when the driver is older than 580 (upstream behavior, unchanged).

## Vendored Code
`code/` is a subset of `labbench-posttrain@4c614ef`, plus the profiling fix recorded in `reference/PENDING_FINAL_RESULTS.md`. The earlier snapshot lacked local modules that the pipeline imports, so the GRPO, filter, eval and export steps of the vendored `scripts/showcase/smoke_cpu.py` failed (`pass=False`). Added in this revision, byte-identical to `4c614ef`: `autolab_wire.py` (imported by `posttrain/grpo.py` in every GRPO step), `bioenvs/` (imported by `posttrain/rewards.py` and `posttrain/hacking_checks.py`), `scripts/posttrain/pass_rate_filter.py` (loaded by path by `scripts/showcase/filter_grpo_prompts.py`), their local dependencies `common/__init__.py`, `common/run_meta.py`, `labeval/` and `scientist/`, and `configs/audit_thresholds.yaml` (read by `bioenvs/audit.py`). Not vendored on purpose: `scripts/posttrain/run_nemo_rl.py`, imported by `src/labrl/engines/__init__.py` only when NeMo RL is installed, and `common/llm.py`, an HTTP client for hosted LLM APIs imported by `labeval/run.py`, which only the LAB-Bench transfer evaluation uses (no Showcase stage calls it).

CPU smoke after the change: a scratch copy of `code/` ran `PYTHONPATH=.:src python scripts/showcase/smoke_cpu.py --work <tmp>` to `smoke pass=True in 426.7s` on a shared 8-core CPU (tiny models; all steps including GRPO, prompt filter, eval, export and the closed-loop demos). That run used a venv with torch 2.14.0, transformers 5.27.1 and peft 0.22.0, not the full Showcase lock.

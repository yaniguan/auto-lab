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
Final reference metrics are pending completion of the live H100 4B retry; see `reference/PENDING_FINAL_RESULTS.md`.

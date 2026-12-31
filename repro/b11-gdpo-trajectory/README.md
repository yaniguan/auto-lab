# Job B11: Interleaved Varlen cu_seqlens Operator SFT -> GDPO

## Summary
Compares naive padded SFT, varlen cu_seqlens SFT, and varlen cu_seqlens SFT + GDPO on Qwen/Qwen3-1.7B across 3 seeds (0, 1, 2) on a single RTX A6000 GPU.

- **Hardware**: 1x NVIDIA RTX A6000 (48 GB VRAM), PyTorch 2.11.0+cu128, Python 3.12.16
- **Corpus**: 487 train / 85 val / 1380 test protocols; 140 train / 24 val / 36 test trajectories; split guard signature 76d3b5342d5b2436
- **Checkpoints**: All 9 original checkpoints (3 seeds x 3 arms, 555 MB compressed) are published on GitHub Release repro-gpu-v1 as b11_checkpoints.tar.gz with per-file sha256 verification.

## Pinned Sources and Licenses
- yaniguan/labbench-posttrain (MIT): commit da5cda6ff6f52c9047beb2448cd660e300507aa0 (code vendored in code/) + PR #107 patch (patches/pr107_sft_eval_budget.patch)
- BioProBench (CC BY-NC 4.0) and data/v0 (mixed CC-BY-SA-4.0 ORD / CC-BY-SA-3.0 ChEMBL): **NOT vendored** into MIT auto-lab; fetched on demand at pinned commit da5cda6 via configs/data_manifest.json with sha256 verification.
- Qwen/Qwen3-1.7B (Apache-2.0): downloaded from Hugging Face on demand.

## Commands
    python3 repro/b11-gdpo-trajectory/check_cpu.py
    bash repro/b11-gdpo-trajectory/run.sh --dry-run
    bash repro/b11-gdpo-trajectory/run.sh --out repro/b11-gdpo-trajectory/runs/repro
    python3 repro/b11-gdpo-trajectory/verify.py --run-dir repro/b11-gdpo-trajectory/runs/repro

## Known Gaps and Differences from Original Run
1. **PR #107 fix applied by default**: The original run at da5cda6 scored both SFT arms at 1024 tokens instead of 1792 (issue #106), then re-scored all 6 SFT checkpoints at 1792 (recorded in reference/reeval_summary.json). run.sh applies patches/pr107_sft_eval_budget.patch by default so fresh runs score cleanly at 1792 tokens; pass --no-pr107 to match the unpatched original script.
2. **1024-token reproduction check discrepancy**: When re-checking seed 0 naive_padded_sft at 1024 tokens, parse_rate was 0.4444 vs 0.5278 recorded originally (3/36 trajectories differed under greedy decoding). Recorded honestly in reference/reeval_summary.json.
3. **Snapshot completed in this revision**: the earlier snapshot lacked modules that the entry script imports, so `run.sh` stopped with `ModuleNotFoundError: No module named 'scientist'` on any hardware. Added byte-identical from `da5cda6`: `scientist/` (imported by `src/labrl/functional/__init__.py`), `autolab_wire.py` (imported by `bioenvs/fuzzy_lean_ir_env.py` and `posttrain/grpo.py`) and `configs/audit_thresholds.yaml` (read by `bioenvs/audit.py`, which the entry script runs before training). `configs/data_manifest.json` now also fetches `data/calisol/calisol23.csv` and `data/calisol/calisol_smiles.csv` (CALiSol-23, CC BY 4.0), which the same audit reads. Not vendored on purpose: `scripts/posttrain/run_nemo_rl.py`, imported by `src/labrl/engines/__init__.py` only when NeMo RL is installed (B11 does not use NeMo RL), and `common/llm.py`, an HTTP client for hosted LLM APIs imported by `labeval/run.py`, which only the LAB-Bench transfer evaluation uses (not called by B11).
4. **CPU smoke of the real entry script (wiring only)**: with the code from this directory, the PR #107 patch, the pinned data files and a tiny public test model (`trl-internal-testing/tiny-Qwen3ForCausalLM`), `run_interleaved_varlen_operator_gpu.py --smoke` ran SFT, GDPO and evaluation to the end on CPU (exit 0) and wrote `summary.json`, `seed_0_report.json`, `base_eval.json` and `bioenvs_audit.json`, which `verify.py` parses. Smoke mode uses a reduced corpus and one seed, so its numbers are not comparable to the reference.
5. **Checkpoints on the release are not used by run.sh**: `run.sh` retrains all 9 checkpoints; `b11_checkpoints.tar.gz` (Release `repro-gpu-v1`) holds the original ones for inspection.

## Environment
- `env/requirements.txt` pins `torch==2.11.0+cu128`, the build recorded in `reference/summary.json` (CUDA 12.8; compiled for sm_75 to sm_120, which covers the RTX A6000; V100 is not supported). `make_venv` fails if the installed build differs.

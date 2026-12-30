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

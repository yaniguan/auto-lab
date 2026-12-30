# Ouroboros-OCSR: Parameter-Matched C8 Steerable CNN (v0.2.0-mit)

## Summary
Packages the main GPU benchmark of yaniguan/ouroboros-ocsr: parameter-matched (~18.0M encoder, 3 seeds) C8 steerable CNN (Arm C, Arm C+) vs plain CNN baselines (Arm A, Arm B with 360-deg rotation augmentation) across 24 rotation angles on synthetic ZINC250k + MOSES RDKit renderings.

- **Source commit**: yaniguan/ouroboros-ocsr@b857edc0078c97890dabb19c848b8ef2739d3943 (MIT, vendored in code/)
- **Headline result (reference/param_matched_summary.json)**: Across 24 angles, Arm C achieves **43.9% +/- 0.9%** and Arm C+ **46.2% +/- 0.8%**, vs **30.4% +/- 0.9%** (Arm B) and **12.6% +/- 0.3%** (Arm A).
- **Pretrained weights**: MIT-licensed v0.2.0-mit weights are published on GitHub Release yaniguan/ouroboros-ocsr/releases/tag/v0.2.0-mit and fetched via python -m ouroboros.weights fetch --preset param-matched with SHA-256 verification.

## Commands
    python3 repro/ouroboros-ocsr-steerable/check_cpu.py
    bash repro/ouroboros-ocsr-steerable/run.sh --dry-run
    bash repro/ouroboros-ocsr-steerable/run.sh --out repro/ouroboros-ocsr-steerable/runs/repro
    python3 repro/ouroboros-ocsr-steerable/verify.py --run-dir repro/ouroboros-ocsr-steerable/runs/repro

## Known Gaps
1. **Real-document / hand-drawn v0.2.0 weights are CC BY-NC 4.0**: Only the MIT-licensed synthetic v0.2.0-mit parameter-matched weights are fetched by default. Real-document benchmarks (frozen-test-v2, DECIMER hand-drawn) require CC BY-NC 4.0 data/weights and are not vendored in this MIT repository.
2. **Full 3-seed retraining**: run.sh fetches the published MIT v0.2.0-mit weights and runs evaluation; full 3-seed retraining from scratch requires generating the 36,342 mirror-paired ZINC250k RDKit renderings via code/scripts/build_dataset.py.

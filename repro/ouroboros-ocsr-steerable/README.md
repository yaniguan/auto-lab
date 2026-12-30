# Ouroboros-OCSR: Parameter-Matched C8 Steerable CNN (v0.2.0-mit)

## Summary
Packages the main GPU benchmark of yaniguan/ouroboros-ocsr: parameter-matched (~18.0M encoder, 3 seeds) C8 steerable CNN (Arm C, Arm C+) vs plain CNN baselines (Arm A, Arm B with 360-deg rotation augmentation) across 24 rotation angles on synthetic ZINC250k + MOSES RDKit renderings.

- **Source commit**: yaniguan/ouroboros-ocsr@b857edc0078c97890dabb19c848b8ef2739d3943 (MIT, vendored in code/)
- **Headline result**: Across 24 angles, Arm C achieves **43.9% +/- 0.9%** and Arm C+ **46.2% +/- 0.8%**, vs **30.4% +/- 0.9%** (Arm B) and **12.6% +/- 0.3%** (Arm A).
- **Pretrained weights**: MIT-licensed v0.2.0-mit weights are published on GitHub Release yaniguan/ouroboros-ocsr/releases/tag/v0.2.0-mit and verified by SHA-256 via configs/weights.json. Real-document/handdrawn v0.2.0 weights are CC BY-NC 4.0 and are NOT vendored.

## Commands
    python3 repro/ouroboros-ocsr-steerable/check_cpu.py
    bash repro/ouroboros-ocsr-steerable/run.sh --dry-run
    bash repro/ouroboros-ocsr-steerable/run.sh --out repro/ouroboros-ocsr-steerable/runs/repro
    python3 repro/ouroboros-ocsr-steerable/verify.py --run-dir repro/ouroboros-ocsr-steerable/runs/repro

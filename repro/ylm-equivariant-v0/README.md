# YLM v0: Equivariant 3D Vector Prediction (MatSciBERT, MiniLM, TaskID)

## Summary
Packages the main GPU training and evaluation pipeline of yaniguan/YLM on TensorQA-v0 (QM9-size organic molecules, GFN2-xTB dipole and atomic force labels, 60 epochs, ~35 min per seed on 1x V100 or RTX A6000).

- **Source commit**: yaniguan/YLM@8d929ac74b447faa0a25b5a1e9d3400d7e5a5752 (MIT, vendored in code/)
- **Pinned HF text encoders**:
  - m3rg-iitd/matscibert @ ced9d8f5f208712c4a90f98a246fe32155b29995
  - sentence-transformers/all-MiniLM-L6-v2 @ 1110a243fdf4706b3f48f1d95db1a4f5529b4d41
- **Headline result (seed 0, reference/results.json)**:
  - ylm_matscibert_s0: test dipole MAE 0.0856 (cos 0.9786, eq_err 2.10e-6), test force MAE 0.00686 (cos 0.9540, atom_acc 94.16%, eq_err 2.82e-6)
  - ylm_minilm_s0: test dipole MAE 0.0830 (cos 0.9809), test force MAE 0.00745 (cos 0.9445, atom_acc 74.62%)
- **Checkpoints**: All 3 MIT v0 checkpoints (ylm_matscibert_s0.pt, ylm_minilm_s0.pt, baseline_taskid_s0.pt) are fetched on demand from yaniguan/YLM@8d929ac via configs/v0_ckpts_manifest.json with SHA-256 verification.

## Commands
    python3 repro/ylm-equivariant-v0/check_cpu.py
    bash repro/ylm-equivariant-v0/run.sh --dry-run
    bash repro/ylm-equivariant-v0/run.sh --out repro/ylm-equivariant-v0/runs/repro
    python3 repro/ylm-equivariant-v0/verify.py --run-dir repro/ylm-equivariant-v0/runs/repro

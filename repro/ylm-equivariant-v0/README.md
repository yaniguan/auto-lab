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

## What run.sh does
1. Copies `code/` to the work tree and fetches the 3 v0 checkpoints (`configs/v0_ckpts_manifest.json`, sha256-verified).
2. Builds the venv (`torch==2.14.0+cu126`: compiled for sm_50 to sm_90, so the recorded V100 and RTX A6000 are supported; `make_venv` fails if the installed build differs) and downloads both text encoders at pinned revisions.
3. Unpacks the official TensorQA-v0 data with `scripts/06b_unpack_release.py --download` (release `v0.1.0` asset `tensorqa_v0.tar.gz`; the script and `python -m src.provenance --check-v0` verify the pinned sha256 values and the 84,757 questions / 584 unique strings / 19,843 molecules). This is the upstream-documented path (`README.md`, Reproduce; `DATA_CARD.md`): rebuilding labels with `scripts/01_make_labels.py` and `02_make_questions.py` yields a different question file across tblite/RDKit builds, so the v0 table must not be compared with a rebuild.
4. Embeds all 584 questions with each frozen encoder (`scripts/03_embed_text.py --name matscibert|minilm`).
5. Default: evaluates each checkpoint with `scripts/09_eval_checkpoint.py --ckpt checkpoints/v0/<name>.pt --data_dir data --splits test test_heldout --eval_rotations 32 --out OUT/eval_<name>.json`.
   `--train`: retrains each model with `scripts/04_train.py --text <matscibert|minilm|taskid> --name <name> --epochs 60 --batch_size 128 --lr 0.001 --seed 0 --eval_rotations 32 --output_dir OUT/train/<name>`, the arguments stored in each v0 checkpoint's `args`.
6. Writes `OUT/results.json` = `{name: {"test": ..., "test_heldout": ...}}` for `ylm_matscibert_s0`, `ylm_minilm_s0` and `baseline_taskid_s0`, the layout of `reference/results.json`, which `verify.py` reads. `check_cpu.py` runs the exact aggregation commands printed by `run.sh --dry-run` (both modes) and requires `verify.py` to accept the result.

## Changes in this revision
- The earlier run.sh called `scripts/01_sample_qm9.py` and `scripts/02_label_xtb.py` (they do not exist in YLM) and passed flags that `09_eval_checkpoint.py` and `04_train.py` do not have (`--text-emb`, `--splits <file>`, `--data` silently abbreviated to `--data_dir`). It now uses the vendored scripts with their real flags (checked by `repro/common/check_entrypoints.py`).
- `code/scripts/06b_unpack_release.py` was added, byte-identical to `YLM@8d929ac`.
- `code/pyproject.toml` lists the packages `lab`, `recipes` and `recipes.coscientist_posttrain`, but those directories were not part of the earlier snapshot, so `pip install --no-deps -e code` failed with `error: package directory 'lab' does not exist`. The three package markers `lab/__init__.py`, `recipes/__init__.py` and `recipes/coscientist_posttrain/__init__.py` are now included, byte-identical to `YLM@8d929ac`. The rest of `lab/` and `recipes/` is not needed by this job and is not vendored (some of those files record cluster scratch paths). The v0 scripts import `src` through their own `sys.path` setup.

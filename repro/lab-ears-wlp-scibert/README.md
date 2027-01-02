# Lab-Ears: Zero-Leakage SciBERT + BIOES CRF on Wet Lab Protocols (WLP)

## Summary
Zero-leakage 3-seed GPU training and evaluation of `TransformerBioesCrfTagger` (`allenai/scibert_scivocab_uncased` + first-piece subword pooling + 17-state BIOES Linear-Chain CRF) on the Wet Lab Protocols corpus (`chaitanya2334/WLP-Dataset@1f51ae6e620a5aa3590acf725713f430783f56d7`, MIT license; 374 train / 123 dev / 125 test protocols).
- **Source**: `yaniguan/lab-ears@ada793b35eef96b5f96ce7f510e0d1cf3bc841ee` (MIT license, vendored in `code/`).
- **Pinned Hugging Face encoder**: `allenai/scibert_scivocab_uncased@24f92d32b1bfb0bcaf9ab193ff3ad01e87732fc1` (enforced at runtime via `repro/common/fetch_hf_snapshot.py` and `--local-files-only`).
- **Reference hardware & runtime**: 1x NVIDIA L40S, 314.7 s wall time, 5.29 GB peak VRAM.
- **Reference dev hyperparameter best**: `dev_micro_f1_exact = 0.8822`, `dev_micro_f1_overlap = 0.9079`.

## Quickstart
```bash
# CPU-only check
python3 repro/lab-ears-wlp-scibert/check_cpu.py

# Dry run
bash repro/lab-ears-wlp-scibert/run.sh --dry-run

# Full GPU run (1x GPU with >= 8 GB VRAM)
bash repro/lab-ears-wlp-scibert/run.sh --out repro/lab-ears-wlp-scibert/runs/repro
python3 repro/lab-ears-wlp-scibert/verify.py --run-dir repro/lab-ears-wlp-scibert/runs/repro
```

## Environment
- `env/requirements.txt` pins `torch==2.14.0+cu126` (compiled for sm_50 to sm_90, which covers the recorded L40S, sm_89). The torch build of the original run was not recorded. `make_venv` fails if the installed build differs.

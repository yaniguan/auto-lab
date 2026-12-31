# Twinstep: Naive Padding vs Protocol-Boundary Sequence Packing

## Summary
GPU study comparing 6 batching/packing strategies (`naive_global_pad`, `naive_dynamic_pad`, `length_bucketed_pad`, `naive_concat_unmasked`, `protocol_pack_tok_norm`, `protocol_pack_protocol_norm`) across 3 seeds (`0, 1, 2`) and 3 protocol suites (`structured_multistage`, `open_protocols`, `all_protocols_heterogeneous`) using `ProtocolSequenceTransformer` (`d_model=160, n_heads=4, n_layers=4, d_ff=384`).
- **Source**: `yaniguan/twinstep@14de91ef84ce70dabb284e18b3f4739aa1473941` (MIT license, vendored in `code/`).
- **Reference hardware & runtime**: 1x NVIDIA GeForce RTX 2080 Ti (3,524.8 s total wall time).
- **Reference numbers (`structured_multistage`, iso-epoch 7-way macro F1)**:
  - `naive_dynamic_pad`: `0.7561 +- 0.0179`
  - `length_bucketed_pad`: `0.7547 +- 0.0226`
  - `naive_global_pad`: `0.7415 +- 0.0278`
  - `protocol_pack_tok_norm`: `0.7399 +- 0.0164`
  - `protocol_pack_protocol_norm`: `0.7374 +- 0.0263`
  - `naive_concat_unmasked`: `0.7099 +- 0.0295`

## Quickstart
```bash
# CPU-only check
python3 repro/twinstep-protocol-packing/check_cpu.py

# Dry run
bash repro/twinstep-protocol-packing/run.sh --dry-run

# Full GPU run (1x GPU with >= 8 GB VRAM)
bash repro/twinstep-protocol-packing/run.sh --out repro/twinstep-protocol-packing/runs/repro
python3 repro/twinstep-protocol-packing/verify.py --run-dir repro/twinstep-protocol-packing/runs/repro
```

## Environment
- `env/requirements.txt` pins `torch==2.11.0+cu128`, the build recorded in `reference/protocol_packing_vs_padding_gpu.json` (CUDA 12.8; compiled for sm_75 to sm_120, so the recorded RTX 2080 Ti (sm_75) is supported and V100 is not). `make_venv` fails if the installed build differs.

## Vendored Code
- `code/` is `twinstep@14de91e` except one line of `benchmarks/run_protocol_packing_vs_padding.py` (line 347): the upstream default for `--open-data-dir` pointed to a private cluster scratch directory and now points to `data/open_protocols` inside the work tree. `run.sh` always passes `--open-data-dir`, so the default is not used.
- `code/community_extensions/` (`__init__.py`, `saboteur_evolver.py`) was added in this revision, byte-identical to `14de91e`. `twinstep.injectors.synthesize_saboteur_records` loads `community_extensions/saboteur_evolver.py` when the file exists, and the benchmark calls it for every suite with `include_saboteurs=True`. Without the file the `structured_multistage` suite has 867 train / 251 test records instead of the recorded 869 / 253; with it, the train and test record counts and the short/long step counts match the reference exactly (measured on CPU with `build_all_study_suites`).

## Known Gap: open protocol corpus
`open_protocols` and `all_protocols_heterogeneous` are built from `data/open_protocols/`. The recorded run read a pre-populated cluster directory whose contents were not recorded (reference `protocol_counts`: open_protocols train 67 / val 30 / test 124 protocols). `scripts/fetch_open_protocols.py` at `14de91e` downloads only the catalog's sample slices (6 WLP protocols, 10 Opentrons files, 6 BioPlanner files, 2 BioProBench files), from which the loader builds 6 / 2 / 59 protocols (measured). The loader prefers `wlp/train`, `wlp/val` and `wlp/test` directories (top 48 / 24 / 36 protocols by size), up to 140 Opentrons JSON files and 24 BioPlanner files. These two suites will therefore differ from the reference; `verify.py` checks numbers only for `structured_multistage` (macro-F1 within 0.08 per arm) and only the presence of the other two suites.

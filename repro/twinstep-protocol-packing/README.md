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

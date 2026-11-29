# The Auto-Lab Post-Training & Data Flywheel (`L3` ↔ `L0`–`L6`)

Autonomous wet-lab agents fail when trained solely on static next-token prediction over literature text: free-form text models hallucinate reagent volumes, swap wash and read steps, ignore pipette capacity limits, and exploit naive scalar RL rewards via verbose `<think>` padding or answer-format gaming.

The Auto-Lab stack closes this gap with a four-stage **Execution-to-RLVR Flywheel**:

## 1. Episodic Logging, Causal Blame Filtering & Seeded Contrastive Twins (`lab-rehearsal` + `lab-attrib` → `twinstep`)

1. Every dry-run and mock/hardware run in [`lab-rehearsal`](https://github.com/yaniguan/lab-rehearsal) records structured violation traces (`enough_liquid`, `volume_in_range`, `no_overfill`, `no_tip_reuse`) into `runs.jsonl`.
2. After physical or simulated bench execution, [`lab-attrib`](https://github.com/yaniguan/lab-attrib) runs its 25-theorem Lean 4 blame calculus and NNLS precursor ghost-peak deconvolver—quarantining robotic execution glitches (`EXECUTION_ARTIFACT`) and ambiguous diffraction overlap (`AMBIGUOUS_CHARACTERIZATION`) so only **Proof-Carrying Positive and Negative Results** enter the SHA-256 scientific ledger (`0.0%` FDR, `0` poisoned memory entries).
3. [`twinstep`](https://github.com/yaniguan/twinstep) takes valid liquid-handling protocols (`transfer`, `mix`, `incubate`, `wash`, `read`) and deterministically injects six typed failure modes (`swap_order`, `wrong_volume`, `wrong_unit`, `missing_step`, `wrong_temperature`, `wrong_time`), paired with minimal liquid-flow and stage-barrier ordering DAGs.

## 2. Tensorized Filtering, Repair & GPU Packing (`labfill`)

Short, variable-length protocol traces (`8..512` tokens) waste ~70%-80% of compute on pad tokens under naive batching. [`labfill`](https://github.com/yaniguan/labfill) provides five recipes bridging data generation and single-GPU utilization, measured on both 1-thread CPU and UCLA Hoffman2 `g15` (`NVIDIA A100-SXM4-40GB`, `CUDA 12.8`, `PyTorch 2.11.0+cu128`, `312.00 TFLOPS` BF16 peak):

- **Recipe 1 & 5**: Overflow-free 120-bit tensorized protocol rule validation (`142,731.0 proto/s` at `B=16,384` in `114.8 ms` on A100, up to `10,000 mL` carboys; `308/310` live `YLM` `LabLean` CI match) and batched 96-well plate volume rehearsal (`181.2 plates/s` A100, `307.1 plates/s` 1T CPU, volume conserved).
- **Recipe 2**: Generate-N / Check / Keep filtering (`33,657.6 candidates/s` on A100, `0.0%` false positives) and intent-preserving single-edit repair (`K=26` parallel edits, `100.0%` checker pass rate at `503.2-504.4 proto/s` on A100).
- **Recipe 4**: Ding et al. (2024) `O(N log N)` Segment-Tree Best-Fit-Decreasing (`pack_sequences_obfd`) raises useful-token density from `20.3%` (`94,047.1 tok/s`, `0.62%` MFU) to `98.7%-100.0%` on A100: `352,987.8 tok/s` (`2.32%` MFU, `3.62x`) via PyTorch `cu128` `varlen_attn` FlashAttention-2 BF16 (`e2_packed_varlen_bf16`), `172,410.3 tok/s` (`1.13%` MFU) via compiled `FlexAttention` (`h_block_sparse_bf16`), `495,088.1 tok/s` (`3.25%` MFU, `5.18x`) via `f_packed_torch_compile`, and **`824,039.1 tok/s` (`5.41%` MFU, `8.76x` speedup, `4.9 ms/step`)** via static-shape `i_cuda_graphs`.

## 3. Multi-Stage Verified Post-Training (`labbench-posttrain` / `labrl`)

[`labbench-posttrain`](https://github.com/yaniguan/labbench-posttrain) unifies two domain tracks (**Scientist** + **Operator**) and code-checked protocol/electrolyte RL environments (`BioProBench` `PQA`/`ORD`/`ERR`/`GEN` + `CALiSol-23` conductivity) under the installable `labrl` SDK:

```text
SFT (Anchor Policy)
  └──► Offline Preference & Hybrid Alignment: DPO / MPO (DPO + BCO + SFT) / TROPD (On-Policy Distillation)
         └──► Online Verifiable RL (RLVR): PPO (Causal GAE / VAPO) / GRPO / GDPO (Multi-Reward) + DAPO
                └──► Evaluation Harness: LAB-Bench (Strictly Eval-Only Canary Guard) & Prospective Blind Holdout
```

Key post-training safeguards and measured Hoffman2 GPU baselines (`g34`, `1x NVIDIA RTX PRO 6000 Blackwell Server Edition`, `94.97 GiB` VRAM, BF16 + PEFT LoRA `r=16, alpha=32`) in `labbench-posttrain`:
- **Cryptographic `SplitGuard`**: 49,139 multi-origin records (`40,491` train / `4,321` val / `4,327` test, `0` `cid|` fallbacks) with **0 cross-split group overlap**, strict separation of `measurement` (`29,399`), `compute` (`13,990`), `ml_prediction` (`5,667`), and `human_annotation` (`83`), and an NFKC/Base64/hex-hardened canary block preventing training on `data/labbench/`.
- **Spurious-Reward Control Ladder (`#18`, `Qwen/Qwen3-1.7B` 4 Arms x 3 Seeds)**: `grpo_random_control` drops to `0.1900 +- 0.0269` (`-0.0235` below `0.2135` Base, falsifying spurious random-reward boost) vs `gspo_true` `0.2317 +- 0.0059`, `grpo_true` `0.2247 +- 0.0087`, and `grpo_format_control` `0.2349 +- 0.0027` (isolating cold-start `[ANSWER_START]` tag dominance on macro while true-reward RL lifts `ORD` step ordering `0.1134 -> 0.1480/0.1468`).
- **Sequential `SFT -> MPO -> GDPO` (`#49`, `Qwen/Qwen3-8B` 3 Seeds, Frozen `SFT` `k3` KL Anchor)**: Monotonically improves held-out `BioProBench` test macro `0.4082` Base -> `0.4602 +- 0.0089` `SFT` -> `0.4656 +- 0.0108` `MPO` -> **`0.4786 +- 0.0071` `GDPO`** with **`0.3455 +- 0.0063`** zero-shot `LAB-Bench` transfer (`0.3981` `ProtocolQA`), and reaches **`0.2248 +- 0.0202`** macro / **`0.3637 +- 0.0403`** `calisol_predict` (`0.0860` `calisol_design`) on zero-DOI-leakage `CALiSol-23`.
- **Dual Execution Engines**: `TorchLocalEngine` for CPU smoke verification and 1xGPU BF16 + LoRA runs, plus pinned `yaniguan/RL` `NeMoRLEngine` 4-axis recipe generation (`algo x domain x model x hardware`) for multi-node `8xA100` / `H100` clusters.

## 4. Edge Compression & Bench Deployment (`lab-feet` → `L1`/`L2`)

Once a Scientist or Operator policy is aligned and verified in `labbench-posttrain`, [`lab-feet`](https://github.com/yaniguan/lab-feet) targets distillation and low-bit quantization (`int8` and `4-bit` packed weights, `35×` parameter reduction in the baseline MLP probe) so routine sensory monitoring (`lab-ears`), step checking, and tactile reflex loops (`lab-hands`) execute locally next to the bench without round-trip cloud latency.

# Qwen3-8B Tool-Calling GPU Run: Results and Profiling Report

**Hardware and cost:** one NVIDIA H100 80GB HBM3 (driver 580.105.08). The instance ran from 3:15:43 PM to 5:20:30 PM PT on December 31, 2026 (2 h 04 m 47 s). Total spend was $11.80 against a $58 cap. That includes $1.628 from two earlier launches that failed.

## 1. What completed and what failed

| Stage | Outcome |
| --- | --- |
| Setup, data check | Completed. Datasets matched their manifests. |
| vLLM check, base model | Completed (`ok: true`) |
| Solver-only evaluation | Stored results were reused, not rerun |
| SFT, 300 steps | Completed. Wall time 2966.0 s, 12 checkpoints (every 25 steps) |
| SFT evaluation | Completed on vLLM with no fallbacks (4 vLLM calls) |
| vLLM check, SFT model | Completed (`ok: true`) |
| Profiling | Completed: throughput logs, GPU sampling, Nsight Systems, torch traces |
| GRPO seed 0 | Aborted after 20 steps (744.7 s wall time). No checkpoints saved. |
| GRPO seed 0 evaluation | Failed while loading the tokenizer |
| GRPO seed 1 | Not started |
| Final report | Not started |

## 2. SFT evaluation compared with the solver-only evaluation

| Split | n | Solver-only strict | SFT strict | Solver-only mean_total | SFT mean_total | Tool-call rate (both) |
| --- | --- | --- | --- | --- | --- | --- |
| design/dev | 500 | 0.894 | 0.894 (447/500) | 0.83906 | 0.83910 | 1.0 |
| recovery/dev | 500 | 0.842 | 0.842 (421/500) | 0.89711 | 0.89711 | 1.0 |
| design/test_id | 1000 | 0.896 | 0.896 (896/1000) | 0.84179 | 0.84202 | 1.0 |
| recovery/test_id | 1000 | 0.828 | 0.828 (828/1000) | 0.88156 | 0.88156 | 1.0 |

- The SFT model called the tool on every evaluated item.
- Strict scores are identical to the solver-only baseline on all four splits.
- mean_total is identical for recovery. For design it differs only in the fourth decimal place.
- The SFT result therefore shows that the model learned to call the tool. The tool's output decides the score. This run does not measure any gain beyond the solver.
- SFT evaluation wall time was 1106.1 s in total. The stored solver-only evaluation took 1632.8 s. These were different runs, so the times are not a controlled comparison.

**SFT training:**
- Loss fell from 2.046875 at step 0 to 3.596e-7 at step 299.
- Settings: batch size 16, micro-batch 1, learning rate 2e-4, LoRA r=32 / alpha=64, maximum length 8192, 12,000 examples.
- Mean step time was 9.66 s (p50 9.01 s, max 28.69 s).
- Mean throughput was 4494.1 tokens/s over 300 steps (p50 4607.0, max 5339.2). The run status gives 4487.8 tokens/s, probably from a slightly different set of steps.
- Peak GPU memory was 26.225 GB.
- Each checkpoint save took 16.5-18.8 s.

## 3. GRPO seed 0: why it stopped and why its evaluation failed

**Why training stopped**
- Configuration: 100 planned steps, 8 prompts per step, group size 8, maximum 96 new tokens, learning rate 1e-5, KL coefficient 0.01, LoRA initialized from the SFT adapter, vLLM rollouts.
- Recorded status: `aborted: zero-variance fraction above 0.3 for 20 consecutive steps`.
- Every recorded step had a zero-variance fraction of 1.0. Every completion in a group got the same reward, so no group produced a usable advantage.
- The trainer skipped the update on every step and aborted at the 20-step limit.
- There were 3840 tool calls across 3840 completions (tool-call rate 1.0) and 60 vLLM calls.
- No checkpoint was written, because the first one was due at step 25.
- The saved adapter is byte-identical to the SFT adapter (SHA-256 `707b18a7...920c88`). No GRPO update was ever applied.

**Why evaluation failed**
- Profiling had exported `LABPT_ADAPTER_ONLY=1` into the shell, and later stages inherited it.
- As a result, GRPO created the merged directory `runs/showcase/toolcall/grpo_s0/hf` but left it empty.
- The run summary lists `hf_dir` as the adapter directory, but evaluation loaded the empty `hf` directory.
- `AutoTokenizer.from_pretrained` found no tokenizer files there and raised `ValueError: Couldn't instantiate the backend tokenizer`. The error text about sentencepiece/tiktoken is a secondary message, not the actual cause.

**Checks on CPU (transformers 5.27.1)**
- The SFT and GRPO adapter tokenizers both load and produce identical token ids for the same text.
- The adapter weights load from safetensors.
- The only `tokenizer_config` difference is `is_local` (false for SFT, true for GRPO). It does not affect loading.
- The adapters were not merged here, because the base model was not stored on the machine.

**Fix:** `run_toolcall.sh` now sets `LABPT_ADAPTER_ONLY=1` only on the four profiling commands. This fix has not yet been tested in a run.

## 4. Profiling

**Throughput and memory (short profiling runs plus the full SFT run)**

| Run | Steps | tokens/s mean (p50 / max) | Peak GPU GB | Per-step timing (mean) |
| --- | --- | --- | --- | --- |
| profile_sft | 6 | 3200.2 (3322.2 / 3442.0) | 25.542 | train 12.42 s |
| profile_sft_torch | 6 | 2981.8 (3736.4 / 3994.2) | 25.542 | train 36.32 s (p50 11.01, max 138.13) |
| sft (full run) | 300 | 4494.1 (4607.0 / 5339.2) | 26.225 | train 9.66 s |
| profile_grpo | 4 | 1091.4 (1060.2 / 1173.9) | 53.921 | rollout 2.47 s, score 0.79 s, train 44.82 s |
| profile_grpo_torch | 4 | 1093.5 (1069.6 / 1167.5) | 53.921 | rollout 2.46 s, score 0.69 s, train 42.57 s |

- The 138 s maximum step in the torch-profiled SFT run raises its mean. Its p50 (11.01 s) is close to the plain profiling run.
- In GRPO, the training step takes up most of each step: about 45 s, against about 3.3 s for rollout plus scoring.
- GRPO peak memory is about 2.1 times SFT's, and its throughput is about one third of the SFT profiling run's.

**GPU sampling over the whole run (1222 samples)**
- GPU utilization: mean 42.6%, p95 100%.
- Memory-controller utilization: mean 24.4%, p95 62%, max 85%.
- Memory used: mean 35,638 MiB, p95 and max 69,919 MiB. This is above every torch-reported peak. The likely cause is memory held outside the PyTorch allocator, such as vLLM's engine reservation.
- Power: mean 346.4 W, p95 667.0 W, max 700.58 W.
- Temperature: mean 43.8  degC, max 64  degC.

**Nsight Systems ranges, GRPO**

| Range | Total | Instances | Share of NVTX time |
| --- | --- | --- | --- |
| fwd_bwd | 93.94 s | 4 | 70.8% (about 23.5 s each) |
| rollout | 35.60 s | 12 | 26.8% |
| score | 3.09 s | 768 | 2.3% |

- The CCCL/cuBLAS ranges (DeviceSelect, DeviceReduce, DeviceScan, cublasCreate) each total 0.024 s or less.

**Nsight Systems ranges, SFT**
- The NVTX table has 5,605,277 rows, because `--nvtx` labels every operator with unique sequence and operation ids. Only the 40 slowest were kept.
- Top range: `fwd`, 22.38 s over 96 ranges.
- The next largest are single-instance ranges:
  - two `aten::copy_` at 0.73 s each
  - `LigerRMSNormFunction` (op 15958) at 0.53 s
  - several `aten::linear` / `matmul` / `mm` at about 0.21-0.22 s each
  - `AdamW.step` at 0.145 s
  - `aten::item` / `_local_scalar_dense` host syncs at 0.07-0.10 s each
- Percentages are computed over the summed NVTX time, which counts nested operator ranges. They should not be read as shares of wall time.

**GRPO swimlane (about 230 s timeline)**
- One long rollout runs from about 10 s to 37 s. Later rollout, score and fwd_bwd bars are short.
- There are four fwd_bwd blocks, at about 43-65 s, 119-145 s, 152-174 s and 185-208 s. GPU kernel activity on stream 13 lines up with them.
- Between about 65 s and 117 s there are no NVTX ranges or kernels. The GPU sits idle for roughly 50 s.
- Stream 25 is active only at about 27-32 s, and stream 7 shows a single event near 10 s.
- After about 208 s, the timeline shows a dense burst of memory copies.

**SFT swimlane (about 152 s timeline)**
- Memory copies run from 0 to about 17 s.
- No GPU activity follows until about 51 s.
- From about 53 s to 128 s, stream 7 kernels run continuously, matching the 96 `fwd` ranges.
- The two 0.73 s `copy_` ranges sit at about 129 s and 149 s, inside a dense memory-copy burst from about 129 s to 152 s.
- The first roughly 50 s of the profiled window contain no compute.

**Large profile log**
- `profile.log` reached 1.1 GB because the full SFT NVTX table (about 5.6 M rows) was copied into the stage log.
- `profile_nsys.sh` now writes that table to `nvtx_summary.txt` and prints only the first 30 lines.
- `profile_summary.py` stores only the 40 slowest ranges.
- Timelines, torch traces, the full NVTX table, and the SFT adapter weights (grpo_s0 is bit-identical and not duplicated) are hosted on GitHub Release `repro-qwen3-8b-toolcall-v1` (pinned in `release_assets.json`) and restored with `python3 results/restore_results.py`.

## 5. Limits of the result

- **No model skill beyond the tool was measured.** SFT strict scores equal the solver-only scores exactly, so the ceiling is set by the solver.
- **No GRPO result exists.** No update was applied, no GRPO checkpoint exists, and there is no GRPO evaluation score. The zero-variance collapse happened on inputs where the SFT policy already gave uniform rewards within each group. Nothing was tested to find out whether more diverse rollouts would change that.
- **Only one seed.** GRPO seed 1 was not run, so there is no variance estimate for any stage.
- **Solver-only results were reused,** not regenerated on this instance.
- **Evaluation covers dev and test_id only.** No out-of-distribution split was evaluated.
- **The loss figure is not a generalization measure.** SFT loss of 3.6e-7 shows the training targets were fit almost exactly; it says nothing on its own about generalization.
- **Profiling runs are short** (4 GRPO steps, 6 SFT steps). The torch-profiled runs carry profiler overhead, with a 138 s outlier step.
- **GPU sampling covers the whole instance lifetime** and mixes setup, evaluation, training and idle time. The 42.6% mean utilization is not specific to any one stage.
- **The SFT Nsight percentages** come from nested per-operator ranges and do not represent wall-time shares.

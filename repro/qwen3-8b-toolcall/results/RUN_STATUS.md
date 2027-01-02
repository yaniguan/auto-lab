# Qwen3-8B tool-calling run status

Lambda Cloud instance (us-southeast-1), NVIDIA H100 80GB HBM3,
driver 580.105.08. Launched December 31, 2026 at 3:15:43 PM PT and terminated at
5:20:30 PM PT after a SHA-256 verified final backup.

Cumulative spend was $11.80 of the $58 cap, including $1.628 from two earlier
failed launches. No Lambda instance is running.

## What finished

| Stage | Status |
| --- | --- |
| setup | done |
| data check | done, datasets matched manifests |
| vLLM check on the base model | done, engine vllm, ok true |
| solver-only evaluation | reused stored results |
| SFT, 300 steps | done |
| SFT evaluation | done, engine vllm, no fallback |
| vLLM check on the SFT model | done, engine vllm, ok true |
| profiling | done, including Nsight Systems swimlanes |
| GRPO seed 0 | stopped early after 20 steps because reward variance was zero |
| GRPO seed 0 evaluation | failed while loading the tokenizer |
| GRPO seed 1 | not started |
| report | not started |

## SFT evaluation

The SFT model called the tool on every evaluated item. Strict scores:

| Skill | dev | test_id |
| --- | --- | --- |
| design | 0.894 (447/500) | 0.896 (896/1000) |
| recovery | 0.842 (421/500) | 0.828 (828/1000) |

These match the stored solver-only evaluation. SFT learned to call the tool, and
the tool result is the score.

SFT loss went from 2.046875 at step 0 to 0.0000003596 at step 299.
Mean throughput was 4487.8 tokens/s. Peak GPU memory was 26.225 GB.
Mean step time was 9.68 s.

## GRPO seed 0

Every recorded step had zero-variance fraction 1.0. The trainer skipped updates
when no group had reward variance, then aborted after 20 consecutive such steps.
The saved adapter weights are identical to the SFT adapter:

SHA-256 707b18a73e6970e5d43f760e3fb6783ef2254ddb178cf72623a63669d0920c88

The run summary records hf_dir as runs/showcase/toolcall/grpo_s0/adapter.
The merged directory runs/showcase/toolcall/grpo_s0/hf was created empty and was
not filled, because profiling had exported LABPT_ADAPTER_ONLY=1 into the same
shell. Evaluation then loaded that empty directory and failed with:

ValueError: Couldn't instantiate the backend tokenizer

The tokenizer files saved in the adapter directory are valid. On CPU, both the
SFT adapter tokenizer and the GRPO adapter tokenizer load with transformers
5.27.1, and both encode the same text to the same ids. The adapter weights also
load from safetensors on CPU. The base model is not stored on this machine, so
the adapters were not merged into a full model here.

The only tokenizer_config difference is is_local: false in the SFT adapter and
true in the GRPO adapter. That records whether the tokenizer was loaded from a
local directory. It does not prevent loading.

## Fix for a later run

scripts/showcase/run_toolcall.sh now sets LABPT_ADAPTER_ONLY=1 only on the four
profiling commands. It no longer exports that variable for later stages, so GRPO
can write the merged checkpoint that evaluation loads.

## Profiling

Nsight Systems swimlanes:

- results/showcase/toolcall/profile/nsys_sft/swimlane.png
- results/showcase/toolcall/profile/nsys_grpo/swimlane.png

The readable summary is results/showcase/toolcall/profile/summary.md.
summary.compact.json keeps the 40 slowest NVTX ranges instead of every range.

SFT Nsight profiling used --nvtx, which labels every operator. Those labels
include unique sequence and operation ids, so the SFT NVTX summary has about
5.6 million rows. profile.log is 1.1 GB because it copied that table to the
stage log. For later runs, profile_nsys.sh writes the table to nvtx_summary.txt
and prints only the first 30 lines. profile_summary.py stores only the 40
slowest ranges.

GPU sampling over the run: utilization mean 42.6%, p95 100%; memory used mean
35638 MiB, p95 69919 MiB.

GRPO Nsight ranges: fwd_bwd 93.94 s over 4 ranges, rollout 35.60 s over 12
ranges, score 3.09 s over 768 ranges.

Profile runs: SFT about 3200 tokens/s and 25.542 GB peak memory; GRPO about
1091 tokens/s and 53.921 GB peak memory.

Large timelines, torch traces, the full SFT NVTX table, and the SFT adapter weights
(grpo_s0 weights are bit-identical and omitted as a duplicate download) are hosted
on GitHub Release `repro-qwen3-8b-toolcall-v1` (pinned in `release_assets.json`).
Restore them with:

    python3 results/restore_results.py

from the package directory.

# Tool-calling GPU cost estimate

No GPU instance was launched for this estimate. Price: one H100 SXM at 4.89 USD/h.

## Base model

| Model | Parameters | License | bf16 weights |
| --- | --- | --- | --- |
| Qwen/Qwen3-8B | 8,190,735,360 | Apache-2.0 | 15.26 GiB |
| Qwen/Qwen3-14B | 14,768,307,200 | Apache-2.0 | 27.51 GiB |
| openai/gpt-oss-20b | 20,914,757,184 | Apache-2.0 | 38.96 GiB if dequantized; 12.82 GiB on disk as MXFP4 |
| Qwen/Qwen3-32B | 32.76B | Apache-2.0 | 65.5 GB |

The GRPO trainer keeps the policy, a frozen reference copy from `clone_frozen`, and a vLLM copy.

- Qwen3-14B: 3 x 27.51 = 82.53 GiB before activations, LoRA optimizer state and KV cache. One H100 has 80 GB, about 79.6 GiB. It does not fit.
- gpt-oss-20b in bf16: one copy is 38.96 GiB, two copies are 77.9 GiB, three copies are 116.9 GiB. It does not fit the current GRPO layout. MXFP4 training and the gpt-oss tool-call format are not wired into this trainer.
- Qwen3-32B: one bf16 copy is already about 61 GiB, so a vLLM copy does not fit.
- Qwen3-8B: 3 x 15.26 = 45.77 GiB. The measured Qwen3-4B GRPO peak allocated memory was 42.9 GB. This is the closest dense model in the same family that is expected to fit. The 8B fit is estimated, not measured.

Chosen prepared base: `Qwen/Qwen3-8B`. It is not a 20B model. No model near 20B fits one 80 GB H100 for GRPO with the current three-copy layout.

## Time basis

Measured Qwen3-4B runs on one H100:

- SFT: 1500 steps, 12103 s, about 8.07 s/step
- GRPO: 200 steps, about 11100 s, about 55.5 s/step
- SFT eval: 762 s
- GRPO eval of two seeds: 2105 s
- setup: 208 s

The prepared round is tool-calling SFT for 300 steps, then GRPO for 100 steps at seeds 0 and 1, plus eval and profiling. Tool-call completions are short, but prompts are long, so GRPO step time is not assumed to fall by the full completion-length ratio.

Scale from 4B to 8B by parameter count: 8.19 / 4.02 = 2.04.

| Stage | Low hours | Expected hours | High hours |
| --- | --- | --- | --- |
| setup and data check | 0.1 | 0.15 | 0.3 |
| CPU oracle-caller eval | 0.4 | 0.5 | 0.6 |
| tool SFT, 300 steps | 1.0 | 1.4 | 2.0 |
| GRPO, 100 steps x 2 seeds | 4.8 | 6.3 | 8.0 |
| solver calls inside GRPO reward | 0.6 | 1.3 | 2.0 |
| model eval | 0.6 | 1.0 | 2.0 |
| profiling | 0.3 | 0.4 | 0.8 |
| total | 7.8 | 11.1 | 15.7 |
| cost at 4.89 USD/h | 38 | 54 | 77 |

The expected 8B tool-calling SFT + GRPO round is about 11 hours and about 54 USD, range about 38 to 77 USD. It does not fit the approved 10-25 USD range, and it does not fit a 30 USD hard cap.

A 14B or 20B GRPO round would cost more if the memory layout were changed so that it fit. It is not a runnable single-H100 job with the current trainer.

SFT only, without GRPO, is smaller. For Qwen3-8B, setup + SFT + eval + profiling is about 2 to 4 hours, about 10 to 20 USD. That does not include GRPO.

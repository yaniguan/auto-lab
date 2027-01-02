# Tool-calling design and recovery

This document describes the tool-calling round for the design and recovery skills.

## Why the targets are tool calls

A single-turn text policy has to write the full answer. On design, the previous
round replaced most `train_sft` references with `oracle_output`, which depends on
hidden parameters that are not in the prompt. That target is not a function of
the visible input.

The observable solver reads only `public_item(item)`. A policy that calls that
solver can reach the solver's strict score without copying a long JSON answer.

## Data

1. `scripts/showcase/build_observable_design.py` rewrites
   `data/showcase/design/train_sft.jsonl`. Prompts, ids and `prompt_hash` stay
   the same. The target becomes the observable solver output, and
   `reference_source` is `observable_solver`. `reference_check` is rescored with
   the design verifier. The manifest records the new sha256 and the previous
   sha256.
2. `scripts/showcase/build_toolcall_data.py` writes
   `data/showcase/toolcall/<skill>/<split>.jsonl` and
   `data/showcase/toolcall/manifest.json`.

Each tool-calling row contains the tool prompt, the tool call as `reference`,
the tool result, and the verifier score of that result.

## Tools

| Tool | Skill | Implementation |
| --- | --- | --- |
| `solve_design` | design | `labpt.showcase.tools.design_solver.solve_design` |
| `solve_recovery` | recovery | `labpt.showcase.tools.recovery_solver.solve_recovery` |

Both tools take no arguments. The harness binds the current item and passes only
its public part to the solver.

Call format:

```
<tool_call>
{"name": "solve_design", "arguments": {}}
</tool_call>
```

Default scoring mode is `tool_result`: a valid call is executed and the tool
result is scored. A completion with no tool call is scored as the answer text.
A call to the other skill's tool is rejected and the raw text is scored.

The same harness is used by `scripts/showcase/eval_tool.py` and by the GRPO
reward in `scripts/showcase/train_tool_grpo.py`.

`--oracle-caller` scores the tool result on every item. It is the ceiling of a
policy that always calls the correct tool. It is not a trained model score.

## Recovery solver

The scripted recovery teacher handles at most two simultaneous faults and is
weak on `underfilled_source`. `solve_recovery` searches up to three faults,
re-estimates the underfilled source volume with a fine likelihood scan, and
refines continuous fault parameters. It still uses only the public trace.

Recovery 99% is not a target of this round. Some faults are not identifiable
from the public trace, and reaching 99% would require adding missing constants
to the benchmark. That would be a benchmark change, not a model score.

## Base model and one H100

The requested size is about 20B.

| Model | Parameters | License | bf16 weights |
| --- | --- | --- | --- |
| Qwen/Qwen3-8B | 8,190,735,360 | Apache-2.0 | 16.4 GB |
| Qwen/Qwen3-14B | 14,768,307,200 | Apache-2.0 | 29.5 GB |
| openai/gpt-oss-20b | 20,914,757,184 | Apache-2.0 | 13.8 GB on disk as MXFP4 |
| Qwen/Qwen3-32B | 32.76B | Apache-2.0 | 65.5 GB |

The current GRPO trainer keeps three bf16 copies on the GPU: the policy, a
frozen reference made by `clone_frozen`, and a vLLM copy used for rollouts.

- Qwen3-32B: one bf16 copy is 65.5 GB, so a second copy does not fit.
- Qwen3-14B: three bf16 copies are about 88.6 GB before activations, optimizer
  state and KV cache, so it does not fit 80 GB.
- gpt-oss-20b is the closest model to 20B. Its checkpoint is MXFP4, but this
  trainer loads bf16 and clones the reference, which would be about 41.8 GB per
  copy. It also uses a different chat and tool-call format from the Qwen
  `<tool_call>` format used here. It is not prepared as the training base.
- Qwen3-8B: three bf16 copies are about 49.1 GB. The measured Qwen3-4B GRPO
  peak allocated memory was 42.9 GB, which leaves room for the extra weights if
  vLLM memory is kept near the previous setting. This fit is an estimate from
  the 4B measurement, not a measurement of 8B.

The prepared run therefore uses `Qwen/Qwen3-8B`. Qwen3-14B would need a trainer
change that does not keep a separate reference copy, and even then the fit
would be tight. That change is not in this round.

## Run

`scripts/showcase/run_toolcall.sh` refuses to start if the NVIDIA driver major
version is below 580. It then runs setup, a dataset hash check, the oracle-caller
eval, tool-calling SFT, SFT eval, GRPO seeds 0 and 1, GRPO eval, and profiling.

Profiling writes:

- `results/showcase/toolcall/profile/gpu_samples.csv` from `nvidia-smi` every 5 s
- Nsight Systems reports and `showcase.nsys-rep` timelines for short SFT and GRPO runs
- torch profiler traces from separate short runs, because Nsight and the torch profiler both use CUPTI
- `scripts/showcase/profile_summary.py` output

`scripts/showcase/live_metrics.py --watch` writes `metrics_live.json` every 30 s
with the current stage, latest step loss or reward, and estimated spend.

The spend guard stops before a stage if estimated spend is at least 28 USD.
The hard cap is 30 USD. Estimated spend is 4.89 USD/h times hours since the job
started.

Adapters are saved every 25 steps under `<out>/checkpoints/step_XXXXXX`.

## Evaluation comparison

Report strict scores on the unchanged verifier.

| Arm | Recovery dev | Design dev |
| --- | --- | --- |
| Previous GRPO seed 1 | 0.542 | 0.662 |
| Observable design solver | | about 0.90 |

Fill the tool-calling rows only with measured scores from this round.

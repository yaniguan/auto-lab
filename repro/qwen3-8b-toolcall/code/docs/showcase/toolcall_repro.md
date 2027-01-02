# Reproduce the tool-calling data and CPU ceilings

All commands run from the repository root. CPU only.

## Environment

The CPU data build used Python 3.12 with numpy and scipy from the system interpreter.
The planned GPU environment is the pinned showcase environment:

- Python 3.12
- torch 2.14.0 (CUDA 13.0 wheels, NVIDIA driver >= 580)
- vllm 0.36.0
- transformers 5.27.1
- peft 0.22.0
- accelerate 1.16.0
- pins: `scripts/showcase/requirements-gpu.txt`
- lock: `scripts/showcase/requirements-gpu.lock.txt`

Record the installed environment on the GPU machine with:

```
PYTHONPATH=.:src python scripts/showcase/env_report.py --pins scripts/showcase/requirements-gpu.txt --out results/showcase/toolcall/env.json --check
```

## Design training targets

```
PYTHONPATH=.:src python scripts/showcase/build_observable_design.py --data data/showcase --splits train_sft --workers 6
```

This replaces the design `train_sft` references with `solve_design`, which reads only `public_item(item)`. Prompts, ids and `prompt_hash` are unchanged.

Measured result of this rewrite:

- rows: 6000
- `reference_source`: `observable_solver` for all 6000 rows
- reference strict rate: 0.9062 (5437/6000)
- indicator_assay: 0.8777 (4034/4596)
- electrolyte: 0.9993 (1403/1404)
- sha256: `080d55062131fe9c456027070c308731e36e81e1ec0ef5464d52cd6d3395eeb7`
- previous sha256: `f3882a9b307b12fe9542797bb113d067fe42271c61c506aaed8c5049d282ee0a`

## Tool-calling trajectories

```
PYTHONPATH=.:src python scripts/showcase/build_toolcall_data.py --skip-tool-result --workers 2
```

`--skip-tool-result` writes the tool-call targets without rerunning the solvers. The solver scores are measured separately:

```
PYTHONPATH=.:src python scripts/showcase/eval_tool.py --oracle-caller --splits dev test_id --workers 7 --out results/showcase/toolcall_eval
```

Measured oracle-caller strict scores, where every item is answered by the correct tool:

| Skill | dev | test_id |
| --- | --- | --- |
| design | 0.894 (447/500) | 0.896 (896/1000) |
| recovery | 0.842 (421/500) | 0.828 (828/1000) |

The earlier stored design solver file reported 0.898 dev and 0.900 test_id. The current port, scored by the repository verifier, measured 0.894 dev and 0.896 test_id. Use the current measured numbers.

## Recovery solver

`src/labpt/showcase/tools/recovery_solver.py` is the extended solver. On dev it matches the selected prototype on all 500 items: 421/500 = 0.842.

| Fault count | Scripted teacher dev | Extended solver dev |
| --- | --- | --- |
| 1 | 187/233 = 0.803 | 217/233 = 0.931 |
| 2 | 136/216 = 0.630 | 166/216 = 0.769 |
| 3 | 0/51 = 0.000 | 38/51 = 0.745 |
| underfilled_source, one fault | 1/29 | 28/29 |
| all dev | 323/500 = 0.646 | 421/500 = 0.842 |

The extended solver loses 7 dev items that the scripted teacher passed. A per-item choice of the better of the two, which uses the gold score and is not available at inference, would be 428/500 = 0.856. The structural ceiling quoted earlier, if the two-fault limit and `underfilled_source` were both fixed with no regressions, is 434/500 = 0.868. Recovery 99% is not reached.

## GPU run, not launched

```
BASE_MODEL=Qwen/Qwen3-8B bash scripts/showcase/run_toolcall.sh
```

The script exits before training if the NVIDIA driver major version is below 580. It stops before a stage if estimated spend reaches 28 USD. The hard cap is 30 USD.

Context length is 8192. On the recovery tool-calling `train_sft` split, 1115 of 6000 prompts are longer than 4096 tokens with the Qwen3 tokenizer, and the longest is 5521 tokens.

## Approved run budget and execution order

This round uses Qwen/Qwen3-8B on one H100 SXM at 4.89 USD/h, with a hard cap of 58 USD.
Launch-time settings are recorded in the downloaded environment report and pip freeze.

    JOB_START_EPOCH=$(date +%s) BASE_MODEL=Qwen/Qwen3-8B bash scripts/showcase/run_toolcall.sh

The run starts vLLM on the base model before SFT and on the SFT checkpoint before GRPO.
Any fallback from vLLM stops the run. Short profiling runs, including Nsight Systems and
the torch profiler, take place before the main GRPO stages. Each GRPO seed is evaluated
immediately after training. Before the second seed, `scripts/showcase/toolcall_budget.py`
projects the total cost; the second seed is skipped if that projection exceeds 56 USD.

Outputs are stored in `results/showcase/toolcall` and `runs/showcase/toolcall`.

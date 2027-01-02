# Reproduce Qwen3-8B tool-calling training

This package contains the code and all training and evaluation data for the Qwen3-8B
tool-calling round. Run every command from the repository root on one NVIDIA H100
80 GB SXM machine with NVIDIA driver 580 or newer.

## Files

| Path | Contents |
| --- | --- |
| `scripts/showcase/run_toolcall.sh` | Installs the environment, checks data, trains, evaluates, and profiles |
| `scripts/showcase/start_toolcall_detached.py` | Starts the same job detached from the terminal without starting a duplicate |
| `configs/showcase/toolcall.yaml` | Model, training, evaluation, profiling, and budget settings |
| `scripts/showcase/requirements-gpu.txt` | Direct GPU dependencies |
| `scripts/showcase/requirements-gpu.lock.txt` | Pinned Python 3.12 environment |
| `data/showcase/manifest.json` | Original dataset file hashes |
| `data/showcase/toolcall/` | Tool-calling prompts and target tool calls for design and recovery |
| `data/showcase/toolcall/manifest.json` | Tool-calling dataset hashes |
| `docs/showcase/toolcall_files.sha256` | SHA-256 hashes of the code and data in this package |

## Verify and run

```bash
sha256sum -c docs/showcase/toolcall_files.sha256
BASE_MODEL=Qwen/Qwen3-8B bash scripts/showcase/run_toolcall.sh
```

To run detached:

```bash
BASE_MODEL=Qwen/Qwen3-8B TOOLCALL_JOB_HOME="$PWD/.." python3 scripts/showcase/start_toolcall_detached.py start
TOOLCALL_JOB_HOME="$PWD/.." python3 scripts/showcase/start_toolcall_detached.py status
```

The base model is downloaded from Hugging Face as `Qwen/Qwen3-8B`. The run stores the
exact installed packages in `results/showcase/toolcall/env.json` and
`results/showcase/toolcall/pip-freeze.txt`.

## Stages

1. Driver check, environment setup, and dataset hash check.
2. vLLM generation check on the base model. A fallback to another engine stops the run.
3. LoRA SFT, 300 steps, seed 0, batch size 16, context 8192.
4. Evaluation on dev and test_id for design and recovery.
5. Another vLLM check, then Nsight Systems and torch profiler runs.
6. GRPO seed 0 and seed 1, 100 steps each, evaluating each seed after training.
   The second seed is skipped if the projected cost exceeds 56 USD. No new stage starts
   after 55 USD; the supervising process terminates the instance before 58 USD.

Adapters are saved every 25 steps in `runs/showcase/toolcall/<stage>/checkpoints/`.
Live metrics are in `results/showcase/toolcall/metrics_live.json`. The final comparison is
`results/showcase/toolcall/comparison.json`. Profiling artifacts are in
`results/showcase/toolcall/profile/`, including `nsys_*/swimlane.png`.

The stored solver-only evaluation is reused from `results/showcase/toolcall_eval/oracle_caller`.
To recompute it, run:

```bash
PYTHONPATH=.:src .venv-showcase/bin/python scripts/showcase/eval_tool.py --oracle-caller --splits dev test_id --workers 16
```

See `docs/showcase/toolcall_repro.md` for regenerating the datasets.

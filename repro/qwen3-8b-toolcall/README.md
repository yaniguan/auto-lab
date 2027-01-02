# Reproduce the Qwen3-8B tool-calling run

This folder packages the Qwen3-8B tool-calling GPU job: the canonical codebase
under `code/`, recorded lightweight results and logs under `results/`, and a
pinned manifest (`release_assets.json`) for the large binary artifacts and raw
JSONL datasets hosted on GitHub Release `repro-qwen3-8b-toolcall-v1`.

The job trains Qwen3-8B to call `solve_design` or `solve_recovery`, then
evaluates the trained model and profiles SFT and GRPO.

## What is in this folder

| Path | What it is |
| --- | --- |
| `code/` | Single canonical codebase, configs, environment pins, showcase tests, and dataset manifests |
| `code/scripts/showcase/run_toolcall.sh` | Full GPU pipeline: setup, data check, SFT, evaluation, profiling, GRPO |
| `code/scripts/showcase/train_tool_sft.py` | SFT training |
| `code/scripts/showcase/train_tool_grpo.py` | GRPO training |
| `code/scripts/showcase/eval_tool.py` | Tool-calling evaluation |
| `code/configs/showcase/toolcall.yaml` | Exact training and evaluation settings |
| `code/scripts/showcase/requirements-gpu.txt` | Direct GPU package pins |
| `code/scripts/showcase/requirements-gpu.lock.txt` | Full pinned Python environment |
| `code/docs/showcase/toolcall_files.sha256` | SHA-256 manifest for every committed file under `code/` |
| `release_assets.json` | Pinned GitHub Release (`repro-qwen3-8b-toolcall-v1`) URLs and SHA-256 hashes for datasets, SFT adapter, Nsight profiles, and torch traces |
| `restore_data.py` | Downloads and verifies `toolcall_showcase_data_v1.tar.gz` into `code/data/showcase/` and checks `toolcall_files.sha256` |
| `install_nsys.sh` | Installs Nsight Systems 2025.3.2 on Ubuntu 24.04 |
| `model.json` | Base model name and revision |
| `recorded/` | Environment report, installed packages, and the base-model vLLM check from this run |
| `results/` | Run status, analysis report, evaluation summaries, sanitized stage logs, training summaries (`results/training/`), swimlane PNGs, and `restore_results.py` |
| `SOLVER_RESULTS.md` | Current design and recovery solver results, measured separately from the original GPU run |
| `RECOVERY_V2_RESULTS.md` | Recovery benchmark v2 design and separate v1 and v2 results |
| `RECOVERY_V2_MEASUREMENTS.md` | Frozen hashes and exact v1/v2 recovery evaluation table |
| `supervision/` | Optional cloud supervision helpers (env-configured; not needed to run the job locally) |

Large binary artifacts and raw `.jsonl` datasets are hosted on GitHub Release
`repro-qwen3-8b-toolcall-v1` rather than committed into git:

- `toolcall_showcase_data_v1.tar.gz` - complete `data/showcase/` tree (design, recovery, protocol, and toolcall splits)
- `toolcall_sft_adapter.tar.gz` - Qwen3-8B SFT LoRA adapter (`adapter_model.safetensors`, `tokenizer.json`, configs). Note: `grpo_s0` adapter weights (`707b18a7...`) and tokenizer (`be756060...`) are bit-identical because GRPO aborted after 20 zero-variance steps with zero gradient updates, so `grpo_s0` is not duplicated.
- `toolcall_nsys_profiles.tar.gz` - Nsight Systems `.nsys-rep` timelines (SFT and GRPO) and the 5.6M-row SFT NVTX CSV
- `toolcall_torch_traces.tar.gz` - PyTorch Chrome profiler traces (SFT and GRPO)

## Machine you need

- One NVIDIA H100 80 GB SXM
- Ubuntu 24.04, x86_64
- NVIDIA driver 580 or newer
- About 150 GB of free disk
- Internet access, to download Python packages, release assets, and the base model

Check the driver before you start:

```bash
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
```

The machine used for this run reported `NVIDIA H100 80GB HBM3, 580.105.08`.

## Step 1. Open this folder

```bash
cd repro/qwen3-8b-toolcall
```

## Step 2. Fetch and verify the datasets and code

```bash
python3 restore_data.py
```

This downloads `toolcall_showcase_data_v1.tar.gz` from GitHub Release
`repro-qwen3-8b-toolcall-v1`, verifies the archive and every member SHA-256,
extracts `data/showcase/` into `code/`, and checks every committed file listed
in `code/docs/showcase/toolcall_files.sha256`. Pass `--local-cache DIR` (or set
`REPRO_LOCAL_CACHE=DIR` / `REPRO_OFFLINE=1`) for offline verification.

To verify only the committed `code/` files without downloading datasets:

```bash
python3 restore_data.py --verify-only
```

## Step 3. Install Nsight Systems

```bash
bash install_nsys.sh
export PATH="/usr/local/bin:$PATH"
nsys --version
```

The installed version on this run was `NVIDIA Nsight Systems version 2025.3.2.474-253236389321v0`.

## Step 4. Download the base model at the recorded revision

```bash
python3 -m pip install huggingface-hub==2.9.0
python3 - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="Qwen/Qwen3-8B",
    revision="b968826d9c46dd6066d109eabc6255188de91218",
    local_dir="Qwen3-8B",
)
PY
```

## Step 5. Run the whole job

```bash
cd code
export PATH="/usr/local/bin:$PATH"
BASE_MODEL="$(cd .. && pwd)/Qwen3-8B" bash scripts/showcase/run_toolcall.sh
```

By default `oracle_eval` evaluates the current solvers freshly on `dev` and
`test_id`. Set `REUSE_STORED_ORACLE_EVAL=1` only if you want to reuse the
pre-upgrade baseline stored under `code/results/showcase/toolcall_eval/oracle_caller/`.

## Step 6. Results from the December 31, 2026 run

The recorded outcome is in `results/RUN_STATUS.md` and `results/analysis.md`.

SFT finished 300 steps. On the SFT evaluation, design strict score was 0.894 on
dev and 0.896 on test_id. Recovery strict score was 0.842 on dev and 0.828 on
test_id. The tool-call rate was 1.0 on all four splits.

GRPO seed 0 stopped early after 20 steps because every group had zero reward
variance. Its adapter weights are identical to the SFT adapter. The following
evaluation failed because the merged checkpoint directory was empty after
profiling exported `LABPT_ADAPTER_ONLY=1`. `code/scripts/showcase/run_toolcall.sh`
fixes that by scoping `LABPT_ADAPTER_ONLY=1` strictly to the four profiling
commands. GRPO seed 1 did not start.

## Restore profiling files and SFT adapter

From this directory:

```bash
python3 results/restore_results.py
```

This downloads and verifies `toolcall_sft_adapter.tar.gz`,
`toolcall_nsys_profiles.tar.gz`, and `toolcall_torch_traces.tar.gz` into
`work/restored_results/` (ignored by git).

Swimlane pictures are committed directly:

- `results/showcase/toolcall/profile/nsys_sft/swimlane.png`
- `results/showcase/toolcall/profile/nsys_grpo/swimlane.png`

#!/usr/bin/env bash
# Tool-calling round on one H100.
#
# Refuses to start unless the NVIDIA driver major version is >= 580. Driver 570
# cannot run vLLM 0.36.0 or the CUDA 13 torch wheels used here.
#
# Stages: setup, data check, tool-calling SFT, SFT eval, GRPO seed 0, GRPO seed 1,
# GRPO eval, short profiling (Nsight Systems swimlane, then torch profiler),
# profile summary. The adapter is saved every 25 steps by the trainers.
#
# A spend guard stops the job when estimated spend reaches STOP_USD (default 55),
# under the hard cap of 58 USD. Spend is price per hour times hours since
# JOB_START. The supervisor shifts JOB_START_EPOCH back to include earlier instances.
set -euo pipefail
cd "$(dirname "$0")/../.."
JOB_START_EPOCH="${JOB_START_EPOCH:-}"
export PYTHONPATH="${PYTHONPATH:-}:.:src"

RES=results/showcase/toolcall
RUNS=runs/showcase/toolcall
mkdir -p "$RES/stages" "$RES/logs" "$RES/profile" "$RUNS"
PY=.venv-showcase/bin/python
PRICE_PER_HOUR=${PRICE_PER_HOUR:-4.89}
STOP_USD=${STOP_USD:-55}
BASE_MODEL=${BASE_MODEL:-Qwen/Qwen3-8B}

driver_gate() {
  local driver major
  driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1 | tr -d ' ')
  major=${driver%%.*}
  echo "nvidia driver $driver"
  if (( major < 580 )); then
    echo "driver $driver is below 580; refusing to train. Re-provision an H100 with driver >= 580." >&2
    echo "{\"status\":\"driver_too_old\",\"driver\":\"$driver\"}" > "$RES/stages/JOB_STOPPED"
    exit 4
  fi
}

spend_guard() {
  local start now hours spend
  start=$(cat "$RES/stages/JOB_START")
  now=$(date +%s)
  hours=$(python3 -c "print(($now-$start)/3600)")
  spend=$(python3 -c "print(round($hours*$PRICE_PER_HOUR, 2))")
  echo "$spend" > "$RES/stages/spend_usd"
  if python3 -c "import sys; sys.exit(0 if $spend >= $STOP_USD else 1)"; then
    echo "spend guard: estimated \$$spend >= \$$STOP_USD; stopping" >&2
    echo "{\"status\":\"spend_guard\",\"spend_usd\":$spend}" > "$RES/stages/JOB_STOPPED"
    exit 5
  fi
}

run_stage() {
  local name="$1"; shift
  if [[ -f "$RES/stages/${name}.done" ]]; then
    echo "[toolcall] skip $name (already done)"
    return 0
  fi
  spend_guard
  echo "$name" > "$RES/stages/CURRENT"
  date +%s > "$RES/stages/${name}.started"
  echo "[toolcall] start $name"
  if "$@" > "$RES/logs/${name}.log" 2>&1; then
    date +%s > "$RES/stages/${name}.done"
    echo "[toolcall] done $name"
  else
    local rc=$?
    date +%s > "$RES/stages/${name}.failed"
    echo "[toolcall] failed $name rc=$rc"
    tail -n 60 "$RES/logs/${name}.log" || true
    echo "{\"stage\": \"$name\", \"exit\": $rc}" > "$RES/stages/JOB_STOPPED"
    exit "$rc"
  fi
}

setup() {
  nvidia-smi
  driver_gate
  if [[ ! -x .venv-showcase/bin/python ]]; then
    if ! command -v uv >/dev/null 2>&1; then
      curl -LsSf https://astral.sh/uv/install.sh | sh
      export PATH="$HOME/.local/bin:$PATH"
    fi
    uv python install 3.12
    uv venv --python 3.12 --seed .venv-showcase
  fi
  PY=.venv-showcase/bin/python
  "$PY" -m pip install -q -U pip wheel
  "$PY" -m pip install -q -r scripts/showcase/requirements-gpu.txt -c scripts/showcase/requirements-gpu.lock.txt
  "$PY" -m pip install -q -r requirements.txt -c scripts/showcase/requirements-gpu.lock.txt || true
  for candidate in /usr/local/cuda/bin/nsys /opt/nvidia/nsight-systems*/bin/nsys; do
    if ! command -v nsys >/dev/null 2>&1 && [[ -x "$candidate" ]]; then
      export PATH="$(dirname "$candidate"):$PATH"
    fi
  done
  if ! command -v nsys >/dev/null 2>&1; then
    sudo apt-get update -qq && sudo apt-get install -y -qq nsight-systems-cli || true
  fi
  command -v nsys && nsys --version || echo "nsys missing"
  "$PY" scripts/showcase/env_report.py --pins scripts/showcase/requirements-gpu.txt --out "$RES/env.json" --check
  "$PY" -m pip install -q matplotlib==3.11.2 -c scripts/showcase/requirements-gpu.lock.txt
  "$PY" -m pip freeze > "$RES/pip-freeze.txt"
}

check_data() {
  "$PY" - <<'PY'
import hashlib, json, sys
from pathlib import Path
bad = []
for manifest_path in (Path("data/showcase/manifest.json"), Path("data/showcase/toolcall/manifest.json")):
    m = json.loads(manifest_path.read_text())
    for skill, splits in m["skills"].items():
        for split, e in splits.items():
            if not isinstance(e, dict) or "sha256" not in e:
                continue
            p = Path(e["path"])
            if not p.is_absolute():
                pass
            if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != e["sha256"]:
                bad.append(str(p))
if bad:
    print("dataset mismatch", bad)
    sys.exit(1)
print("datasets match manifests")
PY
}


WORKERS=16
export WORKERS LABPT_REQUIRE_VLLM=1 LABPT_TOOL_WORKERS=16 PYTHONUNBUFFERED=1

sft() {
  "$PY" scripts/showcase/train_tool_sft.py --model "$BASE_MODEL" --out "$RUNS/sft" \
    --steps 300 --batch-size 16 --micro-batch-size 1 --lora --lora-r 32 --lora-alpha 64 \
    --max-length 8192 --gradient-checkpointing --save-every 25 --nvtx
}

evaluate() {
  "$PY" scripts/showcase/eval_tool.py --model "$1" --tag "$2" --splits dev test_id --engine vllm \
    --workers "$WORKERS" --out "$RES/eval"
}

grpo() {
  local seed="$1" rc=0
  "$PY" scripts/showcase/train_tool_grpo.py --sft "$RUNS/sft/hf" --init-adapter "$RUNS/sft/adapter" --lora \
    --out "$RUNS/grpo_s$seed" --steps 100 --seed "$seed" --prompts-per-step 8 --group-size 8 \
    --max-new-tokens 96 --engine vllm --vllm-gpu-mem 0.30 --rollout-max-context 8192 \
    --gradient-checkpointing --save-every 25 || rc=$?
  if (( rc == 3 )); then
    echo '{"reason":"zero reward variance; checkpoint saved for evaluation"}' > "$RES/stages/tool_grpo_s$seed.early_stop"
    echo "GRPO seed $seed stopped early: zero reward variance; continuing to evaluation"
    return 0
  fi
  return "$rc"
}

oracle_eval() {
  if [[ "${REUSE_STORED_ORACLE_EVAL:-0}" == "1" && -f results/showcase/toolcall_eval/oracle_caller/summary.json ]]; then
    mkdir -p "$RES/eval"
    cp -a results/showcase/toolcall_eval/oracle_caller "$RES/eval/"
    echo "reused stored solver-only evaluation (REUSE_STORED_ORACLE_EVAL=1)"
  else
    "$PY" scripts/showcase/eval_tool.py --oracle-caller --splits dev test_id --workers "$WORKERS" --out "$RES/eval"
  fi
}

profile() {
  local prof="$RES/profile"
  local common=(--sft "$RUNS/sft/hf" --init-adapter "$RUNS/sft/adapter" --lora
    --steps 4 --max-new-tokens 96 --engine vllm --vllm-gpu-mem 0.30 --rollout-max-context 8192
    --gradient-checkpointing --save-every 0)
  local sp=(--model "$BASE_MODEL" --steps 6 --batch-size 16 --micro-batch-size 1
    --lora --lora-r 32 --lora-alpha 64 --max-length 8192 --gradient-checkpointing --save-every 0)
  # Keep adapter-only saving inside the profiling commands. Exporting it here
  # would leak into later GRPO stages and skip the merged checkpoint that eval loads.
  for candidate in /usr/local/cuda/bin/nsys /opt/nvidia/nsight-systems*/bin/nsys; do
    if ! command -v nsys >/dev/null 2>&1 && [[ -x "$candidate" ]]; then
      export PATH="$(dirname "$candidate"):$PATH"
    fi
  done
  if ! command -v nsys >/dev/null 2>&1; then
    echo "Nsight Systems is required for profiling" >&2
    return 1
  fi
  LABPT_ADAPTER_ONLY=1 bash scripts/showcase/profile_nsys.sh "$prof/nsys_sft" -- "$PY" scripts/showcase/train_tool_sft.py \
    "${sp[@]}" --out "$RUNS/profile_sft" --nvtx
  LABPT_ADAPTER_ONLY=1 bash scripts/showcase/profile_nsys.sh "$prof/nsys_grpo" -- "$PY" scripts/showcase/train_tool_grpo.py \
    "${common[@]}" --out "$RUNS/profile_grpo"
  LABPT_ADAPTER_ONLY=1 "$PY" scripts/showcase/train_tool_sft.py "${sp[@]}" --out "$RUNS/profile_sft_torch" --profile
  LABPT_ADAPTER_ONLY=1 "$PY" scripts/showcase/train_tool_grpo.py "${common[@]}" --out "$RUNS/profile_grpo_torch" --profile
  mkdir -p "$prof/torch_sft" "$prof/torch_grpo"
  cp -a "$RUNS/profile_sft_torch/profile/." "$prof/torch_sft/"
  cp -a "$RUNS/profile_grpo_torch/profile/." "$prof/torch_grpo/"
  "$PY" scripts/showcase/profile_summary.py --out "$prof" --runs "$RUNS"
  "$PY" scripts/showcase/toolcall_swimlane.py --profile "$prof"
}

report() {
  "$PY" scripts/showcase/profile_summary.py --out "$RES/profile" --runs "$RUNS"
  "$PY" - <<'PY'
import json
from pathlib import Path
root = Path("results/showcase/toolcall")
rows = {"previous_grpo_s1_dev": {"recovery": 0.542, "design": 0.662}}
for p in sorted((root / "eval").glob("*/summary.json")):
    rows[p.parent.name] = {k: {"strict": v["strict"], "n": v["n"], "tool_call_rate": v["tool_call_rate"]}
                           for k, v in json.loads(p.read_text())["results"].items()}
(root / "comparison.json").write_text(json.dumps(rows, indent=1))
print(json.dumps(rows, indent=1))
PY
}

driver_gate
date +%s > "$RES/stages/JOB_START"
if [[ -n "$JOB_START_EPOCH" ]]; then
  echo "$JOB_START_EPOCH" | cut -d. -f1 > "$RES/stages/JOB_START"
fi
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu \
  --format=csv,nounits -l 5 >> "$RES/profile/gpu_samples.csv" 2>/dev/null &
GPU_SAMPLER=$!
MONITOR=""
trap 'kill $GPU_SAMPLER $MONITOR 2>/dev/null || true' EXIT

run_stage setup setup
PY=.venv-showcase/bin/python
"$PY" scripts/showcase/live_metrics.py --watch --interval 30 \
  --stages "$RES/stages" --runs "$RUNS" --gpu-csv "$RES/profile/gpu_samples.csv" \
  --out "$RES/metrics_live.json" --price-per-hour "$PRICE_PER_HOUR" &
MONITOR=$!

run_stage data check_data
run_stage vllm_check_base "$PY" scripts/showcase/check_tool_vllm.py --model "$BASE_MODEL" --out "$RES/vllm_check_base.json"
run_stage oracle_eval oracle_eval
run_stage tool_sft sft
run_stage tool_sft_eval evaluate "$RUNS/sft/hf" tool_sft
run_stage vllm_check_sft "$PY" scripts/showcase/check_tool_vllm.py --model "$RUNS/sft/hf" --out "$RES/vllm_check_sft.json"
run_stage profile profile
run_stage tool_grpo_s0 grpo 0
run_stage tool_grpo_s0_eval evaluate "$RUNS/grpo_s0/hf" tool_grpo_s0

decision=0
"$PY" scripts/showcase/toolcall_budget.py --decide-second-seed --limit-usd 56 \
  > "$RES/logs/second_seed_decision.log" 2>&1 || decision=$?
if (( decision == 10 )); then
  echo '{"stage":"tool_grpo_s1","reason":"projected cost above budget; second GRPO seed skipped"}' > "$RES/stages/tool_grpo_s1.skipped"
  cp "$RES/stages/tool_grpo_s1.skipped" "$RES/stages/tool_grpo_s1_eval.skipped"
  echo "[toolcall] skip second GRPO seed because of projected cost"
elif (( decision != 0 )); then
  echo '{"stage":"second_seed_decision","exit":1}' > "$RES/stages/JOB_STOPPED"
  exit 1
else
  run_stage tool_grpo_s1 grpo 1
  run_stage tool_grpo_s1_eval evaluate "$RUNS/grpo_s1/hf" tool_grpo_s1
fi
run_stage report report
rm -f "$RES/stages/CURRENT"
echo '{"status":"done"}' > "$RES/stages/JOB_DONE"
echo "[toolcall] job done"

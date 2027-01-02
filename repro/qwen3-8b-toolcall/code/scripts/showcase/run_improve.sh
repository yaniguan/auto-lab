#!/usr/bin/env bash
# One improvement round. Skips pilots, baselines, format control, latency, and closed loop.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="${PYTHONPATH:-}:.:src"
RES=results/showcase
mkdir -p "$RES/stages" "$RES/logs" "$RES/pilot"
date +%s > "$RES/stages/JOB_START"
PY=.venv-showcase/bin/python

run_stage() {
  local name="$1"; shift
  if [[ -f "$RES/stages/${name}.done" ]]; then
    echo "[improve] skip $name (already done)"
    return 0
  fi
  echo "$name" > "$RES/stages/CURRENT"
  date +%s > "$RES/stages/${name}.started"
  echo "[improve] start $name"
  if "$@" > "$RES/logs/${name}.log" 2>&1; then
    date +%s > "$RES/stages/${name}.done"
    echo "[improve] done $name"
  else
    local rc=$?
    date +%s > "$RES/stages/${name}.failed"
    echo "[improve] failed $name rc=$rc"
    tail -n 60 "$RES/logs/${name}.log" || true
    echo "{\"stage\": \"$name\", \"exit\": $rc}" > "$RES/stages/JOB_STOPPED"
    exit "$rc"
  fi
}

setup() {
  nvidia-smi || true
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
  local driver major
  driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1 | tr -d ' ')
  major=${driver%%.*}
  echo "nvidia driver $driver"
  if (( major >= 580 )); then
    "$PY" -m pip install -q -r scripts/showcase/requirements-gpu.txt -c scripts/showcase/requirements-gpu.lock.txt
  else
    "$PY" -m pip install -q 'torch==2.14.0+cu126' --index-url https://download.pytorch.org/whl/cu126
    "$PY" -m pip install -q -r scripts/showcase/requirements-gpu.txt -c scripts/showcase/requirements-gpu.lock.txt
    "$PY" -m pip install -q --force-reinstall --no-deps 'torch==2.14.0+cu126' --index-url https://download.pytorch.org/whl/cu126
  fi
  "$PY" -m pip install -q -r requirements.txt -c scripts/showcase/requirements-gpu.lock.txt || true
  if (( major < 580 )); then
    "$PY" -m pip install -q --force-reinstall --no-deps 'torch==2.14.0+cu126' --index-url https://download.pytorch.org/whl/cu126
  fi
  if ! command -v nsys >/dev/null 2>&1; then
    sudo apt-get update -qq && sudo apt-get install -y -qq nsight-systems-cli || true
  fi
  command -v nsys && nsys --version || echo "nsys missing"
  "$PY" scripts/showcase/env_report.py --pins scripts/showcase/requirements-gpu.txt --out "$RES/env.json" --check
}

check_data() {
  "$PY" - <<'PY'
import hashlib, json, sys
from pathlib import Path
m = json.loads(Path("data/showcase/manifest.json").read_text())
bad = []
for skill, splits in m["skills"].items():
    for split, e in splits.items():
        if not isinstance(e, dict) or "sha256" not in e:
            continue
        p = Path(e["path"])
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != e["sha256"]:
            bad.append(str(p))
if bad:
    print("dataset mismatch", bad)
    sys.exit(1)
print("datasets match manifest")
PY
}

full() { "$PY" scripts/showcase/full_run.py --config configs/showcase/full.yaml --stage "$1"; }

run_stage setup setup
PY=.venv-showcase/bin/python
run_stage data check_data
run_stage full_sft full full_sft
run_stage full_sft_eval full full_sft_eval
run_stage full_filter full full_filter
run_stage full_grpo_s0 full full_grpo_s0
run_stage full_grpo_s1 full full_grpo_s1
run_stage full_grpo_eval full full_grpo_eval
run_stage final_select full final_select
run_stage export full export
run_stage profile full profile
run_stage report "$PY" scripts/showcase/profile_summary.py --out "$RES/profile"
rm -f "$RES/stages/CURRENT"
echo '{"status":"done"}' > "$RES/stages/JOB_DONE"
echo "[improve] job done"

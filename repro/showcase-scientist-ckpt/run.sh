#!/usr/bin/env bash
# End-to-end reproduction of Showcase Job: Auto-lab scientist checkpoints (Qwen3-4B protocol, recovery, design SFT + GRPO).
set -euo pipefail
JOB_NAME="showcase-scientist-ckpt"
JOB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPRO_DIR="$(dirname "$JOB_DIR")"
source "$REPRO_DIR/common/lib.sh"
DRY_RUN=0
WORK_DIR="$JOB_DIR/work"
OUT_DIR="$JOB_DIR/runs/latest"
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --work) WORK_DIR="$(abs_path "$2")"; shift 2 ;;
    --out) OUT_DIR="$(abs_path "$2")"; shift 2 ;;
    -h|--help) echo "Usage: $0 [--dry-run] [--work DIR] [--out DIR]"; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
done
WORK="$WORK_DIR"
SRC_WORK="$WORK_DIR/src"
M4B="$WORK_DIR/hf_models/Qwen3-4B"
M8B="$WORK_DIR/hf_models/Qwen3-8B"
M7B="$WORK_DIR/hf_models/Qwen2.5-7B-Instruct"
VENV_DIR="$WORK_DIR/.venv"
log "work=$WORK_DIR out=$OUT_DIR dry_run=$DRY_RUN"
run_or_echo mkdir -p "$WORK_DIR" "$OUT_DIR"
run_or_echo rm -rf "$SRC_WORK"
run_or_echo cp -a "$JOB_DIR/code" "$SRC_WORK"
run_or_echo mkdir -p "$SRC_WORK/configs/showcase"
run_or_echo cp -a "$JOB_DIR/configs/"*.yaml "$SRC_WORK/configs/showcase/"
# The recorded H100 environment: PyPI torch 2.14.0 is the CUDA 13.0 build (needs NVIDIA driver >= 580).
make_venv "$VENV_DIR" "$JOB_DIR/env/requirements-lock.txt" 2.14.0+cu130
run_or_echo "$VENV_DIR/bin/python" "$REPRO_DIR/common/fetch_hf_snapshot.py" --repo Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c --dest "$M4B"
run_or_echo "$VENV_DIR/bin/python" "$REPRO_DIR/common/fetch_hf_snapshot.py" --repo Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --dest "$M8B"
run_or_echo "$VENV_DIR/bin/python" "$REPRO_DIR/common/fetch_hf_snapshot.py" --repo Qwen/Qwen2.5-7B-Instruct --revision a09a35458c702b33eeacc393d103063234e8bc28 --dest "$M7B"
run_or_echo sed -i "s|Qwen/Qwen3-4B|$M4B|g; s|Qwen/Qwen3-8B|$M8B|g; s|Qwen/Qwen2.5-7B-Instruct|$M7B|g" "$SRC_WORK/configs/showcase/pilot.yaml" "$SRC_WORK/configs/showcase/full.yaml"
# Exact dataset reproduction uses the verified showcase_data_v1.tgz archive from Release repro-gpu-v1.
# Re-running build_datasets.py across different CPU/SciPy/BLAS builds does not produce bit-identical JSONL files (see README.md).
fetch_release showcase_data_v1.tgz "$SRC_WORK"
run_or_echo bash -c "cd '$SRC_WORK' && sha256sum -c '$JOB_DIR/reference/dataset_sha256.txt'"
run_or_echo bash -c "cd '$SRC_WORK' && BUDGET_USD=94 VENV='$VENV_DIR' bash scripts/showcase/run_lambda.sh"
run_or_echo cp "$SRC_WORK/data/showcase/manifest.json" "$OUT_DIR/dataset_manifest.json"
run_or_echo bash -c "[ -d '$SRC_WORK/results/showcase' ] && cp -a '$SRC_WORK/results/showcase/.' '$OUT_DIR/' || true"
log "done. Verify with: python3 $JOB_DIR/verify.py --run-dir $OUT_DIR"

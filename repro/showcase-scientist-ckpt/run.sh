#!/usr/bin/env bash
# End-to-end reproduction of Showcase Job: Auto-lab scientist checkpoints (protocol, recovery, design SFT + GRPO).
set -euo pipefail
JOB_NAME="showcase-scientist-ckpt"
JOB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPRO_DIR="$(dirname "$JOB_DIR")"
source "$REPRO_DIR/common/lib.sh"
DRY_RUN=0
BUILD_DATA=0
WORK_DIR="$JOB_DIR/work"
OUT_DIR="$JOB_DIR/runs/latest"
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --build-data) BUILD_DATA=1; shift ;;
    --work) WORK_DIR="$(abs_path "$2")"; shift 2 ;;
    --out) OUT_DIR="$(abs_path "$2")"; shift 2 ;;
    -h|--help) echo "Usage: $0 [--dry-run] [--build-data] [--work DIR] [--out DIR]"; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
done
WORK="$WORK_DIR"
SRC_WORK="$WORK_DIR/src"
M17B="$WORK_DIR/hf_models/Qwen3-1.7B"
M8B="$WORK_DIR/hf_models/Qwen3-8B"
M7B="$WORK_DIR/hf_models/Qwen2.5-7B-Instruct"
VENV_DIR="$WORK_DIR/.venv"
log "work=$WORK_DIR out=$OUT_DIR dry_run=$DRY_RUN build_data=$BUILD_DATA"
run_or_echo mkdir -p "$WORK_DIR" "$OUT_DIR"
run_or_echo rm -rf "$SRC_WORK"
run_or_echo cp -a "$JOB_DIR/code" "$SRC_WORK"
run_or_echo mkdir -p "$SRC_WORK/configs/showcase"
run_or_echo cp -a "$JOB_DIR/configs/"*.yaml "$SRC_WORK/configs/showcase/"
make_venv "$VENV_DIR" "$JOB_DIR/env/requirements-lock.txt"
run_or_echo "$VENV_DIR/bin/python" "$REPRO_DIR/common/fetch_hf_snapshot.py" --repo Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e --dest "$M17B"
run_or_echo "$VENV_DIR/bin/python" "$REPRO_DIR/common/fetch_hf_snapshot.py" --repo Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --dest "$M8B"
run_or_echo "$VENV_DIR/bin/python" "$REPRO_DIR/common/fetch_hf_snapshot.py" --repo Qwen/Qwen2.5-7B-Instruct --revision a09a35458c702b33eeacc393d103063234e8bc28 --dest "$M7B"
run_or_echo sed -i "s|Qwen/Qwen3-1.7B|$M17B|g; s|Qwen/Qwen3-8B|$M8B|g; s|Qwen/Qwen2.5-7B-Instruct|$M7B|g" "$SRC_WORK/configs/showcase/pilot.yaml" "$SRC_WORK/configs/showcase/full.yaml"
if [ "$BUILD_DATA" = 1 ]; then
  run_or_echo env PYTHONPATH="$SRC_WORK/src:$SRC_WORK:${PYTHONPATH:-}" "$VENV_DIR/bin/python" "$SRC_WORK/scripts/showcase/build_datasets.py" --out "$SRC_WORK/data/showcase"
else
  fetch_release showcase_data_v1.tgz "$SRC_WORK"
fi
run_or_echo bash -c "cd '$SRC_WORK' && sha256sum -c '$JOB_DIR/reference/dataset_sha256.txt'"
run_or_echo bash -c "cd '$SRC_WORK' && BUDGET_USD=94 VENV='$VENV_DIR' bash scripts/showcase/run_lambda.sh"
run_or_echo cp "$SRC_WORK/data/showcase/manifest.json" "$OUT_DIR/dataset_manifest.json"
run_or_echo bash -c "[ -d '$SRC_WORK/results/showcase' ] && cp -a '$SRC_WORK/results/showcase/.' '$OUT_DIR/' || true"
log "done. Verify with: python3 $JOB_DIR/verify.py --run-dir $OUT_DIR"

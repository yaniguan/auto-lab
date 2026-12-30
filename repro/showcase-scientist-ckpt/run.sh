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
SRC_WORK="$WORK_DIR/src"
VENV_DIR="$WORK_DIR/.venv"
WORK="$WORK_DIR"
log "work=$WORK_DIR out=$OUT_DIR dry_run=$DRY_RUN build_data=$BUILD_DATA"
run_or_echo mkdir -p "$WORK_DIR" "$OUT_DIR"
run_or_echo rm -rf "$SRC_WORK"
run_or_echo cp -a "$JOB_DIR/code" "$SRC_WORK"
run_or_echo mkdir -p "$SRC_WORK/configs/showcase"
run_or_echo cp -a "$JOB_DIR/configs/"* "$SRC_WORK/configs/showcase/"
run_or_echo python3 -m venv "$VENV_DIR"
run_or_echo "$VENV_DIR/bin/pip" install --upgrade pip
run_or_echo "$VENV_DIR/bin/pip" install -r "$JOB_DIR/env/requirements-lock.txt"
if [ "$BUILD_DATA" = 1 ]; then
  log "Regenerating MIT synthetic showcase datasets deterministically via build_datasets.py"
  run_or_echo env PYTHONPATH="$SRC_WORK/src:$SRC_WORK:${PYTHONPATH:-}" "$VENV_DIR/bin/python" "$SRC_WORK/scripts/showcase/build_datasets.py" --out "$SRC_WORK/data/showcase"
else
  fetch_release showcase_data_v1.tgz "$SRC_WORK"
fi
run_or_echo bash -c "cd '$SRC_WORK' && (sha256sum -c '$JOB_DIR/reference/dataset_sha256.txt')"
run_or_echo bash -c "cd '$SRC_WORK' && VENV='$VENV_DIR' OUT_ROOT='$OUT_DIR' bash scripts/showcase/run_lambda.sh"
log "done. Verify with: python3 $JOB_DIR/verify.py --run-dir $OUT_DIR"

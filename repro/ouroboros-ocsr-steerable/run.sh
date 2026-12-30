#!/usr/bin/env bash
# End-to-end reproduction of Ouroboros-OCSR parameter-matched C8 steerable CNN (v0.2.0-mit).
set -euo pipefail
JOB_NAME="ouroboros-ocsr-steerable"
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
VENV_DIR="$WORK_DIR/.venv"
log "work=$WORK_DIR out=$OUT_DIR dry_run=$DRY_RUN"
run_or_echo mkdir -p "$WORK_DIR" "$OUT_DIR"
run_or_echo rm -rf "$SRC_WORK"
run_or_echo cp -a "$JOB_DIR/code" "$SRC_WORK"
make_venv "$VENV_DIR" "$JOB_DIR/env/requirements.txt"
run_or_echo "$VENV_DIR/bin/pip" install --no-deps -e "$SRC_WORK"
log "Fetch MIT parameter-matched weights (v0.2.0-mit) via python -m ouroboros.weights fetch --preset param-matched --out"
run_or_echo env PYTHONPATH="$SRC_WORK:${PYTHONPATH:-}" "$VENV_DIR/bin/python" -m ouroboros.weights fetch --preset param-matched --out "$WORK_DIR/weights"
run_or_echo bash -c "cd '$SRC_WORK' && '$VENV_DIR/bin/python' scripts/build_dataset.py --out '$WORK_DIR/data'"
run_or_echo bash -c "cd '$SRC_WORK' && for arm in A B C-pure Cplus-pure; do mkdir -p '$WORK_DIR/runs/'\$arm && ln -sf '$WORK_DIR/weights/ouroboros-pm-'\$arm.pt '$WORK_DIR/runs/'\$arm/best.pt && '$VENV_DIR/bin/python' scripts/evaluate.py --run '$WORK_DIR/runs/'\$arm; done"
log "done. Aggregate arm reports into $OUT_DIR/param_matched_summary.json and verify with: python3 $JOB_DIR/verify.py --run-dir $OUT_DIR"

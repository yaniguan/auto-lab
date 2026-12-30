#!/usr/bin/env bash
# End-to-end reproduction of Ouroboros-OCSR: Parameter-matched C8 steerable CNN 24-angle rotation ablation (v0.2.0-mit).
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
WEIGHTS_DIR="$WORK_DIR/weights"
VENV_DIR="$WORK_DIR/.venv"
log "work=$WORK_DIR out=$OUT_DIR dry_run=$DRY_RUN"
run_or_echo mkdir -p "$WORK_DIR" "$OUT_DIR" "$WEIGHTS_DIR"
run_or_echo rm -rf "$SRC_WORK"
run_or_echo cp -a "$JOB_DIR/code" "$SRC_WORK"
make_venv "$VENV_DIR" "$JOB_DIR/env/requirements.txt"
run_or_echo "$VENV_DIR/bin/pip" install --no-deps -e "$SRC_WORK"
run_or_echo "$VENV_DIR/bin/python" -m ouroboros.weights fetch --preset param-matched --out "$WEIGHTS_DIR"
run_or_echo bash -c "cd '$SRC_WORK' && '$VENV_DIR/bin/python' scripts/build_dataset.py --out '$WORK_DIR/data' --preset 50k --seed 0"
for arm in A B C-pure Cplus-pure; do
  run_or_echo bash -c "cd '$SRC_WORK' && '$VENV_DIR/bin/python' scripts/prepare_and_aggregate_eval.py prepare --ckpt '$WEIGHTS_DIR/ouroboros-$arm.pt' --base-config '$SRC_WORK/configs/base.yaml' --data-shards '$WORK_DIR/data/shards' --run-dir '$WORK_DIR/runs/$arm'"
  run_or_echo bash -c "cd '$SRC_WORK' && '$VENV_DIR/bin/python' scripts/evaluate.py --run '$WORK_DIR/runs/$arm' --ckpt '$WEIGHTS_DIR/ouroboros-$arm.pt'"
done
run_or_echo "$VENV_DIR/bin/python" "$SRC_WORK/scripts/prepare_and_aggregate_eval.py" aggregate --runs-root "$WORK_DIR/runs" --out "$OUT_DIR/param_matched_summary.json"
log "done. Verify with: python3 $JOB_DIR/verify.py --run-dir $OUT_DIR"

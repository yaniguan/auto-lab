#!/usr/bin/env bash
# End-to-end reproduction of Twinstep: Naive Padding vs Protocol-Boundary Sequence Packing GPU study.
set -euo pipefail
JOB_NAME="twinstep-protocol-packing"
JOB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPRO_DIR="$(dirname "$JOB_DIR")"
source "$REPRO_DIR/common/lib.sh"
DRY_RUN=0
WORK_DIR="$JOB_DIR/work"
OUT_DIR="$JOB_DIR/runs/latest"
DEVICE="cuda"
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --work) WORK_DIR="$(abs_path "$2")"; shift 2 ;;
    --out) OUT_DIR="$(abs_path "$2")"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    -h|--help) echo "Usage: $0 [--dry-run] [--work DIR] [--out DIR] [--device cuda|cpu]"; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
done
WORK="$WORK_DIR"
SRC_WORK="$WORK_DIR/src"
VENV_DIR="$WORK_DIR/.venv"
log "work=$WORK_DIR out=$OUT_DIR device=$DEVICE dry_run=$DRY_RUN"
run_or_echo mkdir -p "$WORK_DIR" "$OUT_DIR"
run_or_echo rm -rf "$SRC_WORK"
run_or_echo cp -a "$JOB_DIR/code" "$SRC_WORK"
make_venv "$VENV_DIR" "$JOB_DIR/env/requirements.txt"
run_or_echo "$VENV_DIR/bin/pip" install --no-deps -e "$SRC_WORK"
run_or_echo bash -c "cd '$SRC_WORK' && '$VENV_DIR/bin/python' scripts/fetch_open_protocols.py --data-dir '$SRC_WORK/data/open_protocols'"
run_or_echo bash -c "cd '$SRC_WORK' && '$VENV_DIR/bin/python' benchmarks/run_protocol_packing_vs_padding.py --open-data-dir '$SRC_WORK/data/open_protocols' --output-json '$OUT_DIR/protocol_packing_vs_padding_gpu.json' --output-md '$OUT_DIR/protocol_packing_vs_padding_gpu.md' --device '$DEVICE' --epochs 18 --batch-size 16 --pack-seq-len 1024 --d-model 160 --n-heads 4 --n-layers 4 --d-ff 384 --lr 0.0012 --seeds 0 1 2"
log "done. Verify with: python3 $JOB_DIR/verify.py --run-dir $OUT_DIR"

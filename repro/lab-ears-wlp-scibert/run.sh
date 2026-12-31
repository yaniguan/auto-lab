#!/usr/bin/env bash
# End-to-end reproduction of Lab-Ears: Zero-leakage SciBERT + 17-state BIOES CRF on Wet Lab Protocols (WLP).
set -euo pipefail
JOB_NAME="lab-ears-wlp-scibert"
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
WLP_DIR="$WORK_DIR/WLP-Dataset"
SCIBERT_DIR="$WORK_DIR/hf_models/scibert_scivocab_uncased"
VENV_DIR="$WORK_DIR/.venv"
log "work=$WORK_DIR out=$OUT_DIR device=$DEVICE dry_run=$DRY_RUN"
run_or_echo mkdir -p "$WORK_DIR" "$OUT_DIR"
run_or_echo rm -rf "$SRC_WORK"
run_or_echo cp -a "$JOB_DIR/code" "$SRC_WORK"
make_venv "$VENV_DIR" "$JOB_DIR/env/requirements.txt"
# No editable install: code/pyproject.toml has no build-system or package list, so
# "pip install -e" fails (multiple top-level packages: demo, protocol).
# scripts/train_wlp_gpu.py adds the repository root to sys.path itself.
git_checkout_pinned https://github.com/chaitanya2334/WLP-Dataset.git 1f51ae6e620a5aa3590acf725713f430783f56d7 "$WLP_DIR"
run_or_echo "$VENV_DIR/bin/python" "$REPRO_DIR/common/fetch_hf_snapshot.py" --repo allenai/scibert_scivocab_uncased --revision 24f92d32b1bfb0bcaf9ab193ff3ad01e87732fc1 --dest "$SCIBERT_DIR"
run_or_echo bash -c "cd '$SRC_WORK' && '$VENV_DIR/bin/python' scripts/train_wlp_gpu.py --train '$WLP_DIR/train' --dev '$WLP_DIR/dev' --test '$WLP_DIR/test' --encoder '$SCIBERT_DIR' --local-files-only --seeds 0 1 2 --epochs 14 --batch-size 16 --encoder-lr 3e-5 --head-lr 1e-3 --fn-margin 0.15 --device '$DEVICE' --out '$OUT_DIR/wlp_neural_gpu.json'"
log "done. Verify with: python3 $JOB_DIR/verify.py --run-dir $OUT_DIR"

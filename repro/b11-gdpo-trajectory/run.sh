#!/usr/bin/env bash
# End-to-end reproduction of Job B11: Interleaved varlen cu_seqlens Operator SFT -> GDPO (seeds 0, 1, 2).
set -euo pipefail
JOB_NAME="b11-gdpo-trajectory"
JOB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPRO_DIR="$(dirname "$JOB_DIR")"
source "$REPRO_DIR/common/lib.sh"
DRY_RUN=0
APPLY_PR107=1
WORK_DIR="$JOB_DIR/work"
OUT_DIR="$JOB_DIR/runs/latest"
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --no-pr107) APPLY_PR107=0; shift ;;
    --work) WORK_DIR="$(abs_path "$2")"; shift 2 ;;
    --out) OUT_DIR="$(abs_path "$2")"; shift 2 ;;
    -h|--help) echo "Usage: $0 [--dry-run] [--no-pr107] [--work DIR] [--out DIR]"; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
done
WORK="$WORK_DIR"
SRC_WORK="$WORK_DIR/src"
MODEL_DIR="$WORK_DIR/hf_models/Qwen3-1.7B"
QWEN_REV="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
VENV_DIR="$WORK_DIR/.venv"
log "work=$WORK_DIR out=$OUT_DIR dry_run=$DRY_RUN apply_pr107=$APPLY_PR107"
run_or_echo mkdir -p "$WORK_DIR" "$OUT_DIR"
run_or_echo rm -rf "$SRC_WORK"
run_or_echo cp -a "$JOB_DIR/code" "$SRC_WORK"
if [ "$APPLY_PR107" = 1 ]; then
  log "Applying PR #107 patch (fixes issue #106 so both SFT arms respect --eval-max-new-tokens 1792)"
  run_or_echo patch -d "$SRC_WORK" -p1 -i "$JOB_DIR/patches/pr107_sft_eval_budget.patch"
fi
log "Fetching pinned non-vendored datasets (BioProBench CC BY-NC 4.0; data/v0 mixed CC-BY-SA)"
run_or_echo python3 "$REPRO_DIR/common/fetch_pinned_files.py" --manifest "$JOB_DIR/configs/data_manifest.json" --dest "$SRC_WORK"
run_or_echo python3 -m venv "$VENV_DIR"
run_or_echo "$VENV_DIR/bin/pip" install --upgrade pip
run_or_echo "$VENV_DIR/bin/pip" install -r "$JOB_DIR/env/requirements.txt"
run_or_echo "$VENV_DIR/bin/python" "$REPRO_DIR/common/fetch_hf_snapshot.py" --repo Qwen/Qwen3-1.7B --revision "$QWEN_REV" --dest "$MODEL_DIR"
run_or_echo env PYTHONPATH="$SRC_WORK:${PYTHONPATH:-}" "$VENV_DIR/bin/python" "$SRC_WORK/scripts/posttrain/run_interleaved_varlen_operator_gpu.py" --model-name "$MODEL_DIR" --seeds 0 1 2 --eval-max-new-tokens 1792 --checkpoint-root "$OUT_DIR/checkpoints" --out-dir "$OUT_DIR"
log "done. Verify with: python3 $JOB_DIR/verify.py --run-dir $OUT_DIR"

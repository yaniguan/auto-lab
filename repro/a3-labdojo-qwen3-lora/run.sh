#!/usr/bin/env bash
# End-to-end reproduction of Job A3: LabDojo Qwen3-1.7B LoRA SFT -> GRPO (seeds 0, 1, 2).
set -euo pipefail
JOB_NAME="a3-labdojo-qwen3-lora"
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
LABDOJO_URL="https://github.com/LabDojo/LabDojo.git"
LABDOJO_SHA="840ac363757a082421c2ea2e1c584ecc3aaf1286"
QWEN_REV="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
LABDOJO_DIR="$WORK_DIR/LabDojo"
MODEL_DIR="$WORK_DIR/hf_models/Qwen3-1.7B"
VENV_DIR="$WORK_DIR/.venv"
log "work=$WORK_DIR out=$OUT_DIR dry_run=$DRY_RUN"
log "License notice: LabDojo is PolyForm Noncommercial 1.0.0 (software) / CC BY-NC 4.0 (docs/3D assets); cloned on demand, never vendored."
run_or_echo mkdir -p "$WORK_DIR" "$OUT_DIR"
git_checkout_pinned "$LABDOJO_URL" "$LABDOJO_SHA" "$LABDOJO_DIR"
run_or_echo python3 -m venv "$VENV_DIR"
run_or_echo "$VENV_DIR/bin/pip" install --upgrade pip
run_or_echo "$VENV_DIR/bin/pip" install -r "$JOB_DIR/env/requirements.txt"
run_or_echo "$VENV_DIR/bin/pip" install --no-deps -e "$LABDOJO_DIR"
run_or_echo "$VENV_DIR/bin/python" "$REPRO_DIR/common/fetch_hf_snapshot.py" --repo Qwen/Qwen3-1.7B --revision "$QWEN_REV" --dest "$MODEL_DIR"
run_or_echo env LABDOJO_ROOT="$LABDOJO_DIR" PYTHONPATH="$JOB_DIR/code:${PYTHONPATH:-}" "$VENV_DIR/bin/python" "$JOB_DIR/code/scripts/train_labdojo_gpu.py" --model "$MODEL_DIR" --lora --lora-r 16 --lora-alpha 32 --seeds 0 1 2 --train-episode-seeds 0 1 2 3 --eval-episode-seeds 2000 2001 --sft-steps 200 --sft-batch-size 2 --sft-lr 1e-4 --grpo-steps 50 --grpo-lr 1e-5 --group-size 4 --prompts-per-step 2 --kl-beta 0.01 --max-turns 16 --max-new-tokens 160 --out "$OUT_DIR/qwen3_1.7b" --summary "$OUT_DIR/summary.json"
log "done. Verify with: python3 $JOB_DIR/verify.py --run-dir $OUT_DIR"

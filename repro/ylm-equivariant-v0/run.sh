#!/usr/bin/env bash
# End-to-end reproduction of YLM v0 equivariant dipole/force prediction (MatSciBERT, MiniLM, TaskID).
set -euo pipefail
JOB_NAME="ylm-equivariant-v0"
JOB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPRO_DIR="$(dirname "$JOB_DIR")"
source "$REPRO_DIR/common/lib.sh"
DRY_RUN=0
TRAIN_FROM_SCRATCH=0
WORK_DIR="$JOB_DIR/work"
OUT_DIR="$JOB_DIR/runs/latest"
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --train) TRAIN_FROM_SCRATCH=1; shift ;;
    --work) WORK_DIR="$(abs_path "$2")"; shift 2 ;;
    --out) OUT_DIR="$(abs_path "$2")"; shift 2 ;;
    -h|--help) echo "Usage: $0 [--dry-run] [--train] [--work DIR] [--out DIR]"; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
done
WORK="$WORK_DIR"
SRC_WORK="$WORK_DIR/src"
VENV_DIR="$WORK_DIR/.venv"
MAT_DIR="$WORK_DIR/hf_models/matscibert"
MINI_DIR="$WORK_DIR/hf_models/all-MiniLM-L6-v2"
log "work=$WORK_DIR out=$OUT_DIR dry_run=$DRY_RUN train=$TRAIN_FROM_SCRATCH"
run_or_echo mkdir -p "$WORK_DIR" "$OUT_DIR"
run_or_echo rm -rf "$SRC_WORK"
run_or_echo cp -a "$JOB_DIR/code" "$SRC_WORK"
run_or_echo python3 "$REPRO_DIR/common/fetch_pinned_files.py" --manifest "$JOB_DIR/configs/v0_ckpts_manifest.json" --dest "$SRC_WORK"
make_venv "$VENV_DIR" "$JOB_DIR/env/requirements.txt"
run_or_echo "$VENV_DIR/bin/python" "$REPRO_DIR/common/fetch_hf_snapshot.py" --repo m3rg-iitd/matscibert --revision ced9d8f5f208712c4a90f98a246fe32155b29995 --dest "$MAT_DIR"
run_or_echo "$VENV_DIR/bin/python" "$REPRO_DIR/common/fetch_hf_snapshot.py" --repo sentence-transformers/all-MiniLM-L6-v2 --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 --dest "$MINI_DIR"
run_or_echo sed -i "s|m3rg-iitd/matscibert|$MAT_DIR|g; s|sentence-transformers/all-MiniLM-L6-v2|$MINI_DIR|g" "$SRC_WORK/scripts/03_embed_text.py" "$SRC_WORK/scripts/09_eval_checkpoint.py"
run_or_echo bash -c "mkdir -p '$SRC_WORK/data' && [ -f '$SRC_WORK/data/gdb9.sdf' ] || (curl -fsSL https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/gdb9.tar.gz | tar -xz -C '$SRC_WORK/data')"
run_or_echo bash -c "cd '$SRC_WORK' && '$VENV_DIR/bin/python' scripts/01_make_labels.py && '$VENV_DIR/bin/python' scripts/02_make_questions.py && '$VENV_DIR/bin/python' scripts/03_embed_text.py --name matscibert && '$VENV_DIR/bin/python' scripts/03_embed_text.py --name minilm"
if [ "$TRAIN_FROM_SCRATCH" = 1 ]; then
  run_or_echo bash -c "cd '$SRC_WORK' && '$VENV_DIR/bin/python' scripts/04_train.py --text matscibert --name ylm_matscibert_s0 --epochs 60"
  run_or_echo bash -c "cd '$SRC_WORK' && '$VENV_DIR/bin/python' scripts/04_train.py --text minilm --name ylm_minilm_s0 --epochs 60"
  run_or_echo bash -c "cd '$SRC_WORK' && '$VENV_DIR/bin/python' scripts/04_train.py --text taskid --name baseline_taskid_s0 --epochs 60"
fi
run_or_echo bash -c "cd '$SRC_WORK' && '$VENV_DIR/bin/python' scripts/09_eval_checkpoint.py --ckpt checkpoints/v0/ylm_matscibert_s0.pt --out '$OUT_DIR/ylm_matscibert_s0.json'"
run_or_echo bash -c "cd '$SRC_WORK' && '$VENV_DIR/bin/python' scripts/09_eval_checkpoint.py --ckpt checkpoints/v0/ylm_minilm_s0.pt --out '$OUT_DIR/ylm_minilm_s0.json'"
run_or_echo bash -c "cd '$SRC_WORK' && '$VENV_DIR/bin/python' scripts/09_eval_checkpoint.py --ckpt checkpoints/v0/baseline_taskid_s0.pt --out '$OUT_DIR/baseline_taskid_s0.json'"
run_or_echo python3 -c "import json,sys; from pathlib import Path; d=Path(sys.argv[1]); out={k:json.loads((d/f'{k}.json').read_text()) for k in ('ylm_matscibert_s0','ylm_minilm_s0','baseline_taskid_s0')}; (d/'results.json').write_text(json.dumps(out,indent=2)+'\n')" "$OUT_DIR"
log "done. Verify with: python3 $JOB_DIR/verify.py --run-dir $OUT_DIR"

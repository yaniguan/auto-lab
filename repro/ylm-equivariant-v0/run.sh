#!/usr/bin/env bash
# End-to-end reproduction of YLM v0: Equivariant dipole and force prediction (MatSciBERT / MiniLM).
set -euo pipefail
JOB_NAME="ylm-equivariant-v0"
JOB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPRO_DIR="$(dirname "$JOB_DIR")"
source "$REPRO_DIR/common/lib.sh"
DRY_RUN=0
TRAIN=0
WORK_DIR="$JOB_DIR/work"
OUT_DIR="$JOB_DIR/runs/latest"
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --train) TRAIN=1; shift ;;
    --work) WORK_DIR="$(abs_path "$2")"; shift 2 ;;
    --out) OUT_DIR="$(abs_path "$2")"; shift 2 ;;
    -h|--help) echo "Usage: $0 [--dry-run] [--train] [--work DIR] [--out DIR]"; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
done
WORK="$WORK_DIR"
SRC_WORK="$WORK_DIR/src"
MAT_DIR="$WORK_DIR/hf_models/matscibert"
MINI_DIR="$WORK_DIR/hf_models/all-MiniLM-L6-v2"
VENV_DIR="$WORK_DIR/.venv"
log "work=$WORK_DIR out=$OUT_DIR train=$TRAIN dry_run=$DRY_RUN"
run_or_echo mkdir -p "$WORK_DIR" "$OUT_DIR"
run_or_echo rm -rf "$SRC_WORK"
run_or_echo cp -a "$JOB_DIR/code" "$SRC_WORK"
run_or_echo python3 "$REPRO_DIR/common/fetch_pinned_files.py" --manifest "$JOB_DIR/configs/v0_ckpts_manifest.json" --dest "$SRC_WORK"
make_venv "$VENV_DIR" "$JOB_DIR/env/requirements.txt"
run_or_echo "$VENV_DIR/bin/pip" install --no-deps -e "$SRC_WORK"
run_or_echo "$VENV_DIR/bin/python" "$REPRO_DIR/common/fetch_hf_snapshot.py" --repo m3rg-iitd/matscibert --revision ced9d8f5f208712c4a90f98a246fe32155b29995 --dest "$MAT_DIR"
run_or_echo "$VENV_DIR/bin/python" "$REPRO_DIR/common/fetch_hf_snapshot.py" --repo sentence-transformers/all-MiniLM-L6-v2 --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 --dest "$MINI_DIR"
run_or_echo sed -i "s|m3rg-iitd/matscibert|$MAT_DIR|g; s|sentence-transformers/all-MiniLM-L6-v2|$MINI_DIR|g" "$SRC_WORK/scripts/03_embed_text.py" "$SRC_WORK/scripts/09_eval_checkpoint.py"
# Official TensorQA-v0 data: release v0.1.0 tensorqa_v0.tar.gz (sha256 pinned in code/src/provenance.py).
# Rebuilding labels with scripts/01_make_labels.py + 02_make_questions.py gives a different question file (DATA_CARD.md).
run_or_echo bash -c "cd '$SRC_WORK' && '$VENV_DIR/bin/python' scripts/06b_unpack_release.py --download --tarball data/release/tensorqa_v0.tar.gz --labels-out data/qm9_xtb.pkl --questions-out data/tensorqa_v0.json"
run_or_echo bash -c "cd '$SRC_WORK' && '$VENV_DIR/bin/python' -m src.provenance --check-v0 data/tensorqa_v0.json"
run_or_echo bash -c "cd '$SRC_WORK' && '$VENV_DIR/bin/python' scripts/03_embed_text.py --name matscibert --out data/text_matscibert.pt"
run_or_echo bash -c "cd '$SRC_WORK' && '$VENV_DIR/bin/python' scripts/03_embed_text.py --name minilm --out data/text_minilm.pt"
# name:text pairs; results.json maps each name to {"test": ..., "test_heldout": ...} as in reference/results.json.
ARMS="ylm_matscibert_s0:matscibert ylm_minilm_s0:minilm baseline_taskid_s0:taskid"
if [ "$TRAIN" = 1 ]; then
  # Same arguments as stored in the v0 checkpoints' "args" (60 epochs, batch 128, lr 1e-3, seed 0, 32 eval rotations).
  for arm in $ARMS; do
    name="${arm%%:*}"; text="${arm##*:}"
    run_or_echo bash -c "cd '$SRC_WORK' && '$VENV_DIR/bin/python' scripts/04_train.py --text $text --name $name --epochs 60 --batch_size 128 --lr 0.001 --seed 0 --eval_rotations 32 --output_dir '$OUT_DIR/train/$name'"
  done
  run_or_echo python3 -c "import json,sys; from pathlib import Path; d=Path(sys.argv[1]); res={n: {s: json.loads((d/'train'/n/'results.json').read_text())[s] for s in ('test','test_heldout')} for n in sys.argv[2:]}; (d/'results.json').write_text(json.dumps(res,indent=2)+'\n')" "$OUT_DIR" ylm_matscibert_s0 ylm_minilm_s0 baseline_taskid_s0
else
  for arm in $ARMS; do
    name="${arm%%:*}"
    run_or_echo bash -c "cd '$SRC_WORK' && '$VENV_DIR/bin/python' scripts/09_eval_checkpoint.py --ckpt checkpoints/v0/$name.pt --data_dir data --splits test test_heldout --eval_rotations 32 --out '$OUT_DIR/eval_$name.json'"
  done
  run_or_echo python3 -c "import json,sys; from pathlib import Path; d=Path(sys.argv[1]); res={n: json.loads((d/f'eval_{n}.json').read_text())['splits'] for n in sys.argv[2:]}; (d/'results.json').write_text(json.dumps(res,indent=2)+'\n')" "$OUT_DIR" ylm_matscibert_s0 ylm_minilm_s0 baseline_taskid_s0
fi
log "done. Verify with: python3 $JOB_DIR/verify.py --run-dir $OUT_DIR"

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
run_or_echo bash -c "mkdir -p '$SRC_WORK/data/qm9' && curl -sSL https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/gdb9.tar.gz | tar -xz -C '$SRC_WORK/data/qm9'"
run_or_echo bash -c "cd '$SRC_WORK' && '$VENV_DIR/bin/python' scripts/01_sample_qm9.py --sdf data/qm9/gdb9.sdf --out data/molecules.jsonl --n 5000 --seed 0"
run_or_echo bash -c "cd '$SRC_WORK' && '$VENV_DIR/bin/python' scripts/02_label_xtb.py --in data/molecules.jsonl --out data/tensorqa_v0.h5 --split-out data/splits.json"
run_or_echo bash -c "cd '$SRC_WORK' && '$VENV_DIR/bin/python' scripts/03_embed_text.py --name matscibert --out data/text_emb_matscibert.pt"
run_or_echo bash -c "cd '$SRC_WORK' && '$VENV_DIR/bin/python' scripts/03_embed_text.py --name minilm --out data/text_emb_minilm.pt"
if [ "$TRAIN" = 1 ]; then
  run_or_echo bash -c "cd '$SRC_WORK' && '$VENV_DIR/bin/python' scripts/04_train.py --data data/tensorqa_v0.h5 --splits data/splits.json --text-emb data/text_emb_matscibert.pt --seed 0 --out '$OUT_DIR/ylm_matscibert_s0'"
else
  run_or_echo bash -c "cd '$SRC_WORK' && '$VENV_DIR/bin/python' scripts/09_eval_checkpoint.py --ckpt checkpoints/v0/ylm_matscibert_s0.pt --data data/tensorqa_v0.h5 --splits data/splits.json --text-emb data/text_emb_matscibert.pt --out '$OUT_DIR/eval_matscibert.json'"
  run_or_echo bash -c "cd '$SRC_WORK' && '$VENV_DIR/bin/python' scripts/09_eval_checkpoint.py --ckpt checkpoints/v0/ylm_minilm_s0.pt --data data/tensorqa_v0.h5 --splits data/splits.json --text-emb data/text_emb_minilm.pt --out '$OUT_DIR/eval_minilm.json'"
  run_or_echo bash -c "cd '$SRC_WORK' && '$VENV_DIR/bin/python' scripts/09_eval_checkpoint.py --ckpt checkpoints/v0/baseline_taskid_s0.pt --data data/tensorqa_v0.h5 --splits data/splits.json --out '$OUT_DIR/eval_taskid.json'"
  run_or_echo python3 -c "import json,sys; from pathlib import Path; d=Path(sys.argv[1]); res={k: json.loads((d/f).read_text())['splits'] for k,f in [('ylm_matscibert_s0','eval_matscibert.json'),('ylm_minilm_s0','eval_minilm.json'),('baseline_taskid_s0','eval_taskid.json')]}; (d/'results.json').write_text(json.dumps(res,indent=2)+'\n')" "$OUT_DIR"
fi
log "done. Verify with: python3 $JOB_DIR/verify.py --run-dir $OUT_DIR"

#!/usr/bin/env bash
# End-to-end reproduction of Job B1: WignerFlow argon rescoring under the #128 system-aware overlap rule.
set -euo pipefail
JOB_NAME="b1-wignerflow-rescoring"
JOB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPRO_DIR="$(dirname "$JOB_DIR")"
source "$REPRO_DIR/common/lib.sh"
DRY_RUN=0
WORK_DIR="$JOB_DIR/work"
OUT_DIR="$JOB_DIR/runs/latest"
INPUTS_TAR=""
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --work) WORK_DIR="$(abs_path "$2")"; shift 2 ;;
    --out) OUT_DIR="$(abs_path "$2")"; shift 2 ;;
    --inputs-tar) INPUTS_TAR="$(abs_path "$2")"; shift 2 ;;
    -h|--help) echo "Usage: $0 [--dry-run] [--work DIR] [--out DIR] [--inputs-tar PATH]"; exit 0 ;;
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
run_or_echo python3 "$REPRO_DIR/common/fetch_pinned_files.py" --manifest "$JOB_DIR/configs/public_ckpts_manifest.json" --dest "$SRC_WORK"
fetch_release wignerflow_b1_ckpts_local.tar.gz "$WORK_DIR/local_ckpts"
make_venv "$VENV_DIR" "$JOB_DIR/env/requirements.txt"
run_or_echo "$VENV_DIR/bin/pip" install --no-deps -e "$SRC_WORK"
if [ -n "$INPUTS_TAR" ]; then
  log "Full 17/24-row rescoring using $INPUTS_TAR via scripts/rescore_r109.py (actual execution, no --emit)"
  run_or_echo tar xf "$INPUTS_TAR" -C "$SRC_WORK"
  run_or_echo bash -c "cd '$SRC_WORK' && '$VENV_DIR/bin/python' scripts/rescore_r109.py --results_dir results/argon --ckpt_map '$WORK_DIR/local_ckpts/wignerflow_ckpts/ckpt_map.yaml'"
  run_or_echo python3 -c "import json,sys; from pathlib import Path; root=Path(sys.argv[1]); done=sorted([str(p.parent.relative_to(root)).replace('_r109','') for p in root.rglob('*_r109/metrics.json')]); Path(sys.argv[2]).write_text(json.dumps({'mode':'full','completed_count':len(done),'total_count':24,'completed':done},indent=2)+'\n')" "$SRC_WORK/results/argon" "$OUT_DIR/b1_summary.json"
else
  log "Public-checkpoint mode: generating argon_cpu_reduced data via scripts/gen_data.py and evaluating cpu_reduced/v0 and cpu_reduced/v1"
  run_or_echo bash -c "cd '$SRC_WORK' && '$VENV_DIR/bin/python' scripts/gen_data.py --config configs/argon/B_S3a_cpu_reduced.yaml --out data/argon_cpu_reduced"
  run_or_echo bash -c "cd '$SRC_WORK' && '$VENV_DIR/bin/python' scripts/evaluate.py --ckpt checkpoints/argon_flow_v0.pt --data_dir data/argon_cpu_reduced --device cpu --steps 1000 --starts 1 --seeds 1 --out '$OUT_DIR/cpu_reduced_v0'"
  run_or_echo bash -c "cd '$SRC_WORK' && '$VENV_DIR/bin/python' scripts/evaluate.py --ckpt checkpoints/argon_flow_v1_cpu_reduced.pt --data_dir data/argon_cpu_reduced --device cpu --steps 1000 --starts 1 --seeds 1 --out '$OUT_DIR/cpu_reduced_v1'"
  run_or_echo python3 -c "import json,sys; from pathlib import Path; out=Path(sys.argv[1]); done=[k for k,d in [('cpu_reduced/v0',out/'cpu_reduced_v0'),('cpu_reduced/v1',out/'cpu_reduced_v1')] if (d/'metrics.json').is_file()]; (out/'b1_summary.json').write_text(json.dumps({'mode':'public','completed_count':len(done),'total_count':24,'completed':done},indent=2)+'\n')" "$OUT_DIR"
fi
log "done. Verify with: python3 $JOB_DIR/verify.py --run-dir $OUT_DIR --mode [public|full]"

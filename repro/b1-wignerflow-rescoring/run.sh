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
log "Fetching public Apache-2.0 checkpoints (argon_flow_v0.pt, argon_flow_v1_cpu_reduced.pt) from WignerFlow@7ef3d9a"
run_or_echo python3 "$REPRO_DIR/common/fetch_pinned_files.py" --manifest "$JOB_DIR/configs/public_ckpts_manifest.json" --dest "$SRC_WORK"
run_or_echo python3 -m venv "$VENV_DIR"
run_or_echo "$VENV_DIR/bin/pip" install --upgrade pip
run_or_echo "$VENV_DIR/bin/pip" install -r "$JOB_DIR/env/requirements.txt"
run_or_echo "$VENV_DIR/bin/pip" install --no-deps -e "$SRC_WORK"
if [ -n "$INPUTS_TAR" ]; then
  run_or_echo tar xf "$INPUTS_TAR" -C "$SRC_WORK"
else
  log "Note: pass --inputs-tar wf_b1_inputs.tar to rescore all 17/24 historical rows; without it, public checkpoints cover cpu_reduced/v0, cpu_reduced/v1, and B_S3a_seed1/eval_step10000_cpu_3x1000."
fi
run_or_echo "$VENV_DIR/bin/python" "$SRC_WORK/scripts/evaluate.py" --help
log "done. Verify with: python3 $JOB_DIR/verify.py --run-dir $OUT_DIR"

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
VENV_DIR="$WORK_DIR/.venv"
WORK="$WORK_DIR"
log "work=$WORK_DIR out=$OUT_DIR dry_run=$DRY_RUN"
run_or_echo mkdir -p "$WORK_DIR" "$OUT_DIR"
run_or_echo python3 -m venv "$VENV_DIR"
run_or_echo "$VENV_DIR/bin/pip" install --upgrade pip
run_or_echo "$VENV_DIR/bin/pip" install -r "$JOB_DIR/env/requirements.txt"
run_or_echo "$VENV_DIR/bin/pip" install --no-deps -e "$JOB_DIR/code"
fetch_release wignerflow_b1_ckpts_local.tar.gz "$WORK_DIR/local_ckpts"
if [ -n "$INPUTS_TAR" ]; then
  run_or_echo tar xf "$INPUTS_TAR" -C "$WORK_DIR"
fi
log "To generate argon test trajectories on demand: $VENV_DIR/bin/python $JOB_DIR/code/scripts/gen_argon.py --out $WORK_DIR/data/argon"
run_or_echo "$VENV_DIR/bin/python" "$JOB_DIR/code/scripts/evaluate.py" --help
log "Run scripts/evaluate.py across rows in reference/b1_summary.json and write $OUT_DIR/b1_summary.json, then verify with: python3 $JOB_DIR/verify.py --run-dir $OUT_DIR"

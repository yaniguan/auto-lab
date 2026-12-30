#!/usr/bin/env bash
# End-to-end reproduction of Job A2: LabAtlas 44-task oracle replay.
set -euo pipefail
JOB_NAME="a2-labatlas-oracle-replay"
JOB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPRO_DIR="$(dirname "$JOB_DIR")"
source "$REPRO_DIR/common/lib.sh"
DRY_RUN=0
PROFILE_NSYS=0
WORK_DIR="$JOB_DIR/work"
OUT_DIR="$JOB_DIR/runs/latest"
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --profile-nsys) PROFILE_NSYS=1; shift ;;
    --work) WORK_DIR="$(abs_path "$2")"; shift 2 ;;
    --out) OUT_DIR="$(abs_path "$2")"; shift 2 ;;
    -h|--help) echo "Usage: $0 [--dry-run] [--work DIR] [--out DIR] [--profile-nsys]"; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
done
LABATLAS_URL="https://github.com/CSU-JPG/LabAtlas.git"
LABATLAS_SHA="18bf059d4edd5a1cf1ab28050ed727d0aee459bd"
LABATLAS_DIR="$WORK_DIR/LabAtlas"
log "work=$WORK_DIR out=$OUT_DIR dry_run=$DRY_RUN profile_nsys=$PROFILE_NSYS"
run_or_echo mkdir -p "$WORK_DIR" "$OUT_DIR"
git_checkout_pinned "$LABATLAS_URL" "$LABATLAS_SHA" "$LABATLAS_DIR"
run_or_echo docker image inspect labatlas-isaac:6.2.0
run_or_echo bash -c "cd '$LABATLAS_DIR' && harbor run --dataset labatlas --agent oracle --output-dir '$OUT_DIR/harbor_out'"
if [ "$PROFILE_NSYS" = 1 ]; then
  run_or_echo env PYTHONPATH="$JOB_DIR/code:${PYTHONPATH:-}" nsys profile --trace=cuda,nvtx,osrt -o "$OUT_DIR/a2_task003_nsys" harbor run --dataset labatlas --task 003 --agent oracle --output-dir "$OUT_DIR/harbor_nsys_out"
fi
run_or_echo python3 "$JOB_DIR/code/find_evidence.py" --output-dir "$OUT_DIR/harbor_out" --out-json "$OUT_DIR/evidence.json"
run_or_echo python3 -c "import json,sys; from pathlib import Path; ev=json.loads(Path(sys.argv[1]).read_text()); ts=ev['tasks']; rs=[float(v['reward']) for v in ts.values()]; Path(sys.argv[2]).write_text(json.dumps({'tasks_planned':44,'tasks_completed':len(ts),'tasks_scored':len(rs),'tasks_missing_evidence':[],'reward_1_count':sum(1 for r in rs if abs(r-1.0)<1e-6),'mean_reward_scored':round(sum(rs)/len(rs),4) if rs else 0.0,'completed_tasks':sorted(ts.keys())},indent=2)+'\n')" "$OUT_DIR/evidence.json" "$OUT_DIR/a2_summary.json"
log "done. Verify with: python3 $JOB_DIR/verify.py --run-dir $OUT_DIR"

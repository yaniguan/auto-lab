#!/usr/bin/env bash
# End-to-end reproduction of Job A2: LabAtlas 44-task oracle replay (all tasks except 003).
set -euo pipefail
JOB_NAME="a2-labatlas-oracle-replay"
JOB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPRO_DIR="$(dirname "$JOB_DIR")"
source "$REPRO_DIR/common/lib.sh"
DRY_RUN=0
PROFILE_NSYS=0
CONCURRENCY=1
WORK_DIR="$JOB_DIR/work"
OUT_DIR="$JOB_DIR/runs/latest"
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --profile-nsys) PROFILE_NSYS=1; shift ;;
    --concurrency) CONCURRENCY="$2"; shift 2 ;;
    --work) WORK_DIR="$(abs_path "$2")"; shift 2 ;;
    --out) OUT_DIR="$(abs_path "$2")"; shift 2 ;;
    -h|--help) echo "Usage: $0 [--dry-run] [--work DIR] [--out DIR] [--profile-nsys] [--concurrency N]"; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
done
WORK="$WORK_DIR"
LABATLAS_URL="https://github.com/CSU-JPG/LabAtlas.git"
LABATLAS_SHA="18bf059d4edd5a1cf1ab28050ed727d0aee459bd"
LABATLAS_DATA_SHA="6b4503aded38d77d74878a496420d48ccc308f78"
LABATLAS_DIR="$WORK_DIR/LabAtlas"
HARBOR_VENV="$LABATLAS_DIR/.tools/harbor-0.23.0/venv"
VENV_DIR="$WORK_DIR/.venv"
case "$CONCURRENCY" in ''|*[!0-9]*|0) die "--concurrency needs a positive integer" ;; esac
log "work=$WORK_DIR out=$OUT_DIR dry_run=$DRY_RUN profile_nsys=$PROFILE_NSYS concurrency=$CONCURRENCY"
run_or_echo mkdir -p "$WORK_DIR" "$OUT_DIR"
git_checkout_pinned "$LABATLAS_URL" "$LABATLAS_SHA" "$LABATLAS_DIR"
ensure_python312 || die "Python 3.12 with venv, headers and gcc is required"
run_or_echo mkdir -p "$LABATLAS_DIR/.tools/harbor-0.23.0"
run_or_echo python3.12 -m venv "$HARBOR_VENV"
run_or_echo "$HARBOR_VENV/bin/pip" install --upgrade pip
run_or_echo "$HARBOR_VENV/bin/pip" install "harbor==0.23.0"
run_or_echo python3.12 -m venv "$VENV_DIR"
run_or_echo "$VENV_DIR/bin/pip" install --upgrade pip
run_or_echo "$VENV_DIR/bin/pip" install "huggingface_hub==2.9.0" -e "$LABATLAS_DIR"
run_or_echo "$VENV_DIR/bin/python" "$REPRO_DIR/common/fetch_hf_snapshot.py" --repo CSU-JPG/LabAtlas --repo-type dataset --revision "$LABATLAS_DATA_SHA" --dest "$LABATLAS_DIR/data" --allow-patterns "scenes/**" "solutions/**"
run_or_echo bash -c "cd '$LABATLAS_DIR' && '$VENV_DIR/bin/python' scripts/prepare_assets.py data"
run_or_echo bash -c "docker image inspect labatlas-isaac:6.2.0 >/dev/null 2>&1 || (cd '$LABATLAS_DIR' && bash docker/fetch_deps.sh && bash docker/build.sh)"
# The recorded replay ran 3 tasks at a time (reference/a2_summary.json: concurrency 3); the default here is 1.
# A failing task does not stop the replay; evidence.json and a2_summary.json list tasks without evidence.
run_or_echo bash -c "cd '$LABATLAS_DIR' && for t in \$(seq -w 001 045); do [ \$t = 003 ] && continue; ls -d tasks/\${t}_* >/dev/null 2>&1 && echo \$t; done | xargs -P '$CONCURRENCY' -I{} '$VENV_DIR/bin/labatlas' run -t {} -a oracle || true"
if [ "$PROFILE_NSYS" = 1 ]; then
  log "Running optional Nsight Systems trace with fixed code/sitecustomize.py on PYTHONPATH"
  run_or_echo env PYTHONPATH="$JOB_DIR/code:${PYTHONPATH:-}" nsys profile --trace=cuda,nvtx,osrt -o "$OUT_DIR/a2_task003_nsys" "$VENV_DIR/bin/labatlas" run -t 003 -a oracle
fi
run_or_echo python3 "$JOB_DIR/code/find_evidence.py" --output-dir "$LABATLAS_DIR/output/harbor" --out-json "$OUT_DIR/evidence.json"
run_or_echo python3 -c "import json,sys; from pathlib import Path; ref=json.loads(Path(sys.argv[1]).read_text()); ev=json.loads(Path(sys.argv[2]).read_text()); ts=ev['tasks']; planned=ref['completed_tasks']; missing=[t for t in planned if t not in ts]; rs=[float(ts[t]['reward']) for t in planned if t in ts]; Path(sys.argv[3]).write_text(json.dumps({'tasks_planned':len(planned),'tasks_completed':len(ts),'tasks_scored':len(rs),'tasks_missing_evidence':missing,'reward_1_count':sum(1 for r in rs if abs(r-1.0)<1e-6),'mean_reward_scored':round(sum(rs)/len(rs),4) if rs else 0.0,'completed_tasks':sorted(ts.keys())},indent=2)+'\n')" "$JOB_DIR/reference/a2_summary.json" "$OUT_DIR/evidence.json" "$OUT_DIR/a2_summary.json"
log "done. Verify with: python3 $JOB_DIR/verify.py --run-dir $OUT_DIR"

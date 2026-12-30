#!/usr/bin/env bash
# End-to-end reproduction of Job A1: LabAtlas setup check + oracle replay on task 003.
set -euo pipefail
JOB_NAME="a1-labatlas-setup"
JOB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPRO_DIR="$(dirname "$JOB_DIR")"
source "$REPRO_DIR/common/lib.sh"
DRY_RUN=0
SKIP_VULKAN_FIX=0
WORK_DIR="$JOB_DIR/work"
OUT_DIR="$JOB_DIR/runs/latest"
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --skip-vulkan-fix) SKIP_VULKAN_FIX=1; shift ;;
    --work) WORK_DIR="$(abs_path "$2")"; shift 2 ;;
    --out) OUT_DIR="$(abs_path "$2")"; shift 2 ;;
    -h|--help) echo "Usage: $0 [--dry-run] [--work DIR] [--out DIR] [--skip-vulkan-fix]"; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
done
LABATLAS_URL="https://github.com/CSU-JPG/LabAtlas.git"
LABATLAS_SHA="18bf059d4edd5a1cf1ab28050ed727d0aee459bd"
LABATLAS_DIR="$WORK_DIR/LabAtlas"
log "work=$WORK_DIR out=$OUT_DIR dry_run=$DRY_RUN"
run_or_echo mkdir -p "$WORK_DIR" "$OUT_DIR"
if [ "$SKIP_VULKAN_FIX" = 0 ]; then
  run_or_echo bash -c "dpkg -s libnvidia-gl-580-server >/dev/null 2>&1 || echo Note: if Isaac Sim reports VK_ERROR_INCOMPATIBLE_DRIVER on driver 580.x, install libnvidia-gl-580-server and regenerate /etc/cdi/nvidia.yaml"
fi
git_checkout_pinned "$LABATLAS_URL" "$LABATLAS_SHA" "$LABATLAS_DIR"
run_or_echo docker image inspect labatlas-isaac:6.2.0
run_or_echo bash -c "cd '$LABATLAS_DIR' && harbor run --dataset labatlas --task 003 --agent oracle --output-dir '$OUT_DIR/harbor_out'"
run_or_echo python3 "$JOB_DIR/code/find_evidence.py" --output-dir "$OUT_DIR/harbor_out" --out-json "$OUT_DIR/evidence.json"
run_or_echo python3 -c "import json,sys; from pathlib import Path; ev=json.loads(Path(sys.argv[1]).read_text()); r=ev['tasks'].get('003',{}).get('reward',0.0); Path(sys.argv[2]).write_text(json.dumps({'job':'a1-labatlas-setup','task_id':'003','status':'passed' if r==1.0 else 'failed','reward':r},indent=2)+'\n')" "$OUT_DIR/evidence.json" "$OUT_DIR/a1_summary.json"
log "done. Verify with: python3 $JOB_DIR/verify.py --run-dir $OUT_DIR"

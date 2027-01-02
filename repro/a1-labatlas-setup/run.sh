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
WORK="$WORK_DIR"
LABATLAS_URL="https://github.com/CSU-JPG/LabAtlas.git"
LABATLAS_SHA="18bf059d4edd5a1cf1ab28050ed727d0aee459bd"
LABATLAS_DATA_SHA="6b4503aded38d77d74878a496420d48ccc308f78"
LABATLAS_DIR="$WORK_DIR/LabAtlas"
HARBOR_VENV="$LABATLAS_DIR/.tools/harbor-0.23.0/venv"
VENV_DIR="$WORK_DIR/.venv"
log "work=$WORK_DIR out=$OUT_DIR dry_run=$DRY_RUN"
run_or_echo mkdir -p "$WORK_DIR" "$OUT_DIR"
if [ "$SKIP_VULKAN_FIX" = 0 ]; then
  run_or_echo bash -c "dpkg -s libnvidia-gl-580-server >/dev/null 2>&1 || echo Note: if Isaac Sim reports VK_ERROR_INCOMPATIBLE_DRIVER on driver 580.x, install libnvidia-gl-580-server and regenerate /etc/cdi/nvidia.yaml"
fi
git_checkout_pinned "$LABATLAS_URL" "$LABATLAS_SHA" "$LABATLAS_DIR"
# Install official Harbor 0.23.0 at the exact path simbench/harbor/entry.py expects
ensure_python312 || die "Python 3.12 with venv, headers and gcc is required"
run_or_echo mkdir -p "$LABATLAS_DIR/.tools/harbor-0.23.0"
run_or_echo python3.12 -m venv "$HARBOR_VENV"
run_or_echo "$HARBOR_VENV/bin/pip" install --upgrade pip
run_or_echo "$HARBOR_VENV/bin/pip" install "harbor==0.23.0"
# Create Python 3.12 venv for LabAtlas and fetch pinned HF dataset scenes/solutions
run_or_echo python3.12 -m venv "$VENV_DIR"
run_or_echo "$VENV_DIR/bin/pip" install --upgrade pip
run_or_echo "$VENV_DIR/bin/pip" install "huggingface_hub==2.9.0" -e "$LABATLAS_DIR"
run_or_echo "$VENV_DIR/bin/python" "$REPRO_DIR/common/fetch_hf_snapshot.py" --repo CSU-JPG/LabAtlas --repo-type dataset --revision "$LABATLAS_DATA_SHA" --dest "$LABATLAS_DIR/data" --allow-patterns "scenes/**" "solutions/**"
run_or_echo bash -c "cd '$LABATLAS_DIR' && '$VENV_DIR/bin/python' scripts/prepare_assets.py data"
run_or_echo bash -c "docker image inspect labatlas-isaac:6.2.0 >/dev/null 2>&1 || (cd '$LABATLAS_DIR' && bash docker/fetch_deps.sh && bash docker/build.sh)"
run_or_echo bash -c "cd '$LABATLAS_DIR' && '$VENV_DIR/bin/labatlas' check -t all -a oracle | tee '$OUT_DIR/a1_check.txt'"
run_or_echo bash -c "cd '$LABATLAS_DIR' && '$VENV_DIR/bin/labatlas' run -t 003 -a oracle 2>&1 | tee '$OUT_DIR/a1_oracle_003.log'"
run_or_echo python3 "$JOB_DIR/code/find_evidence.py" --output-dir "$LABATLAS_DIR/output/harbor" --out-json "$OUT_DIR/evidence.json"
run_or_echo python3 -c "import json,sys; from pathlib import Path; ev=json.loads(Path(sys.argv[1]).read_text()); r=ev['tasks'].get('003',{}).get('reward',0.0); Path(sys.argv[2]).write_text(json.dumps({'job':'a1-labatlas-setup','task_id':'003','status':'passed' if r>=0.9999 else 'failed','reward':r},indent=2)+'\n')" "$OUT_DIR/evidence.json" "$OUT_DIR/a1_summary.json"
log "done. Verify with: python3 $JOB_DIR/verify.py --run-dir $OUT_DIR"

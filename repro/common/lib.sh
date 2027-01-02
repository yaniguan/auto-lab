# shellcheck shell=bash
# Shared helpers for repro/*/run.sh. Source it; do not execute it.
#
#   JOB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
#   REPRO_DIR="$(dirname "$JOB_DIR")"
#   source "$REPRO_DIR/common/lib.sh"

REPRO_COMMON="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

log()  { printf '[%s %s] %s\n' "${JOB_NAME:-repro}" "$(date -u +%H:%M:%S)" "$*"; }
warn() { printf '[%s %s] WARNING: %s\n' "${JOB_NAME:-repro}" "$(date -u +%H:%M:%S)" "$*" >&2; }
die()  { printf '[%s %s] ERROR: %s\n' "${JOB_NAME:-repro}" "$(date -u +%H:%M:%S)" "$*" >&2; exit 1; }

# shell_quote ARG: print ARG quoted like Python's shlex.quote.
shell_quote() {
  local sq="'" esc="'\\''"
  case "$1" in
    '' | *[!A-Za-z0-9_@%+=:,./-]*) printf "'%s'" "${1//$sq/$esc}" ;;
    *) printf '%s' "$1" ;;
  esac
}

# run_or_echo CMD...: executes the command, or only prints it when DRY_RUN=1. Dry-run lines quote each
# argument (shell_quote), so common/check_entrypoints.py can recover the exact argv with shlex.split.
run_or_echo() {
  if [ "${DRY_RUN:-0}" = 1 ]; then
    local a
    printf '  [dry-run]'
    for a in "$@"; do printf ' '; shell_quote "$a"; done
    printf '\n'
  else
    "$@"
  fi
}

require_cmd() {
  local c
  for c in "$@"; do
    command -v "$c" >/dev/null 2>&1 || die "required command not found: $c"
  done
}

# abs_path PATH: absolute path without requiring it to exist.
abs_path() {
  case "$1" in
    /*) printf '%s\n' "$1" ;;
    *) printf '%s/%s\n' "$(pwd)" "$1" ;;
  esac
}

# git_checkout_pinned URL SHA DIR: clone (or reuse) DIR and check out exactly SHA (detached HEAD).
git_checkout_pinned() {
  local url="$1" sha="$2" dir="$3"
  if [ "${DRY_RUN:-0}" = 1 ]; then
    printf '  [dry-run] git clone %s %s && git -C %s checkout --force %s\n' "$url" "$dir" "$dir" "$sha"
    return 0
  fi
  if [ ! -d "$dir/.git" ]; then
    git clone --quiet "$url" "$dir"
  fi
  if ! git -C "$dir" cat-file -e "${sha}^{commit}" 2>/dev/null; then
    git -C "$dir" fetch --quiet origin "$sha" || git -C "$dir" fetch --quiet --all
  fi
  git -C "$dir" checkout --quiet --force "$sha"
  local got
  got="$(git -C "$dir" rev-parse HEAD)"
  [ "$got" = "$sha" ] || die "$dir is at $got, expected $sha"
  log "pinned $(basename "$dir") at $sha"
}

# fetch_release ASSET EXTRACT_DIR: download/verify/extract a repro-gpu-v1 release asset.
# Honors REPRO_LOCAL_CACHE (a directory that already holds the asset).
fetch_release() {
  local asset="$1" extract="$2"
  local args=("$asset" --dest "${REPRO_DOWNLOADS:-$WORK/downloads}" --extract "$extract")
  [ -n "${REPRO_LOCAL_CACHE:-}" ] && args+=(--local-cache "$REPRO_LOCAL_CACHE")
  run_or_echo python3 "$REPRO_COMMON/fetch_release_asset.py" "${args[@]}"
}

# fetch_pinned_files MANIFEST DEST: sparse-fetch files from a pinned git commit and verify their sha256.
fetch_pinned_files() {
  local manifest="$1" dest="$2"
  if [ "${DRY_RUN:-0}" = 1 ]; then
    run_or_echo python3 "$REPRO_COMMON/fetch_pinned_files.py" --manifest "$manifest" --dest "$dest" --cache "$WORK/git-cache"
  else
    python3 "$REPRO_COMMON/fetch_pinned_files.py" --manifest "$manifest" --dest "$dest" --cache "$WORK/git-cache"
  fi
}

# host_report OUT_DIR: record GPU, driver, CUDA, CPU, RAM, disk and Python into OUT_DIR/host.txt.
host_report() {
  local out="$1"
  mkdir -p "$out"
  {
    echo "date_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "kernel=$(uname -sr)"
    echo "vcpus=$(nproc 2>/dev/null || echo unknown)"
    free -g 2>/dev/null | awk '/Mem:/{print "ram_gib="$2}'
    df -h / 2>/dev/null | awk 'NR==2{print "disk_root_avail="$4}'
    echo "python3=$(python3 --version 2>&1)"
    if command -v nvidia-smi >/dev/null 2>&1; then
      nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null | sed 's/^/gpu=/'
      nvidia-smi 2>/dev/null | grep -o 'CUDA Version: [0-9.]*' | sed 's/^/cuda_driver_api=/' | head -n1
    else
      echo "gpu=none (nvidia-smi not found)"
    fi
  } > "$out/host.txt"
  log "host report: $(tr '\n' ' ' < "$out/host.txt")"
}

# start_gpu_monitor OUT_JSONL: 1 Hz nvidia-smi sampler in the background; sets GPU_MONITOR_PID.
start_gpu_monitor() {
  GPU_MONITOR_PID=""
  if [ "${DRY_RUN:-0}" = 1 ] || ! command -v nvidia-smi >/dev/null 2>&1; then
    return 0
  fi
  python3 "$REPRO_COMMON/gpu_monitor.py" --out "$1" --interval 1.0 &
  GPU_MONITOR_PID=$!
}

stop_gpu_monitor() {
  if [ -n "${GPU_MONITOR_PID:-}" ]; then
    kill "$GPU_MONITOR_PID" 2>/dev/null || true
    wait "$GPU_MONITOR_PID" 2>/dev/null || true
    GPU_MONITOR_PID=""
  fi
}

# wait_for_apt_lock: Lambda images run unattended-upgrades at boot.
wait_for_apt_lock() {
  local i
  for i in $(seq 1 60); do
    sudo fuser /var/lib/dpkg/lock-frontend >/dev/null 2>&1 || return 0
    sleep 5
  done
}

# ensure_python312: python3.12 with venv and headers (Triton compiles a helper at import time).
ensure_python312() {
  if [ "${DRY_RUN:-0}" = 1 ]; then
    printf '  [dry-run] ensure python3.12, python3.12-venv, python3.12-dev, gcc\n'
    return 0
  fi
  wait_for_apt_lock
  if ! python3.12 -c "import ensurepip, venv" 2>/dev/null; then
    sudo apt-get update -qq
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq software-properties-common
    command -v python3.12 >/dev/null 2>&1 || sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3.12 || true
    if ! python3.12 -c "import ensurepip, venv" 2>/dev/null; then
      sudo add-apt-repository -y ppa:deadsnakes/ppa
      sudo apt-get update -qq
      sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3.12 python3.12-venv
    fi
  fi
  [ -f /usr/include/python3.12/Python.h ] || sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3.12-dev
  command -v gcc >/dev/null 2>&1 || sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq gcc
  python3.12 --version
}

# make_venv DIR REQUIREMENTS [EXPECTED_TORCH]: python3.12 venv with the pinned requirements and an exact torch build.
#
# REQUIREMENTS pins torch with a local version (for example torch==2.14.0+cu126). That build exists only on
# https://download.pytorch.org/whl/<tag>, so pip cannot silently substitute another CUDA build. A pin without a
# local version (the Showcase lock, torch==2.14.0) resolves to the single PyPI wheel; EXPECTED_TORCH then names
# the build that wheel must report (2.14.0+cu130). After installing, the venv must report exactly the expected
# torch.__version__ (and a torchvision build for the same CUDA, when pinned), otherwise make_venv fails. On a
# machine with a GPU it also fails when the GPU architecture is not compiled into the torch build.
make_venv() {
  local venv="$1" req="$2" expected="${3:-}" pin tag
  pin="$(sed -n 's/^torch==\([^ ;#]*\).*/\1/p' "$req" | head -n 1)"
  [ -n "$pin" ] || die "$req does not pin torch==<version>"
  case "$pin" in
    *+*) expected="${expected:-$pin}" ;;
    *) [ -n "$expected" ] || die "$req pins torch==$pin without a local version; pass the expected build to make_venv" ;;
  esac
  [ "$expected" = "$pin" ] || [ "${expected%%+*}" = "$pin" ] || die "expected torch $expected does not match the pin torch==$pin in $req"
  tag="${expected#*+}"
  local pip_args=(-r "$req")
  case "$pin" in *+*) pip_args=(--extra-index-url "https://download.pytorch.org/whl/$tag" "${pip_args[@]}") ;; esac
  if [ "${DRY_RUN:-0}" = 1 ]; then
    ensure_python312
    run_or_echo python3.12 -m venv "$venv"
    run_or_echo "$venv/bin/python" -m pip install "${pip_args[@]}"
    run_or_echo "$venv/bin/python" "$REPRO_COMMON/check_torch_build.py" --expect "$expected" --requirements "$req"
    return 0
  fi
  ensure_python312 || die "Python 3.12 with venv, headers and gcc is required"
  [ -x "$venv/bin/python" ] || python3.12 -m venv "$venv"
  "$venv/bin/python" -m pip install -q --upgrade pip
  "$venv/bin/python" -m pip install -q "${pip_args[@]}"
  "$venv/bin/python" "$REPRO_COMMON/check_torch_build.py" --expect "$expected" --requirements "$req" \
    || die "installed torch build differs from $expected (see above); remove $venv and rerun"
}

# copy_tree SRC DEST: copy vendored code into a scratch work tree (keeps repro/ itself clean).
copy_tree() {
  local src="$1" dest="$2"
  if [ "${DRY_RUN:-0}" = 1 ]; then
    printf '  [dry-run] copy %s -> %s\n' "$src" "$dest"
    return 0
  fi
  mkdir -p "$dest"
  (cd "$src" && tar -cf - --exclude='__pycache__' .) | (cd "$dest" && tar -xf -)
}

#!/usr/bin/env bash
# CPU-only verification of the whole repro/ bundle. No GPU, no network, about 1-3 minutes.
#
#   bash repro/common/check_all_cpu.sh            # from the repository root
#   bash common/check_all_cpu.sh                  # from inside repro/
#
# Runs, in order:
#   1. bash -n on every .sh file and a byte-compile of every .py file in repro/
#   2. <job>/check_cpu.py for all 10 packaged jobs (checksums, vendored-code syntax, headline numbers
#      recomputed from reference/, verify.py self-test, run.sh --dry-run)
#   3. wiring of run.sh to the vendored code (common/check_entrypoints.py): every command of every run.sh mode
#      is parsed from --dry-run; each script must exist, each flag must be an exact argparse option (no prefix
#      abbreviations), required options and literal choices must be satisfied, every module imported by the
#      reachable bundled code must be vendored, stdlib or pinned, files loaded by path must exist, and passed
#      checkpoints must be fetched by run.sh. A planted-defect self-test runs first. Then the torch/CUDA pins
#      (common/check_env_pins.py): exact local-version builds that support each job's documented GPUs.
#   4. common/scan_secrets.py (secrets, IPs, instance IDs, private paths, e-mails, AI-tool mentions,
#      non-English text, files over 5 MB, forbidden binary types)
# Exits 0 only if every step passes.
set -euo pipefail

REPRO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-python3}"
export REPRO_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1

JOBS=(
  a1-labatlas-setup
  a2-labatlas-oracle-replay
  a3-labdojo-qwen3-lora
  b1-wignerflow-rescoring
  b11-gdpo-trajectory
  showcase-scientist-ckpt
  ouroboros-ocsr-steerable
  ylm-equivariant-v0
  twinstep-protocol-packing
  lab-ears-wlp-scibert
)
declare -A RESULT
FAIL=0

echo "=== [1/4] Syntax: bash -n and Python byte-compile over repro/ ==="
if "$PY" - "$REPRO_DIR" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]) / "common"))
import repro_lib as rl
root = Path(sys.argv[1])
print("  " + rl.bash_syntax_tree(root))
print("  " + rl.compile_python_tree(root))
PY
then RESULT[syntax]=PASS; else RESULT[syntax]=FAIL; FAIL=1; fi

echo "=== [2/4] Per-job CPU checks ==="
for job in "${JOBS[@]}"; do
  echo "--- $job"
  if "$PY" "$REPRO_DIR/$job/check_cpu.py"; then RESULT[$job]=PASS; else RESULT[$job]=FAIL; FAIL=1; fi
done

echo "=== [3/4] run.sh wiring vs vendored code, and torch/CUDA pins ==="
if "$PY" "$REPRO_DIR/common/check_entrypoints.py"; then RESULT[entrypoints]=PASS; else RESULT[entrypoints]=FAIL; FAIL=1; fi
if "$PY" "$REPRO_DIR/common/check_env_pins.py"; then RESULT[env_pins]=PASS; else RESULT[env_pins]=FAIL; FAIL=1; fi

echo "=== [4/4] Secret, path, size and text scan ==="
if "$PY" "$REPRO_DIR/common/scan_secrets.py" --root "$REPRO_DIR"; then RESULT[scan]=PASS; else RESULT[scan]=FAIL; FAIL=1; fi

echo
echo "=== Summary ==="
for k in syntax "${JOBS[@]}" entrypoints env_pins scan; do
  printf '  %-28s %s\n' "$k" "${RESULT[$k]}"
done
if [ "$FAIL" = 0 ]; then
  echo "ALL CPU CHECKS PASSED"
else
  echo "SOME CPU CHECKS FAILED"
fi
exit "$FAIL"

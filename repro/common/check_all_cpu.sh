#!/usr/bin/env bash
# CPU-only verification of the whole repro/ bundle. No GPU, no network, about 1-3 minutes.
#
#   bash repro/common/check_all_cpu.sh            # from the repository root
#   bash common/check_all_cpu.sh                  # from inside repro/
#
# Runs, in order:
#   1. bash -n on every .sh file and a byte-compile of every .py file in repro/
#   2. <job>/check_cpu.py for all six jobs (checksums, vendored-code syntax, headline numbers
#      recomputed from reference/, verify.py self-test, run.sh --dry-run; the showcase check also
#      rebuilds one dataset split and compares it with the recorded sha256)
#   3. common/scan_secrets.py (secrets, IPs, instance IDs, private paths, e-mails, AI-tool mentions,
#      non-English text, files over 5 MB, forbidden binary types)
# Exits 0 only if every step passes.
set -euo pipefail

REPRO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-python3}"
export REPRO_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1

JOBS=(a1-labatlas-setup a2-labatlas-oracle-replay a3-labdojo-qwen3-lora b1-wignerflow-rescoring b11-gdpo-trajectory showcase-scientist-ckpt ouroboros-ocsr-steerable ylm-equivariant-v0)
declare -A RESULT
FAIL=0

echo "=== [1/3] Syntax: bash -n and Python byte-compile over repro/ ==="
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

echo "=== [2/3] Per-job CPU checks ==="
for job in "${JOBS[@]}"; do
  echo "--- $job"
  if "$PY" "$REPRO_DIR/$job/check_cpu.py"; then RESULT[$job]=PASS; else RESULT[$job]=FAIL; FAIL=1; fi
done

echo "=== [3/3] Secret, path, size and text scan ==="
if "$PY" "$REPRO_DIR/common/scan_secrets.py" --root "$REPRO_DIR"; then RESULT[scan]=PASS; else RESULT[scan]=FAIL; FAIL=1; fi

echo
echo "=== Summary ==="
for k in syntax "${JOBS[@]}" scan; do
  printf '  %-28s %s\n' "$k" "${RESULT[$k]}"
done
if [ "$FAIL" = 0 ]; then
  echo "ALL CPU CHECKS PASSED"
else
  echo "SOME CPU CHECKS FAILED"
fi
exit "$FAIL"

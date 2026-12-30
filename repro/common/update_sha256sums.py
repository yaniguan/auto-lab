#!/usr/bin/env python3
"""Regenerate <job>/SHA256SUMS for one or all job directories (run after an intentional edit).

    python3 repro/common/update_sha256sums.py            # all six jobs
    python3 repro/common/update_sha256sums.py b11-gdpo-trajectory

check_cpu.py fails when a file differs from, is missing from, or is not listed in SHA256SUMS.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import repro_lib as rl  # noqa: E402

JOBS = ["a1-labatlas-setup", "a2-labatlas-oracle-replay", "a3-labdojo-qwen3-lora",
        "b1-wignerflow-rescoring", "b11-gdpo-trajectory", "showcase-scientist-ckpt", "ouroboros-ocsr-steerable", "ylm-equivariant-v0", "twinstep-protocol-packing", "lab-ears-wlp-scibert"]


def main(argv: list[str]) -> int:
    jobs = argv or JOBS
    for job in jobs:
        d = rl.REPRO_DIR / job
        if not d.is_dir():
            print(f"unknown job directory {d}", file=sys.stderr)
            return 2
        n = rl.write_sha256sums(d)
        print(f"{job}: SHA256SUMS lists {n} files")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

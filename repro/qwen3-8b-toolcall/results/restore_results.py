#!/usr/bin/env python3
"""Fetch and verify Qwen3-8B tool-calling binary results (adapter and profiles) from GitHub Release.

Usage:
    python3 results/restore_results.py
    python3 results/restore_results.py --assets toolcall_sft_adapter.tar.gz
    python3 results/restore_results.py --local-cache DIR
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUNDLE_ROOT = HERE.parent
sys.path.insert(0, str(BUNDLE_ROOT))
from restore_data import fetch_and_extract  # noqa: E402

DEFAULT_ASSETS = (
    "toolcall_sft_adapter.tar.gz",
    "toolcall_nsys_profiles.tar.gz",
    "toolcall_torch_traces.tar.gz",
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assets", nargs="+", default=list(DEFAULT_ASSETS), help="release asset names to restore")
    ap.add_argument("--out", type=Path, default=BUNDLE_ROOT / "work" / "restored_results", help="extraction directory")
    ap.add_argument("--dest", type=Path, default=BUNDLE_ROOT / "downloads", help="archive download cache")
    ap.add_argument("--local-cache", type=Path, default=Path(os.environ["REPRO_LOCAL_CACHE"]) if os.environ.get("REPRO_LOCAL_CACHE") else None)
    args = ap.parse_args(argv)
    for asset in args.assets:
        fetch_and_extract(asset, args.out, args.dest, args.local_cache)
    return 0


if __name__ == "__main__":
    sys.exit(main())

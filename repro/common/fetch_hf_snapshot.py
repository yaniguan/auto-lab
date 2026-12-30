#!/usr/bin/env python3
"""Download a pinned Hugging Face model revision to a local directory.

Enforces exact 40-hex commit SHA pinning at runtime instead of floating on main.
Usage:
    python3 repro/common/fetch_hf_snapshot.py --repo Qwen/Qwen3-1.7B --revision <sha> --dest DIR
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--dest", required=True, type=Path)
    args = ap.parse_args()
    if len(args.revision) != 40:
        raise SystemExit(f"expected 40-hex commit sha for --revision, got {args.revision!r}")
    from huggingface_hub import snapshot_download
    args.dest.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=args.repo,
        revision=args.revision,
        local_dir=str(args.dest),
    )
    print(f"[hf] pinned {args.repo} @ {args.revision} -> {args.dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

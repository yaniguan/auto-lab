#!/usr/bin/env python3
"""Download a pinned Hugging Face model or dataset revision to a local directory.

Enforces exact 40-hex commit SHA pinning at runtime instead of floating on main.
"""
from __future__ import annotations
import argparse
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--dest", required=True, type=Path)
    ap.add_argument("--repo-type", choices=["model", "dataset"], default="model")
    ap.add_argument("--allow-patterns", nargs="*", default=None)
    args = ap.parse_args()
    if len(args.revision) != 40:
        raise SystemExit(f"expected 40-hex commit sha for --revision, got {args.revision!r}")
    from huggingface_hub import snapshot_download
    args.dest.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=args.repo,
        repo_type=args.repo_type,
        revision=args.revision,
        local_dir=str(args.dest),
        allow_patterns=args.allow_patterns,
    )
    print(f"[hf] pinned {args.repo_type} {args.repo} @ {args.revision} -> {args.dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

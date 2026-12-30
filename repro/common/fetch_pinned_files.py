#!/usr/bin/env python3
"""Fetch selected files from a pinned commit of a public git repository and verify their sha256.

Used for third-party data that must NOT be vendored into this MIT repository (non-commercial or
share-alike licenses). The manifest is a JSON file:

    {"repo_url": "https://github.com/OWNER/REPO.git",
     "commit": "<40-hex sha>",
     "license_notice": "text printed before the download",
     "files": {"path/in/repo": "<sha256>", ...}}

    python3 repro/common/fetch_pinned_files.py --manifest M.json --dest DIR [--cache DIR]

Files are written to DIR/<path/in/repo>. Exit 0 when every file matches its sha256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git(*args: str, cwd: Path) -> None:
    subprocess.run(["git", *args], cwd=str(cwd), check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--cache", default=None, help="directory for the sparse git checkout (default: DEST/.git-cache)")
    args = ap.parse_args()

    m = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    dest = Path(args.dest)
    files: dict[str, str] = m["files"]
    print(f"[pinned] {m['repo_url']} @ {m['commit']}")
    if m.get("license_notice"):
        print(f"[pinned] LICENSE NOTICE: {m['license_notice']}")

    def all_ok() -> list[str]:
        return [p for p, h in files.items() if not (dest / p).is_file() or sha256_file(dest / p) != h]

    todo = all_ok()
    if not todo:
        print(f"[pinned] all {len(files)} files already present and verified in {dest}")
        return 0
    if os.environ.get("REPRO_OFFLINE") == "1":
        print(f"[pinned] REPRO_OFFLINE=1 and {len(todo)} files are missing: {todo[:3]}", file=sys.stderr)
        return 3

    cache = Path(args.cache) if args.cache else dest / ".git-cache"
    repo_dir = cache / (m["repo_url"].rstrip("/").split("/")[-1].removesuffix(".git") + "-" + m["commit"][:12])
    if not (repo_dir / ".git").is_dir():
        repo_dir.mkdir(parents=True, exist_ok=True)
        git("init", "--quiet", cwd=repo_dir)
        git("remote", "add", "origin", m["repo_url"], cwd=repo_dir)
    # Fetching a single commit by sha works on GitHub; fall back to a full fetch otherwise.
    try:
        git("fetch", "--quiet", "--depth", "1", "origin", m["commit"], cwd=repo_dir)
    except subprocess.CalledProcessError:
        git("fetch", "--quiet", "origin", cwd=repo_dir)
    git("checkout", "--quiet", m["commit"], "--", *sorted(files), cwd=repo_dir)

    bad = []
    for rel, digest in sorted(files.items()):
        src = repo_dir / rel
        got = sha256_file(src)
        if got != digest:
            bad.append(f"{rel}: got {got}, expected {digest}")
            continue
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest / rel)
    if bad:
        print("[pinned] ERROR: sha256 mismatch:\n  " + "\n  ".join(bad), file=sys.stderr)
        return 4
    print(f"[pinned] fetched and verified {len(files)} files into {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Fetch and verify the Qwen3-8B tool-calling datasets from GitHub Release and verify code hashes.

Usage:
    python3 restore_data.py                     # download & extract data/showcase/ into code/, verify code hashes
    python3 restore_data.py --local-cache DIR   # use a local copy of release assets (offline friendly)
    python3 restore_data.py --verify-only       # verify committed code/ hashes without downloading data

Environment:
    REPRO_RELEASE_BASE_URL   override the download base URL (mirror); asset filename is appended
    REPRO_LOCAL_CACHE        optional local directory holding pre-downloaded release assets
    REPRO_OFFLINE=1          never touch the network (only --dest or --local-cache copies are used)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE / "code"
MANIFEST = HERE / "release_assets.json"
DATASET_ASSET = "toolcall_showcase_data_v1.tar.gz"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def asset_url(manifest: dict, asset: str) -> str:
    base = os.environ.get("REPRO_RELEASE_BASE_URL")
    if base:
        return base.rstrip("/") + "/" + asset
    return manifest["url_template"].format(asset=asset)


def download(url: str, target: Path, expected_bytes: int | None, retries: int = 4) -> None:
    part = target.with_name(target.name + ".part")
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "repro-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, part.open("wb") as out:
                total = int(resp.headers.get("Content-Length") or expected_bytes or 0)
                done, t0, last = 0, time.time(), 0.0
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
                    done += len(chunk)
                    now = time.time()
                    if now - last > 5:
                        pct = f"{100.0 * done / total:5.1f}%" if total else "?"
                        rate = done / max(now - t0, 1e-6) / 1e6
                        print(f"  {target.name}: {done / 1e6:8.1f} MB {pct} {rate:6.1f} MB/s", flush=True)
                        last = now
            part.replace(target)
            return
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            last_error = exc
            print(f"  download attempt {attempt}/{retries} failed: {exc}", file=sys.stderr)
            time.sleep(min(30, 2 ** attempt))
    part.unlink(missing_ok=True)
    raise RuntimeError(f"could not download {url}: {last_error}")


def verify_members(dest: Path, members_expected: dict[str, str]) -> list[str]:
    bad: list[str] = []
    for rel, digest in sorted(members_expected.items()):
        p = dest / rel
        if not p.is_file():
            bad.append(f"missing {rel}")
        elif sha256(p) != digest:
            bad.append(f"sha256 mismatch {rel}")
    return bad


def safe_extract(archive: Path, dest: Path, members_expected: dict[str, str]) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:*") as tar:
        names = []
        for m in tar.getmembers():
            name = m.name
            if name.startswith("/") or ".." in Path(name).parts:
                raise ValueError(f"unsafe member path {name!r}")
            if not (m.isfile() or m.isdir()):
                raise ValueError(f"unexpected member type for {name!r}")
            if m.isfile():
                names.append(name)
        unexpected = sorted(set(names) - set(members_expected))
        if unexpected:
            raise ValueError(f"archive members not in the manifest: {unexpected[:5]}")
        if sys.version_info >= (3, 12):
            tar.extractall(dest, filter="data")
        else:
            tar.extractall(dest)


def fetch_and_extract(asset_name: str, dest: Path, downloads_dir: Path, local_cache: Path | None) -> None:
    manifest = load_manifest()
    info = manifest["assets"][asset_name]
    members = info.get("members", {})
    if members and not verify_members(dest, members):
        print(f"[fetch] {dest} already holds all {len(members)} verified members of {asset_name}")
        return
    downloads_dir.mkdir(parents=True, exist_ok=True)
    target = downloads_dir / asset_name
    if target.is_file() and sha256(target) == info["sha256"]:
        print(f"[fetch] {target} already present and verified")
    else:
        cached = (local_cache / asset_name) if local_cache else None
        if cached is not None and cached.is_file():
            print(f"[fetch] copying {cached} -> {target}")
            shutil.copyfile(cached, target)
        elif os.environ.get("REPRO_OFFLINE") == "1":
            raise SystemExit(f"REPRO_OFFLINE=1 and {asset_name} is not in {downloads_dir} or {local_cache}")
        else:
            url = asset_url(manifest, asset_name)
            print(f"[fetch] downloading {url}")
            download(url, target, info.get("bytes"))
        got = sha256(target)
        if got != info["sha256"]:
            target.rename(target.with_name(target.name + ".bad"))
            raise SystemExit(f"sha256 mismatch for {target}: got {got}, expected {info['sha256']}")
        print(f"[fetch] verified sha256 {got}")
    safe_extract(target, dest, members)
    bad = verify_members(dest, members)
    if bad:
        raise SystemExit(f"member verification failed for {asset_name}: {bad[:5]}")
    print(f"[fetch] extracted and verified {len(members)} members into {dest}")


def verify_code_tree() -> None:
    listing = CODE_ROOT / "docs/showcase/toolcall_files.sha256"
    bad = []
    checked = 0
    for line in listing.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split("  ", 1)
        path = CODE_ROOT / name
        checked += 1
        if not path.is_file() or sha256(path) != digest:
            bad.append(name)
    if bad:
        print("mismatched or missing files:")
        for name in bad:
            print(" ", name)
        raise SystemExit(1)
    print(f"verified {checked} files")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", type=Path, default=HERE / "downloads", help="directory for downloaded archives")
    ap.add_argument("--local-cache", type=Path, default=Path(os.environ["REPRO_LOCAL_CACHE"]) if os.environ.get("REPRO_LOCAL_CACHE") else None)
    ap.add_argument("--verify-only", action="store_true", help="only verify committed code/ hashes")
    args = ap.parse_args(argv)
    if not args.verify_only:
        fetch_and_extract(DATASET_ASSET, CODE_ROOT, args.dest, args.local_cache)
    verify_code_tree()
    return 0


if __name__ == "__main__":
    sys.exit(main())

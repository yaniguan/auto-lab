#!/usr/bin/env python3
"""Download (or copy from a local cache) a repro-gpu-v1 GitHub Release asset and verify its sha256.

    python3 repro/common/fetch_release_asset.py --list
    python3 repro/common/fetch_release_asset.py b11_checkpoints.tar.gz --dest DIR
    python3 repro/common/fetch_release_asset.py b11_checkpoints.tar.gz --dest DIR --extract DIR/unpacked
    python3 repro/common/fetch_release_asset.py showcase_data_v1.tgz --local-cache /path/with/assets --dest DIR

Asset names, URLs, sizes and sha256 values (archive and every member) come from release_assets.json
next to this script. The archive sha256 is always verified; with --extract every member is verified too.
Exit codes: 0 ok, 2 bad arguments, 3 download failed, 4 checksum mismatch, 5 unsafe or unexpected archive.

Environment:
  REPRO_RELEASE_BASE_URL   override the download base URL (for a mirror); the asset name is appended
  REPRO_OFFLINE=1          never touch the network (only --dest or --local-cache copies are used)
(run.sh passes --local-cache "$REPRO_LOCAL_CACHE" when that variable is set; see common/lib.sh, fetch_release.)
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
MANIFEST = HERE / "release_assets.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_manifest() -> dict:
    with open(MANIFEST, encoding="utf-8") as fh:
        return json.load(fh)


def asset_url(manifest: dict, asset: str) -> str:
    base = os.environ.get("REPRO_RELEASE_BASE_URL")
    if base:
        return base.rstrip("/") + "/" + asset
    return manifest["url_template"].format(asset=asset)


def download(url: str, target: Path, expected_bytes: int | None, retries: int = 4) -> None:
    part = target.with_name(target.name + ".part")
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "repro-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(part, "wb") as out:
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
            tar.extractall(dest)  # members were validated above


def verify_members(dest: Path, members_expected: dict[str, str]) -> list[str]:
    bad = []
    for rel, digest in sorted(members_expected.items()):
        p = dest / rel
        if not p.is_file():
            bad.append(f"missing {rel}")
        elif sha256_file(p) != digest:
            bad.append(f"sha256 mismatch {rel}")
    return bad


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("asset", nargs="?", help="asset file name, e.g. b11_checkpoints.tar.gz")
    ap.add_argument("--dest", default="downloads", help="directory for the downloaded archive (default: ./downloads)")
    ap.add_argument("--local-cache", help="directory that may already hold the asset (offline testing or a mirror)")
    ap.add_argument("--extract", help="extract into this directory and verify every member's sha256")
    ap.add_argument("--list", action="store_true", help="print the known assets and exit")
    ap.add_argument("--print-url", action="store_true", help="print the download URL and exit")
    args = ap.parse_args(argv)

    manifest = load_manifest()
    assets = manifest["assets"]
    if args.list:
        for name, info in assets.items():
            print(f"{name}\t{info['bytes']} bytes\tsha256={info['sha256']}\tjob={info['job']}")
            print(f"\t{asset_url(manifest, name)}")
        return 0
    if not args.asset or args.asset not in assets:
        print(f"unknown asset {args.asset!r}; known: {', '.join(assets)}", file=sys.stderr)
        return 2
    info = assets[args.asset]
    if args.print_url:
        print(asset_url(manifest, args.asset))
        return 0

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / args.asset

    if target.is_file() and sha256_file(target) == info["sha256"]:
        print(f"[fetch] {target} already present and verified")
    else:
        cached = Path(args.local_cache) / args.asset if args.local_cache else None
        if cached is not None and cached.is_file():
            print(f"[fetch] copying {cached} -> {target}")
            shutil.copyfile(cached, target)
        elif os.environ.get("REPRO_OFFLINE") == "1":
            print(f"[fetch] REPRO_OFFLINE=1 and {args.asset} is not in --dest or --local-cache", file=sys.stderr)
            return 3
        else:
            url = asset_url(manifest, args.asset)
            print(f"[fetch] downloading {url}")
            try:
                download(url, target, info.get("bytes"))
            except RuntimeError as exc:
                print(f"[fetch] ERROR: {exc}", file=sys.stderr)
                print("[fetch] If the release cannot be reached, place the asset in a directory and pass "
                      "--local-cache DIR (run.sh: set REPRO_LOCAL_CACHE=DIR); see repro/README.md, "
                      "'Release Assets and Download Settings'.", file=sys.stderr)
                return 3
        got = sha256_file(target)
        if got != info["sha256"]:
            print(f"[fetch] ERROR: sha256 mismatch for {target}: got {got}, expected {info['sha256']}", file=sys.stderr)
            target.rename(target.with_name(target.name + ".bad"))
            return 4
        print(f"[fetch] verified sha256 {got}")

    if args.extract:
        out = Path(args.extract)
        members = info.get("members", {})
        if members and not verify_members(out, members):
            print(f"[fetch] {out} already holds all {len(members)} verified members")
            return 0
        try:
            safe_extract(target, out, members)
        except (ValueError, tarfile.TarError) as exc:
            print(f"[fetch] ERROR: refusing to extract {target}: {exc}", file=sys.stderr)
            return 5
        bad = verify_members(out, members)
        if bad:
            print(f"[fetch] ERROR: member verification failed: {bad[:5]}", file=sys.stderr)
            return 4
        print(f"[fetch] extracted and verified {len(members)} members into {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

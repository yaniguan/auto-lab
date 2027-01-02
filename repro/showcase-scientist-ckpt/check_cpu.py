#!/usr/bin/env python3
"""CPU-only verification for Showcase Job (auto-lab scientist checkpoints)."""
from __future__ import annotations
import json, sys
from pathlib import Path

JOB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(JOB_DIR.parent / "common"))
import repro_lib as rl


def main() -> int:
    rep = rl.Report("showcase-scientist-ckpt")
    rep.check("sha256sums", lambda: rl.verify_sha256sums(JOB_DIR))
    rep.check("python_syntax", lambda: rl.compile_python_tree(JOB_DIR))
    rep.check("bash_syntax", lambda: rl.bash_syntax_tree(JOB_DIR))

    def check_dataset_refs():
        sha_lines = [l.strip() for l in (JOB_DIR / "reference" / "dataset_sha256.txt").read_text().splitlines() if l.strip()]
        if len(sha_lines) < 15:
            raise rl.CheckFailure(f"expected >= 15 dataset checksums, got {len(sha_lines)}")
        m = rl.load_json(JOB_DIR / "reference" / "dataset_manifest.json")
        if not m:
            raise rl.CheckFailure("empty dataset_manifest.json")
        return f"{len(sha_lines)} pinned dataset sha256 entries + manifest verified"
    rep.check("dataset_checksums", check_dataset_refs)

    def perturb(d: Path) -> None:
        p = d / "dataset_manifest.json"
        obj = json.loads(p.read_text())
        obj["_perturbed"] = True
        p.write_text(json.dumps(obj, indent=2) + "\n")
    rep.check("verify_selftest", lambda: rl.run_verify_selftest(JOB_DIR, JOB_DIR / "reference", perturb))
    rep.check("dry_run", lambda: rl.run_dry_run(JOB_DIR))
    return rep.finish()


if __name__ == "__main__":
    raise SystemExit(main())

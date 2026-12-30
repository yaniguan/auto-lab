#!/usr/bin/env python3
"""CPU-only verification for Job B11 (Interleaved varlen Operator SFT -> GDPO)."""
from __future__ import annotations
import json, sys
from pathlib import Path

JOB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(JOB_DIR.parent / "common"))
import repro_lib as rl


def main() -> int:
    rep = rl.Report("b11-gdpo-trajectory")
    rep.check("sha256sums", lambda: rl.verify_sha256sums(JOB_DIR))
    rep.check("python_syntax", lambda: rl.compile_python_tree(JOB_DIR))
    rep.check("bash_syntax", lambda: rl.bash_syntax_tree(JOB_DIR))

    def check_ref():
        s = rl.load_json(JOB_DIR / "reference" / "summary.json")
        re = rl.load_json(JOB_DIR / "reference" / "reeval_summary.json")
        if s["corpus_stats"]["split_guard_signature"] != "76d3b5342d5b2436":
            raise rl.CheckFailure("unexpected split_guard_signature")
        if re["eval_max_new_tokens"] != 1792 or not re.get("complete"):
            raise rl.CheckFailure("reeval_summary.json incomplete or wrong token budget")
        dm = rl.load_json(JOB_DIR / "configs" / "data_manifest.json")
        if len(dm.get("files", {})) < 2:
            raise rl.CheckFailure("data_manifest.json missing pinned files")
        return f"split_guard=76d3b5342d5b2436, 1792-token reeval complete, {len(dm['files'])} pinned data files"
    rep.check("reference_metrics", check_ref)

    def perturb(d: Path) -> None:
        p = d / "summary.json"
        obj = json.loads(p.read_text())
        obj["corpus_stats"]["split_guard_signature"] = "0000000000000000"
        p.write_text(json.dumps(obj, indent=2) + "\n")
    rep.check("verify_selftest", lambda: rl.run_verify_selftest(JOB_DIR, JOB_DIR / "reference", perturb))
    rep.check("dry_run", lambda: rl.run_dry_run(JOB_DIR))
    return rep.finish()


if __name__ == "__main__":
    raise SystemExit(main())

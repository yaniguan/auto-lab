#!/usr/bin/env python3
"""CPU-only verification for Job A1 (LabAtlas setup + task 003 oracle replay)."""
from __future__ import annotations
import json, sys
from pathlib import Path

JOB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(JOB_DIR.parent / "common"))
import repro_lib as rl


def main() -> int:
    rep = rl.Report("a1-labatlas-setup")
    rep.check("sha256sums", lambda: rl.verify_sha256sums(JOB_DIR))
    rep.check("python_syntax", lambda: rl.compile_python_tree(JOB_DIR))
    rep.check("bash_syntax", lambda: rl.bash_syntax_tree(JOB_DIR))
    def check_ref():
        s = rl.load_json(JOB_DIR / "reference" / "a1_summary.json")
        if s["task_id"] != "003" or s["reward"] != 1.0 or s["status"] != "passed":
            raise rl.CheckFailure(f"unexpected reference summary: {s}")
        return f"task=003 reward={s['reward']} wall={s['wall_human']}"
    rep.check("reference_metrics", check_ref)
    def perturb(d: Path) -> None:
        p = d / "a1_summary.json"
        obj = json.loads(p.read_text())
        obj["reward"] = 0.0
        p.write_text(json.dumps(obj, indent=2) + "\n")
    rep.check("verify_selftest", lambda: rl.run_verify_selftest(JOB_DIR, JOB_DIR / "reference", perturb))
    rep.check("dry_run", lambda: rl.run_dry_run(JOB_DIR))
    return rep.finish()


if __name__ == "__main__":
    raise SystemExit(main())

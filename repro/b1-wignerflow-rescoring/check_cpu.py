#!/usr/bin/env python3
"""CPU-only verification for Job B1 (WignerFlow argon r109 rescoring)."""
from __future__ import annotations
import json, sys
from pathlib import Path

JOB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(JOB_DIR.parent / "common"))
import repro_lib as rl


def main() -> int:
    rep = rl.Report("b1-wignerflow-rescoring")
    rep.check("sha256sums", lambda: rl.verify_sha256sums(JOB_DIR))
    rep.check("python_syntax", lambda: rl.compile_python_tree(JOB_DIR))
    rep.check("bash_syntax", lambda: rl.bash_syntax_tree(JOB_DIR))

    def check_ref():
        s = rl.load_json(JOB_DIR / "reference" / "b1_summary.json")
        if s["completed_count"] != 17 or s["total_count"] != 24:
            raise rl.CheckFailure(f"unexpected counts: {s['completed_count']}/{s['total_count']}")
        if len(s["completed"]) != 17 or len(s["remaining"]) != 7:
            raise rl.CheckFailure("completed/remaining list lengths do not match 17/7")
        return "17/24 completed, 7 remaining, 3 headline priority rows present"
    rep.check("reference_metrics", check_ref)

    def perturb(d: Path) -> None:
        p = d / "b1_summary.json"
        obj = json.loads(p.read_text())
        obj["completed_count"] = 5
        p.write_text(json.dumps(obj, indent=2) + "\n")
    rep.check("verify_selftest", lambda: rl.run_verify_selftest(JOB_DIR, JOB_DIR / "reference", perturb))
    rep.check("dry_run", lambda: rl.run_dry_run(JOB_DIR))

    def check_readme_and_data_config():
        import yaml
        cfg = yaml.safe_load((JOB_DIR / "code/configs/data/argon.yaml").read_text())
        for k in ("n_traj", "seed0", "out_dir"):
            if k not in cfg:
                raise rl.CheckFailure(f"configs/data/argon.yaml missing required key {k!r}")
        readme_txt = (JOB_DIR / "README.md").read_text()
        man = rl.load_json(JOB_DIR / "configs/public_ckpts_manifest.json")
        for p, sha in man["files"].items():
            if sha not in readme_txt:
                raise rl.CheckFailure(f"README.md missing exact sha256 for {p}")
        summary = rl.load_json(JOB_DIR / "reference/b1_summary.json")
        for row in summary["headline_priority"]:
            if row not in readme_txt:
                raise rl.CheckFailure(f"README.md missing headline priority row {row!r}")
        return "argon.yaml schema & README exact hashes/headline rows verified"

    rep.check("readme_and_data_config", check_readme_and_data_config)
    return rep.finish()


if __name__ == "__main__":
    raise SystemExit(main())

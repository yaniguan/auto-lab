#!/usr/bin/env python3
"""CPU-only verification for Ouroboros-OCSR steerable CNN bundle."""
from __future__ import annotations
import json, sys
from pathlib import Path

JOB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(JOB_DIR.parent / "common"))
import repro_lib as rl


def main() -> int:
    rep = rl.Report("ouroboros-ocsr-steerable")
    rep.check("sha256sums", lambda: rl.verify_sha256sums(JOB_DIR))
    rep.check("python_syntax", lambda: rl.compile_python_tree(JOB_DIR))
    rep.check("bash_syntax", lambda: rl.bash_syntax_tree(JOB_DIR))

    def check_ref():
        w = rl.load_json(JOB_DIR / "configs" / "weights.json")
        pm = w.get("presets", {}).get("param-matched", {})
        if pm.get("version") != "v0.2.0-mit" or pm.get("license") != "MIT":
            raise rl.CheckFailure("param-matched preset missing MIT v0.2.0-mit metadata")
        s = rl.load_json(JOB_DIR / "reference" / "param_matched_summary.json")
        arms = s.get("arms", {})
        for arm in ("A", "B", "C", "Cplus"):
            if arm not in arms:
                raise rl.CheckFailure(f"missing arm {arm} in param_matched_summary.json")
        return f"MIT v0.2.0-mit preset ({len(pm.get('files', []))} files) + param_matched_summary.json verified"
    rep.check("reference_metrics", check_ref)

    def perturb(d: Path) -> None:
        p = d / "param_matched_summary.json"
        obj = json.loads(p.read_text())
        sw = obj["arms"]["C"]["sweep_24_angles"]
        key = "all_24_mean_exact" if "all_24_mean_exact" in sw else "upright_0_exact"
        sw[key]["mean"] = 0.01
        p.write_text(json.dumps(obj, indent=2) + "\n")
    rep.check("verify_selftest", lambda: rl.run_verify_selftest(JOB_DIR, JOB_DIR / "reference", perturb))
    rep.check("dry_run", lambda: rl.run_dry_run(JOB_DIR))
    return rep.finish()


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""CPU-only verification for Job A2 (LabAtlas 44-task oracle replay)."""
from __future__ import annotations
import json, sys
from pathlib import Path

JOB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(JOB_DIR.parent / "common"))
import repro_lib as rl


def main() -> int:
    rep = rl.Report("a2-labatlas-oracle-replay")
    rep.check("sha256sums", lambda: rl.verify_sha256sums(JOB_DIR))
    rep.check("python_syntax", lambda: rl.compile_python_tree(JOB_DIR))
    rep.check("bash_syntax", lambda: rl.bash_syntax_tree(JOB_DIR))
    def check_ref():
        s = rl.load_json(JOB_DIR / "reference" / "a2_summary.json")
        if s["tasks_planned"] != 44 or s["tasks_scored"] != 44:
            raise rl.CheckFailure(f"expected 44/44 scored, got {s['tasks_scored']}/{s['tasks_planned']}")
        if s["reward_1_count"] != 36 or abs(s["mean_reward_scored"] - 0.9113) > 1e-4:
            raise rl.CheckFailure(f"unexpected reference headline: {s}")
        pt_path = JOB_DIR / "reference" / "per_task_rewards.json"
        if pt_path.is_file():
            pt = rl.load_json(pt_path)
            if len(pt) != 44:
                raise rl.CheckFailure(f"expected 44 per-task rewards, got {len(pt)}")
            mean_recomp = sum(pt.values()) / len(pt)
            if abs(mean_recomp - s["mean_reward_scored"]) > 0.001:
                raise rl.CheckFailure(f"recomputed mean {mean_recomp:.4f} != {s['mean_reward_scored']}")
        return f"44/44 scored, 36 at 1.0, mean={s['mean_reward_scored']}"
    rep.check("reference_metrics", check_ref)
    def check_sitecustomize():
        import importlib.util
        spec = importlib.util.spec_from_file_location("a2_sitecustomize", JOB_DIR / "code" / "sitecustomize.py")
        sc = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sc)
        if not callable(getattr(sc, "_annotate", None)):
            raise rl.CheckFailure("_annotate is not defined/callable in sitecustomize.py")
        sc._annotate(None)
        return "sitecustomize._annotate defined and safe"
    rep.check("sitecustomize_fix", check_sitecustomize)
    def perturb(d: Path) -> None:
        p = d / "a2_summary.json"
        obj = json.loads(p.read_text())
        obj["mean_reward_scored"] = 0.5
        p.write_text(json.dumps(obj, indent=2) + "\n")
    rep.check("verify_selftest", lambda: rl.run_verify_selftest(JOB_DIR, JOB_DIR / "reference", perturb))
    rep.check("dry_run", lambda: rl.run_dry_run(JOB_DIR))
    return rep.finish()


if __name__ == "__main__":
    raise SystemExit(main())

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
        key = "mean_24_angles_exact" if "mean_24_angles_exact" in sw else "upright_0_exact"
        sw[key]["mean"] = 0.01
        p.write_text(json.dumps(obj, indent=2) + "\n")
    rep.check("verify_selftest", lambda: rl.run_verify_selftest(JOB_DIR, JOB_DIR / "reference", perturb))
    rep.check("dry_run", lambda: rl.run_dry_run(JOB_DIR))

    def check_eval_aggregation_pipeline():
        import json, subprocess, tempfile
        ref = rl.load_json(JOB_DIR / "reference/param_matched_summary.json")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs = root / "runs"
            arm_map = {"A": "A", "B": "B", "C-pure": "C", "Cplus-pure": "Cplus"}
            for run_name, ref_key in arm_map.items():
                sw = ref["arms"][ref_key]["sweep_24_angles"]
                u0 = float(sw["upright_0_exact"]["mean"])
                m24 = float(sw.get("mean_24_angles_exact", sw["upright_0_exact"])["mean"])
                other = (24.0 * m24 - u0) / 23.0
                entries = [{"set": "rendered_test:sweep", "kind": "synthetic", "angle": float(a), "exact": u0 if a == 0 else other} for a in range(0, 360, 15)]
                ep = runs / run_name / "eval"
                ep.mkdir(parents=True, exist_ok=True)
                (ep / "summary.json").write_text(json.dumps({"entries": entries}))
            out_dir = root / "out"
            out_dir.mkdir()
            helper = JOB_DIR / "code/scripts/prepare_and_aggregate_eval.py"
            r1 = subprocess.run([sys.executable, str(helper), "aggregate", "--runs-root", str(runs), "--out", str(out_dir / "param_matched_summary.json")], capture_output=True, text=True)
            if r1.returncode != 0:
                raise rl.CheckFailure(f"aggregate failed: {r1.stdout} {r1.stderr}")
            r2 = subprocess.run([sys.executable, str(JOB_DIR / "verify.py"), "--run-dir", str(out_dir)], capture_output=True, text=True)
            if r2.returncode != 0:
                raise rl.CheckFailure(f"verify.py rejected aggregated summary: {r2.stdout} {r2.stderr}")
        return "prepare_and_aggregate_eval.py aggregate -> verify.py passed on 24-angle mock summaries"

    rep.check("eval_aggregation_pipeline", check_eval_aggregation_pipeline)
    return rep.finish()


if __name__ == "__main__":
    raise SystemExit(main())

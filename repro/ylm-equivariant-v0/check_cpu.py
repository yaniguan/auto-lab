#!/usr/bin/env python3
"""CPU-only verification for YLM v0 equivariant dipole/force bundle."""
from __future__ import annotations
import json, sys
from pathlib import Path

JOB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(JOB_DIR.parent / "common"))
import repro_lib as rl


def main() -> int:
    rep = rl.Report("ylm-equivariant-v0")
    rep.check("sha256sums", lambda: rl.verify_sha256sums(JOB_DIR))
    rep.check("python_syntax", lambda: rl.compile_python_tree(JOB_DIR))
    rep.check("bash_syntax", lambda: rl.bash_syntax_tree(JOB_DIR))

    def check_ref():
        r = rl.load_json(JOB_DIR / "reference" / "results.json")
        m = r["ylm_matscibert_s0"]["test"]
        if abs(m["dipole"]["mae"] - 0.0856) > 0.001 or abs(m["force"]["atom_acc"] - 0.9416) > 0.001:
            raise rl.CheckFailure(f"unexpected reference metrics: {m}")
        ck = rl.load_json(JOB_DIR / "configs" / "v0_ckpts_manifest.json")
        if len(ck.get("files", {})) != 3:
            raise rl.CheckFailure("expected 3 pinned v0 checkpoints")
        return f"matscibert dipole_mae={m['dipole']['mae']:.4f}, force_atom_acc={m['force']['atom_acc']:.4f}, 3 pinned ckpts"
    rep.check("reference_metrics", check_ref)

    def perturb(d: Path) -> None:
        p = d / "results.json"
        obj = json.loads(p.read_text())
        obj["ylm_matscibert_s0"]["test"]["dipole"]["mae"] = 9.99
        p.write_text(json.dumps(obj, indent=2) + "\n")
    rep.check("verify_selftest", lambda: rl.run_verify_selftest(JOB_DIR, JOB_DIR / "reference", perturb))
    rep.check("dry_run", lambda: rl.run_dry_run(JOB_DIR))

    def check_aggregation_matches_verify():
        """Run the exact aggregation command that run.sh prints (eval and --train modes) on files shaped like the
        outputs of scripts/09_eval_checkpoint.py --out and scripts/04_train.py (runs/<name>/results.json), then
        require verify.py to accept the result. The command is taken from run.sh --dry-run, not re-typed."""
        import shlex, subprocess, tempfile
        ref = rl.load_json(JOB_DIR / "reference" / "results.json")
        names = ["ylm_matscibert_s0", "ylm_minilm_s0", "baseline_taskid_s0"]
        checked = []
        for mode in ([], ["--train"]):
            with tempfile.TemporaryDirectory() as td:
                work, out = Path(td) / "work", Path(td) / "out"
                r = subprocess.run(["bash", str(JOB_DIR / "run.sh"), "--dry-run", "--work", str(work), "--out", str(out)]
                                   + mode, capture_output=True, text=True, timeout=120)
                if r.returncode:
                    raise rl.CheckFailure(f"run.sh --dry-run {mode} failed: {r.stderr[-300:]}")
                agg = [shlex.split(ln[len("  [dry-run] "):]) for ln in r.stdout.splitlines()
                       if ln.startswith("  [dry-run] python3 -c ") and "results.json" in ln]
                if len(agg) != 1:
                    raise rl.CheckFailure(f"expected one aggregation command in run.sh {mode}, found {len(agg)}")
                for n in names:
                    if mode:  # 04_train.py writes {"args", "scale", "test", "test_heldout", "provenance"}
                        d = out / "train" / n
                        d.mkdir(parents=True)
                        (d / "results.json").write_text(json.dumps({"args": {"name": n}, "scale": [1.0, 1.0],
                                                                    "test": ref[n]["test"],
                                                                    "test_heldout": ref[n]["test_heldout"],
                                                                    "provenance": {}}))
                    else:  # 09_eval_checkpoint.py --out writes {"checkpoint", ..., "splits": {split: metrics}}
                        out.mkdir(parents=True, exist_ok=True)
                        (out / f"eval_{n}.json").write_text(json.dumps({"checkpoint": f"checkpoints/v0/{n}.pt",
                                                                        "text": n.split("_")[1], "splits": ref[n]}))
                r = subprocess.run(agg[0], capture_output=True, text=True)
                if r.returncode:
                    raise rl.CheckFailure(f"aggregation command failed: {r.stderr[-300:]}")
                got = rl.load_json(out / "results.json")
                if got != {n: {"test": ref[n]["test"], "test_heldout": ref[n]["test_heldout"]} for n in names}:
                    raise rl.CheckFailure(f"aggregated results.json ({mode}) differs from the per-checkpoint inputs")
                r = subprocess.run([sys.executable, str(JOB_DIR / "verify.py"), "--run-dir", str(out)],
                                   capture_output=True, text=True)
                if r.returncode:
                    raise rl.CheckFailure(f"verify.py rejected the aggregated results.json ({mode}): {r.stdout[-300:]}")
                checked.append("--train" if mode else "eval")
        return f"run.sh aggregation ({', '.join(checked)} modes) -> results.json accepted by verify.py"

    rep.check("aggregation_matches_verify", check_aggregation_matches_verify)
    return rep.finish()


if __name__ == "__main__":
    raise SystemExit(main())

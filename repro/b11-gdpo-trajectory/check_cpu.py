#!/usr/bin/env python3
"""CPU-only verification for Job B11 (Interleaved varlen Operator SFT -> GDPO)."""
from __future__ import annotations
import json, shutil, subprocess, sys, tempfile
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

    def check_pr107_patch():
        patch_file = JOB_DIR / "patches" / "pr107_sft_eval_budget.patch"
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "src"
            shutil.copytree(JOB_DIR / "code", dst)
            r = subprocess.run(["patch", "-d", str(dst), "-p1", "-i", str(patch_file)], capture_output=True, text=True)
            if r.returncode != 0:
                raise rl.CheckFailure(f"PR #107 patch failed: {r.stderr or r.stdout}")
            target = dst / "scripts" / "posttrain" / "run_interleaved_varlen_operator_gpu.py"
            if not target.is_file():
                raise rl.CheckFailure("patched entry script missing")
        return "PR #107 patch applies cleanly to run_interleaved_varlen_operator_gpu.py"
    rep.check("pr107_patch_apply", check_pr107_patch)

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

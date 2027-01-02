#!/usr/bin/env python3
"""CPU-only verification for Job A3 (LabDojo Qwen3-1.7B LoRA SFT -> GRPO)."""
from __future__ import annotations
import json, sys
from pathlib import Path

JOB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(JOB_DIR.parent / "common"))
import repro_lib as rl


def main() -> int:
    rep = rl.Report("a3-labdojo-qwen3-lora")
    rep.check("sha256sums", lambda: rl.verify_sha256sums(JOB_DIR))
    rep.check("python_syntax", lambda: rl.compile_python_tree(JOB_DIR))
    rep.check("bash_syntax", lambda: rl.bash_syntax_tree(JOB_DIR))

    def check_ref():
        s = rl.load_json(JOB_DIR / "reference" / "summary.json")
        sft_p = sum(int(r["evaluation"]["heldout_after_sft"]["strict_pass"]) for r in s["per_seed"])
        sft_n = sum(int(r["evaluation"]["heldout_after_sft"]["episodes"]) for r in s["per_seed"])
        grpo_p = sum(int(r["evaluation"]["heldout_after_grpo"]["strict_pass"]) for r in s["per_seed"])
        grpo_n = sum(int(r["evaluation"]["heldout_after_grpo"]["episodes"]) for r in s["per_seed"])
        if (sft_p, sft_n) != (14, 30) or (grpo_p, grpo_n) != (14, 30):
            raise rl.CheckFailure(f"unexpected reference totals: sft={sft_p}/{sft_n} grpo={grpo_p}/{grpo_n}")
        return f"after_sft={sft_p}/{sft_n}, after_grpo={grpo_p}/{grpo_n} across 3 seeds"
    rep.check("reference_metrics", check_ref)

    def perturb(d: Path) -> None:
        p = d / "summary.json"
        obj = json.loads(p.read_text())
        for r in obj["per_seed"]:
            r["evaluation"]["heldout_after_grpo"]["strict_pass"] = 0
        p.write_text(json.dumps(obj, indent=2) + "\n")
    rep.check("verify_selftest", lambda: rl.run_verify_selftest(JOB_DIR, JOB_DIR / "reference", perturb))
    rep.check("dry_run", lambda: rl.run_dry_run(JOB_DIR))
    return rep.finish()


if __name__ == "__main__":
    raise SystemExit(main())

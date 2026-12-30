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
    return rep.finish()


if __name__ == "__main__":
    raise SystemExit(main())

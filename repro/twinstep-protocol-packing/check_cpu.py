#!/usr/bin/env python3
"""CPU-only verification for twinstep-protocol-packing."""
from __future__ import annotations
import subprocess, sys, tempfile
from pathlib import Path

JOB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(JOB_DIR.parent / "common"))
import repro_lib as rl


def main() -> int:
    rep = rl.Report("twinstep-protocol-packing")
    rep.check("sha256sums", lambda: rl.verify_sha256sums(JOB_DIR))
    rep.check("python_syntax", lambda: rl.compile_python_tree(JOB_DIR))
    rep.check("bash_syntax", lambda: rl.bash_syntax_tree(JOB_DIR))

    def check_ref():
        d = rl.load_json(JOB_DIR / "reference" / "protocol_packing_vs_padding_gpu.json")
        sm = d["suites"]["structured_multistage"]["iso_epoch"]["summary"]
        for arm in ["naive_global_pad", "protocol_pack_tok_norm", "protocol_pack_protocol_norm"]:
            assert arm in sm and sm[arm]["n_seeds"] == 3
        return f"structured_multistage protocol_pack_tok_norm macro_f1={sm['protocol_pack_tok_norm']['macro_f1_7way_mean']:.4f}"

    rep.check("reference_metrics", check_ref)

    def check_verify_selftest():
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "protocol_packing_vs_padding_gpu.json").write_text(
                (JOB_DIR / "reference" / "protocol_packing_vs_padding_gpu.json").read_text()
            )
            r = subprocess.run([sys.executable, str(JOB_DIR / "verify.py"), "--run-dir", str(p)], capture_output=True, text=True)
            if r.returncode != 0:
                raise rl.CheckFailure(f"verify.py rejected reference: {r.stdout} {r.stderr}")
        return "verify.py accepts reference"

    rep.check("verify_selftest", check_verify_selftest)
    rep.check("dry_run", lambda: rl.run_dry_run(JOB_DIR))

    def check_cli_and_import():
        import os
        env = dict(os.environ, PYTHONPATH=str(JOB_DIR / "code/src"))
        r1 = subprocess.run([sys.executable, str(JOB_DIR / "code/scripts/fetch_open_protocols.py"), "--help"], capture_output=True, text=True, env=env)
        if r1.returncode != 0 or "--data-dir" not in r1.stdout:
            raise rl.CheckFailure(f"fetch_open_protocols.py --help missing --data-dir: {r1.stderr}")
        r2 = subprocess.run([sys.executable, str(JOB_DIR / "code/benchmarks/run_protocol_packing_vs_padding.py"), "--help"], capture_output=True, text=True, env=env)
        if r2.returncode != 0 or "--open-data-dir" not in r2.stdout:
            raise rl.CheckFailure(f"run_protocol_packing_vs_padding.py --help failed: {r2.stderr}")
        return "fetch_open_protocols --data-dir & run_protocol_packing_vs_padding --help verified"

    rep.check("cli_and_import", check_cli_and_import)
    return rep.finish()


if __name__ == "__main__":
    raise SystemExit(main())

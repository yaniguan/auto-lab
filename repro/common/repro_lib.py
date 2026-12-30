"""Shared helpers for the repro/ bundle: checksums, syntax checks, tolerant comparisons.

Every job's check_cpu.py and verify.py imports this module with:

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
    import repro_lib as rl

Only the Python standard library is used, so CPU checks run on a bare python3 (>= 3.9).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import py_compile
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Iterable

REPRO_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = REPRO_DIR.parent

# Directories that hold local, untracked state (also listed in the repository .gitignore).
IGNORED_DIR_NAMES = {".venv", "runs", "work", "downloads", ".cache", "__pycache__", ".pytest_cache"}

# Maximum size of any committed file under repro/ (strictly below 5 MB).
MAX_FILE_BYTES = 5_000_000


class CheckFailure(Exception):
    """Raised by checks; the message explains what failed."""


class Report:
    """Collects PASS/FAIL lines and prints a short summary."""

    def __init__(self, job: str):
        self.job = job
        self.failures: list[str] = []
        self.passes = 0

    def check(self, name: str, fn: Callable[[], Any]) -> Any:
        try:
            detail = fn()
        except CheckFailure as exc:
            self.failures.append(f"{name}: {exc}")
            print(f"  FAIL {name}: {exc}")
            return None
        except Exception as exc:  # unexpected errors are failures too
            self.failures.append(f"{name}: {type(exc).__name__}: {exc}")
            print(f"  FAIL {name}: {type(exc).__name__}: {exc}")
            return None
        self.passes += 1
        suffix = f" ({detail})" if isinstance(detail, str) and detail else ""
        print(f"  PASS {name}{suffix}")
        return detail

    def finish(self) -> int:
        status = "PASS" if not self.failures else "FAIL"
        print(f"[{self.job}] {status}: {self.passes} checks passed, {len(self.failures)} failed")
        return 0 if not self.failures else 1


def sha256_file(path: str | os.PathLike, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path: str | os.PathLike) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def load_jsonl(path: str | os.PathLike) -> list[Any]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def iter_job_files(job_dir: Path) -> Iterable[Path]:
    """All files of a job directory that belong in git (ignored local state is skipped)."""
    for root, dirs, files in os.walk(job_dir):
        dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIR_NAMES)
        for name in sorted(files):
            if name.endswith((".pyc", ".pyo")):
                continue
            yield Path(root) / name


def write_sha256sums(job_dir: Path, name: str = "SHA256SUMS") -> int:
    lines = []
    for p in iter_job_files(job_dir):
        rel = p.relative_to(job_dir).as_posix()
        if rel == name:
            continue
        lines.append(f"{sha256_file(p)}  {rel}")
    (job_dir / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


def verify_sha256sums(job_dir: Path, name: str = "SHA256SUMS") -> str:
    """Every file listed matches, and no unlisted file exists (except the list itself)."""
    listing = job_dir / name
    if not listing.is_file():
        raise CheckFailure(f"{listing} is missing")
    expected: dict[str, str] = {}
    for line in listing.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split("  ", 1)
        expected[rel] = digest
    bad, missing = [], []
    for rel, digest in expected.items():
        p = job_dir / rel
        if not p.is_file():
            missing.append(rel)
        elif sha256_file(p) != digest:
            bad.append(rel)
    present = {p.relative_to(job_dir).as_posix() for p in iter_job_files(job_dir)} - {name}
    extra = sorted(present - set(expected))
    if bad or missing or extra:
        raise CheckFailure(f"mismatched={bad[:5]} missing={missing[:5]} unlisted={extra[:5]}"
                           " (if you edited files on purpose, run: python3 repro/common/update_sha256sums.py)")
    return f"{len(expected)} files"


def compile_python_tree(root: Path) -> str:
    """Byte-compile every .py file below root into a temporary directory (no __pycache__ is written)."""
    files = [p for p in iter_job_files(root) if p.suffix == ".py"]
    errors = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, p in enumerate(files):
            try:
                py_compile.compile(str(p), cfile=os.path.join(tmp, f"{i}.pyc"), doraise=True)
            except py_compile.PyCompileError as exc:
                errors.append(f"{p}: {exc.msg.strip().splitlines()[-1] if exc.msg else exc}")
    if errors:
        raise CheckFailure("; ".join(errors[:5]))
    return f"{len(files)} Python files compile"


def bash_syntax_tree(root: Path) -> str:
    files = [p for p in iter_job_files(root) if p.suffix == ".sh"]
    if not files:
        return "no shell scripts"
    bash = shutil.which("bash")
    if not bash:
        raise CheckFailure("bash not found")
    errors = []
    for p in files:
        r = subprocess.run([bash, "-n", str(p)], capture_output=True, text=True)
        if r.returncode:
            errors.append(f"{p}: {r.stderr.strip()[:200]}")
    if errors:
        raise CheckFailure("; ".join(errors[:5]))
    return f"{len(files)} shell scripts pass bash -n"


def run_dry_run(job_dir: Path, extra: list[str] | None = None) -> str:
    """run.sh --dry-run must succeed on a CPU-only machine without network access."""
    with tempfile.TemporaryDirectory() as tmp:
        cmd = ["bash", str(job_dir / "run.sh"), "--dry-run", "--work", tmp, "--out", os.path.join(tmp, "out")]
        cmd += extra or []
        env = dict(os.environ, REPRO_OFFLINE="1")
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=300, env=env, cwd=str(REPO_ROOT))
        if r.returncode:
            raise CheckFailure(f"run.sh --dry-run exited {r.returncode}: {(r.stderr or r.stdout).strip()[-400:]}")
        # The same must work when called from inside repro/.
        r2 = subprocess.run(["bash", os.path.relpath(job_dir / "run.sh", REPRO_DIR), "--dry-run", "--work", tmp,
                             "--out", os.path.join(tmp, "out2")] + (extra or []),
                            capture_output=True, text=True, timeout=300, env=env, cwd=str(REPRO_DIR))
        if r2.returncode:
            raise CheckFailure(f"run.sh --dry-run from repro/ exited {r2.returncode}: {(r2.stderr or r2.stdout).strip()[-400:]}")
    return "run.sh --dry-run works from the repo root and from repro/"


def run_verify_selftest(job_dir: Path, reference_run: Path, perturb: Callable[[Path], None]) -> str:
    """verify.py must accept the reference itself and reject a perturbed copy."""
    verify = job_dir / "verify.py"
    with tempfile.TemporaryDirectory() as tmp:
        good = Path(tmp) / "good"
        shutil.copytree(reference_run, good)
        r = subprocess.run([sys.executable, str(verify), "--run-dir", str(good)], capture_output=True, text=True)
        if r.returncode != 0:
            raise CheckFailure(f"verify.py rejected the reference itself: {r.stdout[-600:]}{r.stderr[-300:]}")
        bad = Path(tmp) / "bad"
        shutil.copytree(reference_run, bad)
        perturb(bad)
        r = subprocess.run([sys.executable, str(verify), "--run-dir", str(bad)], capture_output=True, text=True)
        if r.returncode == 0:
            raise CheckFailure("verify.py accepted a deliberately perturbed run")
    return "verify.py accepts the reference and rejects a perturbed copy"


def close(a: float | None, b: float | None, abs_tol: float = 0.0, rel_tol: float = 0.0) -> bool:
    if a is None or b is None:
        return a is b
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    return math.isclose(float(a), float(b), abs_tol=abs_tol, rel_tol=rel_tol)


def expect_equal(name: str, got: Any, want: Any) -> None:
    if got != want:
        raise CheckFailure(f"{name}: got {got!r}, expected {want!r}")


def expect_close(name: str, got: float, want: float, abs_tol: float = 5e-5, rel_tol: float = 0.0) -> None:
    if not close(got, want, abs_tol=abs_tol, rel_tol=rel_tol):
        raise CheckFailure(f"{name}: got {got!r}, expected {want!r} (abs_tol={abs_tol}, rel_tol={rel_tol})")


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def stdev(xs: list[float], ddof: int = 0) -> float:
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - ddof))


class Verdict:
    """Accumulates verify.py comparisons and prints a table-like report."""

    def __init__(self, title: str):
        self.title = title
        self.rows: list[tuple[str, str, str, str, bool]] = []

    def compare(self, name: str, got: Any, want: Any, abs_tol: float = 0.0, rel_tol: float = 0.0) -> bool:
        if isinstance(want, (int, float)) and not isinstance(want, bool) and got is not None \
                and not isinstance(got, bool):
            ok = close(got, want, abs_tol=abs_tol, rel_tol=rel_tol)
            tol = f"abs<={abs_tol:g}" + (f", rel<={rel_tol:g}" if rel_tol else "")
        else:
            ok = got == want
            tol = "exact"
        self.rows.append((name, repr(got), repr(want), tol, ok))
        return ok

    def require(self, name: str, ok: bool, detail: str = "") -> bool:
        self.rows.append((name, detail or str(ok), "True", "must hold", bool(ok)))
        return bool(ok)

    def finish(self) -> int:
        print(f"== {self.title}")
        width = max([len(r[0]) for r in self.rows] + [10])
        for name, got, want, tol, ok in self.rows:
            print(f"  {'PASS' if ok else 'FAIL'}  {name:<{width}}  got={got}  reference={want}  [{tol}]")
        n_fail = sum(1 for r in self.rows if not r[4])
        print(f"== {'PASS' if n_fail == 0 else 'FAIL'}: {len(self.rows) - n_fail}/{len(self.rows)} comparisons within tolerance")
        return 0 if n_fail == 0 and self.rows else 1

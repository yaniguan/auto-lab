#!/usr/bin/env python3
"""Check that every command run.sh would execute matches the vendored code (offline, standard library only).

    python3 repro/common/check_entrypoints.py                    # all jobs
    python3 repro/common/check_entrypoints.py ylm-equivariant-v0 # one job
    python3 repro/common/check_entrypoints.py -v ...             # also list every checked command

For each job, run.sh --dry-run is executed once per command-line mode (for example YLM with and without
--train, B1 with and without --inputs-tar). The printed commands are parsed back into argv lists (lib.sh quotes
every argument), and every Python invocation is checked statically against the vendored snapshot:

  * the script (or `python -m` module) exists in the bundle; scripts inside repositories that run.sh clones at
    runtime are listed as external and skipped;
  * every --flag is an exact option string of the script's argparse parser. A flag that argparse would only
    accept as an abbreviation (prefix matching, for example --data for --data_dir) is an error, as is an
    unknown flag, an unknown subcommand, a missing required option and a literal value outside `choices`;
  * the import closure: every module imported by the script, and transitively by every bundled module it
    reaches (including imports inside functions), must be part of the vendored snapshot, the standard library,
    or a pinned requirement of the job. A local package that is imported but missing from the snapshot fails;
  * file paths that bundled code builds from string literals and loads at runtime (for example
    importlib.util.spec_from_file_location(ROOT / "posttrain" / "pass_rate_filter.py")) must exist;
  * shell scripts from the bundle that run.sh executes (for example Showcase scripts/showcase/run_lambda.sh)
    are scanned for Python invocations, which get the same checks (flags with unexpanded variables are skipped).

Patches that run.sh applies (patch -d SRC -p1 -i FILE) are applied to a scratch copy before the checks.
Exit code 0 only if every job passes.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

REPRO_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = REPRO_DIR.parent

JOBS = [
    "a1-labatlas-setup", "a2-labatlas-oracle-replay", "a3-labdojo-qwen3-lora", "b1-wignerflow-rescoring",
    "b11-gdpo-trajectory", "showcase-scientist-ckpt", "ouroboros-ocsr-steerable", "ylm-equivariant-v0",
    "twinstep-protocol-packing", "lab-ears-wlp-scibert",
]

# Extra run.sh arguments per mode. "{tmp}" is replaced by a scratch directory. Every run.sh option except
# --dry-run, --work, --out and --help must appear in at least one mode (checked).
MODES: dict[str, list[list[str]]] = {
    "a1-labatlas-setup": [[], ["--skip-vulkan-fix"]],
    "a2-labatlas-oracle-replay": [[], ["--profile-nsys", "--concurrency", "3"]],
    "b1-wignerflow-rescoring": [[], ["--inputs-tar", "{tmp}/wf_b1_inputs.tar"]],
    "b11-gdpo-trajectory": [[], ["--no-pr107"]],
    "ylm-equivariant-v0": [[], ["--train"]],
    "twinstep-protocol-packing": [[], ["--device", "cpu"]],
    "lab-ears-wlp-scibert": [[], ["--device", "cpu"]],
}

# Top-level modules provided by repositories that run.sh clones and installs at runtime (never vendored).
EXTERNAL_MODULES: dict[str, dict[str, str]] = {
    "a3-labdojo-qwen3-lora": {"labdojo": "LabDojo@840ac36 (PolyForm Noncommercial; cloned and installed by run.sh)"},
}

# Reviewed exceptions: modules or files that bundled code imports or loads only on code paths the packaged
# commands never execute (optional backends inside functions). Each entry states why it is safe; anything not
# listed here fails the check.
COMMON_LLM_REASON = ("labeval/run.py (LAB-Bench zero-shot transfer) imports this HTTP client for hosted LLM APIs; it is "
                     "reached only through posttrain.gpu_eval.evaluate_labbench_transfer, which only "
                     "scripts/run_grpo_vs_gspo_3seeds.py and posttrain/mixed_policy.py call; this job runs neither")
OPTIONAL: dict[str, dict[str, str]] = {
    "showcase-scientist-ckpt": {
        "scripts.posttrain.run_nemo_rl": "labrl/engines/__init__.py imports it only when NeMo RL is installed "
                                         "(NEMO_RL_AVAILABLE); the Showcase trains with plain PyTorch/vLLM",
        "common.llm": COMMON_LLM_REASON,
    },
    "a3-labdojo-qwen3-lora": {
        "bioenvs": "posttrain/rewards.py imports it inside BioEnvReward.__init__; A3 scores rollouts with "
                   "LabDojoVerifiedReward (posttrain/labdojo_bridge.py) and never instantiates BioEnvReward",
    },
    "b1-wignerflow-rescoring": {
        "ase": "equitraj/adapters.py reads external trajectory files with ASE inside functions used only by the "
               "electrolyte adapters; gen_data.py, evaluate.py and rescore_r109.py (argon) never call them",
        "mdtraj": "same electrolyte trajectory readers (equitraj/adapters.py, equitraj/electrolyte.py)",
    },
    "ylm-equivariant-v0": {
        "ase": "src/toolkit (ylm command-line tools) reads .xyz/.extxyz files with ASE inside functions; "
               "09_eval_checkpoint.py and 04_train.py import the package but never call them",
        "lammps": "src/toolkit/md_hooks.py optional LAMMPS coupling, never called by the TensorQA-v0 scripts",
    },
    "twinstep-protocol-packing": {
        "sklearn": "learned_verifier.py backend='sklearn' only; the study uses the default pure-Python backend",
        "lightgbm": "learned_verifier.py backend='lightgbm' only; the study uses the default pure-Python backend",
    },
    "b11-gdpo-trajectory": {
        "scripts.posttrain.run_nemo_rl": "labrl/engines/__init__.py imports it only when NeMo RL is installed "
                                         "(NEMO_RL_AVAILABLE); B11 trains with plain PyTorch",
        "PIL": "labeval/run.py downscales LAB-Bench figures inside evaluate_labbench_transfer, which "
               "run_interleaved_varlen_operator_gpu.py never calls",
        "common.llm": COMMON_LLM_REASON,
    },
}

# pip distribution name (normalized) -> import names, where they differ.
DIST_IMPORTS = {
    "pyyaml": ["yaml"], "pillow": ["PIL"], "scikit-learn": ["sklearn"], "beautifulsoup4": ["bs4"],
    "opencv-python": ["cv2"], "opencv-python-headless": ["cv2"], "protobuf": ["google"],
    "huggingface-hub": ["huggingface_hub"], "pytorch-crf": ["torchcrf"], "python-dateutil": ["dateutil"],
    "attrs": ["attr", "attrs"], "typing-extensions": ["typing_extensions"], "pyzmq": ["zmq"],
    "msgpack-python": ["msgpack"], "nvidia-ml-py": ["pynvml"], "jinja2": ["jinja2"], "markupsafe": ["markupsafe"],
    "sentence-transformers": ["sentence_transformers"], "faiss-cpu": ["faiss"], "faiss-gpu": ["faiss"],
    "rdkit": ["rdkit"], "openmm": ["openmm"], "pyarrow": ["pyarrow"], "fair-esm": ["esm"],
    "flash-attn": ["flash_attn"], "torch-c-dlpack-ext": ["torch_c_dlpack_ext"], "llvmlite": ["llvmlite"],
    "cuda-python": ["cuda"], "cuda-bindings": ["cuda"], "cuda-core": ["cuda"], "lean-dojo": ["lean_dojo"],
}

# Import names installed as declared dependencies (Requires-Dist) of pinned packages, as recorded from the
# metadata of venvs built from the pins (torch 2.14.0, transformers 5.27.1, huggingface_hub 2.9.0, peft 0.22.0,
# accelerate 1.16.0, pydantic 2.14.4, e3nn 0.6.0, rdkit 2026.9.3, matplotlib 3.10.1). Closed transitively.
DEPENDS = {
    "torch": ["filelock", "typing_extensions", "setuptools", "pkg_resources", "_distutils_hack", "sympy", "networkx",
              "jinja2", "fsspec", "triton", "cuda"],
    "transformers": ["huggingface_hub", "numpy", "packaging", "yaml", "regex", "tokenizers", "typer", "safetensors",
                     "tqdm", "kernels"],
    "huggingface_hub": ["click", "filelock", "fsspec", "hf_xet", "httpx2", "packaging", "yaml", "tqdm",
                        "typing_extensions"],
    "peft": ["numpy", "packaging", "psutil", "yaml", "torch", "transformers", "tqdm", "accelerate", "safetensors",
             "huggingface_hub"],
    "accelerate": ["numpy", "packaging", "psutil", "yaml", "torch", "huggingface_hub", "safetensors"],
    "pydantic": ["annotated_types", "pydantic_core", "typing_extensions", "typing_inspection"],
    "tokenizers": ["huggingface_hub"], "typer": ["click", "rich", "shellingham"], "rich": ["markdown_it", "pygments"],
    "sympy": ["mpmath"], "jinja2": ["markupsafe"], "scipy": ["numpy"], "h5py": ["numpy"], "rdkit": ["numpy", "PIL"],
    "e3nn": ["sympy", "scipy", "torch", "opt_einsum_fx", "opt_einsum"], "opt_einsum_fx": ["opt_einsum", "packaging"],
    "matplotlib": ["contourpy", "cycler", "fontTools", "kiwisolver", "numpy", "packaging", "PIL", "pyparsing",
                   "dateutil"],
    "tblite": ["cffi", "numpy"], "cffi": ["pycparser"],
}


def close_requirements(names: set[str]) -> set[str]:
    out, todo = set(), list(names)
    while todo:
        n = todo.pop()
        if n not in out:
            out.add(n)
            todo += DEPENDS.get(n, [])
    return out

SKIP_DIRS = {"__pycache__", ".venv", "runs", "work", "downloads", ".cache", ".pytest_cache"}


class CheckError(Exception):
    pass


# ----------------------------------------------------------------------------------------------- dry-run parsing

def dry_run_commands(job_dir: Path, extra: list[str], tmp: Path) -> list[list[str]]:
    work, out = tmp / "work", tmp / "out"
    cmd = ["bash", str(job_dir / "run.sh"), "--dry-run", "--work", str(work), "--out", str(out)] + extra
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300, cwd=str(REPO_ROOT),
                       env=dict(os.environ, REPRO_OFFLINE="1"))
    if r.returncode:
        raise CheckError(f"run.sh --dry-run {' '.join(extra)} exited {r.returncode}: {(r.stderr or r.stdout)[-400:]}")
    cmds = []
    for line in r.stdout.splitlines():
        if line.startswith("  [dry-run] "):
            try:
                cmds.append(shlex.split(line[len("  [dry-run] "):]))
            except ValueError as exc:
                raise CheckError(f"cannot parse dry-run line ({exc}): {line[:200]}") from exc
    if not cmds:
        raise CheckError("run.sh --dry-run printed no commands")
    return cmds


def run_sh_options(job_dir: Path) -> set[str]:
    text = (job_dir / "run.sh").read_text(encoding="utf-8")
    opts = set(re.findall(r"^\s*(--[a-z0-9-]+)\)", text, flags=re.MULTILINE))
    opts |= set(re.findall(r"^\s*-h\|(--help)\)", text, flags=re.MULTILINE))
    return opts - {"--dry-run", "--work", "--out", "--help"}


SEPARATORS = {"&&", "||", ";", "|", "(", ")", "{", "}", "&"}


def split_shell(script: str) -> list[list[str]]:
    """Split a `bash -c` script into simple commands (best effort; enough for run.sh one-liners)."""
    lex = shlex.shlex(script, posix=True, punctuation_chars=";&|(){}")
    lex.whitespace_split = True
    lex.commenters = ""
    out, cur = [], []
    try:
        for tok in lex:
            if tok in SEPARATORS or set(tok) <= set(";&|(){}"):
                if cur:
                    out.append(cur)
                cur = []
            else:
                cur.append(tok)
    except ValueError:
        return out
    if cur:
        out.append(cur)
    return out


@dataclass
class Invocation:
    argv: list[str]           # python argv after the interpreter: [script, args...] or ["-m", mod, args...]
    cwd: str | None
    env: dict[str, str]
    origin: str               # human-readable source of the command
    literal_only: bool = False  # True for commands scanned from shell scripts (values may be unexpanded)


PY_RE = re.compile(r"(^|/)python(3(\.\d+)?)?$")


def strip_prefix(cmd: list[str], env: dict[str, str]) -> list[str]:
    """Drop `env`, VAR=value assignments and `timeout N`-style wrappers; record assignments in env."""
    i = 0
    while i < len(cmd):
        t = cmd[i]
        if t == "env":
            i += 1
            continue
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", t):
            k, v = t.split("=", 1)
            env[k] = v
            i += 1
            continue
        if t in ("exec", "nohup", "time", "command"):
            i += 1
            continue
        break
    return cmd[i:]


def collect_invocations(cmds: list[list[str]], origin: str) -> tuple[list[Invocation], list[list[str]]]:
    """Python invocations plus every other simple command (for patch/cp/pip/bash handling)."""
    pys, others = [], []

    def handle(simple: list[str], cwd: str | None, env: dict[str, str], where: str) -> str | None:
        simple = strip_prefix(simple, env)
        if not simple:
            return cwd
        if simple[0] == "cd" and len(simple) >= 2:
            return simple[1]
        if simple[0] in ("bash", "sh") and len(simple) >= 3 and simple[1] == "-c":
            sub_cwd, sub_env = cwd, dict(env)
            for s in split_shell(simple[2]):
                sub_cwd = handle(s, sub_cwd, sub_env, where)
            return cwd
        if PY_RE.search(simple[0]) and simple[1:3] == ["-m", "pip"]:
            others.append(["pip"] + simple[3:] + ([f"@cwd={cwd}"] if cwd else []))
        elif PY_RE.search(simple[0]):
            pys.append(Invocation(simple[1:], cwd, dict(env), where))
        else:
            others.append(simple + ([f"@cwd={cwd}"] if cwd else []))
        return cwd

    for c in cmds:
        handle(list(c), None, {}, origin)
    return pys, others


# ----------------------------------------------------------------------------------------------- path mapping

@dataclass
class JobContext:
    job: str
    job_dir: Path
    code: Path                      # scratch copy of <job>/code (patches applied)
    work: Path
    out: Path
    mappings: list[tuple[Path, Path]] = field(default_factory=list)  # runtime prefix -> bundle path
    external: list[Path] = field(default_factory=list)               # cloned repositories (not vendored)
    requirements: set[str] = field(default_factory=set)              # allowed third-party import names
    notes: list[str] = field(default_factory=list)

    def resolve(self, p: str, cwd: str | None) -> Path | None:
        """Map a runtime path to the bundle (None when it lies in an external clone)."""
        path = Path(p)
        if not path.is_absolute():
            path = Path(cwd or str(REPO_ROOT)) / path
        path = Path(os.path.normpath(str(path)))
        for ext in self.external:
            if path == ext or ext in path.parents:
                return None
        for runtime, bundle in sorted(self.mappings, key=lambda m: -len(str(m[0]))):
            if path == runtime or runtime in path.parents:
                return bundle / path.relative_to(runtime)
        return path

    def is_external(self, p: str, cwd: str | None) -> bool:
        return self.resolve(p, cwd) is None


def normalize_dist(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def import_names_for(dist: str) -> list[str]:
    d = normalize_dist(dist)
    return DIST_IMPORTS.get(d, [d.replace("-", "_")])


def requirement_imports(req: Path) -> set[str]:
    names = set()
    for line in req.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        m = re.match(r"^([A-Za-z0-9_.-]+)", line)
        if m:
            names.update(import_names_for(m.group(1)))
    return names


# ----------------------------------------------------------------------------------------------- argparse model

@dataclass
class Opt:
    strings: list[str]
    takes: str          # "0", "1", "?", "*", "+", or an integer as text
    required: bool
    choices: list[str] | None


@dataclass
class ParserModel:
    options: dict[str, Opt] = field(default_factory=dict)
    positionals: list[Opt] = field(default_factory=list)
    subparsers: dict[str, "ParserModel"] = field(default_factory=dict)
    sub_required: bool = False
    dynamic: bool = False     # an add_argument call with a non-literal option string
    dynamic_subs: bool = False  # an add_parser call with a non-literal name


ZERO_ACTIONS = {"store_true", "store_false", "store_const", "append_const", "count", "help", "version"}


def _literal(node: ast.AST, consts: dict[str, object]):
    try:
        return ast.literal_eval(node)
    except Exception:
        pass
    if isinstance(node, ast.Name) and node.id in consts:
        return consts[node.id]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("list", "sorted", "tuple") \
            and len(node.args) == 1:
        inner = _literal(node.args[0], consts)
        if isinstance(inner, dict):
            return list(inner)
        if isinstance(inner, (list, tuple, set)):
            return list(inner)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "keys":
        inner = _literal(node.func.value, consts)
        if isinstance(inner, dict):
            return list(inner)
    return None


def module_constants(tree: ast.Module) -> dict[str, object]:
    consts = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                consts[node.targets[0].id] = ast.literal_eval(node.value)
            except Exception:
                pass
    return consts


def build_parser_model(tree: ast.Module) -> ParserModel | None:
    """Static model of the argparse parser(s) in a script; None if the script never uses argparse."""
    consts = module_constants(tree)
    roots: set[str] = set()
    subs_of: dict[str, str] = {}         # subparsers-action var -> parent parser var
    sub_parsers: dict[str, tuple[str, list[str]]] = {}  # parser var -> (subparsers var, names)
    calls: list[tuple[str, ast.Call]] = []
    uses_argparse = False
    dynamic_subs = False

    loop_names: dict[int, list[str]] = {}   # id(add_parser call) -> names from `for name in (...)`
    for node in ast.walk(tree):
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name):
            values = _literal(node.iter, consts)
            if isinstance(values, (list, tuple)):
                for inner in ast.walk(node):
                    if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Attribute) \
                            and inner.func.attr == "add_parser" and inner.args \
                            and isinstance(inner.args[0], ast.Name) and inner.args[0].id == node.target.id:
                        loop_names[id(inner)] = [str(v) for v in values]
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            f = node.value.func
            fname = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else "")
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if fname == "ArgumentParser":
                uses_argparse = True
                roots.update(targets)
            elif fname == "add_subparsers" and isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
                for t in targets:
                    subs_of[t] = f.value.id
                for kw in node.value.keywords:
                    if kw.arg == "required" and isinstance(kw.value, ast.Constant) and kw.value.value:
                        subs_of[t + "#required"] = "1"
            elif fname == "add_parser" and isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
                names = list(loop_names.get(id(node.value), []))
                if node.value.args and isinstance(node.value.args[0], ast.Constant):
                    names.append(node.value.args[0].value)
                elif not names:
                    dynamic_subs = True
                for kw in node.value.keywords:
                    if kw.arg == "aliases":
                        names += list(_literal(kw.value, consts) or [])
                for t in targets:
                    sub_parsers[t] = (f.value.id, names)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
            recv = node.func.value
            calls.append((recv.id if isinstance(recv, ast.Name) else "?", node))
    if not uses_argparse:
        return None

    model = ParserModel()
    model.dynamic_subs = dynamic_subs
    by_var: dict[str, ParserModel] = {r: model for r in roots}
    for var, (subs_var, names) in sub_parsers.items():
        pm = ParserModel()
        by_var[var] = pm
        for n in names:
            model.subparsers[n] = pm
        if subs_of.get(subs_var + "#required"):
            model.sub_required = True
    all_parsers = [model] + list({id(pm): pm for pm in model.subparsers.values()}.values())
    for recv, call in calls:
        # Receivers that are not a known parser variable (helpers such as def add_args(p), or loops such as
        # `for p in sub.choices.values()`) may target any parser: the option is added to all of them.
        targets = [by_var[recv]] if recv in by_var else all_parsers
        target = targets[0]
        strings = []
        for a in call.args:
            if isinstance(a, ast.Constant) and isinstance(a.value, str):
                strings.append(a.value)
            else:
                target.dynamic = True
        if not strings:
            target.dynamic = True
            continue
        kw = {k.arg: k.value for k in call.keywords if k.arg}
        action = _literal(kw["action"], consts) if "action" in kw else None
        if isinstance(kw.get("action"), ast.Attribute) and kw["action"].attr == "BooleanOptionalAction":
            for s in list(strings):
                if s.startswith("--"):
                    strings.append("--no-" + s[2:])
            action = "store_true"
        nargs = _literal(kw["nargs"], consts) if "nargs" in kw else None
        takes = "0" if action in ZERO_ACTIONS else (str(nargs) if nargs is not None else "1")
        required = bool(_literal(kw["required"], consts)) if "required" in kw else False
        choices = _literal(kw["choices"], consts) if "choices" in kw else None
        choices = [str(c) for c in choices] if isinstance(choices, (list, tuple)) else None
        opt = Opt(strings, takes, required, choices)
        if strings[0].startswith("-"):
            for t in targets:
                for s in strings:
                    t.options[s] = opt
        else:
            opt.required = nargs not in ("?", "*")
            target.positionals.append(opt)
    return model


def check_args(script: str, model: ParserModel, args: list[str], literal_only: bool) -> list[str]:
    errors: list[str] = []
    current = model
    i = 0
    seen: set[int] = set()
    positionals: list[str] = []
    chose_sub = not model.subparsers

    def lookup(flag: str, pm: ParserModel) -> tuple[Opt | None, str | None]:
        pool = pm.options
        if flag in pool:
            return pool[flag], None
        cands = sorted(s for s in pool if s.startswith(flag) and s.startswith("--") == flag.startswith("--"))
        return None, (", ".join(cands) if cands else "")

    while i < len(args):
        tok = args[i]
        if literal_only and "$" in tok:
            i += 1
            continue
        if tok == "--":
            positionals += args[i + 1:]
            break
        if tok.startswith("-") and len(tok) > 1 and not re.match(r"^-\d", tok):
            flag, _, inline = tok.partition("=")
            opt, cands = lookup(flag, current)
            if opt is None:
                if current.dynamic:
                    i += 1
                    continue
                if cands:
                    errors.append(f"{script}: {flag} is not an option; argparse would prefix-match it to {cands}")
                else:
                    errors.append(f"{script}: unrecognized argument {flag}")
                i += 1
                continue
            seen.add(id(opt))
            values: list[str] = []
            if inline:
                values = [inline]
                i += 1
            else:
                i += 1
                n = opt.takes
                if n == "0":
                    pass
                elif n in ("1", "?") or n.isdigit():
                    cnt = int(n) if n.isdigit() else 1
                    while cnt and i < len(args) and (n != "?" or not args[i].startswith("-")):
                        values.append(args[i])
                        i += 1
                        cnt -= 1
                    if n.isdigit() and cnt:
                        errors.append(f"{script}: {flag} expects {n} value(s)")
                else:
                    while i < len(args) and not (args[i].startswith("-") and not re.match(r"^-\d", args[i])):
                        values.append(args[i])
                        i += 1
                    if n == "+" and not values:
                        errors.append(f"{script}: {flag} expects at least one value")
            if opt.choices:
                for v in values:
                    if "$" not in v and v not in opt.choices:
                        errors.append(f"{script}: {flag} {v!r} is not one of {opt.choices}")
            continue
        if not chose_sub:
            if tok in model.subparsers:
                current = model.subparsers[tok]
                chose_sub = True
            elif not (model.dynamic or model.dynamic_subs):
                errors.append(f"{script}: unknown subcommand {tok!r} (choices: {sorted(model.subparsers)})")
                chose_sub = True
            i += 1
            continue
        positionals.append(tok)
        i += 1

    if literal_only:
        return errors
    if model.subparsers and not chose_sub and model.sub_required:
        errors.append(f"{script}: missing subcommand (choices: {sorted(model.subparsers)})")
    for pm in {id(model): model, id(current): current}.values():
        if pm.dynamic:
            continue
        for opt in {id(o): o for o in pm.options.values()}.values():
            if opt.required and id(opt) not in seen:
                errors.append(f"{script}: required option {opt.strings[0]} is missing")
    req_pos = [p for p in current.positionals if p.required]
    if not current.dynamic and len(positionals) < len(req_pos):
        errors.append(f"{script}: missing positional argument(s) {[p.strings[0] for p in req_pos[len(positionals):]]}")
    for p, v in zip(current.positionals, positionals[:len(current.positionals)]):
        if p.choices and "$" not in v and v not in p.choices:
            errors.append(f"{script}: positional {p.strings[0]} {v!r} is not one of {p.choices}")
    return errors


# ----------------------------------------------------------------------------------------------- import closure

STDLIB = set(getattr(sys, "stdlib_module_names", ())) | {"__future__", "distutils", "imp", "asynchat", "asyncore",
                                                          "smtpd"}


def _guarded(stack: list[ast.AST]) -> bool:
    for node in stack:
        if isinstance(node, ast.Try):
            for h in node.handlers:
                names = []
                if h.type is None:
                    return True
                for t in (h.type.elts if isinstance(h.type, ast.Tuple) else [h.type]):
                    if isinstance(t, ast.Name):
                        names.append(t.id)
                    elif isinstance(t, ast.Attribute):
                        names.append(t.attr)
                if {"ImportError", "ModuleNotFoundError", "Exception", "BaseException"} & set(names):
                    return True
    return False


def module_imports(tree: ast.Module, pkg: str) -> list[tuple[str, list[str], bool, int]]:
    """(module, imported names, guarded, line) for every import, including ones inside functions."""
    out = []

    def visit(node: ast.AST, stack: list[ast.AST]) -> None:
        if isinstance(node, ast.Import):
            for a in node.names:
                out.append((a.name, [], _guarded(stack), node.lineno))
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = pkg.split(".") if pkg else []
                base = base[: len(base) - (node.level - 1)] if node.level > 1 else base
                mod = ".".join(base + ([node.module] if node.module else []))
            else:
                mod = node.module or ""
            out.append((mod, [a.name for a in node.names], _guarded(stack), node.lineno))
        elif isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else "")
            if name in ("import_module", "__import__") and node.args and isinstance(node.args[0], ast.Constant) \
                    and isinstance(node.args[0].value, str) and not node.args[0].value.startswith("."):
                out.append((node.args[0].value, [], _guarded(stack), node.lineno))
        stack.append(node)
        for child in ast.iter_child_nodes(node):
            visit(child, stack)
        stack.pop()

    visit(tree, [])
    return out


PATH_LITERAL = re.compile(r"^[\w./-]+\.(py|sh)$")


def _path_literal(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str) and PATH_LITERAL.match(node.value):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        parts, cur = [], node
        while isinstance(cur, ast.BinOp) and isinstance(cur.op, ast.Div):
            if not (isinstance(cur.right, ast.Constant) and isinstance(cur.right.value, str)):
                return None
            parts.insert(0, cur.right.value)
            cur = cur.left
        joined = "/".join(parts)
        return joined if PATH_LITERAL.match(joined) else None
    if isinstance(node, ast.JoinedStr) and len(node.values) > 1 and isinstance(node.values[-1], ast.Constant):
        tail = str(node.values[-1].value)
        return tail[1:] if tail.startswith("/") and PATH_LITERAL.match(tail[1:]) else None
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "join" \
            and len(node.args) >= 2 and all(isinstance(a, ast.Constant) and isinstance(a.value, str)
                                             for a in node.args[1:]):
        joined = "/".join(a.value for a in node.args[1:])
        return joined if PATH_LITERAL.match(joined) else None
    return None


LOADERS = {"spec_from_file_location": 1, "run_path": 0, "SourceFileLoader": 1, "load_source": 1}


def path_literals(tree: ast.Module) -> list[tuple[str, int]]:
    """Relative .py/.sh paths that bundled code loads or executes at runtime: arguments of
    importlib.util.spec_from_file_location / runpy.run_path (directly or through a variable assigned in the same
    function), and script paths inside literal subprocess argv lists."""
    found = []
    scopes = [n for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef))]
    for scope in scopes:
        assigned: dict[str, list[tuple[str, int]]] = {}
        for node in ast.walk(scope):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                lit = _path_literal(node.value)
                if lit:
                    assigned.setdefault(node.targets[0].id, []).append((lit, node.lineno))
        for node in ast.walk(scope):
            if not isinstance(node, ast.Call):
                continue
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else "")
            if name not in LOADERS or len(node.args) <= LOADERS[name]:
                continue
            arg = node.args[LOADERS[name]]
            if isinstance(arg, ast.Call) and isinstance(arg.func, ast.Name) and arg.func.id == "str" and arg.args:
                arg = arg.args[0]
            lit = _path_literal(arg)
            if lit:
                found.append((lit, node.lineno))
            elif isinstance(arg, ast.Name):
                found += assigned.get(arg.id, [])
    for lit, _args, line in subprocess_lists(tree):
        found.append((lit, line))
    return sorted(set(found))


RESOURCE_SUFFIXES = (".py", ".sh", ".yaml", ".yml", ".json", ".toml", ".cfg", ".ini", ".txt", ".csv", ".jsonl")
# Directories whose content is fetched, generated or written at runtime (never part of the code snapshot).
RUNTIME_DIRS = {"data", "results", "outputs", "runs", "checkpoints", "logs", "work", "downloads", ".cache", "cache",
                "artifacts", "figures", "profile", "wandb"}


def _anchor_dir(node: ast.AST, file: Path) -> Path | None:
    """Directory denoted by Path(__file__).resolve().parents[N] / .parent chains (None if not anchored)."""
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) and node.value.attr == "parents":
        base = _anchor_dir(node.value.value, file)
        idx = node.slice.value if isinstance(node.slice, ast.Constant) else None
        if base is not None and isinstance(idx, int):
            return base.parents[idx] if idx < len(base.parents) else None
        return None
    if isinstance(node, ast.Attribute) and node.attr == "parent":
        base = _anchor_dir(node.value, file)
        return base.parent if base is not None else None
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
            and node.func.attr in ("resolve", "absolute"):
        return _anchor_dir(node.func.value, file)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Path" and node.args \
            and isinstance(node.args[0], ast.Name) and node.args[0].id == "__file__":
        return file  # Path(__file__); .parent / .parents[0] give its directory
    return None


def anchored_resources(tree: ast.Module, file: Path) -> list[tuple[Path, str, int]]:
    """Bundle resources addressed relative to the module file, e.g.
    Path(__file__).resolve().parents[1] / "configs" / "audit_thresholds.yaml" -> (absolute path, tail, line)."""
    out = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)):
            continue
        parts, cur = [], node
        while isinstance(cur, ast.BinOp) and isinstance(cur.op, ast.Div):
            if not (isinstance(cur.right, ast.Constant) and isinstance(cur.right.value, str)):
                parts = []
                break
            parts.insert(0, cur.right.value)
            cur = cur.left
        if not parts:
            continue
        base = _anchor_dir(cur, file)
        tail = "/".join(parts)
        if base is None or base == file or not tail.endswith(RESOURCE_SUFFIXES) or "{" in tail:
            continue
        if parts[0].split("/")[0] in RUNTIME_DIRS:
            continue
        out.append((Path(os.path.normpath(str(base / tail))), tail, node.lineno))
    return out


def _arg_text(node: ast.AST) -> list[str]:
    """argv element(s) of a literal subprocess list; non-literal values become "$" placeholders."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, int, float)):
        return [str(node.value)]
    if isinstance(node, ast.Starred):
        return ["$*"]
    return ["$"]


def subprocess_lists(tree: ast.Module) -> list[tuple[str, list[str], int]]:
    """[python, "<path>.py", "--flag", value, ...] lists: (script path tail, argv after the script, line)."""
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.List) or len(node.elts) < 2:
            continue
        for idx, el in enumerate(node.elts[:3]):
            tail = None
            if isinstance(el, ast.Constant) and isinstance(el.value, str) and PATH_LITERAL.match(el.value) \
                    and el.value.endswith(".py"):
                tail = el.value
            elif isinstance(el, ast.JoinedStr) and el.values and isinstance(el.values[-1], ast.Constant):
                t = str(el.values[-1].value)
                if t.startswith("/") and PATH_LITERAL.match(t[1:]) and t.endswith(".py"):
                    tail = t[1:]
            if tail:
                args = [a for e in node.elts[idx + 1:] for a in _arg_text(e)]
                found.append((tail, args, node.lineno))
                break
    return found


class Closure:
    def __init__(self, ctx: JobContext):
        self.ctx = ctx
        self.errors: list[str] = []
        self.notes: list[str] = []
        self.done: set[Path] = set()
        self.parent: dict[Path, str] = {}
        self.tree_files = [p for p in iter_files(ctx.code)]
        self.rel_index = {p.relative_to(ctx.code).as_posix(): p for p in self.tree_files}

    def find_module(self, name: str, roots: list[Path]) -> tuple[Path | None, bool]:
        """(file, top_level_is_local)."""
        parts = name.split(".")
        top_local = False
        for root in roots:
            base = root / parts[0]
            if (base.with_suffix(".py")).is_file() or base.is_dir():
                top_local = True
            cand = root.joinpath(*parts)
            if cand.with_suffix(".py").is_file():
                return cand.with_suffix(".py"), True
            if (cand / "__init__.py").is_file():
                return cand / "__init__.py", True
            if cand.is_dir() and top_local:
                return cand, True  # namespace package
        return None, top_local

    def defines(self, file: Path, name: str) -> bool:
        if file.is_dir():
            return (file / f"{name}.py").is_file() or (file / name).is_dir()
        if (file.parent / f"{name}.py").is_file() and file.name == "__init__.py":
            return True
        if (file.parent / name).is_dir() and file.name == "__init__.py":
            return True
        try:
            tree = ast.parse(file.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            return True
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name:
                return True
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for t in targets:
                    for n in ast.walk(t):
                        if isinstance(n, ast.Name) and n.id == name:
                            return True
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for a in node.names:
                    if a.name == "*" or (a.asname or a.name.split(".")[0]) == name:
                        return True
            if isinstance(node, ast.FunctionDef) and node.name == "__getattr__":
                return True
            if isinstance(node, (ast.For, ast.With)) and any(isinstance(n, ast.Name) and n.id == name
                                                             for n in ast.walk(node)):
                return True
        return False

    def problem(self, file: Path, key: str, guarded: bool, msg: str) -> None:
        """Record a missing module or file; guarded imports and reviewed optional paths become notes."""
        msg = f"{msg} [reached via {self.chain(file)}]"
        optional = OPTIONAL.get(self.ctx.job, {})
        for k, reason in optional.items():
            if key == k or key.startswith(k + ".") or key.startswith(k + "/"):
                self.notes.append(f"{msg} (reviewed optional path: {reason})")
                return
        if guarded:
            self.notes.append(f"{msg} (guarded by try/except ImportError)")
        else:
            self.errors.append(msg)

    def chain(self, file: Path) -> str:
        hops, cur, seen = [], file, set()
        while cur in self.parent and len(hops) < 6 and cur not in seen:
            seen.add(cur)
            via = self.parent[cur]
            hops.append(via)
            m = re.match(r"^(code/\S+?|\S+?\.py):\d+$", via)
            cur = (self.ctx.code / m.group(1)[5:]) if m and m.group(1).startswith("code/") else None
        return " <- ".join(hops)

    def visit(self, file: Path, roots: list[Path], via: str) -> None:
        if file in self.done or file.is_dir():
            return
        self.done.add(file)
        self.parent.setdefault(file, via)
        try:
            tree = ast.parse(file.read_text(encoding="utf-8"))
        except SyntaxError as exc:
            self.errors.append(f"{self.rel(file)}: syntax error: {exc}")
            return
        pkg = self.package_of(file, roots)
        for mod, names, guarded, line in module_imports(tree, pkg):
            if not mod:
                continue
            top = mod.split(".")[0]
            target, top_local = self.find_module(mod, roots)
            where = f"{self.rel(file)}:{line}"
            if target is not None:
                parts = mod.split(".")
                for i in range(1, len(parts)):  # importing a.b.c runs a/__init__.py and a/b/__init__.py
                    parent, _ = self.find_module(".".join(parts[:i]), roots)
                    if parent is not None:
                        self.visit(parent, roots, where)
                self.visit(target, roots, where)
                for n in names:
                    if n == "*":
                        continue
                    sub, _ = self.find_module(f"{mod}.{n}", roots)
                    if sub is not None:
                        self.visit(sub, roots, where)
                    elif not self.defines(target, n) and not guarded:
                        self.errors.append(f"{where}: 'from {mod} import {n}': {n} is not defined in the vendored "
                                           f"{self.rel(target)}")
                continue
            if top_local:
                self.problem(file, mod, guarded,
                             f"{where}: imports {mod}, but the vendored package {top} has no such module")
                continue
            if top in STDLIB or top in self.ctx.requirements \
                    or top in EXTERNAL_MODULES.get(self.ctx.job, {}):
                continue
            self.problem(file, mod, guarded, f"{where}: imports {mod!r}, which is neither in the vendored snapshot, "
                                             f"the standard library, nor a pinned requirement")
        for lit, args, line in subprocess_lists(tree):
            hits = [f for rel, f in self.rel_index.items() if rel == lit or rel.endswith("/" + lit)]
            near = [h for h in hits if h.parent == file.parent or (file.parent / lit).resolve() == h.resolve()]
            target = near[0] if len(near) == 1 else (hits[0] if len(hits) == 1 else None)
            if target is None or target.suffix != ".py":
                continue
            try:
                sub_tree = ast.parse(target.read_text(encoding="utf-8"))
            except SyntaxError:
                continue
            model = build_parser_model(sub_tree)
            if model is not None:
                for e in check_args(self.rel(target), model, args, literal_only=True):
                    self.errors.append(f"{self.rel(file)}:{line}: {e}")
        for target, _tail, line in anchored_resources(tree, file):
            if self.ctx.code not in target.parents:
                continue
            if not target.exists():
                rel = target.relative_to(self.ctx.code).as_posix()
                self.problem(file, rel, False, f"{self.rel(file)}:{line}: uses {rel} (Path(__file__)-relative), which "
                                               f"is not in the vendored snapshot")
            elif target.suffix == ".py":
                self.visit(target, roots, f"{self.rel(file)}:{line}")
        for lit, line in path_literals(tree):
            if lit.split("/")[0] in EXTERNAL_MODULES.get(self.ctx.job, {}):
                continue
            hits = [f for rel, f in self.rel_index.items() if rel == lit or rel.endswith("/" + lit)]
            if not hits:
                self.problem(file, lit, False,
                             f"{self.rel(file)}:{line}: loads {lit} at runtime, which is not in the vendored snapshot")
            else:
                for h in hits:
                    if h.suffix == ".py":
                        self.visit(h, roots + [h.parent], f"{self.rel(file)}:{line}")

    def package_of(self, file: Path, roots: list[Path]) -> str:
        for root in sorted(roots, key=lambda r: -len(str(r))):
            if root in file.parents:
                rel = file.relative_to(root).with_suffix("")
                parts = list(rel.parts)
                if parts[-1] == "__init__":
                    return ".".join(parts[:-1])
                return ".".join(parts[:-1])
        return ""

    def rel(self, p: Path) -> str:
        for base, label in ((self.ctx.code, "code"), (self.ctx.job_dir, ""), (REPRO_DIR, "repro")):
            try:
                r = p.relative_to(base).as_posix()
                return f"{label}/{r}" if label else r
            except ValueError:
                continue
        return str(p)


def iter_files(root: Path):
    for dirpath, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for f in files:
            yield Path(dirpath) / f


# ----------------------------------------------------------------------------------------------- shell scripts

SHELL_PY = re.compile(
    r'''(?:"\$\{?PY\}?"|\$\{?PY\}?|"\$\{?PYTHON\}?"|\$\{?PYTHON\}?|\bpython3?(?:\.\d+)?)'''  # interpreter
    r'''\s+(-m\s+[\w.]+|[^\s"'$;|&()]+\.py)'''  # -m module or script path
    r'''([^\n;|&]*)''')  # arguments up to the end of the simple command


def shell_python_calls(sh: Path) -> list[tuple[list[str], int]]:
    """Python invocations written in a bundled shell script (literal arguments only)."""
    calls = []
    for n, line in enumerate(sh.read_text(encoding="utf-8").splitlines(), 1):
        s = line.strip()
        if s.startswith("#"):
            continue
        for m in SHELL_PY.finditer(line):
            target = m.group(1).split()
            rest = m.group(2)
            rest = re.split(r"\s(?:>|2>|>>|<)\S*|\s\|\||\s&&|[;}]", rest)[0]
            try:
                args = shlex.split(rest)
            except ValueError:
                args = rest.split()
            calls.append((target + args, n))
    return calls


# ----------------------------------------------------------------------------------------------- driver

WEIGHT_SUFFIXES = (".pt", ".pth", ".ckpt", ".safetensors", ".bin")


def produced_files(ctx: JobContext, pys: list[Invocation]) -> set[Path] | None:
    """Files that the fetch steps of run.sh write (bundle paths after mapping); None if any step is opaque."""
    out: set[Path] = set()
    for inv in pys:
        a = inv.argv
        if not a:
            continue
        name = Path(a[0]).name
        opt = {a[i]: a[i + 1] for i in range(len(a) - 1) if a[i].startswith("--")}
        if name == "fetch_pinned_files.py" and "--manifest" in opt and "--dest" in opt:
            files = json.loads(Path(opt["--manifest"]).read_text(encoding="utf-8")).get("files", {})
            dest = Path(opt["--dest"])
            out |= {dest / rel for rel in files}
        elif a[:2] == ["-m", "ouroboros.weights"] and "fetch" in a and "--out" in opt:
            wj = ctx.code / "ouroboros" / "weights.json"
            meta = json.loads(wj.read_text(encoding="utf-8"))
            preset = opt.get("--preset")
            if preset:
                out |= {Path(opt["--out"]) / f["filename"] for f in meta["presets"][preset]["files"]}
            else:
                out |= {Path(opt["--out"]) / w["filename"] for w in meta["weights"].values()}
    return out


OUTPUT_OPTION = re.compile(r"^--(out|output|save|dest|export)([-_].*)?$")


def check_weight_args(ctx: JobContext, inv: Invocation, produced: set[Path]) -> list[str]:
    """A checkpoint path given on a command line must be fetched by run.sh, shipped in the bundle, or written by
    an earlier command (a value of an --out/--output/--save/--dest option, which is added to `produced`)."""
    errors = []
    argv = inv.argv[1:]
    for i, tok in enumerate(argv):
        if i and OUTPUT_OPTION.match(argv[i - 1].split("=", 1)[0]) and tok.endswith(WEIGHT_SUFFIXES):
            p = Path(tok) if Path(tok).is_absolute() else Path(inv.cwd or str(REPO_ROOT)) / tok
            produced.add(Path(os.path.normpath(str(p))))
    produced_norm = {Path(os.path.normpath(str(p))) for p in produced}
    for i, tok in enumerate(argv):
        if "$" in tok or not tok.endswith(WEIGHT_SUFFIXES):
            continue
        if i and OUTPUT_OPTION.match(argv[i - 1].split("=", 1)[0]):
            continue
        path = Path(tok) if Path(tok).is_absolute() else Path(inv.cwd or str(REPO_ROOT)) / tok
        path = Path(os.path.normpath(str(path)))
        if ctx.work not in path.parents:
            continue  # outputs under --out, or files in the repository
        if path in produced_norm or (ctx.resolve(str(path), None) or path).is_file():
            continue
        if any(str(path).startswith(str(o)) for o in (ctx.out,)):
            continue
        errors.append(f"{inv.origin}: {tok} is passed to {Path(inv.argv[0]).name if inv.argv else 'python'}, "
                      f"but no fetch step of run.sh produces it")
    return errors


def check_python(ctx: JobContext, inv: Invocation, closure: Closure, verbose: bool) -> list[str]:
    errors: list[str] = []
    argv = list(inv.argv)
    while argv and argv[0] in ("-u", "-B", "-O", "-OO", "-s", "-E", "-I", "-q") or (argv and argv[0].startswith("-W")):
        argv = argv[1:] if not argv[0] == "-W" else argv[2:]
    if not argv:
        return [f"{inv.origin}: python without a script"]
    pypath = [p for p in inv.env.get("PYTHONPATH", "").split(":") if p and "$" not in p]
    cwd = inv.cwd
    if argv[0] == "-c":
        code = argv[1] if len(argv) > 1 else ""
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return [f"{inv.origin}: python -c code does not parse: {exc}"]
        for mod, _n, _g, _l in module_imports(tree, ""):
            if mod.split(".")[0] not in STDLIB and not inv.literal_only:
                errors.append(f"{inv.origin}: python -c imports non-stdlib module {mod}")
        return errors
    if argv[0] == "-m" and len(argv) > 1 and argv[1] in ("pip", "venv", "ensurepip", "json.tool"):
        return []
    if argv[0] == "-m":
        mod, args = argv[1], argv[2:]
        roots = [ctx.resolve(p, cwd) for p in pypath + [cwd or str(REPO_ROOT)]]
        roots = [r for r in roots if r is not None]
        roots += [ctx.code, ctx.code / "src"]
        target = None
        for r in roots:
            cand = r.joinpath(*mod.split("."))
            for f in (cand.with_suffix(".py"), cand / "__main__.py"):
                if f.is_file():
                    target = f
                    break
            if target:
                break
        if target is None:
            top = mod.split(".")[0]
            if top in STDLIB or top in ctx.requirements:
                return []
            return [f"{inv.origin}: python -m {mod}: module not found in the vendored snapshot"]
        script_label = f"-m {mod}"
    else:
        script, args = argv[0], argv[1:]
        if "$" in script:
            return []
        if ctx.is_external(script, cwd):
            ctx.notes.append(f"external (cloned at runtime, not checked): {script}")
            return []
        target = ctx.resolve(script, cwd)
        if not target.is_file():
            return [f"{inv.origin}: script {script} does not exist in the bundle (looked for {closure.rel(target)})"]
        script_label = closure.rel(target)
        roots = [target.parent]
        roots += [r for r in (ctx.resolve(p, cwd) for p in pypath) if r is not None]
        if ctx.code in target.parents:
            roots += [ctx.code, ctx.code / "src"]
        if cwd:
            r = ctx.resolve(cwd, None)
            if r is not None:
                roots.append(r)
    try:
        tree = ast.parse(target.read_text(encoding="utf-8"))
    except SyntaxError as exc:
        return [f"{script_label}: syntax error: {exc}"]
    model = build_parser_model(tree)
    if model is None:
        if args and any(a.startswith("--") for a in args) and not inv.literal_only:
            ctx.notes.append(f"{script_label}: no argparse parser found; flags not checked")
    else:
        errors += check_args(script_label, model, args, inv.literal_only)
    closure.visit(target, [r for r in roots if r.exists()], inv.origin)
    if verbose:
        print(f"    checked {script_label} {' '.join(args)[:160]}")
    return errors


def check_job(job: str, verbose: bool = False) -> tuple[list[str], list[str], int]:
    job_dir = REPRO_DIR / job
    errors: list[str] = []
    n_cmds = 0
    modes = MODES.get(job, [[]])
    covered = {a for m in modes for a in m if a.startswith("--")}
    missing = run_sh_options(job_dir) - covered
    if missing:
        errors.append(f"run.sh options {sorted(missing)} are not exercised by check_entrypoints.MODES")
    notes: list[str] = []
    for mode in modes:
        with tempfile.TemporaryDirectory(prefix="repro-ep-") as td:
            tmp = Path(td)
            extra = [a.replace("{tmp}", td) for a in mode]
            try:
                cmds = dry_run_commands(job_dir, extra, tmp)
            except CheckError as exc:
                errors.append(str(exc))
                continue
            code = tmp / "bundle-code"
            if (job_dir / "code").is_dir():
                shutil.copytree(job_dir / "code", code, ignore=shutil.ignore_patterns(*SKIP_DIRS))
            else:
                code.mkdir()
            ctx = JobContext(job, job_dir, code, tmp / "work", tmp / "out")
            ctx.mappings.append((job_dir / "code", code))
            label = f"run.sh {' '.join(mode)}".strip()
            pys, others = collect_invocations(cmds, label)
            # First pass over non-Python commands: copies, clones, patches, requirements.
            for c in others:
                cwd = next((x[5:] for x in c if x.startswith("@cwd=")), None)
                c = [x for x in c if not x.startswith("@cwd=")]
                if c[0] == "cp" and len(c) >= 3:
                    srcs, dest = [x for x in c[1:-1] if not x.startswith("-")], Path(c[-1])
                    for s in srcs:
                        sp = Path(s)
                        if sp == job_dir / "code":
                            ctx.mappings.append((dest, code))
                        elif sp.exists() and dest.suffix == "":
                            ctx.mappings.append((dest / sp.name, sp))
                        elif "*" in s:
                            for g in sorted(Path(sp.parent).glob(sp.name)):
                                ctx.mappings.append((dest / g.name, g))
                elif c[0] == "git" and "clone" in c:
                    i = c.index("clone")
                    pos = [x for x in c[i + 1:] if not x.startswith("-")]
                    if len(pos) >= 2:
                        ctx.external.append(Path(pos[1]))
                elif c[0] == "patch":
                    d = c[c.index("-d") + 1] if "-d" in c else cwd
                    pf = c[c.index("-i") + 1] if "-i" in c else None
                    target = ctx.resolve(d, None) if d else None
                    if pf and target is not None and target == code:
                        r = subprocess.run(["patch", "-s", "-d", str(code), "-p1", "-i", pf],
                                           capture_output=True, text=True)
                        if r.returncode:
                            errors.append(f"{label}: patch {Path(pf).name} does not apply: {r.stdout}{r.stderr}")
                elif c[0].endswith("pip") or (len(c) > 2 and c[1:3] == ["-m", "pip"]):
                    toks = c[1:]
                    for i, t in enumerate(toks):
                        if t == "-r" and i + 1 < len(toks):
                            req = Path(toks[i + 1])
                            if req.is_file():
                                ctx.requirements |= requirement_imports(req)
                            else:
                                errors.append(f"{label}: requirements file {req} does not exist")
                        elif re.match(r"^[A-Za-z0-9_.-]+(\[[^\]]*\])?==", t):
                            ctx.requirements.update(import_names_for(re.split(r"[\[=]", t)[0]))
            # Requirements installed by vendored scripts themselves (for example Showcase run_lambda.sh).
            for req in code.rglob("requirements*.txt"):
                if req.parent == code or "showcase" in req.parts:
                    ctx.requirements |= requirement_imports(req)
            ctx.requirements = close_requirements(ctx.requirements)
            closure = Closure(ctx)
            produced = produced_files(ctx, pys)
            for inv in pys:
                n_cmds += 1
                errors += check_python(ctx, inv, closure, verbose)
                errors += check_weight_args(ctx, inv, produced)
            # Bundled shell scripts executed by run.sh (bash <file>.sh).
            for c in others:
                cwd = next((x[5:] for x in c if x.startswith("@cwd=")), None)
                c = [x for x in c if not x.startswith("@cwd=")]
                if c[0] in ("bash", "sh") and len(c) >= 2 and c[1].endswith(".sh"):
                    if ctx.is_external(c[1], cwd):
                        continue
                    sh = ctx.resolve(c[1], cwd)
                    if not sh.is_file():
                        errors.append(f"{label}: shell script {c[1]} does not exist in the bundle")
                        continue
                    sh_root = code if code in sh.parents else sh.parent
                    for argv, line in shell_python_calls(sh):
                        n_cmds += 1
                        inv = Invocation(argv, str(sh_root), {"PYTHONPATH": f"{sh_root}:{sh_root}/src"},
                                         f"{closure.rel(sh)}:{line}", literal_only=True)
                        errors += check_python(ctx, inv, closure, verbose)
            errors += closure.errors
            notes += closure.notes + ctx.notes
    return _dedupe(errors), _dedupe(notes), n_cmds


def _dedupe(messages: list[str]) -> list[str]:
    """The same finding reached in several run.sh modes is reported once."""
    seen, out = set(), []
    for m in messages:
        key = re.sub(r" <- run\.sh[^\]]*\]", "]", re.sub(r"^run\.sh[^:]*: ", "run.sh: ", m))
        key = re.sub(r"\[reached via run\.sh[^\]]*\]", "[reached via run.sh]", key)
        if key not in seen:
            seen.add(key)
            out.append(m)
    return sorted(out)


SELFTEST_ENTRY = """\
import argparse
import importlib.util
from pathlib import Path
import localpkg.present
from localpkg import missing_module_xyz
def run():
    from autolab_wire_missing import check  # function-level import of a module that is not vendored
spec = importlib.util.spec_from_file_location("x", Path(__file__).resolve().parents[1] / "helpers" / "absent.py")
THRESHOLDS = Path(__file__).resolve().parents[1] / "configs" / "absent_thresholds.yaml"
ap = argparse.ArgumentParser()
ap.add_argument("--data_dir")
ap.add_argument("--name", required=True)
ap.add_argument("--mode", choices=["a", "b"])
ap.add_argument("--ckpt")
ap.parse_args()
"""

SELFTEST_RUN = """\
#!/usr/bin/env bash
set -euo pipefail
JOB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$REPRO_COMMON_FOR_SELFTEST/lib.sh"
DRY_RUN=0; WORK_DIR=/tmp; OUT_DIR=/tmp
while [ $# -gt 0 ]; do
  case "$1" in --dry-run) DRY_RUN=1; shift ;; --work) WORK_DIR="$2"; shift 2 ;; --out) OUT_DIR="$2"; shift 2 ;;
    *) exit 2 ;; esac
done
run_or_echo cp -a "$JOB_DIR/code" "$WORK_DIR/src"
CKPT="$WORK_DIR/w/model.pt"
run_or_echo bash -c "cd '$WORK_DIR/src' && python3 scripts/entry.py --data /x --mode c --bogus 1 --ckpt '$CKPT'"
run_or_echo python3 "$WORK_DIR/src/scripts/not_there.py"
"""

SELFTEST_EXPECT = [
    "missing_module_xyz is not defined in the vendored",
    "imports 'autolab_wire_missing'",
    "loads helpers/absent.py at runtime",
    "uses configs/absent_thresholds.yaml (Path(__file__)-relative)",
    "--data is not an option; argparse would prefix-match it to --data_dir",
    "unrecognized argument --bogus",
    "'c' is not one of ['a', 'b']",
    "required option --name is missing",
    "script " ,  # not_there.py
    "model.pt is passed to entry.py, but no fetch step of run.sh produces it",
]


def selftest() -> int:
    """Build a deliberately broken job in a temporary directory and require every defect to be reported."""
    global REPRO_DIR
    saved = REPRO_DIR
    with tempfile.TemporaryDirectory(prefix="repro-ep-selftest-") as td:
        root = Path(td)
        job = root / "selftest-job"
        (job / "code" / "scripts").mkdir(parents=True)
        (job / "code" / "localpkg").mkdir()
        (job / "code" / "localpkg" / "__init__.py").write_text("")
        (job / "code" / "localpkg" / "present.py").write_text("X = 1\n")
        (job / "code" / "scripts" / "entry.py").write_text(SELFTEST_ENTRY)
        (job / "run.sh").write_text(SELFTEST_RUN)
        os.environ["REPRO_COMMON_FOR_SELFTEST"] = str(Path(__file__).resolve().parent)
        REPRO_DIR = root
        try:
            errors, _notes, _n = check_job("selftest-job")
        finally:
            REPRO_DIR = saved
    text = "\n".join(errors)
    missed = [e for e in SELFTEST_EXPECT if e not in text]
    if "not_there.py does not exist" not in text:
        missed.append("not_there.py does not exist")
    if missed:
        print("  FAIL selftest: defects not detected: " + "; ".join(missed))
        print("\n".join("    got: " + e for e in errors))
        return 1
    print(f"  PASS selftest: all {len(SELFTEST_EXPECT)} planted defects detected")
    return 0


def main(argv: list[str] | None = None) -> int:
    if sys.version_info < (3, 10):
        print("check_entrypoints.py needs Python 3.10 or newer (sys.stdlib_module_names)", file=sys.stderr)
        return 2
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs", nargs="*", help="job directories (default: all)")
    ap.add_argument("--selftest", action="store_true", help="only run the planted-defect self-test")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--json", help="write per-job results to this file")
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()
    jobs = args.jobs or JOBS
    failed = selftest() if not args.jobs else 0
    results = {}
    for job in jobs:
        if job not in JOBS:
            print(f"unknown job {job}", file=sys.stderr)
            return 2
        errors, notes, n = check_job(job, args.verbose)
        results[job] = {"errors": errors, "notes": notes, "python_commands": n}
        status = "PASS" if not errors else "FAIL"
        print(f"  {status} {job}: {n} Python command(s) checked, {len(errors)} error(s), {len(notes)} note(s)")
        for e in errors:
            print(f"    ERROR {e}")
        if args.verbose:
            for nt in notes:
                print(f"    note  {nt}")
        failed += bool(errors)
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

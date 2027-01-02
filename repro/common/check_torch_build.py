#!/usr/bin/env python3
"""Fail unless the running interpreter has exactly the expected torch build (run inside a job venv).

    <venv>/bin/python repro/common/check_torch_build.py --expect 2.14.0+cu126 --requirements <job>/env/requirements.txt

Checks, in order:
  1. torch.__version__ equals --expect, including the local version (+cu126, +cu128, +cu130, +cpu);
  2. torch.version.cuda matches the CUDA tag of --expect (cu126 -> 12.6, cu130 -> 13.0);
  3. when the requirements pin torchvision: the installed version matches the pin and imports, and it was built
     for the same CUDA major version as torch;
  4. when a GPU is visible: its compute capability is covered by the build's compiled architectures (SASS of the
     same major version and an equal or lower minor version, or PTX of an equal or lower version). Otherwise
     kernels would fail later with "no kernel image is available for execution on the device".
Prints one JSON line with the measured facts. Exit code 0 only if every check passes.
"""

from __future__ import annotations

import argparse
import json
import re
import sys


def cuda_of_tag(tag: str) -> str | None:
    m = re.fullmatch(r"cu(\d+)(\d)", tag)
    if m:
        return f"{int(m.group(1))}.{m.group(2)}"
    if tag == "cpu":
        return None
    raise SystemExit(f"unknown torch local version tag {tag!r}")


def pinned(requirements: str | None, name: str) -> str | None:
    if not requirements:
        return None
    for line in open(requirements, encoding="utf-8"):
        m = re.match(rf"^{re.escape(name)}==([^\s;#]+)", line.strip(), flags=re.IGNORECASE)
        if m:
            return m.group(1)
    return None


def arch_supported(cap: tuple[int, int], arch_flags: list[str]) -> bool:
    major, minor = cap
    for flag in arch_flags:
        m = re.fullmatch(r"(sm|compute)_(\d+)(\d)a?", flag)
        if not m:
            continue
        kind, fmaj, fmin = m.group(1), int(m.group(2)), int(m.group(3))
        if kind == "sm" and fmaj == major and fmin <= minor:
            return True
        if kind == "compute" and (fmaj, fmin) <= (major, minor):
            return True
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--expect", required=True, help="exact torch.__version__, for example 2.14.0+cu126")
    ap.add_argument("--requirements", help="requirements file (used for the torchvision pin)")
    args = ap.parse_args()

    import torch

    errors: list[str] = []
    facts: dict = {"torch": torch.__version__, "torch_cuda": torch.version.cuda}
    if torch.__version__ != args.expect:
        errors.append(f"torch.__version__ is {torch.__version__}, expected {args.expect}")
    tag = args.expect.split("+", 1)[1] if "+" in args.expect else ""
    want_cuda = cuda_of_tag(tag) if tag else None
    if tag and torch.version.cuda != want_cuda:
        errors.append(f"torch.version.cuda is {torch.version.cuda}, expected {want_cuda}")
    arch_flags = torch.cuda.get_arch_list() if torch.cuda.is_available() else []
    if not arch_flags and torch.version.cuda:
        arch_flags = torch._C._cuda_getArchFlags().split()
    facts["arch_flags"] = arch_flags

    tv_pin = pinned(args.requirements, "torchvision")
    if tv_pin:
        try:
            import torchvision
        except Exception as exc:  # torchvision raises at import when its CUDA build does not match torch
            errors.append(f"import torchvision failed: {type(exc).__name__}: {exc}")
        else:
            facts["torchvision"] = torchvision.__version__
            want = tv_pin if "+" in tv_pin else tv_pin + "+"
            if not (torchvision.__version__ == tv_pin or torchvision.__version__.startswith(want)):
                errors.append(f"torchvision is {torchvision.__version__}, pinned {tv_pin}")
            tv_cuda = getattr(getattr(torchvision, "version", None), "cuda", None)
            if isinstance(tv_cuda, int):  # torchvision reports e.g. 12060 for CUDA 12.6
                tv_cuda = f"{tv_cuda // 1000}.{tv_cuda % 1000 // 10}"
            facts["torchvision_cuda"] = tv_cuda
            if torch.version.cuda and tv_cuda and tv_cuda.split(".")[0] != torch.version.cuda.split(".")[0]:
                errors.append(f"torchvision CUDA {tv_cuda} and torch CUDA {torch.version.cuda} differ in major version")

    if torch.cuda.is_available():
        cap = torch.cuda.get_device_capability(0)
        facts["gpu"] = torch.cuda.get_device_name(0)
        facts["gpu_capability"] = f"sm_{cap[0]}{cap[1]}"
        if not arch_supported(cap, arch_flags):
            errors.append(f"GPU {facts['gpu']} (sm_{cap[0]}{cap[1]}) is not covered by this torch build "
                          f"(compiled for {' '.join(arch_flags)}); see repro/README.md, GPU architectures")
    else:
        facts["gpu"] = None
    print(json.dumps(facts))
    for e in errors:
        print(f"check_torch_build: {e}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())

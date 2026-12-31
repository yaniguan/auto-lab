#!/usr/bin/env python3
"""Offline check of the torch/CUDA pins of every job (standard library only).

    python3 repro/common/check_env_pins.py

For every job whose run.sh calls make_venv:
  * the expected torch build is exact, including the local version (2.14.0+cu126, 2.11.0+cu128, 2.14.0+cu130):
    either the requirements file pins it, or run.sh passes it to make_venv (the Showcase lock pins the PyPI
    wheel torch==2.14.0, which is the CUDA 13.0 build);
  * a pinned torchvision is built for the same CUDA tag as torch (or, without a local version, torch has none);
  * the build is listed in the GPU architecture table of repro/README.md (BUILDS below) and that table matches.
It also unit-tests check_torch_build.arch_supported (which GPUs a set of compiled architectures can run).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

COMMON = Path(__file__).resolve().parent
REPRO_DIR = COMMON.parent
sys.path.insert(0, str(COMMON))
from check_torch_build import arch_supported  # noqa: E402

# Measured with torch._C._cuda_getArchFlags() on the installed wheels (see repro/README.md).
BUILDS = {
    "2.14.0+cu126": ["sm_50", "sm_60", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90"],
    "2.11.0+cu128": ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"],
    "2.14.0+cu130": ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"],
}

# GPUs named in the job documentation -> compute capability.
GPUS = {"V100": (7, 0), "RTX 2080 Ti": (7, 5), "A100": (8, 0), "RTX A6000": (8, 6), "L40S": (8, 9),
        "H100": (9, 0), "RTX PRO 6000 Blackwell": (12, 0)}

# Documented hardware per job (repro/README.md job matrix); every GPU must be supported by the job's build.
JOB_GPUS = {
    "a3-labdojo-qwen3-lora": ["RTX A6000"],
    "b1-wignerflow-rescoring": ["RTX A6000"],
    "b11-gdpo-trajectory": ["RTX A6000"],
    "showcase-scientist-ckpt": ["H100"],
    "ouroboros-ocsr-steerable": ["V100", "RTX A6000"],
    "ylm-equivariant-v0": ["V100", "RTX A6000"],
    "twinstep-protocol-packing": ["RTX 2080 Ti"],
    "lab-ears-wlp-scibert": ["L40S"],
}


def pin(req: Path, name: str) -> str | None:
    for line in req.read_text(encoding="utf-8").splitlines():
        m = re.match(rf"^{re.escape(name)}==([^\s;#]+)", line.strip(), flags=re.IGNORECASE)
        if m:
            return m.group(1)
    return None


def main() -> int:
    errors: list[str] = []
    # arch_supported unit tests: same-major SASS with a lower minor runs; another major never does.
    cases = [((7, 0), BUILDS["2.14.0+cu126"], True), ((7, 0), BUILDS["2.11.0+cu128"], False),
             ((8, 9), ["sm_80", "sm_86"], True), ((12, 0), BUILDS["2.14.0+cu126"], False),
             ((10, 0), ["sm_90", "compute_90"], True), ((9, 0), ["sm_80"], False)]
    for cap, flags, want in cases:
        if arch_supported(cap, flags) != want:
            errors.append(f"arch_supported({cap}, {flags}) != {want}")

    readme = (REPRO_DIR / "README.md").read_text(encoding="utf-8")
    for build, archs in BUILDS.items():
        row = next((ln for ln in readme.splitlines() if ln.startswith(f"| `{build}` |") and "sm_" in ln), None)
        if row is None:
            errors.append(f"repro/README.md has no GPU architecture row for torch {build}")
        elif " ".join(archs) not in row:
            errors.append(f"repro/README.md row for {build} does not list {' '.join(archs)}")

    n = 0
    for job, gpus in JOB_GPUS.items():
        run_sh = (REPRO_DIR / job / "run.sh").read_text(encoding="utf-8")
        m = re.search(r'^make_venv[ \t]+"\$VENV_DIR"[ \t]+"\$JOB_DIR/([^"]+)"(?:[ \t]+(\S+))?', run_sh,
                      flags=re.MULTILINE)
        if not m:
            errors.append(f"{job}: run.sh does not call make_venv")
            continue
        req = REPRO_DIR / job / m.group(1)
        torch_pin = pin(req, "torch")
        expected = m.group(2) or torch_pin
        if not torch_pin or not expected or "+" not in expected:
            errors.append(f"{job}: torch build is not exact (pin {torch_pin!r}, make_venv expects {m.group(2)!r})")
            continue
        if "+" in torch_pin and torch_pin != expected:
            errors.append(f"{job}: requirements pin torch=={torch_pin} but make_venv expects {expected}")
        if expected not in BUILDS:
            errors.append(f"{job}: torch {expected} has no measured architecture list in check_env_pins.BUILDS")
            continue
        tag = expected.split("+", 1)[1]
        tv = pin(req, "torchvision")
        if tv and "+" in torch_pin and not tv.endswith("+" + tag):
            errors.append(f"{job}: torchvision=={tv} is not the {tag} build that matches torch=={torch_pin}")
        for gpu in gpus:
            if not arch_supported(GPUS[gpu], BUILDS[expected]):
                errors.append(f"{job}: documented GPU {gpu} (sm_{GPUS[gpu][0]}{GPUS[gpu][1]}) is not supported "
                              f"by torch {expected} ({' '.join(BUILDS[expected])})")
        n += 1
    for e in errors:
        print(f"  FAIL {e}")
    if errors:
        return 1
    print(f"  PASS {n} job environments pin an exact torch build that supports their documented GPUs; "
          f"{len(cases)} arch_supported cases; README architecture table matches")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

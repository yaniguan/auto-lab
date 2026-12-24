"""Regression tests for the declared optional dependency extras (issue #28)."""

from __future__ import annotations

import re
from pathlib import Path

from autolab.catalog import REPO_ROOT

PYPROJECT = REPO_ROOT / "pyproject.toml"


def _extra_requirements(extra: str) -> list[str]:
    """Return the requirement strings of one `[project.optional-dependencies]` entry.

    Parsed with a regex rather than `tomllib` so the test also runs on Python 3.10.
    """
    lines = PYPROJECT.read_text(encoding="utf-8").splitlines()
    block: list[str] = []
    collecting = False
    for line in lines:
        if not collecting:
            if re.match(rf"^{re.escape(extra)}\s*=\s*\[", line):
                collecting = True
                block.append(line.split("[", 1)[1])
                if line.rstrip().endswith("]"):
                    break
            continue
        if line.strip() == "]":
            break
        block.append(line)
    assert collecting, f"Extra {extra!r} not declared in pyproject.toml"
    return re.findall(r"\"([^\"]+)\"", "\n".join(block))


def test_dev_and_opentrons_extras_are_jointly_satisfiable() -> None:
    """`opentrons` pins `jsonschema<4.18`, so `dev` must not require a newer jsonschema."""
    jsonschema_pins = [
        req for req in _extra_requirements("dev") if req.replace(" ", "").startswith("jsonschema")
    ]
    assert jsonschema_pins, "dev extra no longer pins jsonschema; update this test"
    for pin in jsonschema_pins:
        lower_bounds = re.findall(r">=\s*(\d+)\.(\d+)", pin)
        assert lower_bounds, f"Unexpected jsonschema pin {pin!r}"
        for major, minor in lower_bounds:
            assert (int(major), int(minor)) <= (4, 17), (
                f"jsonschema lower bound {pin!r} makes `.[dev,opentrons]` unresolvable "
                "because every opentrons>=8.0 release pins jsonschema<4.18"
            )


def test_opentrons_extra_is_pinned_to_the_tested_simulator_range() -> None:
    """opentrons 10.x breaks the differential tests at import time on Python 3.11."""
    assert _extra_requirements("opentrons") == ["opentrons>=8.8,<8.9"]


def test_no_stale_real_data_extra_is_advertised() -> None:
    """The simulator extra is named `opentrons`; `real-data` never existed."""
    this_file = Path(__file__).resolve()
    for folder in ("autolab", "docs", "benchmarks", "tests"):
        for path in sorted((REPO_ROOT / folder).rglob("*")):
            if path.suffix not in {".py", ".md"} or not path.is_file():
                continue
            if path.resolve() == this_file:  # this test names the stale extra itself
                continue
            text = path.read_text(encoding="utf-8")
            assert "real-data" not in text, f"Stale `real-data` extra referenced in {path}"

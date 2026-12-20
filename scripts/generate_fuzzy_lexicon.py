"""Generate Python and Lean 4 fuzzy lexicon modules from `catalog/fuzzy_lexicon_v1.json`.

Usage:
    python scripts/generate_fuzzy_lexicon.py           # write generated files
    python scripts/generate_fuzzy_lexicon.py --check   # verify generated files are in sync (CI gate)
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
LEXICON_JSON = REPO_ROOT / "catalog" / "fuzzy_lexicon_v1.json"
OUT_PY = REPO_ROOT / "autolab" / "protocol" / "lexicon_generated.py"
OUT_LEAN = REPO_ROOT / "lean" / "AutoLabLean" / "LexiconGenerated.lean"


def _canonical_sha256(raw_bytes: bytes) -> str:
    return hashlib.sha256(raw_bytes.replace(b"\r\n", b"\n")).hexdigest()


def _py_repr_ascii(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=True, sort_keys=False)


def render_python_module(data: dict[str, Any], digest: str) -> str:
    lines = [
        '"""Auto-generated from `catalog/fuzzy_lexicon_v1.json` — DO NOT EDIT MANUALLY.',
        "",
        "Regenerate with: `python scripts/generate_fuzzy_lexicon.py`",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        f'LEXICON_VERSION: str = {_py_repr_ascii(data["schema_version"])}',
        f'LEXICON_SHA256: str = "{digest}"',
        "",
        "# Tuple format: (supp_lo, core_lo, core_hi, supp_hi, unit, label, context)",
        "CORE_LEXICON_SPECS: dict[str, tuple[int, int, int, int, str, str, str]] = {",
    ]
    for key, spec in data["core_entries"].items():
        tup = (
            int(spec["supp_lo"]),
            int(spec["core_lo"]),
            int(spec["core_hi"]),
            int(spec["supp_hi"]),
            spec["unit"],
            spec["label"],
            spec["context"],
        )
        lines.append(f'    "{key}": {tup!r},')
    lines.append("}")
    lines.append("")
    lines.append("EXTENDED_LEXICON_SPECS: dict[str, tuple[int, int, int, int, str, str, str]] = {")
    for key, spec in data["extended_entries"].items():
        tup = (
            int(spec["supp_lo"]),
            int(spec["core_lo"]),
            int(spec["core_hi"]),
            int(spec["supp_hi"]),
            spec["unit"],
            spec["label"],
            spec["context"],
        )
        lines.append(f'    "{key}": {tup!r},')
    lines.append("}")
    lines.append("")
    lines.append(
        "ALL_LEXICON_SPECS: dict[str, tuple[int, int, int, int, str, str, str]] = {\n"
        "    **CORE_LEXICON_SPECS,\n"
        "    **EXTENDED_LEXICON_SPECS,\n"
        "}"
    )
    lines.append("")
    lines.append("LEXICON_ALIASES: dict[str, str] = {")
    for section in ("core_entries", "extended_entries"):
        for key, spec in data[section].items():
            for alias in (*spec.get("en_aliases", ()), *spec.get("zh_aliases", ())):
                lines.append(f"    {_py_repr_ascii(alias)}: {_py_repr_ascii(key)},")
    lines.append("}")
    lines.append("")
    lines.append("CARGO_FRAGILITY_MAX_SHEAR_S_INV: dict[str, int] = {")
    for k, v in data["cargo_fragility_max_shear_s_inv"].items():
        lines.append(f'    "{k}": {int(v)},')
    lines.append("}")
    lines.append("")
    lines.append("SOLVENT_BOILING_POINTS_DECI_C: dict[str, int] = {")
    for k, v in data["solvent_boiling_points_deci_c"].items():
        lines.append(f'    "{k}": {int(v)},')
    lines.append("}")
    lines.append("")
    lines.append("VAGUE_FAIL_CLOSED_TERMS: dict[str, tuple[str, ...]] = {")
    for cat, terms in data["vague_fail_closed_terms"].items():
        rendered = ", ".join(_py_repr_ascii(t) for t in terms)
        lines.append(f'    "{cat}": ({rendered}),')
    lines.append("}")
    lines.append("")
    return "\n".join(lines)


def _lean_int(v: int) -> str:
    return f"({v} : Int)" if v < 0 else str(v)


def render_lean_module(data: dict[str, Any], digest: str) -> str:
    lines = [
        "import AutoLabLean.FuzzyIR",
        "/-!",
        "# AutoLabLean.LexiconGenerated",
        "",
        "Auto-generated from `catalog/fuzzy_lexicon_v1.json` -- DO NOT EDIT MANUALLY.",
        f"Schema: `{data['schema_version']}`",
        f"SHA-256: `{digest}`",
        "-/",
        "",
        "namespace AutoLabLean.LexiconGenerated",
        "",
        "open AutoLabLean.FuzzyIR",
        "",
        f'def lexiconVersion : String := "{data["schema_version"]}"',
        f'def lexiconSha256 : String := "{digest}"',
        "",
    ]
    all_keys: list[str] = []
    for section in ("core_entries", "extended_entries"):
        for key, spec in data[section].items():
            a, b, c, d = (
                int(spec["supp_lo"]),
                int(spec["core_lo"]),
                int(spec["core_hi"]),
                int(spec["supp_hi"]),
            )
            lbl = spec["label"]
            lines.append(f"def {key} : FuzzyVal :=")
            lines.append(
                f'  {{ suppLo := {_lean_int(a)}, coreLo := {_lean_int(b)}, '
                f'coreHi := {_lean_int(c)}, suppHi := {_lean_int(d)}, label := "{lbl}" }}'
            )
            lines.append("")
            all_keys.append(key)

    conj = " ∧\n    ".join(f"{k}.wfB = true" for k in all_keys)
    lines.extend(
        [
            "theorem all_generated_lexicon_entries_well_formed :",
            f"    {conj} := by",
            "  decide",
            "",
            "end AutoLabLean.LexiconGenerated",
            "",
        ]
    )
    return "\n".join(lines)


def _validate_lexicon(data: dict[str, Any]) -> None:
    if data.get("schema_version") != "fuzzy-lexicon/v1":
        raise ValueError(f"Unsupported schema_version: {data.get('schema_version')!r}")
    seen: set[str] = set()
    for section in ("core_entries", "extended_entries"):
        for key, spec in data[section].items():
            if key in seen:
                raise ValueError(f"Duplicate lexicon key: {key!r}")
            seen.add(key)
            a, b, c, d = (
                int(spec["supp_lo"]),
                int(spec["core_lo"]),
                int(spec["core_hi"]),
                int(spec["supp_hi"]),
            )
            if not (a <= b <= c <= d):
                raise ValueError(f"Malformed trapezoid for {key}: ({a}, {b}, {c}, {d})")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="Fail if generated outputs differ from disk.")
    args = ap.parse_args(argv)

    raw_bytes = LEXICON_JSON.read_bytes()
    data = json.loads(raw_bytes.decode("utf-8"))
    _validate_lexicon(data)
    digest = _canonical_sha256(raw_bytes)

    py_src = render_python_module(data, digest)
    lean_src = render_lean_module(data, digest)

    if args.check:
        stale: list[str] = []
        for path, expected in ((OUT_PY, py_src), (OUT_LEAN, lean_src)):
            if not path.is_file():
                stale.append(f"missing: {path}")
            else:
                cur = path.read_text(encoding="utf-8").replace("\r\n", "\n")
                if cur != expected.replace("\r\n", "\n"):
                    stale.append(f"out-of-sync: {path}")
        if stale:
            print("Lexicon generation check failed:\n  " + "\n  ".join(stale), file=sys.stderr)
            return 1
        print(f"OK: {data['schema_version']} ({digest[:12]}) generated files are in sync.")
        return 0

    OUT_PY.write_text(py_src, encoding="utf-8", newline="\n")
    OUT_LEAN.write_text(lean_src, encoding="utf-8", newline="\n")
    print(f"Generated {OUT_PY} and {OUT_LEAN} from {LEXICON_JSON.name} ({digest[:12]}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

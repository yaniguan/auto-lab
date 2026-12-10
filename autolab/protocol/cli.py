"""``autolab protocol``: density reports and rule-based parsing of free-text protocols."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from autolab.protocol.density import density_files, write_jsonl


def _cmd_density(args: argparse.Namespace) -> int:
    reports, rows, summary = density_files(args.files)
    if args.out:
        write_jsonl(reports, args.out)
    if args.steps_out:
        write_jsonl(rows, args.steps_out)
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_parse(args: argparse.Namespace) -> int:
    from dataclasses import asdict

    from autolab.protocol.rule_parser import parse_quantities

    text = Path(args.file).read_text(encoding="utf-8") if args.file != "-" else sys.stdin.read()
    print(json.dumps([asdict(q) for q in parse_quantities(text)], indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="autolab protocol", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("density", help="Physical-action density, padding needs and cleaning per protocol.")
    p.add_argument("files", nargs="+")
    p.add_argument("--out", help="Write per-protocol density reports as JSONL.")
    p.add_argument("--steps-out", help="Write cleaned/enriched step rows as JSONL.")
    p.set_defaults(fn=_cmd_density)
    p = sub.add_parser("parse", help="Extract unit-normalized quantities from a free-text protocol ('-' for stdin).")
    p.add_argument("file")
    p.set_defaults(fn=_cmd_parse)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.fn(args) or 0)

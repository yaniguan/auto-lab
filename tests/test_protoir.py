import json
from dataclasses import replace
from pathlib import Path

import pytest

from autolab.protocol_repair import RepairProgram
from autolab.protoir import (Hole, Span, environment_expect, from_lean, from_render, from_repair_program, tampered,
                             to_lean, to_repair_steps)

REFS = Path(__file__).resolve().parents[1] / "benchmarks" / "results" / "protocol_repair_references.json"


def _refs():
    for r in json.loads(REFS.read_text())["references"]:
        yield r["protocol_id"], RepairProgram(r["pip_min"], r["pip_max"], r["proto_hash"], tuple(r["failed_hashes"]),
                                              tuple(r["wells"]), tuple(tuple(s) for s in r["steps"]))


def test_35_references():
    assert len(list(_refs())) == 35


@pytest.mark.parametrize("pid, prog", list(_refs()))
def test_round_trip_through_lean_source(pid, prog):
    ir = from_repair_program(prog, pid)
    assert from_lean(to_lean(ir)) == ir
    assert to_repair_steps(ir) == prog.steps
    assert len(ir.source) == len(ir.steps)


def test_round_trip_keeps_holes():
    pid, prog = next(iter(_refs()))
    ir = replace(from_repair_program(prog, pid), holes=(Hole("endpoint", "turbidity_below_threshold", 300, Span(0, 4)),
                                                        Hole("tacit", "", 0, Span(5, 9))))
    assert from_lean(to_lean(ir)) == ir


def test_render_parser_matches_ir():
    pid, prog = next(iter(_refs()))
    ir = from_repair_program(prog, pid)
    lines = [f"P|{ir.name}|{ir.pip_min}|{ir.pip_max}|{ir.source_len}"]
    lines += [f"W|{w.id}|{w.vol}|{w.cap}|{w.dead}|{w.sol}|{int(w.buf)}|{int(w.samp)}|{int(w.frozen)}|{int(w.sealed)}"
              for w in ir.wells]
    lines += [f"S|{' '.join([s.op, *map(str, s.args)])}|{s.resource}|{s.src.lo}|{s.src.hi}" for s in ir.steps]
    lines += [f"E|{e.well}|{e.vol}|{e.sol}|{int(e.samp)}" for e in ir.expect]
    lines += [f"O|{' '.join([o.op, *map(str, o.args)])}|{o.src.lo}|{o.src.hi}" for o in ir.source]
    lines.append("CHECK|true")
    back, verdict = from_render("\n".join(lines))
    assert back == ir and verdict is True


def test_expect_is_environment_owned():
    pid, prog = next(iter(_refs()))
    ir = from_repair_program(prog, pid)
    assert ir.expect == environment_expect(prog)


def test_tampered_variants_change_the_plan():
    pid, prog = next(iter(_refs()))
    ir = from_repair_program(prog, pid)
    for name, bad in tampered(ir).items():
        assert bad != ir, name

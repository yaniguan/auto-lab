"""ProtoIR v0: typed protocol IR with source spans, typed holes, assumptions and an environment-owned
expect block, lowered to Lean 4 without dropping fields.

The earlier Lean TSV wire format (protocol_dag.to_lean_tsv_line) left out volume, temperature and
reagent. Here every field reaches Lean, Lean re-renders the elaborated term, and the round trip
IR -> Lean -> IR must be the identity.

Provenance rules:
- every step has a span into the source text (one source line per step for REHEARSAL_CAP programs);
- a hole (tacit / endpoint / judgment) keeps its span; an endpoint hole needs a sensor obligation,
  and a timeout of 0 means it needs human confirmation;
- `expect` is computed by the environment from its own replay of the reference program and is never
  parsed from a candidate.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Sequence

from autolab.protocol_repair import RepairProgram, format_steps, parse_steps
from autolab.rehearsal_capabilities import replay_cap_rehearsal

_XFER_KIND = {"xfer": 0, "xfera": 1, "xferb": 2}
_KIND_XFER = {v: k for k, v in _XFER_KIND.items()}
_RESOURCE = {"pick": "pipette", "drop": "pipette", "xfer": "pipette", "mix": "pipette", "ret": "pipette",
             "waste": "pipette", "inc": "incubator", "seal": "sealer", "thaw": "thaw_station"}


@dataclass(frozen=True)
class Span:
    lo: int
    hi: int


@dataclass(frozen=True)
class Well:
    id: int
    vol: int
    cap: int
    dead: int
    sol: int
    buf: bool
    samp: bool
    frozen: bool
    sealed: bool


@dataclass(frozen=True)
class Step:
    op: str  # pick drop xfer mix inc ret waste seal thaw
    args: tuple[int, ...]  # xfer: (kind, src, dst, vol); mix: (well, vol, reps); inc: (well, temp, secs); ...
    resource: str
    src: Span


@dataclass(frozen=True)
class Hole:
    kind: str  # tacit | endpoint | judgment
    obligation: str
    timeout_s: int
    src: Span


@dataclass(frozen=True)
class Expect:
    well: int
    vol: int
    sol: int
    samp: bool


@dataclass(frozen=True)
class SourceItem:
    op: str
    args: tuple[int, ...]
    src: Span


@dataclass(frozen=True)
class ProtoIR:
    name: str
    pip_min: int
    pip_max: int
    source_len: int
    wells: tuple[Well, ...]
    steps: tuple[Step, ...]
    holes: tuple[Hole, ...] = ()
    expect: tuple[Expect, ...] = ()
    source: tuple[SourceItem, ...] = ()
    assumptions: tuple[dict[str, Any], ...] = field(default=(), compare=False)


def canonical_resource(op: str) -> str:
    return _RESOURCE[op]


def source_text(program: RepairProgram) -> str:
    """The source a REHEARSAL_CAP reference is checked against: one step per line."""
    return format_steps(program.steps).replace(";", "\n")


def environment_expect(program: RepairProgram) -> tuple[Expect, ...]:
    """Expected final state from the environment's own replay of the reference."""
    wmap = replay_cap_rehearsal(program.pip_min, program.pip_max, program.proto_hash, program.failed_hashes,
                                program.wells, program.steps)[1]
    return tuple(Expect(int(w), int(s["vol"]), int(s.get("soluteAmt", 0)), bool(s.get("hasSample", False)))
                 for w, s in sorted(wmap.items()))


def _step(st: Sequence[Any], span: Span) -> Step:
    op = st[0]
    if op in _XFER_KIND:
        return Step("xfer", (_XFER_KIND[op], int(st[1]), int(st[2]), int(st[3])), "pipette", span)
    return Step(op, tuple(int(x) for x in st[1:]), canonical_resource(op), span)


def from_repair_program(program: RepairProgram, name: str) -> ProtoIR:
    text = source_text(program)
    spans, pos = [], 0
    for line in text.split("\n"):
        spans.append(Span(pos, pos + len(line)))
        pos += len(line) + 1
    wells = tuple(Well(int(w["wellId"]), int(w["vol"]), int(w["cap"]), int(w["deadVol"]), int(w["soluteAmt"]),
                       bool(w["hasBuffer"]), bool(w["hasSample"]), bool(w["frozen"]), bool(w["sealed"]))
                  for w in program.wells)
    steps = tuple(_step(st, sp) for st, sp in zip(program.steps, spans))
    return ProtoIR(name, program.pip_min, program.pip_max, len(text), wells, steps, (), environment_expect(program),
                   environment_source(text))


def environment_source(text: str) -> tuple[SourceItem, ...]:
    """Instructions parsed by the environment from the source text, with their spans."""
    out, pos = [], 0
    for line in text.split("\n"):
        parsed = parse_steps(line)
        if parsed:
            st = _step(parsed[0], Span(pos, pos + len(line)))
            out.append(SourceItem(st.op, st.args, st.src))
        pos += len(line) + 1
    return tuple(out)


def to_repair_steps(ir: ProtoIR) -> tuple[tuple[Any, ...], ...]:
    out = []
    for st in ir.steps:
        if st.op == "xfer":
            k, a, b, v = st.args
            out.append((_KIND_XFER[k], a, b, v))
        else:
            out.append((st.op, *st.args))
    return tuple(out)


# ---------------------------------------------------------------- Lean lowering
def _b(x: bool) -> str:
    return "true" if x else "false"


def _lean_str(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _lean_op(st: Step) -> str:
    a = " ".join(str(x) for x in st.args)
    return f"(.{st.op} {a})" if a else f".{st.op}"


def to_lean(ir: ProtoIR, module: str = "inst") -> str:
    wells = ",\n    ".join(f"⟨{w.id}, {w.vol}, {w.cap}, {w.dead}, {w.sol}, {_b(w.buf)}, {_b(w.samp)}, "
                           f"{_b(w.frozen)}, {_b(w.sealed)}⟩" for w in ir.wells)
    steps = ",\n    ".join(f"⟨{_lean_op(s)}, {_lean_str(s.resource)}, ⟨{s.src.lo}, {s.src.hi}⟩⟩" for s in ir.steps)
    holes = ",\n    ".join(f"⟨.{h.kind}, {_lean_str(h.obligation)}, {h.timeout_s}, ⟨{h.src.lo}, {h.src.hi}⟩⟩"
                           for h in ir.holes)
    expect = ",\n    ".join(f"⟨{e.well}, {e.vol}, {e.sol}, {_b(e.samp)}⟩" for e in ir.expect)
    source = ",\n    ".join(f"⟨⟨{it.src.lo}, {it.src.hi}⟩, {_lean_op(Step(it.op, it.args, '', it.src))}⟩"
                            for it in ir.source)
    return (
        "import AutoLabLean.ProtoIR\n"
        "open AutoLabLean.ProtoIR\n"
        "set_option maxRecDepth 200000\n"
        "set_option maxHeartbeats 0\n\n"
        f"def {module} : Protocol := {{\n"
        f"  name := {_lean_str(ir.name)}, pipMin := {ir.pip_min}, pipMax := {ir.pip_max}, "
        f"sourceLen := {ir.source_len},\n"
        f"  wells := [\n    {wells}],\n"
        f"  steps := [\n    {steps}],\n"
        f"  holes := [{holes}],\n"
        f"  expect := [\n    {expect}],\n"
        f"  source := [\n    {source}] }}\n\n"
        f'#eval IO.println (render {module})\n'
        f'#eval IO.println s!"CHECK|{{check {module}}}"\n'
    )


_NUM = r"(\d+)"


def from_lean(text: str) -> ProtoIR:
    """Parse the Lean source emitted by to_lean back into a ProtoIR."""
    hdr = re.search(r'name := "((?:[^"\\]|\\.)*)", pipMin := (\d+), pipMax := (\d+), sourceLen := (\d+)', text)
    if hdr is None:
        raise ValueError("no Protocol header")
    body = lambda key: re.search(rf"  {key} := \[(.*?)\](?:,\n| \}})", text, re.S).group(1)  # noqa: E731
    wells = tuple(Well(*(int(g) for g in m.groups()[:5]), *(g == "true" for g in m.groups()[5:]))
                  for m in re.finditer(r"⟨(\d+), (\d+), (\d+), (\d+), (\d+), (true|false), (true|false), "
                                       r"(true|false), (true|false)⟩", body("wells")))
    steps = []
    for m in re.finditer(r'⟨(\(\.(\w+)((?: \d+)*)\)|\.(\w+)), "((?:[^"\\]|\\.)*)", ⟨(\d+), (\d+)⟩⟩', body("steps")):
        op = m.group(2) or m.group(4)
        args = tuple(int(x) for x in (m.group(3) or "").split())
        steps.append(Step(op, args, m.group(5), Span(int(m.group(6)), int(m.group(7)))))
    holes = tuple(Hole(m.group(1), m.group(2), int(m.group(3)), Span(int(m.group(4)), int(m.group(5))))
                  for m in re.finditer(r'⟨\.(\w+), "((?:[^"\\]|\\.)*)", (\d+), ⟨(\d+), (\d+)⟩⟩', body("holes")))
    expect = tuple(Expect(int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4) == "true")
                   for m in re.finditer(r"⟨(\d+), (\d+), (\d+), (true|false)⟩", body("expect")))
    source = tuple(SourceItem(m.group(4) or m.group(6), tuple(int(x) for x in (m.group(5) or "").split()),
                              Span(int(m.group(1)), int(m.group(2))))
                   for m in re.finditer(r"⟨⟨(\d+), (\d+)⟩, (\(\.(\w+)((?: \d+)*)\)|\.(\w+))⟩", body("source")))
    return ProtoIR(hdr.group(1), int(hdr.group(2)), int(hdr.group(3)), int(hdr.group(4)), wells, tuple(steps),
                   holes, expect, source)


def from_render(out: str) -> tuple[ProtoIR, bool | None]:
    """Parse the text Lean printed for the elaborated term (render) and the check verdict."""
    name = ""
    pip_min = pip_max = slen = 0
    wells, steps, holes, expect, source = [], [], [], [], []
    verdict = None
    for line in out.splitlines():
        f = line.split("|")
        if f[0] == "P":
            name, pip_min, pip_max, slen = f[1], int(f[2]), int(f[3]), int(f[4])
        elif f[0] == "W":
            v = [int(x) for x in f[1:]]
            wells.append(Well(*v[:5], *(bool(x) for x in v[5:])))
        elif f[0] == "S":
            parts = f[1].split()
            steps.append(Step(parts[0], tuple(int(x) for x in parts[1:]), f[2], Span(int(f[3]), int(f[4]))))
        elif f[0] == "H":
            holes.append(Hole(f[1], f[2], int(f[3]), Span(int(f[4]), int(f[5]))))
        elif f[0] == "E":
            expect.append(Expect(int(f[1]), int(f[2]), int(f[3]), f[4] == "1"))
        elif f[0] == "O":
            parts = f[1].split()
            source.append(SourceItem(parts[0], tuple(int(x) for x in parts[1:]), Span(int(f[2]), int(f[3]))))
        elif f[0] == "CHECK":
            verdict = f[1].strip() == "true"
    return ProtoIR(name, pip_min, pip_max, slen, tuple(wells), tuple(steps), tuple(holes), tuple(expect),
                   tuple(source)), verdict


def lean_eval(lean_file: Path, lean_dir: Path) -> tuple[str, str, int]:
    proc = subprocess.run(["lake", "env", "lean", str(lean_file)], cwd=lean_dir, capture_output=True, text=True,
                          timeout=900)
    return proc.stdout, proc.stderr, proc.returncode


# ---------------------------------------------------------------- tampering used by the checks
def tampered(ir: ProtoIR) -> dict[str, ProtoIR]:
    """Plans that must fail the Lean check (when the operator applies to this IR)."""
    out: dict[str, ProtoIR] = {"empty_plan": replace(ir, steps=())}
    if len(ir.steps) >= 3:
        out["truncated"] = replace(ir, steps=ir.steps[: len(ir.steps) // 2])
    out["relabeled_resource"] = replace(ir, steps=tuple(replace(s, resource="bench") for s in ir.steps))
    xf = [i for i, s in enumerate(ir.steps) if s.op == "xfer"]
    for a, b in zip(xf, xf[1:]):
        sa, sb = ir.steps[a], ir.steps[b]
        # A dependency chain (one transfer feeds the other), as in a serial dilution.
        if sa.args[2] == sb.args[1] or sb.args[2] == sa.args[1]:
            steps = list(ir.steps)
            steps[a], steps[b] = replace(sb, src=sa.src), replace(sa, src=sb.src)  # spans kept in order
            out["reordered_transfers"] = replace(ir, steps=tuple(steps))
            break
    if ir.holes:
        out["dropped_hole_obligation"] = replace(ir, holes=tuple(replace(h, obligation="") for h in ir.holes))
    return out

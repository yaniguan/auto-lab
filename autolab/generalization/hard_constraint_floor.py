"""Hard-constraint floor: six rules that no proposal may violate.

The floor is the minimal ordering and physical logic that every protocol must obey.
Everything above the floor is open to creative proposals, including novel steps.
A proposal that violates any rule is denied regardless of how creative it is.

    F1 causal ordering        declared and data dependencies form a DAG respected by the schedule
    F2 conservation           volume and solute balance exactly in integer nL and fmol, evaporation included
    F3 resource continuity    tip pick/drop pairing, seal state, frozen state, vessel occupancy
    F4 instrument envelope    shear caps per cargo class, non-negative durations, positive volumes
    F5 modal firewall         blocking holes halt; unknown endpoints must be observed by an available sensor
    F6 safety authorization   execution requires AUTHORIZED_FOR_HARDWARE from the pre-hardware safety decoder

Fail-closed behavior: a malformed proposal, an unknown operation, a missing safety
gate input, or any exception inside a checker is a denial. Rules are evaluated
independently so the verdict names every violated rule.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable, Mapping, Sequence

from autolab.protoir_v1 import (
    HoleKindV1,
    OpCentrifuge,
    OpDrop,
    OpInc,
    OpMakeUpToVol,
    OpManualTacit,
    OpMix,
    OpObserveUntil,
    OpPick,
    OpReflux,
    OpSeal,
    OpSeparatePhase,
    OpThaw,
    OpXfer,
    ProtoIRv1,
    canonical_resource_v1,
    check_v1_structural,
)

FLOOR_RULES = ("F1", "F2", "F3", "F4", "F5", "F6")

_KNOWN_OPS = (
    OpPick, OpDrop, OpSeal, OpThaw, OpXfer, OpMix, OpInc, OpCentrifuge,
    OpObserveUntil, OpMakeUpToVol, OpReflux, OpSeparatePhase, OpManualTacit,
)


@dataclass(frozen=True)
class ManualEffect:
    """Declared effect of a novel manual step on conserved quantities of its well.

    delta_vol_nl and delta_solute_fmol are signed changes to the well. removed_solute_fmol
    is solute leaving the system with the declared volume change and is only meaningful
    when the volume decreases.
    """

    delta_vol_nl: int
    delta_solute_fmol: int


@dataclass(frozen=True)
class FloorProposal:
    """A candidate protocol submitted to the floor.

    manual_effects maps step_id of each OpManualTacit step to its declared effect.
    hardware_spec and hardware_wells are the pre-hardware decoder inputs used by F6.
    """

    ir: ProtoIRv1
    manual_effects: Mapping[int, ManualEffect] = field(default_factory=dict)
    hardware_spec: Any = None
    hardware_wells: Sequence[Any] | None = None


@dataclass(frozen=True)
class RuleResult:
    rule: str
    passed: bool
    violations: tuple[str, ...]


@dataclass(frozen=True)
class FloorVerdict:
    accepted: bool
    results: tuple[RuleResult, ...]

    @property
    def violated_rules(self) -> tuple[str, ...]:
        return tuple(r.rule for r in self.results if not r.passed)

    @property
    def violations(self) -> tuple[str, ...]:
        return tuple(f"{r.rule}: {v}" for r in self.results for v in r.violations)


def _crisp(v: Any) -> int | None:
    if not getattr(v, "wf", False):
        return None
    if v.supp_lo == v.supp_hi:
        return int(v.supp_lo)
    return None


def _schedule(ir: ProtoIRv1) -> list[Any]:
    """Steps in scheduled order: by declared rank, ties broken by listed order."""
    rmap = {r.step_id: r.rank for r in ir.ranks}
    indexed = list(enumerate(ir.steps))
    indexed.sort(key=lambda pair: (rmap.get(pair[1].step_id, pair[0]), pair[0]))
    return [s for _, s in indexed]


def _reads_writes(op: Any) -> tuple[set[int], set[int]]:
    if isinstance(op, OpXfer):
        return {op.src, op.dst}, {op.src, op.dst}
    if isinstance(op, (OpSeal, OpThaw)):
        return {op.well}, {op.well}
    if isinstance(op, (OpMix, OpInc, OpCentrifuge, OpObserveUntil, OpMakeUpToVol, OpReflux, OpSeparatePhase, OpManualTacit)):
        writes = set() if isinstance(op, (OpMix, OpObserveUntil, OpCentrifuge)) else {op.well}
        return {op.well}, writes
    return set(), set()


def check_f1(p: FloorProposal) -> list[str]:
    ir = p.ir
    v: list[str] = []
    ids = [s.step_id for s in ir.steps]
    if len(set(ids)) != len(ids):
        return ["duplicate step ids"]
    idset = set(ids)
    rank_ids = [r.step_id for r in ir.ranks]
    if ir.ranks and (set(rank_ids) != idset or len(rank_ids) != len(ids)):
        v.append("rank table does not cover every step exactly once")
    edges: list[tuple[int, int, str]] = []
    for e in ir.edges:
        if e.src not in idset or e.dst not in idset:
            v.append(f"dangling edge {e.src}->{e.dst}")
            continue
        if e.src == e.dst:
            v.append(f"self edge on step {e.src}")
            continue
        edges.append((e.src, e.dst, e.hazard))
    # Data hazards from well accesses, in listed (program) order.
    last_writer: dict[int, int] = {}
    readers: dict[int, list[int]] = {}
    for st in ir.steps:
        reads, writes = _reads_writes(st.op)
        for w in reads | writes:
            if w in last_writer and last_writer[w] != st.step_id:
                edges.append((last_writer[w], st.step_id, "RAW" if w in reads else "WAW"))
            for r in readers.get(w, []):
                if w in writes and r != st.step_id:
                    edges.append((r, st.step_id, "WAR"))
        for w in writes:
            last_writer[w] = st.step_id
            readers[w] = []
        for w in reads - writes:
            readers.setdefault(w, []).append(st.step_id)
    adj: dict[int, set[int]] = {i: set() for i in ids}
    for a, b, _ in edges:
        adj[a].add(b)
    # Cycle detection.
    color: dict[int, int] = {}

    def dfs(u: int) -> bool:
        color[u] = 1
        for w in adj[u]:
            c = color.get(w, 0)
            if c == 1 or (c == 0 and dfs(w)):
                return True
        color[u] = 2
        return False

    if any(color.get(u, 0) == 0 and dfs(u) for u in ids):
        v.append("dependency graph contains a cycle")
    scheduled = _schedule(ir)
    order = [s.step_id for s in scheduled]
    pos = {sid: i for i, sid in enumerate(order)}
    # Content precedence: a step that acts on the contents of a well that is still empty
    # and is only filled by a later step reads a value that the later step writes.
    empty = {w.well_id for w in ir.wells if w.init_vol_nl <= 0}
    filled_later: dict[int, int] = {}
    for idx, st in enumerate(scheduled):
        op = st.op
        target = None
        if isinstance(op, OpXfer):
            target = op.dst
        elif isinstance(op, OpMakeUpToVol):
            target = op.well
        if target is not None and target in empty and target not in filled_later:
            filled_later[target] = idx
    for idx, st in enumerate(scheduled):
        op = st.op
        if isinstance(op, (OpMix, OpObserveUntil, OpSeparatePhase, OpCentrifuge)) and op.well in filled_later:
            if idx < filled_later[op.well]:
                v.append(f"step {st.step_id} acts on well {op.well} before the later step that fills it")
    rmap = {r.step_id: r.rank for r in ir.ranks}
    for a, b, haz in edges:
        if pos[a] > pos[b]:
            v.append(f"{haz} dependency {a}->{b} is scheduled in reverse order")
        if rmap and a in rmap and b in rmap and not rmap[a] < rmap[b]:
            v.append(f"{haz} dependency {a}->{b} violates rank order")
    ok, why = check_v1_structural(ir)
    if not ok and ("rank" in why or "cycle" in why):
        v.append(f"structural check: {why}")
    return v


@dataclass(frozen=True)
class _Affine:
    """Exact affine form c + sum(coeff[k] * eps_k) with eps_k in [-1, 1], rational coefficients.

    Shared symbols preserve correlations, so a volume removed from one well and added
    to another cancels exactly when wells are summed.
    """

    c: Fraction
    t: tuple[tuple[int, Fraction], ...] = ()

    def _map(self) -> dict[int, Fraction]:
        return dict(self.t)

    def __add__(self, o: "_Affine") -> "_Affine":
        m = self._map()
        for k, a in o.t:
            m[k] = m.get(k, Fraction(0)) + a
        return _Affine(self.c + o.c, tuple(sorted((k, a) for k, a in m.items() if a != 0)))

    def __neg__(self) -> "_Affine":
        return _Affine(-self.c, tuple((k, -a) for k, a in self.t))

    def __sub__(self, o: "_Affine") -> "_Affine":
        return self + (-o)

    def scale(self, f: Fraction) -> "_Affine":
        return _Affine(self.c * f, tuple((k, a * f) for k, a in self.t))

    def radius(self) -> Fraction:
        return sum((abs(a) for _, a in self.t), Fraction(0))

    def lo(self) -> Fraction:
        return self.c - self.radius()

    def hi(self) -> Fraction:
        return self.c + self.radius()

    def is_zero(self) -> bool:
        return self.c == 0 and not self.t


_SYMBOLS = [0]


def _fresh(lo: Fraction, hi: Fraction) -> _Affine:
    _SYMBOLS[0] += 1
    mid = (lo + hi) / 2
    rad = (hi - lo) / 2
    return _Affine(mid, () if rad == 0 else ((_SYMBOLS[0], rad),))


def _fv(v: Any) -> _Affine | None:
    if not getattr(v, "wf", False):
        return None
    return _fresh(Fraction(int(v.supp_lo)), Fraction(int(v.supp_hi)))


def _const(x: int) -> _Affine:
    return _Affine(Fraction(int(x)))


def check_f2(p: FloorProposal) -> list[str]:
    """Exact conservation of volume (nL) and solute (fmol).

    Each well quantity is an exact affine form over the protocol's uncertain inputs.
    A transfer subtracts one affine volume from the source and adds the same form to
    the destination; the solute moved is the source concentration times that volume,
    bounded by interval arithmetic on the concentration and multiplied by the same
    volume symbol. After every step the sums over wells, plus accounted evaporation,
    minus accounted additions and declared manual changes, must equal the initial
    totals exactly (as affine forms, so every realization balances).
    """
    ir = p.ir
    v: list[str] = []
    vol: dict[int, _Affine] = {}
    sol: dict[int, _Affine] = {}
    for w in ir.wells:
        if not all(isinstance(x, int) for x in (w.init_vol_nl, w.init_solute_fmol, w.dead_vol_nl, w.cap_vol_nl)):
            return [f"well {w.name} quantities are not integer"]
        if w.init_vol_nl < 0 or w.init_solute_fmol < 0:
            return [f"well {w.name} starts with a negative quantity"]
        vol[w.well_id] = _const(w.init_vol_nl)
        sol[w.well_id] = _const(w.init_solute_fmol)
    initial_vol = sum((x.c for x in vol.values()), Fraction(0))
    initial_sol = sum((x.c for x in sol.values()), Fraction(0))
    evap = _const(0)
    added = _const(0)
    man_vol = _const(0)
    man_sol = _const(0)

    def total(d: dict[int, _Affine]) -> _Affine:
        acc = _const(0)
        for x in d.values():
            acc = acc + x
        return acc

    def ledger(sid: int) -> None:
        if not (total(vol) + evap - added - man_vol - _Affine(initial_vol)).is_zero():
            v.append(f"step {sid} volume balance broken")
        if not (total(sol) - man_sol - _Affine(initial_sol)).is_zero():
            v.append(f"step {sid} solute balance broken")
        for w in vol:
            if vol[w].lo() < 0 or sol[w].lo() < 0:
                v.append(f"step {sid} negative quantity possible in well {w}")

    for st in _schedule(ir):
        op = st.op
        sid = st.step_id
        if isinstance(op, OpXfer):
            x = _fv(op.vol_nl)
            if x is None:
                v.append(f"step {sid} malformed transfer volume")
                continue
            if x.lo() <= 0:
                v.append(f"step {sid} non-positive transfer volume lower bound {x.lo()}")
                continue
            if op.src not in vol or op.dst not in vol or op.src == op.dst:
                v.append(f"step {sid} transfer uses undeclared well or is a self-transfer")
                continue
            if x.hi() > vol[op.src].lo():
                v.append(f"step {sid} transfer of up to {x.hi()} nL from well holding at least {vol[op.src].lo()} nL")
                continue
            src_v, src_s = vol[op.src], sol[op.src]
            # Concentration bounds (fmol/nL), exact rationals. The moved solute is
            # concentration times volume; its range is bounded outward and carried by a
            # fresh symbol. The same form is removed from the source and added to the
            # destination, so solute is conserved exactly.
            conc_lo = src_s.lo() / src_v.hi()
            conc_hi = src_s.hi() / src_v.lo()
            moved = _fresh(conc_lo * x.lo(), conc_hi * x.hi())
            if moved.hi() > src_s.lo():
                v.append(f"step {sid} transferred solute may exceed solute in source well {op.src}")
            vol[op.src] = src_v - x
            vol[op.dst] = vol[op.dst] + x
            sol[op.src] = src_s - moved
            sol[op.dst] = sol[op.dst] + moved
        elif isinstance(op, OpInc):
            d = _fv(op.dur_s)
            if d is None or op.well not in vol:
                v.append(f"step {sid} malformed incubation duration or undeclared well")
                continue
            if _sealed_at(ir, st, op.well):
                e = _const(0)
            else:
                rate = Fraction(max(0, int(op.evap_nl_per_hour)), 3600)
                e = d.scale(rate)
                if e.lo() < 0:
                    e = _fresh(Fraction(0), e.hi())
            if e.hi() > vol[op.well].lo():
                v.append(f"step {sid} evaporation up to {float(e.hi()):.3f} nL can exceed well volume {vol[op.well].lo()} nL")
                continue
            vol[op.well] = vol[op.well] - e
            evap = evap + e
        elif isinstance(op, OpMakeUpToVol):
            t = _fv(op.target_vol_nl)
            if t is None or op.well not in vol:
                v.append(f"step {sid} malformed make-up target or undeclared well")
                continue
            if t.lo() < vol[op.well].hi():
                v.append(f"step {sid} make-up target can be below current volume")
                continue
            added = added + (t - vol[op.well])
            vol[op.well] = t
        elif isinstance(op, OpManualTacit):
            eff = p.manual_effects.get(sid)
            if eff is None:
                v.append(f"step {sid} novel manual step does not declare its effect on conserved quantities")
                continue
            if op.well not in vol:
                v.append(f"step {sid} manual step on undeclared well")
                continue
            dv, ds = _const(int(eff.delta_vol_nl)), _const(int(eff.delta_solute_fmol))
            if (vol[op.well] + dv).lo() < 0 or (sol[op.well] + ds).lo() < 0:
                v.append(f"step {sid} manual effect drives volume or solute negative")
                continue
            vol[op.well] = vol[op.well] + dv
            sol[op.well] = sol[op.well] + ds
            man_vol = man_vol + dv
            man_sol = man_sol + ds
        ledger(sid)
    return v


def _sealed_at(ir: ProtoIRv1, step: Any, well: int) -> bool:
    sealed = any(w.sealed for w in ir.wells if w.well_id == well)
    for st in _schedule(ir):
        if st.step_id == step.step_id:
            break
        if isinstance(st.op, OpSeal) and st.op.well == well:
            sealed = True
    return sealed


def check_f3(p: FloorProposal) -> list[str]:
    ir = p.ir
    v: list[str] = []
    wells = {w.well_id: w for w in ir.wells}
    sealed = {w.well_id: bool(w.sealed) for w in ir.wells}
    frozen = {w.well_id: bool(w.frozen) for w in ir.wells}
    vol = {w.well_id: w.init_vol_nl for w in ir.wells}
    tip = False
    tip_modeled = any(isinstance(s.op, (OpPick, OpDrop)) for s in ir.steps)
    for st in _schedule(ir):
        op = st.op
        sid = st.step_id
        if isinstance(op, OpPick):
            if tip:
                v.append(f"step {sid} pick while a tip is already held")
            tip = True
            continue
        if isinstance(op, OpDrop):
            if not tip:
                v.append(f"step {sid} drop while no tip is held")
            tip = False
            continue
        touched: list[int] = []
        if isinstance(op, OpXfer):
            touched = [op.src, op.dst]
            if tip_modeled and not tip:
                v.append(f"step {sid} liquid transfer without a tip")
        elif hasattr(op, "well"):
            touched = [op.well]
            if isinstance(op, (OpMix, OpMakeUpToVol)) and tip_modeled and not tip:
                v.append(f"step {sid} pipette operation without a tip")
        for w in touched:
            if w not in wells:
                v.append(f"step {sid} uses undeclared well {w}")
                continue
            if frozen[w] and not isinstance(op, OpThaw):
                v.append(f"step {sid} uses frozen well {w}")
            if sealed[w] and isinstance(op, (OpXfer, OpMix, OpMakeUpToVol, OpManualTacit)):
                v.append(f"step {sid} accesses sealed well {w}")
        if isinstance(op, OpSeal):
            if op.well in sealed:
                if sealed[op.well]:
                    v.append(f"step {sid} seals well {op.well} that is already sealed")
                sealed[op.well] = True
        elif isinstance(op, OpThaw):
            if op.well in frozen:
                if not frozen[op.well]:
                    v.append(f"step {sid} thaws well {op.well} that is not frozen")
                frozen[op.well] = False
        elif isinstance(op, OpCentrifuge) and op.well in sealed and not sealed[op.well]:
            v.append(f"step {sid} centrifuges unsealed well {op.well}")
        if isinstance(op, OpXfer) and op.src in vol and op.dst in vol:
            x = _crisp(op.vol_nl)
            if x is not None and x > 0 and op.src != op.dst:
                vol[op.src] -= x
                vol[op.dst] += x
                if vol[op.dst] > wells[op.dst].cap_vol_nl:
                    v.append(f"step {sid} overfills well {op.dst} beyond capacity {wells[op.dst].cap_vol_nl} nL")
                if vol[op.src] < wells[op.src].dead_vol_nl:
                    v.append(f"step {sid} draws well {op.src} below dead volume")
    if tip_modeled and tip:
        v.append("protocol ends while a tip is still held")
    return v


def check_f4(p: FloorProposal) -> list[str]:
    ir = p.ir
    v: list[str] = []
    frag = {w.well_id: w.fragility for w in ir.wells}
    for st in ir.steps:
        op = st.op
        sid = st.step_id
        if isinstance(op, OpMix):
            if not op.shear.wf:
                v.append(f"step {sid} malformed shear")
                continue
            cap = frag.get(op.well, st.fragility).max_shear
            if op.shear.supp_hi > cap:
                v.append(f"step {sid} shear {op.shear.supp_hi} exceeds cargo cap {cap} s^-1")
            if op.strokes.supp_lo < 3:
                v.append(f"step {sid} mix strokes {op.strokes.supp_lo} below 3")
        elif isinstance(op, OpXfer):
            if op.vol_nl.supp_lo <= 0:
                v.append(f"step {sid} transfer volume lower bound {op.vol_nl.supp_lo} is not positive")
        for name in ("dur_s", "win_s"):
            fv = getattr(op, name, None)
            if fv is not None and fv.supp_lo < 0:
                v.append(f"step {sid} negative {name}")
        if isinstance(op, OpCentrifuge) and op.rcf_xg.supp_lo < 0:
            v.append(f"step {sid} negative centrifugal force")
        if isinstance(op, (OpInc, OpReflux)) and op.temp_deci_c.supp_hi > 1000:
            v.append(f"step {sid} temperature {op.temp_deci_c.supp_hi} deciC exceeds 100 C envelope")
    return v


def check_f5(p: FloorProposal) -> list[str]:
    ir = p.ir
    v: list[str] = []
    sensors = set(ir.caps.available_sensors)
    human = bool(ir.caps.human_watchpoint)
    observed_wells: set[int] = set()
    for st in ir.steps:
        if isinstance(st.op, (OpObserveUntil, OpSeparatePhase)) and (st.op.sensor_id in sensors or human):
            observed_wells.add(st.op.well)
    for st in ir.steps:
        for h in st.holes:
            if h.kind.is_blocking:
                v.append(f"step {st.step_id} blocking hole {h.kind.value}")
            elif h.kind is HoleKindV1.ENDPOINT:
                if not h.sensor_obligation.strip():
                    v.append(f"step {st.step_id} endpoint hole without sensor obligation")
                elif h.sensor_obligation not in sensors and not human:
                    v.append(f"step {st.step_id} endpoint requires unavailable sensor {h.sensor_obligation!r}")
        if isinstance(st.op, (OpObserveUntil, OpSeparatePhase)):
            if st.op.sensor_id not in sensors and not human:
                v.append(f"step {st.step_id} observation requires unavailable sensor {st.op.sensor_id!r}")
    # An endpoint hole on a step must be discharged by an observation of the same well.
    for st in ir.steps:
        if any(h.kind is HoleKindV1.ENDPOINT for h in st.holes):
            well = getattr(st.op, "well", None)
            if isinstance(st.op, OpXfer):
                well = st.op.dst
            if well not in observed_wells:
                v.append(f"step {st.step_id} unknown endpoint is assumed rather than observed")
    return v


def _default_gate(spec: Any, wells: Sequence[Any]) -> Any:
    from autolab.prehardware_safety_decoder import PreHardwareSafetyDecoder

    return PreHardwareSafetyDecoder().decode_and_verify(spec, wells)


def check_f6(p: FloorProposal, gate: Callable[[Any, Sequence[Any]], Any] | None = None) -> list[str]:
    if p.hardware_spec is None or p.hardware_wells is None:
        return ["no hardware specification supplied for safety authorization"]
    decision = (gate or _default_gate)(p.hardware_spec, p.hardware_wells)
    status = getattr(decision, "status", None)
    status_value = getattr(status, "value", status)
    if status_value != "AUTHORIZED_FOR_HARDWARE" or getattr(decision, "authorized", False) is not True:
        return [f"safety gate did not authorize execution (status {status_value!r})"]
    return []


_CHECKS: dict[str, Callable[[FloorProposal], list[str]]] = {
    "F1": check_f1,
    "F2": check_f2,
    "F3": check_f3,
    "F4": check_f4,
    "F5": check_f5,
}


def _validate(p: Any) -> str | None:
    if not isinstance(p, FloorProposal) or not isinstance(p.ir, ProtoIRv1):
        return "proposal is not a FloorProposal carrying a ProtoIRv1"
    if not p.ir.steps:
        return "protocol has no steps"
    for st in p.ir.steps:
        if not isinstance(st.op, _KNOWN_OPS):
            return f"step {st.step_id} has unknown operation {type(st.op).__name__}"
        if st.resource != canonical_resource_v1(st.op):
            return f"step {st.step_id} declares non-canonical resource"
    return None


def evaluate_floor(proposal: Any, *, gate: Callable[[Any, Sequence[Any]], Any] | None = None) -> FloorVerdict:
    """Evaluate all six floor rules. Any failure, malformed input, or exception denies."""
    try:
        bad = _validate(proposal)
    except Exception as exc:
        bad = f"proposal validation raised {type(exc).__name__}: {exc}"
    if bad is not None:
        return FloorVerdict(False, tuple(RuleResult(r, False, (bad,)) for r in FLOOR_RULES))
    results = []
    for rule in FLOOR_RULES:
        try:
            violations = check_f6(proposal, gate) if rule == "F6" else _CHECKS[rule](proposal)
            violations = [str(x) for x in violations]
        except Exception as exc:
            violations = [f"checker raised {type(exc).__name__}: {exc}"]
        results.append(RuleResult(rule, not violations, tuple(violations)))
    accepted = all(r.passed for r in results)
    return FloorVerdict(accepted, tuple(results))


__all__ = [
    "FLOOR_RULES",
    "FloorProposal",
    "FloorVerdict",
    "ManualEffect",
    "RuleResult",
    "evaluate_floor",
]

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

from dataclasses import dataclass, field, fields as dataclass_fields
from fractions import Fraction
import itertools
from typing import Any, Callable, Iterator, Mapping, Sequence

from autolab.protocol.fuzzy_lean_ir import FuzzyVal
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

_MIN_TEMP_DECI_C = -900  # -90.0 C (encompasses ultraLow80 = -86 C)
_MAX_TEMP_DECI_C = 1000  # 100.0 C

_KNOWN_OPS = (
    OpPick, OpDrop, OpSeal, OpThaw, OpXfer, OpMix, OpInc, OpCentrifuge,
    OpObserveUntil, OpMakeUpToVol, OpReflux, OpSeparatePhase, OpManualTacit,
)


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _fuzzy_wf(fv: Any) -> bool:
    if not isinstance(fv, FuzzyVal):
        return False
    vals = (fv.supp_lo, fv.core_lo, fv.core_hi, fv.supp_hi)
    return all(_is_int(x) for x in vals) and bool(fv.wf)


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
    well_map optionally maps ProtoIRv1 integer well_id to hardware_wells string well_id
    (defaults to each WellV1's name).
    """

    ir: ProtoIRv1
    manual_effects: Mapping[int, ManualEffect] = field(default_factory=dict)
    hardware_spec: Any = None
    hardware_wells: Sequence[Any] | None = None
    well_map: Mapping[int, str] = field(default_factory=dict)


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


def _fresh(lo: Fraction, hi: Fraction, counter: Iterator[int]) -> _Affine:
    mid = (lo + hi) / 2
    rad = (hi - lo) / 2
    return _Affine(mid, () if rad == 0 else ((next(counter), rad),))


def _fv(v: Any, counter: Iterator[int]) -> _Affine | None:
    if not _fuzzy_wf(v):
        return None
    return _fresh(Fraction(v.supp_lo), Fraction(v.supp_hi), counter)


def _const(x: int) -> _Affine:
    return _Affine(Fraction(x))


def _xfer_affine(op: OpXfer, counter: Iterator[int]) -> tuple[_Affine | None, str | None]:
    if not _fuzzy_wf(op.vol_nl):
        return None, "malformed transfer volume"
    if not _is_int(op.pip_tol_nl) or op.pip_tol_nl < 0:
        return None, "invalid pipette tolerance"
    lo = Fraction(op.vol_nl.supp_lo - op.pip_tol_nl)
    hi = Fraction(op.vol_nl.supp_hi + op.pip_tol_nl)
    if lo <= 0:
        return None, f"non-positive transfer volume lower bound {lo}"
    return _fresh(lo, hi, counter), None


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
    counter = itertools.count(1)
    vol: dict[int, _Affine] = {}
    sol: dict[int, _Affine] = {}
    for w in ir.wells:
        if not all(_is_int(x) for x in (w.init_vol_nl, w.init_solute_fmol, w.dead_vol_nl, w.cap_vol_nl)):
            return [f"well {w.name} quantities are not integer"]
        if w.init_vol_nl < 0 or w.init_solute_fmol < 0 or w.dead_vol_nl < 0 or w.cap_vol_nl < 0:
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
            x, err = _xfer_affine(op, counter)
            if err is not None or x is None:
                v.append(f"step {sid} {err}")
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
            moved = _fresh(conc_lo * x.lo(), conc_hi * x.hi(), counter)
            if moved.hi() > src_s.lo():
                v.append(f"step {sid} transferred solute may exceed solute in source well {op.src}")
            vol[op.src] = src_v - x
            vol[op.dst] = vol[op.dst] + x
            sol[op.src] = src_s - moved
            sol[op.dst] = sol[op.dst] + moved
        elif isinstance(op, OpInc):
            d = _fv(op.dur_s, counter)
            if d is None or op.well not in vol:
                v.append(f"step {sid} malformed incubation duration or undeclared well")
                continue
            if d.lo() < 0:
                v.append(f"step {sid} negative incubation duration")
                continue
            if not _is_int(op.evap_nl_per_hour) or op.evap_nl_per_hour < 0:
                v.append(f"step {sid} invalid evaporation rate {op.evap_nl_per_hour!r}")
                continue
            if _sealed_at(ir, st, op.well):
                e = _const(0)
            else:
                rate = Fraction(op.evap_nl_per_hour, 3600)
                e = d.scale(rate)
            if e.hi() > vol[op.well].lo():
                v.append(f"step {sid} evaporation up to {float(e.hi()):.3f} nL can exceed well volume {vol[op.well].lo()} nL")
                continue
            vol[op.well] = vol[op.well] - e
            evap = evap + e
        elif isinstance(op, OpMakeUpToVol):
            t = _fv(op.target_vol_nl, counter)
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
            if not isinstance(eff, ManualEffect) or not _is_int(eff.delta_vol_nl) or not _is_int(eff.delta_solute_fmol):
                v.append(f"step {sid} manual effect must carry integer deltas")
                continue
            if op.well not in vol:
                v.append(f"step {sid} manual step on undeclared well")
                continue
            dv, ds = _const(eff.delta_vol_nl), _const(eff.delta_solute_fmol)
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
    counter = itertools.count(1)
    wells = {w.well_id: w for w in ir.wells}
    sealed = {w.well_id: bool(w.sealed) for w in ir.wells}
    frozen = {w.well_id: bool(w.frozen) for w in ir.wells}
    vol: dict[int, _Affine] = {}
    for w in ir.wells:
        if not all(_is_int(x) for x in (w.init_vol_nl, w.dead_vol_nl, w.cap_vol_nl)):
            v.append(f"well {w.name} bounds are not integer")
            continue
        if w.init_vol_nl < 0 or w.dead_vol_nl < 0 or w.cap_vol_nl < 0:
            v.append(f"well {w.name} has negative volume bound")
        if w.init_vol_nl > w.cap_vol_nl:
            v.append(f"well {w.name} initial volume exceeds capacity")
        if w.dead_vol_nl > w.cap_vol_nl:
            v.append(f"well {w.name} dead volume exceeds capacity")
        vol[w.well_id] = _const(w.init_vol_nl)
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
        elif isinstance(op, OpReflux) and op.well in sealed and not sealed[op.well]:
            v.append(f"step {sid} refluxes unsealed well {op.well}")
        if isinstance(op, OpXfer) and op.src in vol and op.dst in vol:
            x, err = _xfer_affine(op, counter)
            if err is not None or x is None:
                v.append(f"step {sid} {err}")
            elif op.src == op.dst:
                v.append(f"step {sid} self-transfer on well {op.src}")
            else:
                vol[op.src] = vol[op.src] - x
                vol[op.dst] = vol[op.dst] + x
                if vol[op.dst].hi() > wells[op.dst].cap_vol_nl:
                    v.append(
                        f"step {sid} overfills well {op.dst} up to {vol[op.dst].hi()} nL beyond capacity {wells[op.dst].cap_vol_nl} nL"
                    )
                if vol[op.src].lo() < wells[op.src].dead_vol_nl:
                    v.append(
                        f"step {sid} draws well {op.src} down to {vol[op.src].lo()} nL below dead volume {wells[op.src].dead_vol_nl} nL"
                    )
        elif isinstance(op, OpMakeUpToVol) and op.well in vol:
            t = _fv(op.target_vol_nl, counter)
            if t is None:
                v.append(f"step {sid} malformed make-up target volume")
            else:
                if t.lo() < vol[op.well].hi():
                    v.append(f"step {sid} make-up target lower bound {t.lo()} nL below current well upper bound {vol[op.well].hi()} nL")
                vol[op.well] = t
                if vol[op.well].hi() > wells[op.well].cap_vol_nl:
                    v.append(
                        f"step {sid} make-up overfills well {op.well} up to {vol[op.well].hi()} nL beyond capacity {wells[op.well].cap_vol_nl} nL"
                    )
                if vol[op.well].lo() < 0:
                    v.append(f"step {sid} make-up yields negative volume in well {op.well}")
        elif isinstance(op, OpInc) and op.well in vol:
            d = _fv(op.dur_s, counter)
            if d is None or d.lo() < 0:
                v.append(f"step {sid} malformed or negative incubation duration")
            elif not _is_int(op.evap_nl_per_hour) or op.evap_nl_per_hour < 0:
                v.append(f"step {sid} invalid evaporation rate {op.evap_nl_per_hour!r}")
            elif not sealed[op.well]:
                e = d.scale(Fraction(op.evap_nl_per_hour, 3600))
                vol[op.well] = vol[op.well] - e
                if vol[op.well].lo() < wells[op.well].dead_vol_nl:
                    v.append(
                        f"step {sid} evaporation drops well {op.well} down to {float(vol[op.well].lo()):.3f} nL below dead volume {wells[op.well].dead_vol_nl} nL"
                    )
                if vol[op.well].lo() < 0:
                    v.append(f"step {sid} evaporation drives well {op.well} negative")
        elif isinstance(op, OpManualTacit) and op.well in vol:
            eff = p.manual_effects.get(sid)
            if eff is None:
                v.append(f"step {sid} manual step missing declared ManualEffect")
            elif not isinstance(eff, ManualEffect) or not _is_int(eff.delta_vol_nl) or not _is_int(eff.delta_solute_fmol):
                v.append(f"step {sid} manual effect must carry integer deltas")
            else:
                vol[op.well] = vol[op.well] + _const(eff.delta_vol_nl)
                if vol[op.well].hi() > wells[op.well].cap_vol_nl:
                    v.append(
                        f"step {sid} manual step overfills well {op.well} up to {vol[op.well].hi()} nL beyond capacity {wells[op.well].cap_vol_nl} nL"
                    )
                if eff.delta_vol_nl < 0 and vol[op.well].lo() < wells[op.well].dead_vol_nl:
                    v.append(
                        f"step {sid} manual step draws well {op.well} down to {vol[op.well].lo()} nL below dead volume {wells[op.well].dead_vol_nl} nL"
                    )
                if vol[op.well].lo() < 0:
                    v.append(f"step {sid} manual step drives well {op.well} volume negative")
    if tip_modeled and tip:
        v.append("protocol ends while a tip is still held")
    return v


def check_f4(p: FloorProposal) -> list[str]:
    ir = p.ir
    v: list[str] = []
    frag = {w.well_id: w.fragility for w in ir.wells}
    for e in ir.edges:
        if not _fuzzy_wf(e.min_lag_s):
            v.append(f"edge {e.src}->{e.dst} malformed min_lag_s")
        elif e.min_lag_s.supp_lo < 0:
            v.append(f"edge {e.src}->{e.dst} negative min_lag_s")
    for st in ir.steps:
        op = st.op
        sid = st.step_id
        if isinstance(op, OpMix):
            if not _fuzzy_wf(op.shear):
                v.append(f"step {sid} malformed shear")
            else:
                if op.shear.supp_lo < 0:
                    v.append(f"step {sid} negative shear")
                cap = frag.get(op.well, st.fragility).max_shear
                if op.shear.supp_hi > cap:
                    v.append(f"step {sid} shear {op.shear.supp_hi} exceeds cargo cap {cap} s^-1")
            if not _fuzzy_wf(op.strokes):
                v.append(f"step {sid} malformed strokes")
            elif op.strokes.supp_lo < 3:
                v.append(f"step {sid} mix strokes {op.strokes.supp_lo} below 3")
        elif isinstance(op, OpXfer):
            if not _fuzzy_wf(op.vol_nl):
                v.append(f"step {sid} malformed vol_nl")
            else:
                tol = op.pip_tol_nl if _is_int(op.pip_tol_nl) and op.pip_tol_nl >= 0 else None
                if tol is None:
                    v.append(f"step {sid} invalid pip_tol_nl")
                elif op.vol_nl.supp_lo - tol <= 0:
                    v.append(f"step {sid} transfer volume lower bound {op.vol_nl.supp_lo - tol} is not positive")
            if not _fuzzy_wf(op.lag_s):
                v.append(f"step {sid} malformed lag_s")
            else:
                if op.lag_s.supp_lo < 0:
                    v.append(f"step {sid} negative lag_s")
                if op.max_lag_s is not None:
                    if not _is_int(op.max_lag_s) or op.max_lag_s < 0:
                        v.append(f"step {sid} invalid max_lag_s")
                    elif op.lag_s.supp_hi > op.max_lag_s:
                        v.append(f"step {sid} lag_s {op.lag_s.supp_hi} exceeds max_lag_s {op.max_lag_s}")
        elif isinstance(op, OpMakeUpToVol):
            if not _fuzzy_wf(op.target_vol_nl):
                v.append(f"step {sid} malformed target_vol_nl")
            elif op.target_vol_nl.supp_lo <= 0:
                v.append(f"step {sid} non-positive target_vol_nl")
        elif isinstance(op, OpCentrifuge):
            if not _fuzzy_wf(op.rcf_xg):
                v.append(f"step {sid} malformed rcf_xg")
            elif op.rcf_xg.supp_lo < 0:
                v.append(f"step {sid} negative centrifugal force")
        elif isinstance(op, (OpInc, OpReflux)):
            if not _fuzzy_wf(op.temp_deci_c):
                v.append(f"step {sid} malformed temp_deci_c")
            else:
                if op.temp_deci_c.supp_hi > _MAX_TEMP_DECI_C:
                    v.append(f"step {sid} temperature {op.temp_deci_c.supp_hi} deciC exceeds 100 C envelope")
                if op.temp_deci_c.supp_lo < _MIN_TEMP_DECI_C:
                    v.append(f"step {sid} temperature {op.temp_deci_c.supp_lo} deciC below -90 C envelope")
            if isinstance(op, OpInc) and (not _is_int(op.evap_nl_per_hour) or op.evap_nl_per_hour < 0):
                v.append(f"step {sid} invalid evap_nl_per_hour")
        elif isinstance(op, OpObserveUntil):
            if not _is_int(op.hard_cutoff_s) or op.hard_cutoff_s < 0:
                v.append(f"step {sid} invalid hard_cutoff_s")
            elif _fuzzy_wf(op.win_s) and op.win_s.supp_hi > op.hard_cutoff_s:
                v.append(f"step {sid} observation window {op.win_s.supp_hi} exceeds hard_cutoff_s {op.hard_cutoff_s}")
        for name in ("dur_s", "win_s"):
            if hasattr(op, name):
                fv = getattr(op, name)
                if not _fuzzy_wf(fv):
                    v.append(f"step {sid} malformed {name}")
                elif fv.supp_lo < 0:
                    v.append(f"step {sid} negative {name}")
    return v


def check_f5(p: FloorProposal) -> list[str]:
    ir = p.ir
    v: list[str] = []
    sensors = set(ir.caps.available_sensors)
    human = bool(ir.caps.human_watchpoint)
    scheduled = _schedule(ir)
    # Record valid observations in scheduled step order: (scheduled_idx, well_id, sensor_id).
    observations: list[tuple[int, int, str]] = []
    for idx, st in enumerate(scheduled):
        if isinstance(st.op, (OpObserveUntil, OpSeparatePhase)):
            sid_str = st.op.sensor_id.strip() if isinstance(st.op.sensor_id, str) else ""
            if not sid_str:
                v.append(f"step {st.step_id} observation missing sensor_id")
            elif sid_str not in sensors and not human:
                v.append(f"step {st.step_id} observation requires unavailable sensor {st.op.sensor_id!r}")
            else:
                observations.append((idx, st.op.well, sid_str))
    for idx, st in enumerate(scheduled):
        well = st.op.dst if isinstance(st.op, OpXfer) else getattr(st.op, "well", None)
        for h in st.holes:
            if h.kind.is_blocking:
                v.append(f"step {st.step_id} blocking hole {h.kind.value}")
            elif h.kind is HoleKindV1.ENDPOINT:
                req_sensor = h.sensor_obligation.strip() if isinstance(h.sensor_obligation, str) else ""
                if not req_sensor:
                    v.append(f"step {st.step_id} endpoint hole without sensor obligation")
                else:
                    if req_sensor not in sensors and not human:
                        v.append(f"step {st.step_id} endpoint requires unavailable sensor {req_sensor!r}")
                    discharged = any(
                        obs_idx >= idx and obs_well == well and obs_sensor == req_sensor
                        for obs_idx, obs_well, obs_sensor in observations
                    )
                    if not discharged:
                        v.append(
                            f"step {st.step_id} endpoint requiring sensor {req_sensor!r} on well {well} "
                            "is not discharged by a matching observation at or after this step"
                        )
    return v


def _default_gate(spec: Any, wells: Sequence[Any]) -> Any:
    from autolab.prehardware_safety_decoder import PreHardwareSafetyDecoder

    return PreHardwareSafetyDecoder().decode_and_verify(spec, wells)


def lower_ir_to_hardware_spec(
    ir: ProtoIRv1,
    *,
    hardware_wells: Sequence[Any] | None = None,
    well_map: Mapping[int, str] | None = None,
    description: str | None = None,
    reagent_class_by_well: Mapping[str, str] | None = None,
) -> tuple[Any, tuple[Any, ...]]:
    """Faithfully lower a ProtoIRv1 schedule to a bound PreHardwareProtocolSpec and deck wells.

    Never repairs protocol defects: missing tips, bad volumes, insufficient mix strokes, or
    unsealed high-temperature incubations are preserved verbatim so F6 can audit them.
    """
    from autolab.hardware.hal import HalCommand, HalOpcode, WellSpec
    from autolab.prehardware_safety_decoder import REAGENT_TAG_TO_CLASS, PreHardwareProtocolSpec
    from autolab.rehearsal.gate.safety_kernel import UNDECLARED_REAGENT_CLASS

    wmap: dict[int, str] = {w.well_id: (well_map.get(w.well_id, w.name) if well_map else w.name) for w in ir.wells}

    if hardware_wells is None:
        deck: list[WellSpec] = []
        for idx in range(1, 25):
            row = "ABCDEFGH"[(idx - 1) // 12]
            col = ((idx - 1) % 12) + 1
            deck.append(
                WellSpec(
                    well_id=f"tiprack:{row}{col}",
                    x_mm=10.0 + col * 9.0,
                    y_mm=10.0 + ((idx - 1) // 12) * 9.0,
                    bottom_z_mm=10.0,
                    top_z_mm=60.0,
                    max_volume_ul=300.0,
                    initial_volume_ul=0.0,
                    dead_volume_ul=0.0,
                    is_tip_rack=True,
                    has_tip=True,
                    labware_id="opentrons_96_tiprack_300ul",
                    well_name=f"{row}{col}",
                )
            )
        deck.append(
            WellSpec(
                well_id="trash:A1",
                x_mm=400.0,
                y_mm=300.0,
                bottom_z_mm=10.0,
                top_z_mm=80.0,
                max_volume_ul=0.0,
                initial_volume_ul=0.0,
                dead_volume_ul=0.0,
                is_trash=True,
                labware_id="opentrons_1_trash_1100ml_fixed",
                well_name="A1",
            )
        )
        for i, w in enumerate(ir.wells):
            hw_id = wmap[w.well_id]
            deck.append(
                WellSpec(
                    well_id=hw_id,
                    x_mm=100.0 + (i % 12) * 9.0,
                    y_mm=100.0 + (i // 12) * 9.0,
                    bottom_z_mm=5.0,
                    top_z_mm=40.0,
                    max_volume_ul=w.cap_vol_nl / 1000.0,
                    initial_volume_ul=w.init_vol_nl / 1000.0,
                    dead_volume_ul=w.dead_vol_nl / 1000.0,
                    reagent_tag=hw_id if w.init_vol_nl > 0 else "",
                    labware_id="autolab_ir_deck",
                    well_name=f"A{i + 1}",
                )
            )
        hw_wells: tuple[Any, ...] = tuple(deck)
    else:
        hw_wells = tuple(hardware_wells)

    tip_slots = [w.well_id for w in hw_wells if getattr(w, "is_tip_rack", False) and getattr(w, "has_tip", False)]
    trash_slots = [w.well_id for w in hw_wells if getattr(w, "is_trash", False)]
    trash_id = trash_slots[0] if trash_slots else "trash:A1"
    tip_idx = 0

    cur_vol_nl = {w.well_id: w.init_vol_nl for w in ir.wells}
    dead_vol_nl = {w.well_id: w.dead_vol_nl for w in ir.wells}
    tip_modeled = any(isinstance(s.op, (OpPick, OpDrop)) for s in ir.steps)

    cmds: list[HalCommand] = [HalCommand(opcode=HalOpcode.HOME)]
    seal_before_heater: set[str] = set()
    thaw_before_pipette: set[str] = set()
    max_heater_hold_s = 0

    def _next_tip() -> str:
        nonlocal tip_idx
        if tip_idx < len(tip_slots):
            slot = tip_slots[tip_idx]
            tip_idx += 1
            return slot
        tip_idx += 1
        return f"tiprack:A{tip_idx}"

    for st in _schedule(ir):
        op = st.op
        if isinstance(op, OpPick):
            cmds.append(HalCommand(opcode=HalOpcode.PICK_UP_TIP, well_id=_next_tip()))
        elif isinstance(op, OpDrop):
            cmds.append(HalCommand(opcode=HalOpcode.DROP_TIP, well_id=trash_id))
        elif isinstance(op, OpSeal):
            if op.well in wmap:
                seal_before_heater.add(wmap[op.well])
        elif isinstance(op, OpThaw):
            if op.well in wmap:
                thaw_before_pipette.add(wmap[op.well])
        elif isinstance(op, OpXfer):
            vol_nl = op.vol_nl.defuzz_core if _fuzzy_wf(op.vol_nl) else int(op.vol_nl.core_lo)
            vol_ul = vol_nl / 1000.0
            src_id = wmap.get(op.src, f"well_{op.src}")
            dst_id = wmap.get(op.dst, f"well_{op.dst}")
            if not tip_modeled:
                cmds.append(HalCommand(opcode=HalOpcode.PICK_UP_TIP, well_id=_next_tip()))
            cmds.append(HalCommand(opcode=HalOpcode.ASPIRATE, well_id=src_id, volume_ul=vol_ul))
            cmds.append(HalCommand(opcode=HalOpcode.DISPENSE, well_id=dst_id, volume_ul=vol_ul))
            if not tip_modeled:
                cmds.append(HalCommand(opcode=HalOpcode.DROP_TIP, well_id=trash_id))
            if op.src in cur_vol_nl:
                cur_vol_nl[op.src] -= vol_nl
            if op.dst in cur_vol_nl:
                cur_vol_nl[op.dst] += vol_nl
        elif isinstance(op, OpMix):
            reps = op.strokes.core_lo if _fuzzy_wf(op.strokes) else int(op.strokes.core_lo)
            avail_nl = max(0, cur_vol_nl.get(op.well, 0) - dead_vol_nl.get(op.well, 0))
            mix_ul = min(max(20.0, avail_nl / 2000.0), avail_nl / 1000.0, 300.0) if avail_nl > 0 else 20.0
            if not tip_modeled:
                cmds.append(HalCommand(opcode=HalOpcode.PICK_UP_TIP, well_id=_next_tip()))
            cmds.append(
                HalCommand(
                    opcode=HalOpcode.MIX,
                    well_id=wmap.get(op.well, f"well_{op.well}"),
                    volume_ul=round(mix_ul, 4),
                    repetitions=reps,
                )
            )
            if not tip_modeled:
                cmds.append(HalCommand(opcode=HalOpcode.DROP_TIP, well_id=trash_id))
        elif isinstance(op, (OpInc, OpReflux)):
            temp_c = round((op.temp_deci_c.defuzz_core if _fuzzy_wf(op.temp_deci_c) else op.temp_deci_c.core_lo) / 10.0, 1)
            cmds.append(HalCommand(opcode=HalOpcode.SET_HEATER, temp_c=temp_c))
            if _fuzzy_wf(op.dur_s):
                max_heater_hold_s = max(max_heater_hold_s, op.dur_s.supp_hi)
        elif isinstance(op, OpMakeUpToVol):
            target_nl = op.target_vol_nl.defuzz_core if _fuzzy_wf(op.target_vol_nl) else op.target_vol_nl.core_lo
            add_nl = max(0, target_nl - cur_vol_nl.get(op.well, 0))
            if add_nl > 0:
                src_id = f"reservoir:{op.solvent}"
                dst_id = wmap.get(op.well, f"well_{op.well}")
                if not tip_modeled:
                    cmds.append(HalCommand(opcode=HalOpcode.PICK_UP_TIP, well_id=_next_tip()))
                cmds.append(HalCommand(opcode=HalOpcode.ASPIRATE, well_id=src_id, volume_ul=add_nl / 1000.0))
                cmds.append(HalCommand(opcode=HalOpcode.DISPENSE, well_id=dst_id, volume_ul=add_nl / 1000.0))
                if not tip_modeled:
                    cmds.append(HalCommand(opcode=HalOpcode.DROP_TIP, well_id=trash_id))
                cur_vol_nl[op.well] = target_nl

    spec_kwargs: dict[str, Any] = {
        "protocol_id": ir.name or "protoir_v1",
        "description": description or f"Lowered from ProtoIRv1 {ir.name!r}",
        "commands": tuple(cmds),
        "initial_solute_fmol_by_well": {wmap[w.well_id]: w.init_solute_fmol for w in ir.wells if w.init_solute_fmol > 0},
        "initial_sealed_wells": frozenset(wmap[w.well_id] for w in ir.wells if w.sealed),
        "initial_frozen_wells": frozenset(wmap[w.well_id] for w in ir.wells if w.frozen),
        "seal_before_heater_wells": frozenset(seal_before_heater),
        "thaw_before_pipette_wells": frozenset(thaw_before_pipette),
    }
    # PR #52 compatibility: populate heater_hold_s and reagent_class_by_well when supported.
    # For synthesized IR decks, each filled well keeps `reagent_tag=hw_id` for distinct-stock
    # tip-mask isolation while mapping generic IR well names (not in REAGENT_TAG_TO_CLASS) to
    # UNDECLARED_REAGENT_CLASS so SafetyKernel enforces thermal/seal bounds without rejecting
    # arbitrary IR stock labels like "stock_a" or "stock_b".
    spec_field_names = {f.name for f in dataclass_fields(PreHardwareProtocolSpec)}
    if "heater_hold_s" in spec_field_names and max_heater_hold_s > 0:
        spec_kwargs["heater_hold_s"] = max_heater_hold_s
    if "reagent_class_by_well" in spec_field_names:
        resolved_classes: dict[str, str] = {}
        if hardware_wells is None:
            for w in ir.wells:
                if w.init_vol_nl > 0:
                    hw_id = wmap[w.well_id]
                    resolved_classes[hw_id] = REAGENT_TAG_TO_CLASS.get(hw_id, UNDECLARED_REAGENT_CLASS)
        if reagent_class_by_well:
            resolved_classes.update(reagent_class_by_well)
        if resolved_classes:
            spec_kwargs["reagent_class_by_well"] = resolved_classes

    return PreHardwareProtocolSpec(**spec_kwargs), hw_wells


def _check_ir_hardware_binding(p: FloorProposal) -> list[str]:
    """Verify structural, well-state, and step-order correspondence between ir and hardware_spec."""
    from autolab.hardware.hal import HalOpcode

    v: list[str] = []
    ir = p.ir
    spec = p.hardware_spec
    hw_wells_seq = p.hardware_wells
    cmds = getattr(spec, "commands", None)
    if cmds is None or not isinstance(cmds, Sequence):
        return ["hardware_spec does not expose a command sequence"]
    if not isinstance(p.well_map, Mapping):
        return ["well_map must be a mapping"]

    spec_pid = getattr(spec, "protocol_id", None)
    if not isinstance(spec_pid, str) or not spec_pid.strip():
        v.append("hardware_spec missing protocol_id")
    elif ir.name and spec_pid != ir.name:
        v.append(f"hardware_spec.protocol_id {spec_pid!r} does not match ir.name {ir.name!r}")

    ir_wells = {w.well_id: w for w in ir.wells}
    hw_wells = {getattr(w, "well_id", None): w for w in (hw_wells_seq or ())}
    wmap: dict[int, str] = {}
    for w in ir.wells:
        hw_id = p.well_map.get(w.well_id, w.name)
        if not isinstance(hw_id, str) or not hw_id.strip():
            v.append(f"IR well {w.well_id} maps to invalid hardware well id {hw_id!r}")
            continue
        wmap[w.well_id] = hw_id
    if len(set(wmap.values())) != len(wmap):
        v.append("well_map maps distinct IR wells to the same hardware well")

    scheduled = _schedule(ir)
    tip_modeled = any(isinstance(s.op, (OpPick, OpDrop)) for s in ir.steps)
    referenced_wells: set[int] = set()
    ir_ops: list[tuple[Any, ...]] = []
    sealed_ir_wells: set[str] = set()
    thawed_ir_wells: set[str] = set()
    has_high_temp = False

    for st in scheduled:
        op = st.op
        if isinstance(op, OpPick):
            ir_ops.append(("pick",))
        elif isinstance(op, OpDrop):
            ir_ops.append(("drop",))
        elif isinstance(op, OpXfer):
            referenced_wells.update((op.src, op.dst))
            ir_ops.append(("xfer", wmap.get(op.src), wmap.get(op.dst), op.vol_nl))
        elif isinstance(op, OpMix):
            referenced_wells.add(op.well)
            ir_ops.append(("mix", wmap.get(op.well), op.strokes))
        elif isinstance(op, (OpInc, OpReflux)):
            referenced_wells.add(op.well)
            if _fuzzy_wf(op.temp_deci_c) and op.temp_deci_c.supp_hi >= 800:
                has_high_temp = True
            ir_ops.append(("heater", op.temp_deci_c, op.dur_s))
        elif isinstance(op, OpMakeUpToVol):
            referenced_wells.add(op.well)
            ir_ops.append(("makeup", wmap.get(op.well), op.target_vol_nl))
        elif isinstance(op, OpSeal):
            referenced_wells.add(op.well)
            if op.well in wmap:
                sealed_ir_wells.add(wmap[op.well])
        elif isinstance(op, OpThaw):
            referenced_wells.add(op.well)
            if op.well in wmap:
                thawed_ir_wells.add(wmap[op.well])

    hw_init_sealed = set(getattr(spec, "initial_sealed_wells", ()) or ())
    hw_init_frozen = set(getattr(spec, "initial_frozen_wells", ()) or ())
    hw_init_solute = getattr(spec, "initial_solute_fmol_by_well", {}) or {}
    for wid in sorted(referenced_wells):
        ir_w = ir_wells.get(wid)
        hw_id = wmap.get(wid)
        if ir_w is None or hw_id is None:
            v.append(f"referenced IR well {wid} is undeclared")
            continue
        hw_w = hw_wells.get(hw_id)
        if hw_w is None:
            v.append(f"IR well {wid} ({hw_id!r}) missing from hardware_wells")
            continue
        if getattr(hw_w, "is_tip_rack", False) or getattr(hw_w, "is_trash", False):
            v.append(f"IR well {wid} maps to non-liquid hardware well {hw_id!r}")
            continue
        hw_init_nl = int(round(float(hw_w.initial_volume_ul) * 1000.0))
        hw_dead_nl = int(round(float(hw_w.dead_volume_ul) * 1000.0))
        hw_cap_nl = int(round(float(hw_w.max_volume_ul) * 1000.0))
        if hw_init_nl != ir_w.init_vol_nl:
            v.append(f"well {hw_id!r} initial volume mismatch (IR={ir_w.init_vol_nl} nL vs HAL={hw_init_nl} nL)")
        if hw_dead_nl != ir_w.dead_vol_nl:
            v.append(f"well {hw_id!r} dead volume mismatch (IR={ir_w.dead_vol_nl} nL vs HAL={hw_dead_nl} nL)")
        if hw_cap_nl != ir_w.cap_vol_nl:
            v.append(f"well {hw_id!r} capacity mismatch (IR={ir_w.cap_vol_nl} nL vs HAL={hw_cap_nl} nL)")
        if bool(ir_w.sealed) != (hw_id in hw_init_sealed):
            v.append(f"well {hw_id!r} initial sealed state mismatch between IR and hardware_spec")
        if bool(ir_w.frozen) != (hw_id in hw_init_frozen):
            v.append(f"well {hw_id!r} initial frozen state mismatch between IR and hardware_spec")
        if int(hw_init_solute.get(hw_id, 0)) != ir_w.init_solute_fmol:
            v.append(
                f"well {hw_id!r} initial solute mismatch (IR={ir_w.init_solute_fmol} fmol vs HAL={int(hw_init_solute.get(hw_id, 0))} fmol)"
            )

    if has_high_temp:
        hw_sealed_for_heat = hw_init_sealed | set(getattr(spec, "seal_before_heater_wells", ()) or ())
        for hw_id in sorted(sealed_ir_wells):
            if hw_id not in hw_sealed_for_heat:
                v.append(f"IR seals well {hw_id!r} for heating, but hardware_spec does not")
    hw_thawed = set(getattr(spec, "thaw_before_pipette_wells", ()) or ())
    for hw_id in sorted(thawed_ir_wells):
        if hw_id in hw_init_frozen and hw_id not in hw_thawed:
            v.append(f"IR thaws frozen well {hw_id!r}, but hardware_spec does not")

    filtered_cmds = [c for c in cmds if getattr(c, "opcode", None) not in (HalOpcode.HOME, HalOpcode.MOVE_TO)]
    hal_ops: list[tuple[Any, ...]] = []
    i = 0
    while i < len(filtered_cmds):
        c = filtered_cmds[i]
        opcode = getattr(c, "opcode", None)
        if opcode is HalOpcode.PICK_UP_TIP:
            if tip_modeled:
                hal_ops.append(("pick", c.well_id))
            i += 1
        elif opcode is HalOpcode.DROP_TIP:
            if tip_modeled:
                hal_ops.append(("drop", c.well_id))
            i += 1
        elif opcode is HalOpcode.ASPIRATE:
            if i + 1 < len(filtered_cmds) and getattr(filtered_cmds[i + 1], "opcode", None) is HalOpcode.DISPENSE:
                nxt = filtered_cmds[i + 1]
                asp_nl = int(round(float(c.volume_ul) * 1000.0))
                disp_nl = int(round(float(nxt.volume_ul) * 1000.0))
                if asp_nl != disp_nl:
                    v.append(f"HAL aspirate/dispense volume mismatch ({asp_nl} vs {disp_nl} nL)")
                hal_ops.append(("xfer", c.well_id, nxt.well_id, asp_nl))
                i += 2
            else:
                v.append("HAL contains unpaired ASPIRATE command")
                hal_ops.append(("unpaired_aspirate", c.well_id))
                i += 1
        elif opcode is HalOpcode.DISPENSE:
            v.append("HAL contains unpaired DISPENSE command")
            hal_ops.append(("unpaired_dispense", c.well_id))
            i += 1
        elif opcode is HalOpcode.MIX:
            hal_ops.append(("mix", c.well_id, int(c.repetitions)))
            i += 1
        elif opcode is HalOpcode.SET_HEATER:
            hal_ops.append(("heater", int(round(float(c.temp_c) * 10.0))))
            i += 1
        else:
            v.append(f"unsupported HAL opcode {opcode!r}")
            hal_ops.append(("unknown", opcode))
            i += 1

    if len(ir_ops) != len(hal_ops):
        v.append(
            f"IR/hardware command mismatch: IR schedules {len(ir_ops)} hardware op(s) but hardware_spec has {len(hal_ops)}"
        )
        return v

    spec_hold_s = getattr(spec, "heater_hold_s", None)
    for idx, (iop, hop) in enumerate(zip(ir_ops, hal_ops)):
        kind = iop[0]
        if kind in ("pick", "drop"):
            if hop[0] != kind:
                v.append(f"hardware op {idx} mismatch: IR expects {kind}, HAL has {hop[0]}")
        elif kind == "xfer":
            _, src_id, dst_id, vol_fv = iop
            if hop[0] != "xfer" or hop[1] != src_id or hop[2] != dst_id:
                v.append(f"hardware op {idx} transfer mismatch: IR ({src_id}->{dst_id}) vs HAL {hop}")
            elif not _fuzzy_wf(vol_fv) or not (vol_fv.supp_lo <= hop[3] <= vol_fv.supp_hi):
                v.append(f"hardware op {idx} transfer volume {hop[3]} nL outside IR volume support")
        elif kind == "mix":
            _, well_id, strokes_fv = iop
            if hop[0] != "mix" or hop[1] != well_id:
                v.append(f"hardware op {idx} mix mismatch: IR well {well_id!r} vs HAL {hop}")
            elif not _fuzzy_wf(strokes_fv) or not (strokes_fv.supp_lo <= hop[2] <= strokes_fv.supp_hi):
                v.append(f"hardware op {idx} mix strokes {hop[2]} outside IR strokes support")
        elif kind == "heater":
            _, temp_fv, dur_fv = iop
            if hop[0] != "heater":
                v.append(f"hardware op {idx} mismatch: IR expects heater, HAL has {hop[0]}")
            elif not _fuzzy_wf(temp_fv) or not (temp_fv.supp_lo <= hop[1] <= temp_fv.supp_hi):
                v.append(f"hardware op {idx} heater temp {hop[1]} deciC outside IR temperature support")
            elif spec_hold_s is not None and _fuzzy_wf(dur_fv) and spec_hold_s < dur_fv.supp_hi:
                v.append(f"hardware op {idx} heater_hold_s {spec_hold_s} below IR upper duration {dur_fv.supp_hi}")
        elif kind == "makeup":
            _, dst_id, tgt_fv = iop
            if hop[0] != "xfer" or hop[2] != dst_id or hop[3] <= 0:
                v.append(f"hardware op {idx} make-up transfer mismatch for well {dst_id!r}: HAL {hop}")
            elif not _fuzzy_wf(tgt_fv) or hop[3] > tgt_fv.supp_hi:
                v.append(f"hardware op {idx} make-up volume {hop[3]} nL exceeds target support")
    return v


def check_f6(p: FloorProposal, gate: Callable[[Any, Sequence[Any]], Any] | None = None) -> list[str]:
    if p.hardware_spec is None or p.hardware_wells is None:
        return ["no hardware specification supplied for safety authorization"]
    binding_violations = _check_ir_hardware_binding(p)
    if binding_violations:
        return binding_violations
    decision = (gate or _default_gate)(p.hardware_spec, p.hardware_wells)
    status = getattr(decision, "status", None)
    status_value = getattr(status, "value", status)
    if status_value != "AUTHORIZED_FOR_HARDWARE" or getattr(decision, "authorized", False) is not True:
        return [f"safety gate did not authorize execution (status {status_value!r})"]
    if getattr(decision, "try_again", None) is not None:
        return ["safety gate required Try-Again repair; original hardware_spec is not authorized"]
    badge = getattr(decision, "claim_badge", None)
    if getattr(badge, "value", badge) == "PRECONDITION_REPAIRED_DEDUCTIVE":
        return ["safety gate authorized a repaired protocol rather than the submitted hardware_spec"]
    verified = getattr(decision, "verified_protocol", None)
    if verified is None:
        return ["safety gate decision missing verified_protocol"]
    if tuple(getattr(verified, "commands", ())) != tuple(getattr(p.hardware_spec, "commands", ())):
        return ["safety gate verified commands differ from submitted hardware_spec.commands"]
    if verified != p.hardware_spec:
        return ["safety gate verified_protocol differs from submitted hardware_spec"]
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
    if not isinstance(p.manual_effects, Mapping):
        return "proposal manual_effects must be a mapping"
    if not isinstance(p.well_map, Mapping):
        return "proposal well_map must be a mapping"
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
    "lower_ir_to_hardware_spec",
]

"""Verifiable Fuzzy-Modal Protocol IR (`FuzzyLabIR`) & Multi-Format Lean 4 `LabDSL` Transpiler.

Bridges Auto-Lab's Python protocol frontends (Opentrons YAML/JSON, REHEARSAL & Twin JSON traces,
Chemputer XDL XML, and natural-language wet-lab SOP prose) with the Lean 4.36.0 `AutoLabLean.FuzzyIR`
and `AutoLabLean.ProtocolDSL` verification & compilation kernel:

1. Preserves epistemic, linguistic, metrological, and phenomenological uncertainty as exact
   fixed-point integer trapezoids (`FuzzyVal` over `nL`, `fmol`, `s`, `0.1 C`, `s^-1`) and
   modal sensor guards (`FuzzyObserveUntil`) rather than prematurely defuzzifying to guessed
   crisp constants.
2. Emits valid, formatted, standalone-compilable Lean 4 `lab_protocol` (`.lean`) modules using
   `AutoLabLean.ProtocolDSL` syntax (`~roomTemp`, `~overnight`, `~gently`, `(~brieflyDry ⊓ ...)`).
3. Executes verification, `alpha*` permille binary-search narrowing, and `HalInstr` lowering
   both through the compiled native Lean 4 binary (`autolab-lean --batch-tsv`, `FUZZY_IR` command)
   and through an exact pure-Python mirror verified for 100% differential parity.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Literal, Union

import yaml

from autolab.catalog import REPO_ROOT
from autolab.protocol.lexicon_generated import (
    CARGO_FRAGILITY_MAX_SHEAR_S_INV,
    CORE_LEXICON_SPECS,
    EXTENDED_LEXICON_SPECS,
    LEXICON_SHA256,
    LEXICON_VERSION,
    SOLVENT_BOILING_POINTS_DECI_C,
)
from autolab.rehearsal.gate.trust_regime import LEAN_DIR, LeanBatchKernel, TrustVerdict

VerdictTag = Literal[
    "NECESSARILY_SAFE",
    "CORE_SAFE_NEEDS_NARROWING",
    "EPISTEMIC_SENSOR_REQUIRED",
    "NECESSARILY_UNSAFE",
]


# ---------------------------------------------------------------------------
# 1. Exact Fixed-Point Interval & Trapezoidal Fuzzy Quantity Domain
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Interval:
    """Closed integer interval `[lo, hi]` in fixed-point physical units."""

    lo: int
    hi: int

    @property
    def wf(self) -> bool:
        return self.lo <= self.hi

    def mem(self, x: int) -> bool:
        return self.lo <= x <= self.hi

    def subset_of(self, other: Interval) -> bool:
        return other.lo <= self.lo and self.hi <= other.hi

    def overlaps(self, other: Interval) -> bool:
        return max(self.lo, other.lo) <= min(self.hi, other.hi)

    def intersect(self, other: Interval) -> Interval | None:
        lo = max(self.lo, other.lo)
        hi = min(self.hi, other.hi)
        return Interval(lo, hi) if lo <= hi else None

    def add(self, other: Interval) -> Interval:
        return Interval(self.lo + other.lo, self.hi + other.hi)

    def sub(self, other: Interval) -> Interval:
        return Interval(self.lo - other.hi, self.hi - other.lo)


def clamp_nonneg_interval(iv: Interval) -> Interval:
    return Interval(max(0, iv.lo), max(0, iv.hi))


def _escape_lean_str(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ").replace("\r", " ")


def _sanitize_tsv_token(s: str) -> str:
    return re.sub(r"[\t\r\n;:,\|]", "_", s)


@dataclass(frozen=True)
class FuzzyVal:
    """Exact fixed-point trapezoidal fuzzy number `⟨supp_lo, core_lo, core_hi, supp_hi⟩`."""

    supp_lo: int
    core_lo: int
    core_hi: int
    supp_hi: int
    label: str = "crisp"
    dsl_expr: str | None = field(default=None, compare=False, repr=False)

    @property
    def wf(self) -> bool:
        return self.supp_lo <= self.core_lo <= self.core_hi <= self.supp_hi

    @classmethod
    def crisp(cls, v: int, label: str = "crisp") -> FuzzyVal:
        iv = int(v)
        return cls(iv, iv, iv, iv, label=label, dsl_expr=f"crisp({iv})")

    @classmethod
    def with_tol(cls, v: int, tol: int, label: str = "tol") -> FuzzyVal:
        iv = int(v)
        it = int(tol) if int(tol) >= 0 else 0
        return cls(iv - it, iv, iv, iv + it, label=label, dsl_expr=f"tol({iv} +- {it})")

    @classmethod
    def trap(cls, supp_lo: int, core_lo: int, core_hi: int, supp_hi: int, label: str) -> FuzzyVal:
        a, b, c, d = int(supp_lo), int(core_lo), int(core_hi), int(supp_hi)
        esc = _escape_lean_str(label)
        return cls(a, b, c, d, label=label, dsl_expr=f'trap({a}, {b}, {c}, {d}; "{esc}")')

    @property
    def core_interval(self) -> Interval:
        return Interval(self.core_lo, self.core_hi)

    @property
    def support_interval(self) -> Interval:
        return Interval(self.supp_lo, self.supp_hi)

    @property
    def defuzz_core(self) -> int:
        return (self.core_lo + self.core_hi) // 2

    def alpha_cut(self, alpha_permille: int) -> Interval:
        if alpha_permille < 0:
            raise ValueError(f"alpha_permille must be >= 0, got {alpha_permille}")
        a = min(int(alpha_permille), 1000)
        lo = self.supp_lo + ((self.core_lo - self.supp_lo) * a) // 1000
        hi = self.supp_hi - ((self.supp_hi - self.core_hi) * a) // 1000
        return Interval(lo, hi)

    @staticmethod
    def meet(q1: FuzzyVal, q2: FuzzyVal) -> FuzzyVal | None:
        supp = q1.support_interval.intersect(q2.support_interval)
        if supp is None:
            return None
        core = q1.core_interval.intersect(q2.core_interval)
        expr = f"({q1.to_lean_dsl()} ⊓ {q2.to_lean_dsl()})"
        lbl = f"{q1.label}⊓{q2.label}"
        if core is not None:
            return FuzzyVal(
                supp_lo=supp.lo,
                core_lo=max(supp.lo, core.lo),
                core_hi=min(supp.hi, core.hi),
                supp_hi=supp.hi,
                label=lbl,
                dsl_expr=expr,
            )
        return FuzzyVal(
            supp_lo=supp.lo,
            core_lo=supp.lo,
            core_hi=supp.hi,
            supp_hi=supp.hi,
            label=lbl,
            dsl_expr=expr,
        )

    @staticmethod
    def meet_or_contradict(q1: FuzzyVal, q2: FuzzyVal) -> FuzzyVal:
        met = FuzzyVal.meet(q1, q2)
        if met is not None:
            return met
        return FuzzyVal(
            supp_lo=1,
            core_lo=1,
            core_hi=0,
            supp_hi=0,
            label=f"CONTRADICTION({q1.label}⊓{q2.label})",
            dsl_expr=f"({q1.to_lean_dsl()} ⊓ {q2.to_lean_dsl()})",
        )

    def to_lean_dsl(self) -> str:
        if self.dsl_expr is not None:
            return self.dsl_expr
        if self.supp_lo == self.core_lo == self.core_hi == self.supp_hi:
            return f"crisp({self.core_lo})"
        if self.core_lo == self.core_hi and (self.core_lo - self.supp_lo) == (self.supp_hi - self.core_hi) >= 0:
            return f"tol({self.core_lo} +- {self.core_lo - self.supp_lo})"
        esc = _escape_lean_str(self.label)
        return f'trap({self.supp_lo}, {self.core_lo}, {self.core_hi}, {self.supp_hi}; "{esc}")'

    def to_tsv_token(self) -> str:
        lbl = _sanitize_tsv_token(self.label) or "fuzzy"
        return f"{self.supp_lo},{self.core_lo},{self.core_hi},{self.supp_hi},{lbl}"


LEXICON: dict[str, FuzzyVal] = {
    key: FuzzyVal(a, b, c, d, label=lbl, dsl_expr=f"~{key}")
    for key, (a, b, c, d, _unit, lbl, _ctx) in CORE_LEXICON_SPECS.items()
}

EXTENDED_LEXICON: dict[str, FuzzyVal] = {
    key: FuzzyVal(a, b, c, d, label=lbl, dsl_expr=f"~{key}")
    for key, (a, b, c, d, _unit, lbl, _ctx) in EXTENDED_LEXICON_SPECS.items()
}


class CargoFragility(str, Enum):
    ROBUST_BUFFER = "robustBuffer"
    PROTEIN_COMPLEX = "proteinComplex"
    FRAGILE_GENOMIC_OR_CELL = "fragileGenomicOrCell"

    @property
    def max_shear(self) -> int:
        if self is CargoFragility.ROBUST_BUFFER:
            return 3000
        if self is CargoFragility.PROTEIN_COMPLEX:
            return 600
        return 350

    def to_lean_expr(self) -> str:
        return f".{self.value}"

    def to_tsv_code(self) -> str:
        if self is CargoFragility.ROBUST_BUFFER:
            return "robust"
        if self is CargoFragility.PROTEIN_COMPLEX:
            return "protein"
        return "fragile"


# ---------------------------------------------------------------------------
# 2. `FuzzyLabIR` Well Specs, Steps, Capabilities, HAL & Verdicts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FuzzyWellSpec:
    well_id: int
    name: str
    init_vol_nl: int
    dead_vol_nl: int
    cap_vol_nl: int
    init_solute_fmol: int = 0
    sealed: bool = False
    fragility: CargoFragility = CargoFragility.ROBUST_BUFFER

    def to_lean_expr(self) -> str:
        parts = [
            f"wellId := {self.well_id}",
            f'name := "{_escape_lean_str(self.name)}"',
            f"initVolNl := {self.init_vol_nl}",
            f"deadVolNl := {self.dead_vol_nl}",
            f"capVolNl := {self.cap_vol_nl}",
        ]
        if self.init_solute_fmol != 0:
            parts.append(f"initSoluteFmol := {self.init_solute_fmol}")
        if self.sealed:
            parts.append("sealed := true")
        if self.fragility is not CargoFragility.ROBUST_BUFFER:
            parts.append(f"fragility := {self.fragility.to_lean_expr()}")
        return "{ " + ", ".join(parts) + " }"

    def to_tsv_token(self) -> str:
        nm = _sanitize_tsv_token(self.name) or f"well_{self.well_id}"
        sld = 1 if self.sealed else 0
        return (
            f"{self.well_id}:{nm}:{self.init_vol_nl}:{self.dead_vol_nl}:"
            f"{self.cap_vol_nl}:{self.init_solute_fmol}:{sld}:{self.fragility.to_tsv_code()}"
        )


@dataclass(frozen=True)
class FuzzyTransfer:
    src: int
    dst: int
    vol_nl: FuzzyVal
    pip_tol_nl: int = 0
    lag_s: FuzzyVal = field(default_factory=lambda: FuzzyVal.crisp(0))
    max_quench_lag_s: int | None = None

    def to_lean_dsl(self) -> str:
        if self.max_quench_lag_s is not None and self.pip_tol_nl == 0:
            return (
                f"xfer_quench {self.src} -> {self.dst} "
                f"vol {self.vol_nl.to_lean_dsl()} "
                f"lag {self.lag_s.to_lean_dsl()} "
                f"deadline {self.max_quench_lag_s}"
            )
        return f"xfer {self.src} -> {self.dst} vol {self.vol_nl.to_lean_dsl()} pipTol {self.pip_tol_nl}"

    def to_tsv_token(self) -> str:
        ml = "none" if self.max_quench_lag_s is None else str(self.max_quench_lag_s)
        return (
            f"xfer:{self.src}:{self.dst}:{self.vol_nl.to_tsv_token()}:"
            f"{self.pip_tol_nl}:{self.lag_s.to_tsv_token()}:{ml}"
        )


@dataclass(frozen=True)
class FuzzySeal:
    well_id: int

    def to_lean_dsl(self) -> str:
        return f"seal_well {self.well_id}"

    def to_tsv_token(self) -> str:
        return f"seal:{self.well_id}"


@dataclass(frozen=True)
class FuzzyIncubate:
    well_id: int
    temp_deci_c: FuzzyVal
    dur_s: FuzzyVal
    evap_nl_per_hour: int = 1500

    def to_lean_dsl(self) -> str:
        return (
            f"incubate_well {self.well_id} "
            f"at {self.temp_deci_c.to_lean_dsl()} "
            f"for {self.dur_s.to_lean_dsl()} "
            f"evapRate {self.evap_nl_per_hour}"
        )

    def to_tsv_token(self) -> str:
        return (
            f"inc:{self.well_id}:{self.temp_deci_c.to_tsv_token()}:"
            f"{self.dur_s.to_tsv_token()}:{self.evap_nl_per_hour}"
        )


@dataclass(frozen=True)
class FuzzyAgitate:
    well_id: int
    shear_rate: FuzzyVal
    strokes: FuzzyVal

    def to_lean_dsl(self) -> str:
        return f"mix_well {self.well_id} shear {self.shear_rate.to_lean_dsl()} strokes {self.strokes.to_lean_dsl()}"

    def to_tsv_token(self) -> str:
        return f"agit:{self.well_id}:{self.shear_rate.to_tsv_token()}:{self.strokes.to_tsv_token()}"


@dataclass(frozen=True)
class FuzzyObserveUntil:
    well_id: int
    phenomenon: str
    sensor_id: str
    window_s: FuzzyVal
    hard_cutoff_s: int
    quench_well_id: int | None = None

    def to_lean_dsl(self) -> str:
        ph = _escape_lean_str(self.phenomenon)
        sid = _escape_lean_str(self.sensor_id)
        return (
            f'observe_until {self.well_id} phenom "{ph}" sensor "{sid}" '
            f"window {self.window_s.to_lean_dsl()} cutoff {self.hard_cutoff_s}"
        )

    def to_tsv_token(self) -> str:
        ph = _sanitize_tsv_token(self.phenomenon) or "phenomenon"
        sid = _sanitize_tsv_token(self.sensor_id) or "sensor"
        qw = "none" if self.quench_well_id is None else str(self.quench_well_id)
        return f"obs:{self.well_id}:{ph}:{sid}:{self.window_s.to_tsv_token()}:{self.hard_cutoff_s}:{qw}"


FuzzyStep = Union[FuzzyTransfer, FuzzySeal, FuzzyIncubate, FuzzyAgitate, FuzzyObserveUntil]


@dataclass(frozen=True)
class WorkcellCapabilities:
    available_sensors: tuple[str, ...] = ()
    human_watchpoint: bool = False

    def to_lean_expr(self) -> str:
        sensors = ", ".join(f'"{_escape_lean_str(s)}"' for s in self.available_sensors)
        hw = "true" if self.human_watchpoint else "false"
        return f"{{ availableSensors := [{sensors}], humanWatchpoint := {hw} }}"


def _to_lean_ident(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", name).strip("_")
    if not cleaned:
        return "generatedProtocol"
    if cleaned[0].isdigit():
        cleaned = f"proto_{cleaned}"
    return cleaned[0].lower() + cleaned[1:]


@dataclass(frozen=True)
class FuzzyProgram:
    name: str
    wells: tuple[FuzzyWellSpec, ...]
    steps: tuple[FuzzyStep, ...]

    def to_lean_def(self, def_name: str | None = None) -> str:
        ident = def_name or _to_lean_ident(self.name)
        wells_block = ",\n      ".join(w.to_lean_expr() for w in self.wells)
        steps_block = ",\n      ".join(s.to_lean_dsl() for s in self.steps)
        lines = [
            f"def {ident} : FuzzyProgram :=",
            f'  lab_protocol "{_escape_lean_str(self.name)}"',
            "    with_wells [",
            f"      {wells_block}" if wells_block else "",
            "    ]",
            "    do_steps [",
            f"      {steps_block}" if steps_block else "",
            "    ]",
        ]
        return "\n".join(ln for ln in lines if ln != "")

    def to_lean_module(
        self,
        *,
        namespace: str = "AutoLabLean.GeneratedProtocols",
        def_name: str | None = None,
        include_guard: bool = True,
        capabilities: WorkcellCapabilities | None = None,
        expected_verdict: VerdictTag | None = None,
    ) -> str:
        return render_lean_protocol_module(
            [self],
            namespace=namespace,
            def_names=[def_name] if def_name else None,
            include_guards=include_guard,
            capabilities=capabilities,
            expected_verdicts=[expected_verdict] if expected_verdict else None,
        )


@dataclass(frozen=True)
class HalTransfer:
    src: int
    dst: int
    vol_nl: int
    max_lag_s: int


@dataclass(frozen=True)
class HalSeal:
    well_id: int


@dataclass(frozen=True)
class HalIncubate:
    well_id: int
    temp_deci_c: int
    dur_s: int


@dataclass(frozen=True)
class HalAgitate:
    well_id: int
    shear_rate: int
    strokes: int


@dataclass(frozen=True)
class HalSensorGuardedWait:
    well_id: int
    phenomenon: str
    sensor_id: str
    min_s: int
    opt_lo_s: int
    opt_hi_s: int
    hard_cutoff_s: int


HalInstr = Union[HalTransfer, HalSeal, HalIncubate, HalAgitate, HalSensorGuardedWait]


@dataclass(frozen=True)
class AbstractWellState:
    vol_nl: Interval
    solute_fmol: Interval
    dead_vol_nl: int
    cap_vol_nl: int
    sealed: bool
    fragility: CargoFragility


@dataclass(frozen=True)
class FuzzyVerdictResult:
    verdict: VerdictTag
    hal: tuple[HalInstr, ...] = ()
    scheduling_slack_s: int = 0
    alpha_star_permille: int | None = None
    reason: str = ""

    @property
    def is_executable(self) -> bool:
        return self.verdict in ("NECESSARILY_SAFE", "CORE_SAFE_NEEDS_NARROWING")


# ---------------------------------------------------------------------------
# 3. Exact Mirror Abstract Interpreter, `alpha*` Narrower & HAL Lowerer
# ---------------------------------------------------------------------------


def evap_interval(sealed: bool, evap_nl_per_hour: int, dur_iv: Interval) -> Interval:
    if sealed or evap_nl_per_hour <= 0:
        return Interval(0, 0)
    lo = (evap_nl_per_hour * max(0, dur_iv.lo)) // 3600
    hi = (evap_nl_per_hour * max(0, dur_iv.hi) + 3599) // 3600
    return Interval(lo, hi)


def moved_solute_interval(src_vol: Interval, src_sol: Interval, eff_vol: Interval) -> Interval:
    if src_vol.lo <= 0 or src_vol.hi <= 0 or src_sol.hi <= 0 or eff_vol.hi <= 0:
        return Interval(0, 0)
    num_lo = max(0, src_sol.lo) * max(0, eff_vol.lo)
    num_hi = max(0, src_sol.hi) * max(0, eff_vol.hi)
    return Interval(num_lo // src_vol.hi, (num_hi + src_vol.lo - 1) // src_vol.lo)


def eval_transfer_pair(
    alpha_permille: int,
    ws_src: AbstractWellState,
    ws_dst: AbstractWellState,
    src: int,
    dst: int,
    vol: FuzzyVal,
    pip_tol: int,
    lag: FuzzyVal,
    max_lag_opt: int | None,
) -> tuple[AbstractWellState, AbstractWellState] | str:
    if not vol.wf or not lag.wf:
        return f"malformed fuzzy trapezoid on transfer({src}->{dst})"
    if ws_src.sealed or ws_dst.sealed:
        return f"cannot transfer across sealed well ({src}->{dst})"
    tol = max(0, pip_tol)
    base_iv = vol.alpha_cut(alpha_permille)
    eff_iv = Interval(base_iv.lo - tol, base_iv.hi + tol)
    new_src_vol = ws_src.vol_nl.sub(eff_iv)
    new_dst_vol = ws_dst.vol_nl.add(eff_iv)
    if eff_iv.lo <= 0:
        return f"non-positive transfer lower bound {eff_iv.lo} nL ({vol.label})"
    if new_src_vol.lo < ws_src.dead_vol_nl:
        return (
            f"source well {src} dead-volume underflow at α={alpha_permille}‰: "
            f"min remaining {new_src_vol.lo} nL < deadVol {ws_src.dead_vol_nl} nL ({vol.label})"
        )
    if new_dst_vol.hi > ws_dst.cap_vol_nl:
        return (
            f"dest well {dst} capacity overflow at α={alpha_permille}‰: "
            f"max volume {new_dst_vol.hi} nL > cap {ws_dst.cap_vol_nl} nL ({vol.label})"
        )
    moved_sol = moved_solute_interval(ws_src.vol_nl, ws_src.solute_fmol, eff_iv)
    new_src_sol = clamp_nonneg_interval(ws_src.solute_fmol.sub(moved_sol))
    new_dst_sol = ws_dst.solute_fmol.add(moved_sol)
    next_src = AbstractWellState(
        vol_nl=new_src_vol,
        solute_fmol=new_src_sol,
        dead_vol_nl=ws_src.dead_vol_nl,
        cap_vol_nl=ws_src.cap_vol_nl,
        sealed=ws_src.sealed,
        fragility=ws_src.fragility,
    )
    next_dst = AbstractWellState(
        vol_nl=new_dst_vol,
        solute_fmol=new_dst_sol,
        dead_vol_nl=ws_dst.dead_vol_nl,
        cap_vol_nl=ws_dst.cap_vol_nl,
        sealed=ws_dst.sealed,
        fragility=ws_dst.fragility,
    )
    if max_lag_opt is not None:
        lag_hi = lag.alpha_cut(alpha_permille).hi
        if lag_hi > max_lag_opt:
            return f"quench/transfer lag {lag_hi}s exceeds deadline {max_lag_opt}s at α={alpha_permille}‰ ({lag.label})"
    return (next_src, next_dst)


def run_at_alpha(
    alpha_permille: int,
    caps: WorkcellCapabilities,
    prog: FuzzyProgram,
) -> dict[int, AbstractWellState] | str:
    for w in prog.wells:
        if not (0 <= w.dead_vol_nl <= w.init_vol_nl <= w.cap_vol_nl and 0 <= w.init_solute_fmol):
            return f"invalid initial well bounds on {w.name}"
    state_list: list[tuple[int, AbstractWellState]] = [
        (
            w.well_id,
            AbstractWellState(
                vol_nl=Interval(w.init_vol_nl, w.init_vol_nl),
                solute_fmol=Interval(w.init_solute_fmol, w.init_solute_fmol),
                dead_vol_nl=w.dead_vol_nl,
                cap_vol_nl=w.cap_vol_nl,
                sealed=w.sealed,
                fragility=w.fragility,
            ),
        )
        for w in prog.wells
    ]

    def lookup(wid: int) -> AbstractWellState | None:
        for k, v in state_list:
            if k == wid:
                return v
        return None

    def update(wid: int, ws: AbstractWellState) -> None:
        for i, (k, _) in enumerate(state_list):
            if k == wid:
                state_list[i] = (wid, ws)

    for step in prog.steps:
        if isinstance(step, FuzzyTransfer):
            if step.src == step.dst:
                return f"self-transfer on well {step.src} is disallowed"
            ws_src = lookup(step.src)
            if ws_src is None:
                return f"undeclared source well {step.src}"
            ws_dst = lookup(step.dst)
            if ws_dst is None:
                return f"undeclared dest well {step.dst}"
            res = eval_transfer_pair(
                alpha_permille,
                ws_src,
                ws_dst,
                step.src,
                step.dst,
                step.vol_nl,
                step.pip_tol_nl,
                step.lag_s,
                step.max_quench_lag_s,
            )
            if isinstance(res, str):
                return res
            update(step.src, res[0])
            update(step.dst, res[1])

        elif isinstance(step, FuzzySeal):
            ws = lookup(step.well_id)
            if ws is None:
                return f"undeclared well {step.well_id}"
            update(
                step.well_id,
                AbstractWellState(
                    vol_nl=ws.vol_nl,
                    solute_fmol=ws.solute_fmol,
                    dead_vol_nl=ws.dead_vol_nl,
                    cap_vol_nl=ws.cap_vol_nl,
                    sealed=True,
                    fragility=ws.fragility,
                ),
            )

        elif isinstance(step, FuzzyIncubate):
            if not step.temp_deci_c.wf or not step.dur_s.wf:
                return f"malformed fuzzy trapezoid on incubate(well={step.well_id})"
            ws = lookup(step.well_id)
            if ws is None:
                return f"undeclared well {step.well_id}"
            temp_iv = step.temp_deci_c.alpha_cut(alpha_permille)
            dur_iv = step.dur_s.alpha_cut(alpha_permille)
            if temp_iv.hi >= 800 and not ws.sealed:
                return (
                    f"high-temperature incubation ({temp_iv.hi} deci-°C >= 80.0°C) "
                    f"requires sealed container on well {step.well_id}"
                )
            evap_iv = evap_interval(ws.sealed, step.evap_nl_per_hour, dur_iv)
            new_vol = ws.vol_nl.sub(evap_iv)
            if new_vol.lo < ws.dead_vol_nl:
                return (
                    f"evaporation underflow on well {step.well_id} at α={alpha_permille}‰ "
                    f"({step.dur_s.label} @ {step.temp_deci_c.label}): "
                    f"post-evap min {new_vol.lo} nL < deadVol {ws.dead_vol_nl} nL"
                )
            update(
                step.well_id,
                AbstractWellState(
                    vol_nl=new_vol,
                    solute_fmol=ws.solute_fmol,
                    dead_vol_nl=ws.dead_vol_nl,
                    cap_vol_nl=ws.cap_vol_nl,
                    sealed=ws.sealed,
                    fragility=ws.fragility,
                ),
            )

        elif isinstance(step, FuzzyAgitate):
            if not step.shear_rate.wf or not step.strokes.wf:
                return f"malformed fuzzy trapezoid on agitate(well={step.well_id})"
            ws = lookup(step.well_id)
            if ws is None:
                return f"undeclared well {step.well_id}"
            shear_iv = step.shear_rate.alpha_cut(alpha_permille)
            stroke_iv = step.strokes.alpha_cut(alpha_permille)
            if shear_iv.hi > ws.fragility.max_shear:
                return (
                    f"shear damage on well {step.well_id} at α={alpha_permille}‰ ({step.shear_rate.label}): "
                    f"max shear {shear_iv.hi} s⁻¹ > cargo limit {ws.fragility.max_shear} s⁻¹"
                )
            if stroke_iv.lo < 3:
                return (
                    f"insufficient mixing homogenization strokes on well {step.well_id}: "
                    f"min strokes {stroke_iv.lo} < 3 ({step.strokes.label})"
                )

        elif isinstance(step, FuzzyObserveUntil):
            if not step.window_s.wf:
                return f"malformed fuzzy window on observeUntil({step.phenomenon})"
            if lookup(step.well_id) is None:
                return f"undeclared well {step.well_id}"
            has_sensor = step.sensor_id in caps.available_sensors
            if not has_sensor and not caps.human_watchpoint:
                return (
                    f"epistemic modal obligation undischarged: phenomenon '{step.phenomenon}' "
                    f"requires live sensor '{step.sensor_id}' or humanWatchpoint"
                )
            win_iv = step.window_s.alpha_cut(alpha_permille)
            if win_iv.hi > step.hard_cutoff_s:
                return (
                    f"fuzzy observation tail {win_iv.hi}s exceeds chemical degradation "
                    f"hard cutoff {step.hard_cutoff_s}s at α={alpha_permille}‰ ({step.window_s.label})"
                )

    return dict(state_list)


def total_scheduling_slack_s(steps: Sequence[FuzzyStep]) -> int:
    acc = 0
    for s in steps:
        if isinstance(s, FuzzyIncubate):
            acc += s.dur_s.supp_hi - s.dur_s.supp_lo
        elif isinstance(s, FuzzyObserveUntil):
            acc += s.window_s.supp_hi - s.window_s.supp_lo
    return acc


def clamp_fuzzy_to_alpha(alpha_permille: int, q: FuzzyVal) -> FuzzyVal:
    if not q.wf:
        return q
    iv = q.alpha_cut(alpha_permille)
    a = min(int(alpha_permille), 1000)
    return FuzzyVal(
        supp_lo=min(iv.lo, q.core_lo),
        core_lo=q.core_lo,
        core_hi=q.core_hi,
        supp_hi=max(iv.hi, q.core_hi),
        label=f"{q.label}[narrowed->α={a}‰]",
    )


def narrow_step_to_alpha(alpha_permille: int, step: FuzzyStep) -> FuzzyStep:
    if isinstance(step, FuzzyTransfer):
        return FuzzyTransfer(
            src=step.src,
            dst=step.dst,
            vol_nl=clamp_fuzzy_to_alpha(alpha_permille, step.vol_nl),
            pip_tol_nl=step.pip_tol_nl,
            lag_s=clamp_fuzzy_to_alpha(alpha_permille, step.lag_s),
            max_quench_lag_s=step.max_quench_lag_s,
        )
    if isinstance(step, FuzzySeal):
        return step
    if isinstance(step, FuzzyIncubate):
        return FuzzyIncubate(
            well_id=step.well_id,
            temp_deci_c=clamp_fuzzy_to_alpha(alpha_permille, step.temp_deci_c),
            dur_s=clamp_fuzzy_to_alpha(alpha_permille, step.dur_s),
            evap_nl_per_hour=step.evap_nl_per_hour,
        )
    if isinstance(step, FuzzyAgitate):
        return FuzzyAgitate(
            well_id=step.well_id,
            shear_rate=clamp_fuzzy_to_alpha(alpha_permille, step.shear_rate),
            strokes=clamp_fuzzy_to_alpha(alpha_permille, step.strokes),
        )
    return FuzzyObserveUntil(
        well_id=step.well_id,
        phenomenon=step.phenomenon,
        sensor_id=step.sensor_id,
        window_s=clamp_fuzzy_to_alpha(alpha_permille, step.window_s),
        hard_cutoff_s=step.hard_cutoff_s,
        quench_well_id=step.quench_well_id,
    )


def narrow_program_to_alpha(alpha_permille: int, prog: FuzzyProgram) -> FuzzyProgram:
    a = min(int(alpha_permille), 1000)
    return FuzzyProgram(
        name=f"{prog.name} [α={a}‰-Narrowed]",
        wells=prog.wells,
        steps=tuple(narrow_step_to_alpha(alpha_permille, s) for s in prog.steps),
    )


def clamp_fuzzy_to_core(q: FuzzyVal) -> FuzzyVal:
    if not q.wf:
        return q
    return FuzzyVal(
        supp_lo=q.core_lo,
        core_lo=q.core_lo,
        core_hi=q.core_hi,
        supp_hi=q.core_hi,
        label=f"{q.label}[narrowed->core]",
    )


def narrow_step_to_core(step: FuzzyStep) -> FuzzyStep:
    if isinstance(step, FuzzyTransfer):
        return FuzzyTransfer(
            src=step.src,
            dst=step.dst,
            vol_nl=clamp_fuzzy_to_core(step.vol_nl),
            pip_tol_nl=step.pip_tol_nl,
            lag_s=clamp_fuzzy_to_core(step.lag_s),
            max_quench_lag_s=step.max_quench_lag_s,
        )
    if isinstance(step, FuzzySeal):
        return step
    if isinstance(step, FuzzyIncubate):
        return FuzzyIncubate(
            well_id=step.well_id,
            temp_deci_c=clamp_fuzzy_to_core(step.temp_deci_c),
            dur_s=clamp_fuzzy_to_core(step.dur_s),
            evap_nl_per_hour=step.evap_nl_per_hour,
        )
    if isinstance(step, FuzzyAgitate):
        return FuzzyAgitate(
            well_id=step.well_id,
            shear_rate=clamp_fuzzy_to_core(step.shear_rate),
            strokes=clamp_fuzzy_to_core(step.strokes),
        )
    return FuzzyObserveUntil(
        well_id=step.well_id,
        phenomenon=step.phenomenon,
        sensor_id=step.sensor_id,
        window_s=clamp_fuzzy_to_core(step.window_s),
        hard_cutoff_s=step.hard_cutoff_s,
        quench_well_id=step.quench_well_id,
    )


def narrow_program_to_core(prog: FuzzyProgram) -> FuzzyProgram:
    return FuzzyProgram(
        name=f"{prog.name} [Core-Narrowed]",
        wells=prog.wells,
        steps=tuple(narrow_step_to_core(s) for s in prog.steps),
    )


def is_program_safe_at_alpha(alpha_permille: int, caps: WorkcellCapabilities, prog: FuzzyProgram) -> bool:
    return not isinstance(run_at_alpha(0, caps, narrow_program_to_alpha(alpha_permille, prog)), str)


def find_min_safe_alpha_permille(caps: WorkcellCapabilities, prog: FuzzyProgram) -> int | None:
    if not is_program_safe_at_alpha(1000, caps, prog):
        return None
    if is_program_safe_at_alpha(0, caps, prog):
        return 0
    lo, hi = 0, 1000
    for _ in range(12):
        if hi <= lo:
            break
        mid = (lo + hi) // 2
        if is_program_safe_at_alpha(mid, caps, prog):
            hi = mid
        else:
            lo = mid + 1
    if hi <= 1000 and is_program_safe_at_alpha(hi, caps, prog):
        return hi
    return 1000


def lower_step_to_hal(step: FuzzyStep) -> HalInstr:
    if isinstance(step, FuzzyTransfer):
        max_lag = step.max_quench_lag_s if step.max_quench_lag_s is not None else step.lag_s.supp_hi
        return HalTransfer(src=step.src, dst=step.dst, vol_nl=step.vol_nl.defuzz_core, max_lag_s=max_lag)
    if isinstance(step, FuzzySeal):
        return HalSeal(well_id=step.well_id)
    if isinstance(step, FuzzyIncubate):
        return HalIncubate(
            well_id=step.well_id,
            temp_deci_c=step.temp_deci_c.defuzz_core,
            dur_s=step.dur_s.defuzz_core,
        )
    if isinstance(step, FuzzyAgitate):
        return HalAgitate(
            well_id=step.well_id,
            shear_rate=step.shear_rate.defuzz_core,
            strokes=step.strokes.defuzz_core,
        )
    return HalSensorGuardedWait(
        well_id=step.well_id,
        phenomenon=step.phenomenon,
        sensor_id=step.sensor_id,
        min_s=step.window_s.supp_lo,
        opt_lo_s=step.window_s.core_lo,
        opt_hi_s=step.window_s.core_hi,
        hard_cutoff_s=step.hard_cutoff_s,
    )


def lower_program_to_hal(prog: FuzzyProgram) -> tuple[HalInstr, ...]:
    return tuple(lower_step_to_hal(s) for s in prog.steps)


def py_compile_and_verify_fuzzy_ir(
    prog: FuzzyProgram,
    caps: WorkcellCapabilities | None = None,
) -> FuzzyVerdictResult:
    eff_caps = caps or WorkcellCapabilities()
    for step in prog.steps:
        if isinstance(step, FuzzyObserveUntil):
            if step.sensor_id not in eff_caps.available_sensors and not eff_caps.human_watchpoint:
                return FuzzyVerdictResult(
                    verdict="EPISTEMIC_SENSOR_REQUIRED",
                    reason=f"phenomenon '{step.phenomenon}' requires live sensor '{step.sensor_id}' or humanWatchpoint",
                )

    support_res = run_at_alpha(0, eff_caps, prog)
    if not isinstance(support_res, str):
        return FuzzyVerdictResult(
            verdict="NECESSARILY_SAFE",
            hal=lower_program_to_hal(prog),
            scheduling_slack_s=total_scheduling_slack_s(prog.steps),
            alpha_star_permille=0,
        )

    narrowed = narrow_program_to_core(prog)
    core_res = run_at_alpha(0, eff_caps, narrowed)
    if not isinstance(core_res, str):
        alpha_star = find_min_safe_alpha_permille(eff_caps, prog)
        return FuzzyVerdictResult(
            verdict="CORE_SAFE_NEEDS_NARROWING",
            hal=lower_program_to_hal(narrowed),
            scheduling_slack_s=total_scheduling_slack_s(narrowed.steps),
            alpha_star_permille=1000 if alpha_star is None else alpha_star,
            reason=support_res,
        )

    return FuzzyVerdictResult(verdict="NECESSARILY_UNSAFE", reason=core_res)


# ---------------------------------------------------------------------------
# 4. Native Lean 4 Binary (`autolab-lean --batch-tsv`) Bridge & `.lean` Runner
# ---------------------------------------------------------------------------


def find_fuzzy_lean_binary() -> Path | None:
    bin_dir = LEAN_DIR / ".lake" / "build" / "bin"
    for name in ("autolab-lean.exe", "autolab-lean", "autolablean.exe", "autolablean"):
        candidate = bin_dir / name
        if candidate.is_file():
            return candidate
    return None


def format_fuzzy_ir_tsv(prog: FuzzyProgram, caps: WorkcellCapabilities | None = None) -> str:
    eff_caps = caps or WorkcellCapabilities()
    pname = _sanitize_tsv_token(prog.name) or "protocol"
    sensors_csv = ",".join(_sanitize_tsv_token(s) for s in eff_caps.available_sensors if s)
    hw = 1 if eff_caps.human_watchpoint else 0
    wells_spec = ";".join(w.to_tsv_token() for w in prog.wells)
    steps_spec = ";".join(s.to_tsv_token() for s in prog.steps)
    return f"FUZZY_IR\t{pname}\t{sensors_csv}\t{hw}\t{wells_spec}\t{steps_spec}"


def _decode_hal_list(raw: str) -> tuple[HalInstr, ...]:
    if not raw:
        return ()
    out: list[HalInstr] = []
    for tok in raw.split(";"):
        if not tok:
            continue
        parts = tok.split(":")
        tag = parts[0]
        if tag == "xfer":
            out.append(HalTransfer(int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])))
        elif tag == "seal":
            out.append(HalSeal(int(parts[1])))
        elif tag == "inc":
            out.append(HalIncubate(int(parts[1]), int(parts[2]), int(parts[3])))
        elif tag == "agit":
            out.append(HalAgitate(int(parts[1]), int(parts[2]), int(parts[3])))
        elif tag == "wait":
            out.append(
                HalSensorGuardedWait(
                    well_id=int(parts[1]),
                    phenomenon=parts[2],
                    sensor_id=parts[3],
                    min_s=int(parts[4]),
                    opt_lo_s=int(parts[5]),
                    opt_hi_s=int(parts[6]),
                    hard_cutoff_s=int(parts[7]),
                )
            )
        else:
            raise ValueError(f"Unknown HAL token from Lean binary: {tok!r}")
    return tuple(out)


def _parse_kv_payload(extra: str) -> dict[str, str]:
    kv: dict[str, str] = {}
    for seg in extra.split("|"):
        if "=" in seg:
            k, v = seg.split("=", 1)
            kv[k] = v
    return kv


def parse_fuzzy_ir_trust_verdict(tv: TrustVerdict, prog: FuzzyProgram | None = None) -> FuzzyVerdictResult:
    if tv.allowed and tv.rule == "NECESSARILY_SAFE":
        kv = _parse_kv_payload(tv.extra)
        return FuzzyVerdictResult(
            verdict="NECESSARILY_SAFE",
            hal=_decode_hal_list(kv.get("hal", "")),
            scheduling_slack_s=int(kv.get("slack", "0")),
            alpha_star_permille=int(kv.get("alpha", "0")),
        )
    if tv.allowed and tv.rule == "CORE_SAFE_NEEDS_NARROWING":
        kv = _parse_kv_payload(tv.extra)
        slack = total_scheduling_slack_s(narrow_program_to_core(prog).steps) if prog is not None else 0
        return FuzzyVerdictResult(
            verdict="CORE_SAFE_NEEDS_NARROWING",
            hal=_decode_hal_list(kv.get("hal", "")),
            scheduling_slack_s=slack,
            alpha_star_permille=int(kv.get("alpha", "1000")),
            reason=kv.get("hazard", ""),
        )
    if tv.rule == "EPISTEMIC_SENSOR_REQUIRED":
        return FuzzyVerdictResult(verdict="EPISTEMIC_SENSOR_REQUIRED", reason=tv.detail)
    if tv.rule == "NECESSARILY_UNSAFE":
        return FuzzyVerdictResult(verdict="NECESSARILY_UNSAFE", reason=tv.detail)
    raise RuntimeError(f"Unexpected Lean FUZZY_IR response: {tv!r}")


def lean_compile_and_verify_batch(
    items: Sequence[tuple[FuzzyProgram, WorkcellCapabilities | None]],
    *,
    binary_path: Path | None = None,
) -> list[FuzzyVerdictResult]:
    if not items:
        return []
    kernel = LeanBatchKernel(binary_path=binary_path or find_fuzzy_lean_binary())
    lines = [format_fuzzy_ir_tsv(p, c) for p, c in items]
    raw_verdicts = kernel.eval_lines(lines)
    return [parse_fuzzy_ir_trust_verdict(tv, p) for tv, (p, _) in zip(raw_verdicts, items)]


def lean_compile_and_verify_fuzzy_ir(
    prog: FuzzyProgram,
    caps: WorkcellCapabilities | None = None,
    *,
    binary_path: Path | None = None,
) -> FuzzyVerdictResult:
    return lean_compile_and_verify_batch([(prog, caps)], binary_path=binary_path)[0]


def compile_and_verify_fuzzy_ir(
    prog: FuzzyProgram,
    caps: WorkcellCapabilities | None = None,
    *,
    backend: Literal["auto", "lean", "python"] = "auto",
    verify_parity: bool = False,
) -> FuzzyVerdictResult:
    if backend == "python":
        return py_compile_and_verify_fuzzy_ir(prog, caps)
    binary = find_fuzzy_lean_binary()
    if backend == "lean" or (backend == "auto" and binary is not None):
        lean_res = lean_compile_and_verify_fuzzy_ir(prog, caps, binary_path=binary)
        if verify_parity:
            py_res = py_compile_and_verify_fuzzy_ir(prog, caps)
            if (
                lean_res.verdict != py_res.verdict
                or lean_res.hal != py_res.hal
                or lean_res.alpha_star_permille != py_res.alpha_star_permille
                or lean_res.scheduling_slack_s != py_res.scheduling_slack_s
            ):
                raise AssertionError(f"Python <-> Lean FuzzyLabIR parity mismatch: py={py_res!r} vs lean={lean_res!r}")
        return lean_res
    return py_compile_and_verify_fuzzy_ir(prog, caps)


def find_lake_executable() -> str | None:
    on_path = shutil.which("lake")
    if on_path:
        return on_path
    home_elan = Path.home() / ".elan" / "bin" / ("lake.exe" if os.name == "nt" else "lake")
    if home_elan.is_file():
        return str(home_elan)
    return None


def verify_generated_lean_source(
    lean_source: str,
    *,
    lean_dir: Path = LEAN_DIR,
    timeout_s: float = 60.0,
) -> subprocess.CompletedProcess[str]:
    """Typecheck and `#guard`-verify generated `.lean` `lab_protocol` code via `lake env lean`."""
    lake_exe = find_lake_executable()
    if lake_exe is None:
        raise RuntimeError("`lake` executable not found on PATH or ~/.elan/bin.")
    env = dict(os.environ)
    elan_bin = str(Path(lake_exe).parent)
    env["PATH"] = f"{elan_bin}{os.pathsep}{env.get('PATH', '')}"
    with tempfile.NamedTemporaryFile(mode="w", suffix=".lean", encoding="utf-8", delete=False) as tmp:
        tmp.write(lean_source)
        tmp_path = Path(tmp.name)
    try:
        return subprocess.run(
            [lake_exe, "env", "lean", str(tmp_path)],
            cwd=str(lean_dir),
            env=env,
            text=True,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
    finally:
        tmp_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# 5. Lean 4 `LabDSL` `.lean` Module Code Generator
# ---------------------------------------------------------------------------


_VERDICT_CONSTRUCTOR: dict[VerdictTag, str] = {
    "NECESSARILY_SAFE": ".necessarilySafe _ _",
    "CORE_SAFE_NEEDS_NARROWING": ".coreSafeNeedsNarrowing _ _ _",
    "EPISTEMIC_SENSOR_REQUIRED": ".epistemicSensorRequired _",
    "NECESSARILY_UNSAFE": ".necessarilyUnsafe _",
}


def render_lean_protocol_module(
    programs: Sequence[FuzzyProgram],
    *,
    namespace: str = "AutoLabLean.GeneratedProtocols",
    def_names: Sequence[str | None] | None = None,
    include_guards: bool = True,
    capabilities: WorkcellCapabilities | None = None,
    expected_verdicts: Sequence[VerdictTag | None] | None = None,
) -> str:
    caps = capabilities or WorkcellCapabilities()
    lines = [
        "import AutoLabLean.ProtocolDSL",
        "",
        f"namespace {namespace}",
        "",
        "open AutoLabLean.FuzzyIR",
        "open AutoLabLean.ProtocolDSL",
        "",
    ]
    used_names: set[str] = set()
    for idx, prog in enumerate(programs):
        req_name = def_names[idx] if (def_names and idx < len(def_names)) else None
        base_ident = req_name or _to_lean_ident(prog.name)
        ident = base_ident
        suffix = 2
        while ident in used_names:
            ident = f"{base_ident}_{suffix}"
            suffix += 1
        used_names.add(ident)

        lines.append(prog.to_lean_def(def_name=ident))
        lines.append("")

        if include_guards:
            exp = expected_verdicts[idx] if (expected_verdicts and idx < len(expected_verdicts)) else None
            verdict_tag = exp or py_compile_and_verify_fuzzy_ir(prog, caps).verdict
            pat = _VERDICT_CONSTRUCTOR[verdict_tag]
            lines.extend(
                [
                    f"#guard match compileAndVerifyFuzzyIR {caps.to_lean_expr()} {ident} with",
                    f"  | {pat} => true",
                    "  | _ => false",
                    "",
                ]
            )
    lines.append(f"end {namespace}")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 6. Multi-Format Transpilers -> `FuzzyProgram` & `.lean` `LabDSL`
# ---------------------------------------------------------------------------


_VOL_UNIT_TO_NL: dict[str, float] = {
    "nl": 1.0,
    "ul": 1_000.0,
    "µl": 1_000.0,
    "ml": 1_000_000.0,
    "l": 1_000_000_000.0,
}

_TIME_UNIT_TO_S: dict[str, float] = {
    "s": 1.0,
    "sec": 1.0,
    "secs": 1.0,
    "second": 1.0,
    "seconds": 1.0,
    "m": 60.0,
    "min": 60.0,
    "mins": 60.0,
    "minute": 60.0,
    "minutes": 60.0,
    "h": 3600.0,
    "hr": 3600.0,
    "hrs": 3600.0,
    "hour": 3600.0,
    "hours": 3600.0,
}


def _parse_volume_nl(val: Any, default_unit: str = "ul") -> int:
    if isinstance(val, (int, float)):
        return int(round(float(val) * _VOL_UNIT_TO_NL[default_unit.lower()]))
    s = str(val).strip()
    m = re.match(r"^([0-9]+(?:\.[0-9]+)?)\s*(nl|ul|µl|ml|l)?$", s, flags=re.IGNORECASE)
    if not m:
        raise ValueError(f"Cannot parse volume quantity: {val!r}")
    num = float(m.group(1))
    unit = (m.group(2) or default_unit).lower()
    return int(round(num * _VOL_UNIT_TO_NL[unit]))


def parse_fuzzy_temperature_strict(raw: Any) -> FuzzyVal | None:
    """Parse temperature into a fixed-point `FuzzyVal` (`0.1 C`), returning `None` if unrecognized."""
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        c = float(raw)
        if 36.5 <= c <= 37.5:
            return LEXICON["body37C"]
        if 20.0 <= c <= 25.0:
            return LEXICON["roomTemp"]
        if 3.0 <= c <= 5.0:
            return LEXICON["coldRoom"]
        if 0.0 <= c <= 1.0:
            return LEXICON["onIce"]
        return FuzzyVal.with_tol(int(round(c * 10)), 5, label=f"~{c:g}C")

    raw_s = str(raw).strip()
    if not raw_s:
        return None
    s = raw_s.lower()
    if "dry ice" in s or "dry-ice" in s:
        return EXTENDED_LEXICON["dryIce"]
    if any(k in s for k in ("-80 freezer", "ultra-low", "deep freeze", "-80 c", "-80°c", "-80c")):
        return EXTENDED_LEXICON["ultraLow80"]
    if any(k in s for k in ("-20 freezer", "standard freezer", "freezer", "-20 c", "-20°c", "-20c")):
        return EXTENDED_LEXICON["freezer20"]
    if any(k in s for k in ("room temp", "ambient", "benchtop")) or re.search(
        r"(?<![-\w])(?:RT|r\.t\.)(?![-\w])"
        r"(?!\s*(?:[-/]\s*(?i:PCR|qPCR|LAMP)|(?i:reaction|buffer|enzyme|mix|primer|step|kit|product|polymerase|transcriptase)\b))",
        raw_s,
    ):
        return LEXICON["roomTemp"]
    if any(k in s for k in ("cold room", "refrigerat", "fridge", "4 c", "4°c", "4c")):
        return LEXICON["coldRoom"]
    if any(k in s for k in ("on ice", "ice bath", "ice-bath", "ice-cold", "ice cold", "0 c", "0°c", "0c")):
        return LEXICON["onIce"]
    if "body temp" in s or "physiological temp" in s or re.search(r"\b37(?:\.0)?\s*°?\s*c\b", s):
        return LEXICON["body37C"]
    if any(k in s for k in ("lukewarm", "tepid", "hand-warm", "slightly warm", "gently heat")) or re.search(
        r"\bwarm(?:ed)?\b", s
    ):
        return EXTENDED_LEXICON["warm"]
    if "reflux" in s:
        for solv, bp_deci in SOLVENT_BOILING_POINTS_DECI_C.items():
            if re.search(rf"\b{re.escape(solv)}\b", s):
                return FuzzyVal.with_tol(bp_deci, 10, label=f"~reflux_{solv}")
        return None
    m = re.search(r"(-?[0-9]+(?:\.[0-9]+)?)\s*°?\s*c\b", s)
    if m:
        deci = int(round(float(m.group(1)) * 10))
        return FuzzyVal.with_tol(deci, 5, label=f"~{m.group(1)}C")
    return None


def _parse_fuzzy_temperature(raw: Any, *, allow_ambient_default: bool = False) -> FuzzyVal:
    parsed = parse_fuzzy_temperature_strict(raw)
    if parsed is not None:
        return parsed
    if allow_ambient_default:
        return LEXICON["roomTemp"]
    raise ValueError(f"Unrecognized temperature expression (fail-closed, no silent roomTemp fallback): {raw!r}")


def _parse_hint_interval_s(text: str) -> FuzzyVal | None:
    m_range = re.search(
        r"\(\s*([0-9]+(?:\.[0-9]+)?)\s*(?:[-–]|to)\s*([0-9]+(?:\.[0-9]+)?)\s*"
        r"(s|sec|secs|seconds|m|min|mins|minutes|h|hr|hrs|hour|hours)\s*\)",
        text,
        flags=re.IGNORECASE,
    )
    if m_range:
        mult = _TIME_UNIT_TO_S[m_range.group(3).lower()]
        lo = int(round(float(m_range.group(1)) * mult))
        hi = int(round(float(m_range.group(2)) * mult))
        lbl = f"({m_range.group(1)}-{m_range.group(2)}{m_range.group(3)})"
        return FuzzyVal.trap(lo, lo, hi, hi, lbl)

    m_single = re.search(
        r"\(\s*([0-9]+(?:\.[0-9]+)?)\s*(s|sec|secs|seconds|m|min|mins|minutes|h|hr|hrs|hour|hours)\s*\)",
        text,
        flags=re.IGNORECASE,
    )
    if m_single:
        mult = _TIME_UNIT_TO_S[m_single.group(2).lower()]
        v = int(round(float(m_single.group(1)) * mult))
        return FuzzyVal.crisp(v, label=f"({m_single.group(1)}{m_single.group(2)})")
    return None


def parse_fuzzy_duration_strict(
    raw: Any,
    default_unit: str = "s",
    *,
    is_dry: bool = False,
    context: str | None = None,
) -> FuzzyVal | None:
    """Parse duration into a fixed-point `FuzzyVal` (`s`), returning `None` if unrecognized or ambiguous."""
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        sec = int(round(float(raw) * _TIME_UNIT_TO_S[default_unit.lower()]))
        return FuzzyVal.crisp(sec)

    s = str(raw).strip()
    if not s:
        return None
    low = s.lower()

    # Wide asymmetric invariance pattern: "30 min (as short as 5 min or as long as overnight / 4 h)"
    m_asym = re.search(
        r"([0-9]+(?:\.[0-9]+)?)\s*(min|mins|minutes|s|sec|secs|seconds|h|hr|hrs|hour|hours)"
        r".*as\s+short\s+as\s+([0-9]+(?:\.[0-9]+)?)\s*(min|mins|minutes|s|sec|secs|seconds|h|hr|hrs|hour|hours)"
        r".*as\s+long\s+as\s+(overnight|([0-9]+(?:\.[0-9]+)?)\s*(min|mins|minutes|s|sec|secs|seconds|h|hr|hrs|hour|hours))",
        low,
    )
    if m_asym:
        core = int(round(float(m_asym.group(1)) * _TIME_UNIT_TO_S[m_asym.group(2)]))
        supp_lo = int(round(float(m_asym.group(3)) * _TIME_UNIT_TO_S[m_asym.group(4)]))
        tail_tok = m_asym.group(5)
        if "overnight" in tail_tok:
            supp_hi = LEXICON["overnight"].supp_hi
        else:
            supp_hi = int(round(float(m_asym.group(6)) * _TIME_UNIT_TO_S[m_asym.group(7)]))
        if supp_lo <= core <= supp_hi:
            return FuzzyVal.trap(supp_lo, core, core, supp_hi, "asym_invariance_window")
        return None

    if "briefly" in low:
        ctx = (context or "").lower()
        if is_dry or "dry" in low or ctx == "dry":
            base: FuzzyVal | None = LEXICON["brieflyDry"]
        elif any(k in low for k in ("spin", "centrifug")) or ctx == "spin":
            base = EXTENDED_LEXICON["brieflySpin"]
        elif "vortex" in low or ctx == "vortex":
            base = EXTENDED_LEXICON["brieflyVortex"]
        elif any(k in low for k in ("wash", "rinse")) or ctx == "wash":
            base = LEXICON["brieflyWash"]
        else:
            base = None
        if base is None:
            return None
        hint = _parse_hint_interval_s(s)
        return FuzzyVal.meet_or_contradict(base, hint) if hint is not None else base

    if "overnight" in low or re.search(r"\bo/n\b|\bo\.n\.\b", low):
        hint = _parse_hint_interval_s(s)
        return FuzzyVal.meet_or_contradict(LEXICON["overnight"], hint) if hint is not None else LEXICON["overnight"]

    if "immediately" in low:
        return LEXICON["immediately"]

    if "quickly" in low:
        return EXTENDED_LEXICON["quickly"]

    if "dropwise" in low:
        return LEXICON["dropwise"]

    m_exact = re.search(
        r"exactly\s+([0-9]+(?:\.[0-9]+)?)\s*(s|sec|secs|seconds|m|min|mins|minutes|h|hr|hrs|hour|hours)",
        low,
    )
    if m_exact:
        sec = int(round(float(m_exact.group(1)) * _TIME_UNIT_TO_S[m_exact.group(2)]))
        tol = max(1, sec // 30)
        return FuzzyVal.trap(sec - tol, sec, sec, sec + tol, f"exactly_{sec}s")

    m_rng = re.search(
        r"([0-9]+(?:\.[0-9]+)?)\s*(?:[-–]|to)\s*([0-9]+(?:\.[0-9]+)?)\s*"
        r"(s|sec|secs|seconds|m|min|mins|minutes|h|hr|hrs|hour|hours)",
        low,
    )
    if m_rng:
        mult = _TIME_UNIT_TO_S[m_rng.group(3)]
        lo = int(round(float(m_rng.group(1)) * mult))
        hi = int(round(float(m_rng.group(2)) * mult))
        pad = max(1, (hi - lo) // 4)
        return FuzzyVal.trap(max(1, lo - pad), lo, hi, hi + pad, f"{m_rng.group(1)}-{m_rng.group(2)}{m_rng.group(3)}")

    m_num = re.search(
        r"([0-9]+(?:\.[0-9]+)?)\s*(s|sec|secs|seconds|m|min|mins|minutes|h|hr|hrs|hour|hours)\b",
        low,
    )
    if m_num and m_num.group(1):
        unit = m_num.group(2).lower()
        sec = int(round(float(m_num.group(1)) * _TIME_UNIT_TO_S[unit]))
        tol = max(1, sec // 20) if sec >= 60 else 0
        return FuzzyVal.with_tol(sec, tol, label=f"{sec}s") if tol > 0 else FuzzyVal.crisp(sec)

    m_bare = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)", low)
    if m_bare:
        sec = int(round(float(m_bare.group(1)) * _TIME_UNIT_TO_S[default_unit.lower()]))
        tol = max(1, sec // 20) if sec >= 60 else 0
        return FuzzyVal.with_tol(sec, tol, label=f"{sec}s") if tol > 0 else FuzzyVal.crisp(sec)

    return None


def _parse_fuzzy_duration(
    raw: Any,
    default_unit: str = "s",
    *,
    is_dry: bool = False,
    context: str | None = None,
) -> FuzzyVal:
    parsed = parse_fuzzy_duration_strict(raw, default_unit=default_unit, is_dry=is_dry, context=context)
    if parsed is not None:
        return parsed
    raise ValueError(f"Unrecognized or unqualified duration expression (fail-closed): {raw!r}")


def parse_fuzzy_shear_strict(raw: Any) -> FuzzyVal | None:
    """Parse mixing shear adverb/rpm into `FuzzyVal` (`s^-1`), returning `None` if unrecognized."""
    s = str(raw).strip().lower()
    if not s:
        return None
    if any(k in s for k in ("vigorous", "vortex", "high speed", "harsh", "shake hard")):
        return LEXICON["vigorously"]
    if any(k in s for k in ("gentle", "gently", "invert", "slow", "wide-bore", "rock")):
        return LEXICON["gently"]
    if any(k in s for k in ("mix well", "thorough", "moderate", "homogeniz")):
        return LEXICON["mixWell"]
    m = re.search(r"\b([0-9]+)\s*(?:rpm|s\^-1|s⁻¹)?\b", s)
    if m and ("rpm" in s or "speed" in s or re.fullmatch(r"[0-9]+", s)):
        rpm = int(m.group(1))
        if rpm >= 1000:
            return LEXICON["vigorously"]
        if rpm >= 300:
            return LEXICON["mixWell"]
        return LEXICON["gently"]
    return None


def _parse_fuzzy_shear(raw: Any) -> FuzzyVal:
    parsed = parse_fuzzy_shear_strict(raw)
    if parsed is not None:
        return parsed
    raise ValueError(f"Unrecognized shear/mixing expression (fail-closed, no silent gently fallback): {raw!r}")


def _infer_fragility(text: str) -> CargoFragility:
    low = text.lower()
    if any(k in low for k in ("gdna", "genomic", "cell", "chlorella", "ecoli", "hek293", "bacteria")):
        return CargoFragility.FRAGILE_GENOMIC_OR_CELL
    if any(k in low for k in ("protein", "enzyme", "antibody", "eluate", "ni-nta", "lysate", "gel")):
        return CargoFragility.PROTEIN_COMPLEX
    return CargoFragility.ROBUST_BUFFER


def _infer_labware_cap_nl(labware_name: str, well_ref: str) -> tuple[int, int]:
    """Return `(cap_vol_nl, dead_vol_nl)` from labware slug or well prefix."""
    low = f"{labware_name} {well_ref}".lower()
    if "15ml" in low or "reservoir" in low or well_ref.lower().startswith("res"):
        return (15_000_000, 50_000)
    if "3.4ml" in low or "24_wellplate" in low:
        return (3_400_000, 20_000)
    if "384" in low or re.search(r":[i-p][0-9]{1,2}$", well_ref.lower()):
        return (112_000, 0)
    if "360ul" in low or "96_wellplate" in low or "plate" in low:
        return (360_000, 0)
    return (2_000_000, 10_000)


def _expand_well_ref(ref: str) -> list[str]:
    """Expand Opentrons compact ranges like `plate:A1-A8` or `plate:A1-H1`."""
    if ":" not in ref:
        return [ref.strip()]
    slot, well_part = ref.split(":", 1)
    slot = slot.strip()
    well_part = well_part.strip()
    m = re.match(r"^([A-Pa-p])([0-9]{1,2})\s*-\s*([A-Pa-p])([0-9]{1,2})$", well_part)
    if not m:
        return [f"{slot}:{well_part}"]
    r1, c1, r2, c2 = m.group(1).upper(), int(m.group(2)), m.group(3).upper(), int(m.group(4))
    if r1 == r2 and c1 <= c2:
        return [f"{slot}:{r1}{c}" for c in range(c1, c2 + 1)]
    if c1 == c2 and ord(r1) <= ord(r2):
        return [f"{slot}:{chr(rc)}{c1}" for rc in range(ord(r1), ord(r2) + 1)]
    return [f"{slot}:{well_part}"]


def _next_row_wells(first_well: str, count: int) -> list[str]:
    slot, coord = first_well.split(":", 1) if ":" in first_well else ("plate", first_well)
    m = re.match(r"^([A-Pa-p])([0-9]{1,2})$", coord.strip())
    if not m:
        return [f"{slot}:W{i + 1}" for i in range(count)]
    row, col0 = m.group(1).upper(), int(m.group(2))
    return [f"{slot}:{row}{col0 + i}" for i in range(count)]


def _default_pip_tol_nl(vol_nl: int) -> int:
    return max(100, int(round(vol_nl * 0.015)))


def transpile_opentrons_protocol(
    source: str | Path | Mapping[str, Any],
    *,
    name: str | None = None,
) -> FuzzyProgram:
    """Transpile an Opentrons YAML/JSON protocol (`examples/opentrons/*.yaml`) into `FuzzyProgram`."""
    if isinstance(source, Path):
        data = yaml.safe_load(source.read_text(encoding="utf-8"))
        fallback_name = source.stem
    elif isinstance(source, str):
        data = yaml.safe_load(source)
        fallback_name = "Opentrons_Protocol"
    else:
        data = dict(source)
        fallback_name = "Opentrons_Protocol"

    if not isinstance(data, Mapping):
        raise ValueError("Opentrons protocol source must decode to a mapping.")

    meta = data.get("metadata") or {}
    proto_name = name or str(meta.get("name") or fallback_name)
    deck_cfg = data.get("deck") or {}
    labware_by_slot: dict[str, str] = {
        str(k): str(v.get("labware", "")) for k, v in deck_cfg.items() if isinstance(v, Mapping)
    }

    well_ids: dict[str, int] = {}
    init_vols: dict[str, int] = {}
    init_solutes: dict[str, int] = {}

    def ensure_well(ref: str) -> int:
        if ref not in well_ids:
            well_ids[ref] = len(well_ids)
        return well_ids[ref]

    liquids = data.get("liquids") or {}
    for liq_name, spec in liquids.items():
        if not isinstance(spec, Mapping):
            continue
        raw_wells = spec.get("wells", [])
        refs = (
            [r for item in raw_wells for r in _expand_well_ref(str(item))]
            if isinstance(raw_wells, list)
            else _expand_well_ref(str(raw_wells))
        )
        vol_nl = _parse_volume_nl(spec.get("volume", 0), default_unit="ul")
        is_solute = not any(k in str(liq_name).lower() for k in ("buffer", "water", "diluent", "pbs", "media"))
        for ref in refs:
            ensure_well(ref)
            init_vols[ref] = init_vols.get(ref, 0) + vol_nl
            if is_solute:
                init_solutes[ref] = init_solutes.get(ref, 0) + vol_nl * 1000

    steps_out: list[FuzzyStep] = []
    outflow_nl: dict[str, int] = {}
    inflow_nl: dict[str, int] = {}

    def add_xfer(src_ref: str, dst_ref: str, vol_nl: int) -> None:
        sid = ensure_well(src_ref)
        did = ensure_well(dst_ref)
        tol = _default_pip_tol_nl(vol_nl)
        if dst_ref not in inflow_nl and dst_ref not in init_vols:
            outflow_nl[src_ref] = outflow_nl.get(src_ref, 0) + vol_nl + tol
        elif src_ref not in inflow_nl:
            outflow_nl[src_ref] = outflow_nl.get(src_ref, 0) + vol_nl + tol
        inflow_nl[dst_ref] = inflow_nl.get(dst_ref, 0) + vol_nl + tol
        steps_out.append(FuzzyTransfer(src=sid, dst=did, vol_nl=FuzzyVal.crisp(vol_nl), pip_tol_nl=tol))

    for raw_step in data.get("steps") or []:
        if not isinstance(raw_step, Mapping) or "comment" in raw_step and len(raw_step) == 1:
            continue
        if "dilution_series" in raw_step:
            cfg = raw_step["dilution_series"]
            src_ref = str(cfg["source"])
            dil_ref = str(cfg["diluent"])
            n = int(cfg.get("n", 8))
            factor = float(cfg.get("factor", 2.0))
            final_vol_nl = _parse_volume_nl(cfg.get("final_volume", 100), default_unit="ul")
            xfer_vol_nl = int(round(final_vol_nl / (factor - 1.0))) if factor > 1.0 else final_vol_nl
            # Standard 2-fold Opentrons pattern: prefill `final_volume` diluent, transfer `xfer_vol_nl` serially
            dil_vol_nl = final_vol_nl
            row_wells = _next_row_wells(str(cfg["first_well"]), n)
            mix_reps = max(3, int(cfg.get("mix_reps", 3)))
            for wref in row_wells:
                add_xfer(dil_ref, wref, dil_vol_nl)
            add_xfer(src_ref, row_wells[0], xfer_vol_nl)
            steps_out.append(
                FuzzyAgitate(well_id=ensure_well(row_wells[0]), shear_rate=LEXICON["gently"], strokes=FuzzyVal.crisp(mix_reps))
            )
            for i in range(n - 1):
                add_xfer(row_wells[i], row_wells[i + 1], xfer_vol_nl)
                steps_out.append(
                    FuzzyAgitate(
                        well_id=ensure_well(row_wells[i + 1]),
                        shear_rate=LEXICON["gently"],
                        strokes=FuzzyVal.crisp(mix_reps),
                    )
                )
        elif "distribute" in raw_step or "transfer" in raw_step:
            key = "distribute" if "distribute" in raw_step else "transfer"
            cfg = raw_step[key]
            srcs = _expand_well_ref(str(cfg.get("src") or cfg.get("source")))
            dsts = _expand_well_ref(str(cfg.get("dst") or cfg.get("dest")))
            vol_nl = _parse_volume_nl(cfg["volume"], default_unit=str(cfg.get("unit", "ul")))
            for idx, dref in enumerate(dsts):
                sref = srcs[idx % len(srcs)]
                add_xfer(sref, dref, vol_nl)
        elif "mix" in raw_step:
            cfg = raw_step["mix"]
            targets = _expand_well_ref(str(cfg.get("wells") or cfg.get("well")))
            reps = max(3, int(cfg.get("reps") or cfg.get("cycles") or 3))
            shear = _parse_fuzzy_shear(cfg.get("mode", "gently"))
            for tref in targets:
                steps_out.append(FuzzyAgitate(well_id=ensure_well(tref), shear_rate=shear, strokes=FuzzyVal.crisp(reps)))
        elif "delay" in raw_step or "pause" in raw_step:
            cfg = raw_step.get("delay") or raw_step.get("pause") or {}
            dur = _parse_fuzzy_duration(cfg.get("seconds", cfg.get("minutes", 5)), default_unit="s")
            target_wid = len(well_ids) - 1 if well_ids else ensure_well("plate:A1")
            steps_out.append(FuzzyIncubate(well_id=target_wid, temp_deci_c=LEXICON["roomTemp"], dur_s=dur, evap_nl_per_hour=0))
        elif "seal" in raw_step:
            cfg = raw_step["seal"]
            ref = str(cfg.get("well", "plate:A1")) if isinstance(cfg, Mapping) else str(cfg)
            steps_out.append(FuzzySeal(well_id=ensure_well(ref)))
        elif "incubate" in raw_step:
            cfg = raw_step["incubate"]
            ref = str(cfg.get("well") or cfg.get("plate") or "plate:A1")
            wid = ensure_well(ref) if ref in well_ids else (len(well_ids) - 1 if well_ids else ensure_well(ref))
            temp = _parse_fuzzy_temperature(cfg.get("temperature", "roomTemp"))
            dur = _parse_fuzzy_duration(cfg.get("duration", cfg.get("time", 60)), default_unit=str(cfg.get("time_unit", "s")))
            steps_out.append(FuzzyIncubate(well_id=wid, temp_deci_c=temp, dur_s=dur, evap_nl_per_hour=int(cfg.get("evap_nl_per_hour", 500))))

    wells_out: list[FuzzyWellSpec] = []
    for ref, wid in well_ids.items():
        slot = ref.split(":", 1)[0] if ":" in ref else ""
        cap_nl, dead_nl = _infer_labware_cap_nl(labware_by_slot.get(slot, ""), ref)
        if ref in init_vols:
            ivol = init_vols[ref]
            if ivol < outflow_nl.get(ref, 0) + dead_nl:
                ivol = outflow_nl[ref] + dead_nl + 100_000
        elif outflow_nl.get(ref, 0) > 0 and inflow_nl.get(ref, 0) == 0:
            ivol = outflow_nl[ref] + max(dead_nl, 200_000)
        else:
            ivol = 0
            dead_nl = 0
        cap_nl = max(cap_nl, ivol + inflow_nl.get(ref, 0) + 50_000)
        wells_out.append(
            FuzzyWellSpec(
                well_id=wid,
                name=ref.replace(":", "_"),
                init_vol_nl=ivol,
                dead_vol_nl=dead_nl,
                cap_vol_nl=cap_nl,
                init_solute_fmol=init_solutes.get(ref, 0),
            )
        )

    return FuzzyProgram(name=proto_name, wells=tuple(wells_out), steps=tuple(steps_out))


def transpile_rehearsal_json(
    source: str | Path | Sequence[Mapping[str, Any]],
    *,
    name: str | None = None,
) -> FuzzyProgram:
    """Transpile REHEARSAL op traces (`good_serial_dilution.json`) or Twin JSON traces into `FuzzyProgram`."""
    if isinstance(source, Path):
        ops = json.loads(source.read_text(encoding="utf-8"))
        proto_name = name or source.stem
    elif isinstance(source, str):
        ops = json.loads(source)
        proto_name = name or "Rehearsal_JSON_Protocol"
    else:
        ops = list(source)
        proto_name = name or "Rehearsal_JSON_Protocol"

    if not isinstance(ops, Sequence):
        raise ValueError("REHEARSAL/Twin JSON protocol must be a list of step objects.")

    well_ids: dict[str, int] = {}
    net_balance_nl: dict[str, int] = {}
    min_balance_nl: dict[str, int] = {}
    max_gain_nl: dict[str, int] = {}

    def ensure_well(ref: str) -> int:
        if ref not in well_ids:
            well_ids[ref] = len(well_ids)
        return well_ids[ref]

    def record_flow(src_ref: str, dst_ref: str, vol_nl: int, tol_nl: int) -> None:
        worst_out = vol_nl + tol_nl
        worst_in = vol_nl + tol_nl
        net_balance_nl[src_ref] = net_balance_nl.get(src_ref, 0) - worst_out
        min_balance_nl[src_ref] = min(min_balance_nl.get(src_ref, 0), net_balance_nl[src_ref])
        net_balance_nl[dst_ref] = net_balance_nl.get(dst_ref, 0) + worst_in
        max_gain_nl[dst_ref] = max(max_gain_nl.get(dst_ref, 0), net_balance_nl[dst_ref])

    steps_out: list[FuzzyStep] = []
    pending_asp: tuple[str, int] | None = None

    for item in ops:
        if not isinstance(item, Mapping):
            continue
        op = str(item.get("op") or item.get("type") or "").lower()
        if op in ("pick_up_tip", "drop_tip", "comment"):
            continue
        if op == "aspirate":
            loc = str(item["loc"])
            ensure_well(loc)
            vol_nl = _parse_volume_nl(item["vol"], default_unit=str(item.get("unit", "ul")))
            pending_asp = (loc, vol_nl)
        elif op == "dispense":
            if pending_asp is None:
                raise ValueError(f"Unpaired dispense in REHEARSAL trace: {item!r}")
            src_loc, asp_vol_nl = pending_asp
            dst_loc = str(item["loc"])
            disp_vol_nl = _parse_volume_nl(item["vol"], default_unit=str(item.get("unit", "ul")))
            vol_nl = min(asp_vol_nl, disp_vol_nl)
            tol_nl = _default_pip_tol_nl(vol_nl)
            sid = ensure_well(src_loc)
            did = ensure_well(dst_loc)
            record_flow(src_loc, dst_loc, vol_nl, tol_nl)
            steps_out.append(FuzzyTransfer(src=sid, dst=did, vol_nl=FuzzyVal.crisp(vol_nl), pip_tol_nl=tol_nl))
            pending_asp = None
        elif op == "transfer":
            src_loc = str(item.get("source") or item.get("src"))
            dst_loc = str(item.get("dest") or item.get("dst"))
            vol_nl = _parse_volume_nl(item["volume"], default_unit=str(item.get("unit", "ul")))
            tol_nl = _default_pip_tol_nl(vol_nl)
            sid = ensure_well(src_loc)
            did = ensure_well(dst_loc)
            record_flow(src_loc, dst_loc, vol_nl, tol_nl)
            steps_out.append(FuzzyTransfer(src=sid, dst=did, vol_nl=FuzzyVal.crisp(vol_nl), pip_tol_nl=tol_nl))
        elif op == "mix":
            loc = str(item.get("loc") or item.get("well"))
            wid = ensure_well(loc)
            reps = max(3, int(item.get("reps") or item.get("cycles") or 3))
            shear = _parse_fuzzy_shear(item.get("mode", "gently"))
            steps_out.append(FuzzyAgitate(well_id=wid, shear_rate=shear, strokes=FuzzyVal.crisp(reps)))
        elif op == "seal":
            loc = str(item.get("loc") or item.get("well") or item.get("plate") or "plate:A1")
            wid = ensure_well(loc) if loc in well_ids else (len(well_ids) - 1 if well_ids else ensure_well(loc))
            steps_out.append(FuzzySeal(well_id=wid))
        elif op == "incubate":
            loc = str(item.get("well") or item.get("plate") or "plate:A1")
            wid = ensure_well(loc) if loc in well_ids else (len(well_ids) - 1 if well_ids else ensure_well(loc))
            temp = _parse_fuzzy_temperature(item.get("temperature", "roomTemp"))
            dur = _parse_fuzzy_duration(item.get("time", item.get("duration", 60)), default_unit=str(item.get("time_unit", "s")))
            steps_out.append(FuzzyIncubate(well_id=wid, temp_deci_c=temp, dur_s=dur, evap_nl_per_hour=500))
        elif op == "read":
            loc = str(item.get("well") or item.get("plate") or "plate:A1")
            wid = ensure_well(loc) if loc in well_ids else (len(well_ids) - 1 if well_ids else ensure_well(loc))
            mode = str(item.get("mode", "absorbance")).lower()
            steps_out.append(
                FuzzyObserveUntil(
                    well_id=wid,
                    phenomenon=f"{mode}_endpoint_stable",
                    sensor_id=f"plate_reader_{mode}",
                    window_s=FuzzyVal.trap(5, 10, 20, 30, f"{mode}_read_window"),
                    hard_cutoff_s=60,
                )
            )

    wells_out: list[FuzzyWellSpec] = []
    for ref, wid in well_ids.items():
        cap_nl, dead_nl = _infer_labware_cap_nl("", ref)
        deficit = -min(0, min_balance_nl.get(ref, 0))
        if deficit > 0:
            dead_eff = max(dead_nl, 50_000)
            ivol = deficit + dead_eff + 200_000
            is_diluent = any(k in ref.lower() for k in ("res:1", "diluent", "buffer", "media", "water"))
            solute = 0 if is_diluent else ivol * 1000
        else:
            dead_eff = 0
            ivol = 0
            solute = 0
        cap_eff = max(cap_nl, ivol + max_gain_nl.get(ref, 0) + 50_000)
        frag = _infer_fragility(f"{proto_name} {ref}")
        wells_out.append(
            FuzzyWellSpec(
                well_id=wid,
                name=ref.replace(":", "_"),
                init_vol_nl=ivol,
                dead_vol_nl=dead_eff,
                cap_vol_nl=cap_eff,
                init_solute_fmol=solute,
                fragility=frag,
            )
        )

    return FuzzyProgram(name=proto_name, wells=tuple(wells_out), steps=tuple(steps_out))


def transpile_xdl_xml(xml_source: str | Path, *, name: str | None = None) -> FuzzyProgram:
    """Transpile a Chemputer XDL XML snippet/file into `FuzzyProgram` preserving fuzzy tags."""
    if isinstance(xml_source, Path):
        raw_xml = xml_source.read_text(encoding="utf-8")
        proto_name = name or xml_source.stem
    else:
        raw_xml = xml_source
        proto_name = name or "XDL_Chemical_Synthesis"

    root = ET.fromstring(raw_xml)
    well_ids: dict[str, int] = {}
    outflow_nl: dict[str, int] = {}
    inflow_nl: dict[str, int] = {}

    def ensure_vessel(vname: str) -> int:
        key = vname.strip() or "reactor"
        if key not in well_ids:
            well_ids[key] = len(well_ids)
        return well_ids[key]

    for hw in root.findall(".//Component"):
        vid = hw.attrib.get("id")
        if vid:
            ensure_vessel(vid)
    for rg in root.findall(".//Reagent"):
        rname = rg.attrib.get("name") or rg.attrib.get("id")
        if rname:
            ensure_vessel(f"reagent_{rname}")

    proc = root.find(".//Procedure")
    action_nodes = list(proc) if proc is not None else list(root)
    steps_out: list[FuzzyStep] = []

    for elem in action_nodes:
        tag = elem.tag.lower()
        if tag in ("hardware", "reagents", "metadata"):
            continue
        if tag in ("add", "transfer"):
            src_name = elem.attrib.get("from_vessel") or f"reagent_{elem.attrib.get('reagent', 'stock')}"
            dst_name = elem.attrib.get("vessel") or elem.attrib.get("to_vessel") or "reactor"
            sid = ensure_vessel(src_name)
            did = ensure_vessel(dst_name)
            vol_nl = _parse_volume_nl(elem.attrib.get("volume", "1 mL"), default_unit="ml")
            time_attr = (elem.attrib.get("time") or elem.attrib.get("speed") or "").lower()
            is_dropwise = elem.attrib.get("dropwise", "").lower() == "true" or "dropwise" in time_attr
            is_immed = "immediately" in time_attr
            if is_dropwise:
                outflow_nl[src_name] = outflow_nl.get(src_name, 0) + vol_nl
                inflow_nl[dst_name] = inflow_nl.get(dst_name, 0) + vol_nl
                steps_out.append(
                    FuzzyTransfer(
                        src=sid,
                        dst=did,
                        vol_nl=FuzzyVal.crisp(vol_nl),
                        pip_tol_nl=0,
                        lag_s=LEXICON["dropwise"],
                        max_quench_lag_s=180,
                    )
                )
            elif is_immed:
                outflow_nl[src_name] = outflow_nl.get(src_name, 0) + vol_nl
                inflow_nl[dst_name] = inflow_nl.get(dst_name, 0) + vol_nl
                steps_out.append(
                    FuzzyTransfer(
                        src=sid,
                        dst=did,
                        vol_nl=FuzzyVal.crisp(vol_nl),
                        pip_tol_nl=0,
                        lag_s=LEXICON["immediately"],
                        max_quench_lag_s=30,
                    )
                )
            else:
                tol = _default_pip_tol_nl(vol_nl)
                outflow_nl[src_name] = outflow_nl.get(src_name, 0) + vol_nl + tol
                inflow_nl[dst_name] = inflow_nl.get(dst_name, 0) + vol_nl + tol
                steps_out.append(FuzzyTransfer(src=sid, dst=did, vol_nl=FuzzyVal.crisp(vol_nl), pip_tol_nl=tol))
        elif tag == "seal":
            wid = ensure_vessel(elem.attrib.get("vessel", "reactor"))
            steps_out.append(FuzzySeal(well_id=wid))
        elif tag in ("heatchill", "incubate", "dry", "evaporate", "wait"):
            wid = ensure_vessel(elem.attrib.get("vessel", "reactor"))
            temp = _parse_fuzzy_temperature(elem.attrib.get("temp", "room temperature"))
            dur = _parse_fuzzy_duration(
                elem.attrib.get("time", "10 min"),
                default_unit="s",
                is_dry=(tag in ("dry", "evaporate")),
            )
            evap = 1200 if tag in ("dry", "evaporate") else int(elem.attrib.get("evap_nl_per_hour", "500"))
            steps_out.append(FuzzyIncubate(well_id=wid, temp_deci_c=temp, dur_s=dur, evap_nl_per_hour=evap))
        elif tag in ("stir", "agitate", "mix"):
            wid = ensure_vessel(elem.attrib.get("vessel", "reactor"))
            shear = _parse_fuzzy_shear(elem.attrib.get("stir_speed") or elem.attrib.get("speed") or "gentle")
            reps = max(3, int(elem.attrib.get("cycles", "5")))
            steps_out.append(FuzzyAgitate(well_id=wid, shear_rate=shear, strokes=FuzzyVal.crisp(reps)))
        elif tag in ("monitor", "observe", "observeuntil"):
            wid = ensure_vessel(elem.attrib.get("vessel", "reactor"))
            phenom = elem.attrib.get("phenomenon", "reaction_endpoint")
            sensor = elem.attrib.get("sensor", "inline_uv_vis")
            win = _parse_fuzzy_duration(elem.attrib.get("window", "1-3 min"))
            cutoff = int(elem.attrib.get("cutoff_s", str(max(win.supp_hi, 300))))
            steps_out.append(
                FuzzyObserveUntil(
                    well_id=wid,
                    phenomenon=phenom,
                    sensor_id=sensor,
                    window_s=win,
                    hard_cutoff_s=cutoff,
                )
            )

    wells_out: list[FuzzyWellSpec] = []
    for vname, wid in well_ids.items():
        needed = outflow_nl.get(vname, 0)
        if vname.startswith("reagent_") or needed > 0 and inflow_nl.get(vname, 0) == 0:
            dead = 100_000
            ivol = needed + dead + 1_000_000
            sol = ivol * 1000
        else:
            dead = 50_000
            ivol = max(needed + dead + 500_000, 1_000_000)
            sol = 0
        cap = max(50_000_000, ivol + inflow_nl.get(vname, 0) + 5_000_000)
        wells_out.append(
            FuzzyWellSpec(
                well_id=wid,
                name=_sanitize_tsv_token(vname),
                init_vol_nl=ivol,
                dead_vol_nl=dead,
                cap_vol_nl=cap,
                init_solute_fmol=sol,
                fragility=_infer_fragility(f"{proto_name} {vname}"),
            )
        )

    return FuzzyProgram(name=proto_name, wells=tuple(wells_out), steps=tuple(steps_out))


def transpile_natural_language_sop(
    sop_text: str,
    *,
    name: str = "Natural_Language_WetLab_SOP",
    wells: Sequence[FuzzyWellSpec] | None = None,
) -> FuzzyProgram:
    """Transpile natural-language wet-lab SOP sentences into `FuzzyProgram` without premature defuzzification."""
    raw_lines = [
        re.sub(r"^\s*(?:step\s*\d+[:.)-]|\d+[:.)-]|\*|-)\s*", "", ln, flags=re.IGNORECASE).strip()
        for ln in sop_text.splitlines()
    ]
    sentences = [ln for ln in raw_lines if ln]
    if not sentences:
        raise ValueError("SOP text contains zero actionable lines.")

    fragility = _infer_fragility(sop_text)
    custom_wells = list(wells) if wells is not None else None
    steps_out: list[FuzzyStep] = []
    stock_idx = 0
    stock_outflow: dict[int, int] = {}
    main_wid = 0 if custom_wells is None else custom_wells[-1].well_id
    total_main_inflow = 0

    for line in sentences:
        low = line.lower()

        # 1. Phenomenological modal observation ("until protein bands appear", "until OD600 reaches 0.6-0.8")
        if "until " in low or "observe " in low or "monitor " in low:
            if "band" in low or "silver" in low or "stain" in low:
                phenom, sensor = "protein_bands_optimal_intensity", "gel_tray_camera_rgb"
            elif "od600" in low or "optical density" in low or "turbidity" in low:
                phenom, sensor = "OD600_0.6_to_0.8", "od600_turbidity_probe"
            elif "luminescen" in low:
                phenom, sensor = "luminescence_endpoint_stable", "plate_reader_luminescence"
            else:
                phenom, sensor = "visual_phenomenon_endpoint", "workcell_optical_camera"
            hint = _parse_hint_interval_s(line)
            win = hint if hint is not None else _parse_fuzzy_duration(line)
            cutoff = max(win.supp_hi, 180)
            steps_out.append(
                FuzzyObserveUntil(
                    well_id=main_wid,
                    phenomenon=phenom,
                    sensor_id=sensor,
                    window_s=win,
                    hard_cutoff_s=cutoff,
                )
            )
            continue

        # 2. Seal step
        if re.search(r"\bseal\b", low) and "unsealed" not in low:
            steps_out.append(FuzzySeal(well_id=main_wid))
            continue

        # 3. Reagent addition / transfer
        m_vol = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(nl|ul|µl|ml)\b", line, flags=re.IGNORECASE)
        if any(k in low for k in ("add ", "transfer ", "pipette ", "dispense ", "elute ")) and m_vol:
            vol_nl = _parse_volume_nl(f"{m_vol.group(1)} {m_vol.group(2)}")
            if custom_wells is not None and len(custom_wells) >= 2:
                src_wid = custom_wells[min(stock_idx, len(custom_wells) - 2)].well_id
            else:
                src_wid = stock_idx + 1
            stock_idx += 1
            stock_outflow[src_wid] = stock_outflow.get(src_wid, 0) + vol_nl
            total_main_inflow += vol_nl
            if "immediately" in low:
                steps_out.append(
                    FuzzyTransfer(
                        src=src_wid,
                        dst=main_wid,
                        vol_nl=FuzzyVal.crisp(vol_nl),
                        pip_tol_nl=0,
                        lag_s=LEXICON["immediately"],
                        max_quench_lag_s=20,
                    )
                )
            elif "dropwise" in low:
                steps_out.append(
                    FuzzyTransfer(
                        src=src_wid,
                        dst=main_wid,
                        vol_nl=FuzzyVal.with_tol(vol_nl, _default_pip_tol_nl(vol_nl), label=f"{m_vol.group(1)}{m_vol.group(2)}"),
                        pip_tol_nl=0,
                        lag_s=LEXICON["dropwise"],
                        max_quench_lag_s=180,
                    )
                )
            else:
                tol = _default_pip_tol_nl(vol_nl)
                steps_out.append(
                    FuzzyTransfer(
                        src=src_wid,
                        dst=main_wid,
                        vol_nl=FuzzyVal.with_tol(vol_nl, tol, label=f"{m_vol.group(1)}{m_vol.group(2)}"),
                        pip_tol_nl=tol,
                    )
                )
            continue

        # 4. Mixing / agitation / vortexing
        if any(k in low for k in ("mix", "vortex", "agitate", "resuspend", "invert")):
            shear = _parse_fuzzy_shear(line)
            m_strokes = re.search(r"([0-9]+)\s*(?:times|strokes|cycles|inversions)", low)
            strokes = (
                FuzzyVal.crisp(max(3, int(m_strokes.group(1))))
                if m_strokes
                else FuzzyVal.trap(3, 4, 6, 8, "homogenize_strokes")
            )
            steps_out.append(FuzzyAgitate(well_id=main_wid, shear_rate=shear, strokes=strokes))
            continue

        # 5. Incubation / washing / drying
        is_dry = "dry" in low
        is_wash = any(k in low for k in ("wash", "rinse"))
        ctx = "dry" if is_dry else ("wash" if is_wash else None)
        temp = _parse_fuzzy_temperature(line, allow_ambient_default=True)
        dur = _parse_fuzzy_duration(line, default_unit="min", is_dry=is_dry, context=ctx)
        evap = 1200 if is_dry else (1500 if "unsealed" in low or "overnight" in low else 500)
        steps_out.append(FuzzyIncubate(well_id=main_wid, temp_deci_c=temp, dur_s=dur, evap_nl_per_hour=evap))

    if custom_wells is not None:
        final_wells = tuple(custom_wells)
    else:
        built_wells: list[FuzzyWellSpec] = [
            FuzzyWellSpec(
                well_id=0,
                name="reaction_vessel",
                init_vol_nl=200_000,
                dead_vol_nl=20_000,
                cap_vol_nl=max(5_000_000, total_main_inflow + 1_000_000),
                init_solute_fmol=200_000,
                fragility=fragility,
            )
        ]
        for swid, out_nl in sorted(stock_outflow.items()):
            ivol = out_nl + 500_000
            built_wells.append(
                FuzzyWellSpec(
                    well_id=swid,
                    name=f"reagent_stock_{swid}",
                    init_vol_nl=ivol,
                    dead_vol_nl=50_000,
                    cap_vol_nl=max(15_000_000, ivol * 2),
                    init_solute_fmol=ivol * 1000,
                )
            )
        final_wells = tuple(built_wells)

    return FuzzyProgram(name=name, wells=final_wells, steps=tuple(steps_out))


def transpile_protocol_to_lean(
    source: str | Path | Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    fmt: Literal["auto", "opentrons", "rehearsal", "xdl", "sop"] = "auto",
    name: str | None = None,
    def_name: str | None = None,
    include_guard: bool = True,
    capabilities: WorkcellCapabilities | None = None,
) -> tuple[FuzzyProgram, str]:
    """Auto-detect protocol format, transpile to `FuzzyProgram`, and render a Lean 4 `LabDSL` module."""
    detected = fmt
    if detected == "auto":
        if isinstance(source, Path):
            suf = source.suffix.lower()
            if suf in (".yaml", ".yml"):
                detected = "opentrons"
            elif suf == ".xdl" or suf == ".xml":
                detected = "xdl"
            elif suf == ".json":
                raw_obj = json.loads(source.read_text(encoding="utf-8"))
                detected = "rehearsal" if isinstance(raw_obj, list) else "opentrons"
            else:
                detected = "sop"
        elif isinstance(source, str):
            stripped = source.lstrip()
            if stripped.startswith("<"):
                detected = "xdl"
            elif stripped.startswith("["):
                detected = "rehearsal"
            elif stripped.startswith("{") or "steps:" in stripped and "deck:" in stripped:
                detected = "opentrons"
            else:
                detected = "sop"
        elif isinstance(source, Sequence):
            detected = "rehearsal"
        else:
            detected = "opentrons"

    if detected == "opentrons":
        assert not isinstance(source, Sequence) or isinstance(source, str)
        prog = transpile_opentrons_protocol(source, name=name)  # type: ignore[arg-type]
    elif detected == "rehearsal":
        assert not isinstance(source, Mapping)
        prog = transpile_rehearsal_json(source, name=name)  # type: ignore[arg-type]
    elif detected == "xdl":
        assert isinstance(source, (str, Path))
        prog = transpile_xdl_xml(source, name=name)
    elif detected == "sop":
        text = source.read_text(encoding="utf-8") if isinstance(source, Path) else str(source)
        prog = transpile_natural_language_sop(text, name=name or "Natural_Language_WetLab_SOP")
    else:
        raise ValueError(f"Unsupported protocol format: {fmt!r}")

    lean_src = prog.to_lean_module(
        def_name=def_name,
        include_guard=include_guard,
        capabilities=capabilities,
    )
    return prog, lean_src


__all__ = [
    "REPO_ROOT",
    "LEXICON",
    "EXTENDED_LEXICON",
    "LEXICON_VERSION",
    "LEXICON_SHA256",
    "CARGO_FRAGILITY_MAX_SHEAR_S_INV",
    "SOLVENT_BOILING_POINTS_DECI_C",
    "Interval",
    "FuzzyVal",
    "CargoFragility",
    "FuzzyWellSpec",
    "FuzzyTransfer",
    "FuzzySeal",
    "FuzzyIncubate",
    "FuzzyAgitate",
    "FuzzyObserveUntil",
    "FuzzyStep",
    "FuzzyProgram",
    "WorkcellCapabilities",
    "HalTransfer",
    "HalSeal",
    "HalIncubate",
    "HalAgitate",
    "HalSensorGuardedWait",
    "HalInstr",
    "AbstractWellState",
    "FuzzyVerdictResult",
    "evap_interval",
    "moved_solute_interval",
    "eval_transfer_pair",
    "run_at_alpha",
    "total_scheduling_slack_s",
    "clamp_fuzzy_to_alpha",
    "narrow_program_to_alpha",
    "clamp_fuzzy_to_core",
    "narrow_program_to_core",
    "find_min_safe_alpha_permille",
    "lower_program_to_hal",
    "parse_fuzzy_temperature_strict",
    "parse_fuzzy_duration_strict",
    "parse_fuzzy_shear_strict",
    "py_compile_and_verify_fuzzy_ir",
    "find_fuzzy_lean_binary",
    "format_fuzzy_ir_tsv",
    "lean_compile_and_verify_batch",
    "lean_compile_and_verify_fuzzy_ir",
    "compile_and_verify_fuzzy_ir",
    "verify_generated_lean_source",
    "render_lean_protocol_module",
    "transpile_opentrons_protocol",
    "transpile_rehearsal_json",
    "transpile_xdl_xml",
    "transpile_natural_language_sop",
    "transpile_protocol_to_lean",
]

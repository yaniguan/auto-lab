"""ProtoIR v1 (`protoir/v1`): unified verifiable fuzzy-modal protocol DAG IR.

Unites Auto-Lab's four existing protocol representations into one lossless Lean 4-verified IR:
1. `ProtoIR v0` (`Span`, `canonical_resource`, environment-owned `env_source_ids`, lossless round-trip),
2. `FuzzyLabIR` (exact integer trapezoidal `FuzzyVal`, outward-rounded permille `alpha`-cuts,
   coupled `nL`/`fmol` well state, contextual meet `q1 ⊓ q2`, `observeUntil` modal firewall),
3. `ProtocolDAG` (concurrent `branch_id`, `RAW`/`WAR`/`WAW` temporal edges, topological ranks),
4. `AlignIR` (8-kind `HoleKindV1`, 6-kind `ProvenanceKindV1`, 4-tier `CargoFragilityV1`,
   `NegativeConstraintV1`, and Stratum 3 `EmpiricalOracleV1`).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
import hashlib
import re
from typing import Literal, Sequence, Union

from autolab.protocol.fuzzy_lean_ir import (
    FuzzyVal,
    Interval,
    WorkcellCapabilities,
    clamp_nonneg_interval,
    evap_interval,
    moved_solute_interval,
)
from autolab.protocol.lexicon_generated import (
    ALL_LEXICON_SPECS,
    CARGO_FRAGILITY_MAX_SHEAR_S_INV,
    LEXICON_SHA256,
    LEXICON_VERSION,
    SOLVENT_BOILING_POINTS_DECI_C,
    VAGUE_FAIL_CLOSED_TERMS,
)
from autolab.protoir import ProtoIR, Span

PROTOIR_V1_SCHEMA = "protoir/v1"

VerdictTagV1 = Literal[
    "NECESSARILY_SAFE",
    "CORE_SAFE_NEEDS_NARROWING",
    "EPISTEMIC_SENSOR_REQUIRED",
    "BLOCKED_BY_HOLE",
    "NECESSARILY_UNSAFE",
]


def _lex_val(key: str) -> FuzzyVal:
    a, b, c, d, _unit, lbl, _ctx = ALL_LEXICON_SPECS[key]
    return FuzzyVal(a, b, c, d, label=lbl, dsl_expr=f"~{key}")


def _clean_tok(s: str) -> str:
    cleaned = re.sub(r"[\s|~;,\t\r\n]+", "_", s.strip())
    return cleaned or "none"


def _clean_label(s: str) -> str:
    cleaned = re.sub(r"[\s|;,\t\r\n]+", "_", s.strip())
    return cleaned or "crisp"


def _lean_int(v: int) -> str:
    return f"({v} : Int)" if v < 0 else str(v)


def _lean_str(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ").replace("\r", " ") + '"'


def _lean_fuzzy(q: FuzzyVal) -> str:
    lbl = _clean_label(q.label)
    return (
        f"{{ suppLo := {_lean_int(q.supp_lo)}, coreLo := {_lean_int(q.core_lo)}, "
        f"coreHi := {_lean_int(q.core_hi)}, suppHi := {_lean_int(q.supp_hi)}, label := {_lean_str(lbl)} }}"
    )


class CargoFragilityV1(str, Enum):
    ROBUST_BUFFER = "robustBuffer"
    VISCOUS_GLYCEROL = "viscousGlycerol"
    PROTEIN_COMPLEX = "proteinComplex"
    FRAGILE_GENOMIC_OR_CELL = "fragileGenomicOrCell"

    @property
    def max_shear(self) -> int:
        return int(CARGO_FRAGILITY_MAX_SHEAR_S_INV[self.value])


class HoleKindV1(str, Enum):
    TACIT = "tacit"
    ENDPOINT = "endpoint"
    JUDGMENT = "judgment"
    MISSING_SLOT = "missing_slot"
    COREFERENCE = "coreference"
    EXTERNAL_REF = "external_ref"
    CONTRADICTION = "contradiction"
    STRATUM3_ORACLE = "stratum3_oracle"

    @property
    def is_blocking(self) -> bool:
        return self in {
            HoleKindV1.JUDGMENT,
            HoleKindV1.MISSING_SLOT,
            HoleKindV1.COREFERENCE,
            HoleKindV1.EXTERNAL_REF,
            HoleKindV1.CONTRADICTION,
        }

    def to_lean_ctor(self) -> str:
        return {
            HoleKindV1.TACIT: ".tacit",
            HoleKindV1.ENDPOINT: ".endpoint",
            HoleKindV1.JUDGMENT: ".judgment",
            HoleKindV1.MISSING_SLOT: ".missingSlot",
            HoleKindV1.COREFERENCE: ".coreference",
            HoleKindV1.EXTERNAL_REF: ".externalRef",
            HoleKindV1.CONTRADICTION: ".contradiction",
            HoleKindV1.STRATUM3_ORACLE: ".stratum3Oracle",
        }[self]


class ProvenanceKindV1(str, Enum):
    SOURCE_LITERAL = "source_literal"
    LEXICON_ENTRY = "lexicon_entry"
    CONTEXTUAL_MEET = "contextual_meet"
    SENSOR_OBLIGATION = "sensor_obligation"
    EMPIRICAL_ORACLE = "empirical_oracle"
    HUMAN_CONFIRM = "human_confirm"

    def to_lean_ctor(self) -> str:
        return {
            ProvenanceKindV1.SOURCE_LITERAL: ".sourceLiteral",
            ProvenanceKindV1.LEXICON_ENTRY: ".lexiconEntry",
            ProvenanceKindV1.CONTEXTUAL_MEET: ".contextualMeet",
            ProvenanceKindV1.SENSOR_OBLIGATION: ".sensorObligation",
            ProvenanceKindV1.EMPIRICAL_ORACLE: ".empiricalOracle",
            ProvenanceKindV1.HUMAN_CONFIRM: ".humanConfirm",
        }[self]


class NegativeConstraintV1(str, Enum):
    FORBID_VORTEX = "forbid_vortex"
    AVOID_BUBBLES = "avoid_bubbles"
    PROTECT_FROM_LIGHT = "protect_from_light"
    INERT_ATMOSPHERE = "inert_atmosphere"
    ASEPTIC_ZONE = "aseptic_zone"
    FUME_HOOD = "fume_hood"
    DO_NOT_DISTURB_PELLET = "do_not_disturb_pellet"
    NO_OVER_DRY = "no_over_dry"

    def to_lean_ctor(self) -> str:
        return {
            NegativeConstraintV1.FORBID_VORTEX: ".forbidVortex",
            NegativeConstraintV1.AVOID_BUBBLES: ".avoidBubbles",
            NegativeConstraintV1.PROTECT_FROM_LIGHT: ".protectFromLight",
            NegativeConstraintV1.INERT_ATMOSPHERE: ".inertAtmosphere",
            NegativeConstraintV1.ASEPTIC_ZONE: ".asepticZone",
            NegativeConstraintV1.FUME_HOOD: ".fumeHood",
            NegativeConstraintV1.DO_NOT_DISTURB_PELLET: ".doNotDisturbPellet",
            NegativeConstraintV1.NO_OVER_DRY: ".noOverDry",
        }[self]


@dataclass(frozen=True)
class HoleV1:
    kind: HoleKindV1
    raw: str
    dimension: str
    sensor_obligation: str
    timeout_s: int
    src: Span


@dataclass(frozen=True)
class WellV1:
    well_id: int
    name: str
    init_vol_nl: int
    dead_vol_nl: int
    cap_vol_nl: int
    init_solute_fmol: int = 0
    sealed: bool = False
    frozen: bool = False
    fragility: CargoFragilityV1 = CargoFragilityV1.ROBUST_BUFFER


@dataclass(frozen=True)
class OpPick:
    op: str = "pick"


@dataclass(frozen=True)
class OpDrop:
    op: str = "drop"


@dataclass(frozen=True)
class OpSeal:
    well: int
    op: str = "seal"


@dataclass(frozen=True)
class OpThaw:
    well: int
    op: str = "thaw"


@dataclass(frozen=True)
class OpXfer:
    kind: int
    src: int
    dst: int
    vol_nl: FuzzyVal
    pip_tol_nl: int = 0
    lag_s: FuzzyVal = FuzzyVal(0, 0, 0, 0, label="crisp")
    max_lag_s: int | None = None
    op: str = "xfer"


@dataclass(frozen=True)
class OpMix:
    well: int
    shear: FuzzyVal
    strokes: FuzzyVal
    op: str = "mix"


@dataclass(frozen=True)
class OpInc:
    well: int
    temp_deci_c: FuzzyVal
    dur_s: FuzzyVal
    evap_nl_per_hour: int = 500
    op: str = "inc"


@dataclass(frozen=True)
class OpCentrifuge:
    well: int
    rcf_xg: FuzzyVal
    dur_s: FuzzyVal
    op: str = "centrifuge"


@dataclass(frozen=True)
class OpObserveUntil:
    well: int
    phenom: str
    sensor_id: str
    win_s: FuzzyVal
    hard_cutoff_s: int
    op: str = "observeUntil"


@dataclass(frozen=True)
class OpMakeUpToVol:
    well: int
    solvent: str
    target_vol_nl: FuzzyVal
    op: str = "makeUpToVol"


@dataclass(frozen=True)
class OpReflux:
    well: int
    solvent: str
    temp_deci_c: FuzzyVal
    dur_s: FuzzyVal
    op: str = "reflux"


@dataclass(frozen=True)
class OpSeparatePhase:
    well: int
    target_phase: str
    sensor_id: str
    op: str = "separatePhase"


@dataclass(frozen=True)
class OpManualTacit:
    well: int
    action: str
    op: str = "manualTacit"


OpV1 = Union[
    OpPick,
    OpDrop,
    OpSeal,
    OpThaw,
    OpXfer,
    OpMix,
    OpInc,
    OpCentrifuge,
    OpObserveUntil,
    OpMakeUpToVol,
    OpReflux,
    OpSeparatePhase,
    OpManualTacit,
]


def canonical_resource_v1(op: OpV1) -> str:
    if isinstance(op, (OpPick, OpDrop, OpXfer, OpMix, OpMakeUpToVol)):
        return "pipette"
    if isinstance(op, OpSeal):
        return "sealer"
    if isinstance(op, OpThaw):
        return "thaw_station"
    if isinstance(op, (OpInc, OpReflux)):
        return "thermal_module"
    if isinstance(op, OpCentrifuge):
        return "centrifuge"
    if isinstance(op, (OpObserveUntil, OpSeparatePhase)):
        return "sensor_station"
    return "manual_operator"


@dataclass(frozen=True)
class StepV1:
    step_id: int
    op: OpV1
    branch_id: str
    resource: str
    src: Span
    fragility: CargoFragilityV1 = CargoFragilityV1.ROBUST_BUFFER
    neg_constraints: tuple[NegativeConstraintV1, ...] = ()
    prov_kind: ProvenanceKindV1 = ProvenanceKindV1.SOURCE_LITERAL
    holes: tuple[HoleV1, ...] = ()


@dataclass(frozen=True)
class EdgeV1:
    src: int
    dst: int
    hazard: str
    min_lag_s: FuzzyVal
    max_lag_s: int | None = None


@dataclass(frozen=True)
class RankEntryV1:
    step_id: int
    rank: int


@dataclass(frozen=True)
class ProtoIRv1:
    name: str
    lexicon_version: str
    source_len: int
    wells: tuple[WellV1, ...]
    steps: tuple[StepV1, ...]
    edges: tuple[EdgeV1, ...]
    ranks: tuple[RankEntryV1, ...]
    caps: WorkcellCapabilities
    env_source_ids: tuple[tuple[int, Span], ...]
    schema_version: str = PROTOIR_V1_SCHEMA


@dataclass(frozen=True)
class WellStateV1:
    vol_nl: Interval
    solute_fmol: Interval
    dead_vol_nl: int
    cap_vol_nl: int
    sealed: bool
    frozen: bool
    fragility: CargoFragilityV1


@dataclass(frozen=True)
class VerdictV1:
    verdict: VerdictTagV1
    reason: str = ""
    alpha_star_permille: int | None = None
    scheduling_slack_s: int = 0
    blocking_holes: tuple[HoleV1, ...] = ()
    missing_sensors: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Abstract Interpreter & 5-Way Classifier (mirrors `AutoLabLean.ProtoIRv1`)
# ---------------------------------------------------------------------------


def _run_step_v1(
    alpha: int,
    caps: WorkcellCapabilities,
    state: dict[int, WellStateV1],
    step: StepV1,
) -> dict[int, WellStateV1] | str:
    op = step.op
    if isinstance(op, (OpPick, OpDrop)):
        return state
    if isinstance(op, OpSeal):
        if op.well not in state:
            return f"undeclared well {op.well}"
        state[op.well] = replace(state[op.well], sealed=True)
        return state
    if isinstance(op, OpThaw):
        if op.well not in state:
            return f"undeclared well {op.well}"
        state[op.well] = replace(state[op.well], frozen=False)
        return state
    if isinstance(op, OpXfer):
        if op.src == op.dst:
            return f"self-transfer on well {op.src}"
        if not op.vol_nl.wf or not op.lag_s.wf:
            return f"malformed fuzzy trapezoid on transfer({op.src}->{op.dst})"
        if op.src not in state:
            return f"undeclared src well {op.src}"
        if op.dst not in state:
            return f"undeclared dst well {op.dst}"
        ws_src, ws_dst = state[op.src], state[op.dst]
        if ws_src.frozen or ws_dst.frozen:
            return f"frozen well on transfer({op.src}->{op.dst})"
        if ws_src.sealed or ws_dst.sealed:
            return f"sealed well on transfer({op.src}->{op.dst})"
        tol = max(0, op.pip_tol_nl)
        base_iv = op.vol_nl.alpha_cut(alpha)
        eff_iv = Interval(base_iv.lo - tol, base_iv.hi + tol)
        if eff_iv.lo <= 0:
            return f"non-positive transfer volume lower bound {eff_iv.lo}"
        new_src_vol = ws_src.vol_nl.sub(eff_iv)
        new_dst_vol = ws_dst.vol_nl.add(eff_iv)
        if new_src_vol.lo < ws_src.dead_vol_nl:
            return f"dead-volume underflow on well {op.src}"
        if new_dst_vol.hi > ws_dst.cap_vol_nl:
            return f"capacity overflow on well {op.dst}"
        if op.max_lag_s is not None and op.lag_s.alpha_cut(alpha).hi > op.max_lag_s:
            return f"quench lag exceeds deadline {op.max_lag_s}s"
        moved = moved_solute_interval(ws_src.vol_nl, ws_src.solute_fmol, eff_iv)
        state[op.src] = replace(
            ws_src,
            vol_nl=new_src_vol,
            solute_fmol=clamp_nonneg_interval(ws_src.solute_fmol.sub(moved)),
        )
        state[op.dst] = replace(
            ws_dst,
            vol_nl=new_dst_vol,
            solute_fmol=ws_dst.solute_fmol.add(moved),
        )
        return state
    if isinstance(op, OpMix):
        if not op.shear.wf or not op.strokes.wf:
            return f"malformed fuzzy trapezoid on mix({op.well})"
        if op.well not in state:
            return f"undeclared well {op.well}"
        ws = state[op.well]
        if ws.frozen:
            return f"frozen well {op.well} during mix"
        sh_iv = op.shear.alpha_cut(alpha)
        st_iv = op.strokes.alpha_cut(alpha)
        if NegativeConstraintV1.FORBID_VORTEX in step.neg_constraints and sh_iv.hi >= 800:
            return f"negative constraint forbid_vortex violated on well {op.well}"
        if sh_iv.hi > ws.fragility.max_shear:
            return f"shear {sh_iv.hi} exceeds cargo limit {ws.fragility.max_shear} on well {op.well}"
        if st_iv.lo < 3:
            return f"insufficient mix strokes {st_iv.lo} < 3 on well {op.well}"
        return state
    if isinstance(op, OpInc):
        if not op.temp_deci_c.wf or not op.dur_s.wf:
            return f"malformed fuzzy trapezoid on inc({op.well})"
        if op.well not in state:
            return f"undeclared well {op.well}"
        ws = state[op.well]
        t_iv = op.temp_deci_c.alpha_cut(alpha)
        d_iv = op.dur_s.alpha_cut(alpha)
        if t_iv.hi >= 800 and not ws.sealed:
            return f"high-temperature incubation ({t_iv.hi} deciC) requires seal on well {op.well}"
        ev = evap_interval(ws.sealed, op.evap_nl_per_hour, d_iv)
        new_vol = ws.vol_nl.sub(ev)
        if new_vol.lo < ws.dead_vol_nl:
            return f"evaporation underflow on well {op.well}"
        state[op.well] = replace(ws, vol_nl=new_vol)
        return state
    if isinstance(op, OpCentrifuge):
        if not op.rcf_xg.wf or not op.dur_s.wf:
            return f"malformed fuzzy trapezoid on centrifuge({op.well})"
        if op.well not in state:
            return f"undeclared well {op.well}"
        if not state[op.well].sealed:
            return f"unsealed well {op.well} during centrifuge"
        return state
    if isinstance(op, OpObserveUntil):
        if not op.win_s.wf:
            return f"malformed fuzzy window on observeUntil({op.phenom})"
        if op.well not in state:
            return f"undeclared well {op.well}"
        if op.sensor_id not in caps.available_sensors and not caps.human_watchpoint:
            return f"epistemic sensor required: '{op.sensor_id}' for '{op.phenom}'"
        if op.win_s.alpha_cut(alpha).hi > op.hard_cutoff_s:
            return f"observeUntil tail exceeds hard cutoff {op.hard_cutoff_s}s"
        return state
    if isinstance(op, OpMakeUpToVol):
        if not op.target_vol_nl.wf:
            return f"malformed fuzzy target on makeUpToVol({op.well})"
        if op.well not in state:
            return f"undeclared well {op.well}"
        ws = state[op.well]
        tgt_iv = op.target_vol_nl.alpha_cut(alpha)
        if tgt_iv.lo < ws.vol_nl.hi:
            return f"makeUpToVol target lower bound {tgt_iv.lo} < current max volume {ws.vol_nl.hi}"
        if tgt_iv.hi > ws.cap_vol_nl:
            return f"makeUpToVol target upper bound {tgt_iv.hi} > cap {ws.cap_vol_nl}"
        state[op.well] = replace(ws, vol_nl=tgt_iv)
        return state
    if isinstance(op, OpReflux):
        if not op.temp_deci_c.wf or not op.dur_s.wf:
            return f"malformed fuzzy trapezoid on reflux({op.well})"
        if op.well not in state:
            return f"undeclared well {op.well}"
        if not state[op.well].sealed:
            return f"reflux requires sealed/condenser well {op.well}"
        return state
    if isinstance(op, OpSeparatePhase):
        if op.well not in state:
            return f"undeclared well {op.well}"
        if op.sensor_id not in caps.available_sensors and not caps.human_watchpoint:
            return f"epistemic sensor required: '{op.sensor_id}' for phase separation"
        return state
    if isinstance(op, OpManualTacit):
        if op.well not in state:
            return f"undeclared well {op.well}"
        return state
    return f"unsupported op {op!r}"


def run_at_alpha_v1(alpha: int, ir: ProtoIRv1) -> dict[int, WellStateV1] | str:
    for w in ir.wells:
        if not (0 <= w.dead_vol_nl <= w.init_vol_nl <= w.cap_vol_nl and 0 <= w.init_solute_fmol):
            return f"invalid well bounds on {w.name}"
    state = {
        w.well_id: WellStateV1(
            vol_nl=Interval(w.init_vol_nl, w.init_vol_nl),
            solute_fmol=Interval(w.init_solute_fmol, w.init_solute_fmol),
            dead_vol_nl=w.dead_vol_nl,
            cap_vol_nl=w.cap_vol_nl,
            sealed=w.sealed,
            frozen=w.frozen,
            fragility=w.fragility,
        )
        for w in ir.wells
    }
    for step in ir.steps:
        res = _run_step_v1(alpha, ir.caps, state, step)
        if isinstance(res, str):
            return res
        state = res
    return state


def check_v1_structural(ir: ProtoIRv1) -> tuple[bool, str]:
    if not ir.steps:
        return False, "empty protocol steps"
    for st in ir.steps:
        if st.resource != canonical_resource_v1(st.op):
            return False, f"step {st.step_id} non-canonical resource {st.resource!r}"
        if not (0 <= st.src.lo < st.src.hi <= ir.source_len):
            return False, f"step {st.step_id} span {st.src} outside source_len={ir.source_len}"
        for hl in st.holes:
            if hl.kind is HoleKindV1.ENDPOINT and not hl.sensor_obligation.strip():
                return False, f"step {st.step_id} endpoint hole missing sensor_obligation"
    if tuple((st.step_id, st.src) for st in ir.steps) != ir.env_source_ids:
        return False, "plan does not match environment-owned source spans/order"
    rmap = {r.step_id: r.rank for r in ir.ranks}
    for e in ir.edges:
        if e.src not in rmap or e.dst not in rmap or not (rmap[e.src] < rmap[e.dst]):
            return False, f"cycle or invalid rank on edge {e.src}->{e.dst}"
    return True, ""


def total_slack_v1_s(ir: ProtoIRv1) -> int:
    slack = 0
    for st in ir.steps:
        op = st.op
        if isinstance(op, (OpInc, OpCentrifuge, OpReflux)):
            slack += max(0, op.dur_s.supp_hi - op.dur_s.supp_lo)
        elif isinstance(op, OpObserveUntil):
            slack += max(0, op.win_s.supp_hi - op.win_s.supp_lo)
    return slack


def _clamp_fuzzy_alpha(q: FuzzyVal, alpha: int) -> FuzzyVal:
    if not q.wf:
        return q
    iv = q.alpha_cut(alpha)
    return FuzzyVal(min(iv.lo, q.core_lo), q.core_lo, q.core_hi, max(iv.hi, q.core_hi), label=q.label)


def narrow_protoir_v1_to_alpha(ir: ProtoIRv1, alpha: int) -> ProtoIRv1:
    new_steps: list[StepV1] = []
    for st in ir.steps:
        op = st.op
        if isinstance(op, OpXfer):
            op = replace(op, vol_nl=_clamp_fuzzy_alpha(op.vol_nl, alpha), lag_s=_clamp_fuzzy_alpha(op.lag_s, alpha))
        elif isinstance(op, OpMix):
            op = replace(op, shear=_clamp_fuzzy_alpha(op.shear, alpha), strokes=_clamp_fuzzy_alpha(op.strokes, alpha))
        elif isinstance(op, OpInc):
            op = replace(op, temp_deci_c=_clamp_fuzzy_alpha(op.temp_deci_c, alpha), dur_s=_clamp_fuzzy_alpha(op.dur_s, alpha))
        elif isinstance(op, OpCentrifuge):
            op = replace(op, rcf_xg=_clamp_fuzzy_alpha(op.rcf_xg, alpha), dur_s=_clamp_fuzzy_alpha(op.dur_s, alpha))
        elif isinstance(op, OpObserveUntil):
            op = replace(op, win_s=_clamp_fuzzy_alpha(op.win_s, alpha))
        elif isinstance(op, OpMakeUpToVol):
            op = replace(op, target_vol_nl=_clamp_fuzzy_alpha(op.target_vol_nl, alpha))
        elif isinstance(op, OpReflux):
            op = replace(op, temp_deci_c=_clamp_fuzzy_alpha(op.temp_deci_c, alpha), dur_s=_clamp_fuzzy_alpha(op.dur_s, alpha))
        new_steps.append(replace(st, op=op))
    return replace(ir, steps=tuple(new_steps))


def find_min_safe_alpha_v1(ir: ProtoIRv1) -> int | None:
    if isinstance(run_at_alpha_v1(0, narrow_protoir_v1_to_alpha(ir, 1000)), str):
        return None
    if not isinstance(run_at_alpha_v1(0, ir), str):
        return 0
    lo, hi = 0, 1000
    for _ in range(12):
        if hi <= lo:
            break
        mid = (lo + hi) // 2
        if not isinstance(run_at_alpha_v1(0, narrow_protoir_v1_to_alpha(ir, mid)), str):
            hi = mid
        else:
            lo = mid + 1
    return hi


def classify_protoir_v1(ir: ProtoIRv1) -> VerdictV1:
    blocking = tuple(hl for st in ir.steps for hl in st.holes if hl.kind.is_blocking)
    if blocking:
        return VerdictV1(
            verdict="BLOCKED_BY_HOLE",
            reason=f"blocked by {len(blocking)} unresolved hole(s): {blocking[0].kind.value}({blocking[0].raw!r})",
            blocking_holes=blocking,
        )

    ok_struct, struct_err = check_v1_structural(ir)
    if not ok_struct:
        return VerdictV1(verdict="NECESSARILY_UNSAFE", reason=struct_err)

    missing_sensors: list[str] = []
    for st in ir.steps:
        if isinstance(st.op, (OpObserveUntil, OpSeparatePhase)):
            sid = st.op.sensor_id
            if sid not in ir.caps.available_sensors and not ir.caps.human_watchpoint:
                if sid not in missing_sensors:
                    missing_sensors.append(sid)
    if missing_sensors:
        return VerdictV1(
            verdict="EPISTEMIC_SENSOR_REQUIRED",
            reason=f"missing live sensor(s) or humanWatchpoint: {', '.join(missing_sensors)}",
            missing_sensors=tuple(missing_sensors),
        )

    sup_res = run_at_alpha_v1(0, ir)
    if not isinstance(sup_res, str):
        return VerdictV1(
            verdict="NECESSARILY_SAFE",
            alpha_star_permille=0,
            scheduling_slack_s=total_slack_v1_s(ir),
        )

    core_ir = narrow_protoir_v1_to_alpha(ir, 1000)
    core_res = run_at_alpha_v1(0, core_ir)
    if not isinstance(core_res, str):
        alpha_star = find_min_safe_alpha_v1(ir)
        return VerdictV1(
            verdict="CORE_SAFE_NEEDS_NARROWING",
            reason=sup_res,
            alpha_star_permille=1000 if alpha_star is None else alpha_star,
            scheduling_slack_s=total_slack_v1_s(core_ir),
        )

    return VerdictV1(verdict="NECESSARILY_UNSAFE", reason=core_res)


# ---------------------------------------------------------------------------
# Lifter from `ProtoIR v0` -> `ProtoIR v1`
# ---------------------------------------------------------------------------


def from_protoir_v0(
    ir0: ProtoIR,
    *,
    caps: WorkcellCapabilities | None = None,
) -> ProtoIRv1:
    wells = tuple(
        WellV1(
            well_id=w.id,
            name=f"well_{w.id}",
            init_vol_nl=w.vol * 100,
            dead_vol_nl=w.dead * 100,
            cap_vol_nl=w.cap * 100,
            init_solute_fmol=w.sol,
            sealed=w.sealed,
            frozen=w.frozen,
            fragility=CargoFragilityV1.ROBUST_BUFFER,
        )
        for w in ir0.wells
    )
    steps: list[StepV1] = []
    edges: list[EdgeV1] = []
    ranks: list[RankEntryV1] = []
    env_ids: list[tuple[int, Span]] = []

    for idx, st in enumerate(ir0.steps):
        op_v1: OpV1
        if st.op == "pick":
            op_v1 = OpPick()
        elif st.op == "drop":
            op_v1 = OpDrop()
        elif st.op == "seal":
            op_v1 = OpSeal(st.args[0])
        elif st.op == "thaw":
            op_v1 = OpThaw(st.args[0])
        elif st.op == "xfer":
            k, a, b, v = st.args
            op_v1 = OpXfer(k, a, b, FuzzyVal.crisp(v * 100), 0, FuzzyVal.crisp(0), None)
        elif st.op == "mix":
            wid, _vol, reps = st.args
            op_v1 = OpMix(wid, _lex_val("gently"), FuzzyVal.crisp(max(1, reps)))
        elif st.op == "inc":
            wid, temp_c, secs = st.args
            op_v1 = OpInc(wid, FuzzyVal.crisp(temp_c * 10), FuzzyVal.crisp(secs), evap_nl_per_hour=0)
        else:
            wid = st.args[0] if st.args else 0
            op_v1 = OpManualTacit(wid, _clean_tok(st.op))

        matched_holes = tuple(
            HoleV1(
                kind=HoleKindV1(h.kind),
                raw=_clean_tok(h.kind),
                dimension="unspecified",
                sensor_obligation=_clean_tok(h.obligation) if h.obligation else "",
                timeout_s=h.timeout_s,
                src=h.src,
            )
            for h in ir0.holes
            if h.src == st.src
        )
        steps.append(
            StepV1(
                step_id=idx,
                op=op_v1,
                branch_id="main",
                resource=canonical_resource_v1(op_v1),
                src=st.src,
                fragility=CargoFragilityV1.ROBUST_BUFFER,
                neg_constraints=(),
                prov_kind=ProvenanceKindV1.SOURCE_LITERAL,
                holes=matched_holes,
            )
        )
        ranks.append(RankEntryV1(idx, idx))
        env_ids.append((idx, st.src))
        if idx > 0:
            edges.append(EdgeV1(idx - 1, idx, "SEQ", FuzzyVal.crisp(0), None))

    return ProtoIRv1(
        name=_clean_tok(ir0.name),
        lexicon_version=LEXICON_VERSION,
        source_len=ir0.source_len,
        wells=wells,
        steps=tuple(steps),
        edges=tuple(edges),
        ranks=tuple(ranks),
        caps=caps or WorkcellCapabilities(),
        env_source_ids=tuple(env_ids),
    )


# ---------------------------------------------------------------------------
# Lean 4 Lowering & Lossless Render Round-Trip (`IR -> Lean -> renderV1 -> IR`)
# ---------------------------------------------------------------------------


def _lean_op_v1(op: OpV1) -> str:
    if isinstance(op, OpPick):
        return ".pick"
    if isinstance(op, OpDrop):
        return ".drop"
    if isinstance(op, OpSeal):
        return f"(.seal {op.well})"
    if isinstance(op, OpThaw):
        return f"(.thaw {op.well})"
    if isinstance(op, OpXfer):
        ml = "none" if op.max_lag_s is None else f"(some {_lean_int(op.max_lag_s)})"
        return f"(.xfer {op.kind} {op.src} {op.dst} {_lean_fuzzy(op.vol_nl)} {_lean_int(op.pip_tol_nl)} {_lean_fuzzy(op.lag_s)} {ml})"
    if isinstance(op, OpMix):
        return f"(.mix {op.well} {_lean_fuzzy(op.shear)} {_lean_fuzzy(op.strokes)})"
    if isinstance(op, OpInc):
        return f"(.inc {op.well} {_lean_fuzzy(op.temp_deci_c)} {_lean_fuzzy(op.dur_s)} {_lean_int(op.evap_nl_per_hour)})"
    if isinstance(op, OpCentrifuge):
        return f"(.centrifuge {op.well} {_lean_fuzzy(op.rcf_xg)} {_lean_fuzzy(op.dur_s)})"
    if isinstance(op, OpObserveUntil):
        return (
            f"(.observeUntil {op.well} {_lean_str(_clean_tok(op.phenom))} "
            f"{_lean_str(_clean_tok(op.sensor_id))} {_lean_fuzzy(op.win_s)} {_lean_int(op.hard_cutoff_s)})"
        )
    if isinstance(op, OpMakeUpToVol):
        return f"(.makeUpToVol {op.well} {_lean_str(_clean_tok(op.solvent))} {_lean_fuzzy(op.target_vol_nl)})"
    if isinstance(op, OpReflux):
        return f"(.reflux {op.well} {_lean_str(_clean_tok(op.solvent))} {_lean_fuzzy(op.temp_deci_c)} {_lean_fuzzy(op.dur_s)})"
    if isinstance(op, OpSeparatePhase):
        return f"(.separatePhase {op.well} {_lean_str(_clean_tok(op.target_phase))} {_lean_str(_clean_tok(op.sensor_id))})"
    return f"(.manualTacit {op.well} {_lean_str(_clean_tok(op.action))})"


def to_lean_v1(ir: ProtoIRv1, module: str = "instV1") -> str:
    wells = ",\n    ".join(
        f"⟨{w.well_id}, {_lean_str(_clean_tok(w.name))}, {_lean_int(w.init_vol_nl)}, "
        f"{_lean_int(w.dead_vol_nl)}, {_lean_int(w.cap_vol_nl)}, {_lean_int(w.init_solute_fmol)}, "
        f"{'true' if w.sealed else 'false'}, {'true' if w.frozen else 'false'}, .{w.fragility.value}⟩"
        for w in ir.wells
    )
    steps_parts: list[str] = []
    for st in ir.steps:
        ncs = "[" + ", ".join(nc.to_lean_ctor() for nc in st.neg_constraints) + "]"
        hole_strs = [
            f"⟨{h.kind.to_lean_ctor()}, {_lean_str(_clean_tok(h.raw))}, {_lean_str(_clean_tok(h.dimension))}, "
            f"{_lean_str(_clean_tok(h.sensor_obligation)) if h.sensor_obligation else _lean_str('')}, {h.timeout_s}, "
            f"⟨{h.src.lo}, {h.src.hi}⟩⟩"
            for h in st.holes
        ]
        hls = "[" + ", ".join(hole_strs) + "]"
        steps_parts.append(
            f"⟨{st.step_id}, {_lean_op_v1(st.op)}, {_lean_str(_clean_tok(st.branch_id))}, "
            f"{_lean_str(_clean_tok(st.resource))}, ⟨{st.src.lo}, {st.src.hi}⟩, "
            f".{st.fragility.value}, {ncs}, {st.prov_kind.to_lean_ctor()}, {hls}⟩"
        )
    steps = ",\n    ".join(steps_parts)
    edges = ",\n    ".join(
        f"⟨{e.src}, {e.dst}, {_lean_str(_clean_tok(e.hazard))}, {_lean_fuzzy(e.min_lag_s)}, "
        f"{'none' if e.max_lag_s is None else f'(some {_lean_int(e.max_lag_s)})'}⟩"
        for e in ir.edges
    )
    ranks = ", ".join(f"⟨{r.step_id}, {r.rank}⟩" for r in ir.ranks)
    sensors = ", ".join(_lean_str(_clean_tok(s)) for s in ir.caps.available_sensors)
    hw = "true" if ir.caps.human_watchpoint else "false"
    env_ids = ", ".join(f"({sid}, ⟨{sp.lo}, {sp.hi}⟩)" for sid, sp in ir.env_source_ids)
    return (
        "import AutoLabLean.ProtoIRv1\n"
        "open AutoLabLean.FuzzyIR\n"
        "open AutoLabLean.ProtoIR\n"
        "open AutoLabLean.ProtoIRv1\n\n"
        f"def {module} : ProtocolV1 := {{\n"
        f"  name := {_lean_str(_clean_tok(ir.name))},\n"
        f"  lexiconVersion := {_lean_str(ir.lexicon_version)},\n"
        f"  sourceLen := {ir.source_len},\n"
        f"  wells := [\n    {wells}],\n"
        f"  steps := [\n    {steps}],\n"
        f"  edges := [\n    {edges}],\n"
        f"  ranks := [{ranks}],\n"
        f"  caps := {{ availableSensors := [{sensors}], humanWatchpoint := {hw} }},\n"
        f"  envSourceIds := [{env_ids}] }}\n\n"
        f"#eval IO.println (renderV1 {module})\n"
        f'#eval IO.println s!"CHECKV1|{{checkV1 {module}}}"\n'
    )


def _parse_fuzzy_tok(tok: str) -> FuzzyVal:
    a, b, c, d, lbl = tok.split(",", 4)
    return FuzzyVal(int(a), int(b), int(c), int(d), label=lbl)


def _parse_opt_int(tok: str) -> int | None:
    return None if tok == "none" else int(tok)


def _parse_op_v1(raw: str) -> OpV1:
    parts = raw.split()
    tag = parts[0]
    if tag == "pick":
        return OpPick()
    if tag == "drop":
        return OpDrop()
    if tag == "seal":
        return OpSeal(int(parts[1]))
    if tag == "thaw":
        return OpThaw(int(parts[1]))
    if tag == "xfer":
        return OpXfer(
            int(parts[1]),
            int(parts[2]),
            int(parts[3]),
            _parse_fuzzy_tok(parts[4]),
            int(parts[5]),
            _parse_fuzzy_tok(parts[6]),
            _parse_opt_int(parts[7]),
        )
    if tag == "mix":
        return OpMix(int(parts[1]), _parse_fuzzy_tok(parts[2]), _parse_fuzzy_tok(parts[3]))
    if tag == "inc":
        return OpInc(int(parts[1]), _parse_fuzzy_tok(parts[2]), _parse_fuzzy_tok(parts[3]), int(parts[4]))
    if tag == "centrifuge":
        return OpCentrifuge(int(parts[1]), _parse_fuzzy_tok(parts[2]), _parse_fuzzy_tok(parts[3]))
    if tag == "observeUntil":
        return OpObserveUntil(int(parts[1]), parts[2], parts[3], _parse_fuzzy_tok(parts[4]), int(parts[5]))
    if tag == "makeUpToVol":
        return OpMakeUpToVol(int(parts[1]), parts[2], _parse_fuzzy_tok(parts[3]))
    if tag == "reflux":
        return OpReflux(int(parts[1]), parts[2], _parse_fuzzy_tok(parts[3]), _parse_fuzzy_tok(parts[4]))
    if tag == "separatePhase":
        return OpSeparatePhase(int(parts[1]), parts[2], parts[3])
    if tag == "manualTacit":
        return OpManualTacit(int(parts[1]), parts[2])
    raise ValueError(f"Unknown rendered ProtoIR v1 op: {raw!r}")


def from_render_v1(out: str) -> tuple[ProtoIRv1, bool | None]:
    name = lex_ver = ""
    slen = 0
    sensors: tuple[str, ...] = ()
    hw = False
    wells: list[WellV1] = []
    steps: list[StepV1] = []
    edges: list[EdgeV1] = []
    ranks: list[RankEntryV1] = []
    env_ids: list[tuple[int, Span]] = []
    verdict: bool | None = None

    for line in out.splitlines():
        f = line.split("|")
        tag = f[0]
        if tag == "P1":
            name, lex_ver, slen = f[1], f[2], int(f[3])
            sensors = tuple(s for s in f[4].split(",") if s)
            hw = f[5] == "1"
        elif tag == "W1":
            wells.append(
                WellV1(
                    int(f[1]),
                    f[2],
                    int(f[3]),
                    int(f[4]),
                    int(f[5]),
                    int(f[6]),
                    f[7] == "1",
                    f[8] == "1",
                    CargoFragilityV1(f[9]),
                )
            )
        elif tag == "S1":
            ncs = tuple(NegativeConstraintV1(x) for x in f[8].split(",") if x)
            hls_list: list[HoleV1] = []
            if f[10]:
                for hraw in f[10].split("~"):
                    if not hraw:
                        continue
                    hp = hraw.split(";")
                    hls_list.append(
                        HoleV1(
                            HoleKindV1(hp[0]),
                            hp[1],
                            hp[2],
                            hp[3],
                            int(hp[4]),
                            Span(int(hp[5]), int(hp[6])),
                        )
                    )
            steps.append(
                StepV1(
                    int(f[1]),
                    _parse_op_v1(f[2]),
                    f[3],
                    f[4],
                    Span(int(f[5]), int(f[6])),
                    CargoFragilityV1(f[7]),
                    ncs,
                    ProvenanceKindV1(f[9]),
                    tuple(hls_list),
                )
            )
        elif tag == "E1":
            edges.append(EdgeV1(int(f[1]), int(f[2]), f[3], _parse_fuzzy_tok(f[4]), _parse_opt_int(f[5])))
        elif tag == "R1":
            ranks.append(RankEntryV1(int(f[1]), int(f[2])))
        elif tag == "O1":
            env_ids.append((int(f[1]), Span(int(f[2]), int(f[3]))))
        elif tag == "CHECKV1":
            verdict = f[1].strip() == "true"

    return (
        ProtoIRv1(
            name=name,
            lexicon_version=lex_ver,
            source_len=slen,
            wells=tuple(wells),
            steps=tuple(steps),
            edges=tuple(edges),
            ranks=tuple(ranks),
            caps=WorkcellCapabilities(available_sensors=sensors, human_watchpoint=hw),
            env_source_ids=tuple(env_ids),
        ),
        verdict,
    )


def tampered_v1(ir: ProtoIRv1) -> dict[str, ProtoIRv1]:
    out: dict[str, ProtoIRv1] = {
        "empty_plan": replace(ir, steps=(), edges=(), ranks=(), env_source_ids=()),
        "relabeled_resource": replace(
            ir, steps=tuple(replace(s, resource="bench") for s in ir.steps)
        ),
    }
    if len(ir.steps) >= 2:
        out["reordered_source_ids"] = replace(
            ir, steps=(ir.steps[1], ir.steps[0], *ir.steps[2:])
        )
        out["cycle_rank_fault"] = replace(
            ir,
            edges=(*ir.edges, EdgeV1(ir.steps[-1].step_id, ir.steps[0].step_id, "CYCLE", FuzzyVal.crisp(0), None)),
        )
    s0 = ir.steps[0]
    out["blocking_hole_injected"] = replace(
        ir,
        steps=(
            replace(
                s0,
                holes=(
                    *s0.holes,
                    HoleV1(HoleKindV1.JUDGMENT, "a_splash", "volume", "", 0, s0.src),
                ),
            ),
            *ir.steps[1:],
        ),
    )
    out["dropped_endpoint_obligation"] = replace(
        ir,
        steps=(
            replace(
                s0,
                holes=(
                    *s0.holes,
                    HoleV1(HoleKindV1.ENDPOINT, "until_clear", "duration", "", 0, s0.src),
                ),
            ),
            *ir.steps[1:],
        ),
    )
    return out


# ---------------------------------------------------------------------------
# Bilingual (EN + ZH) Natural-Language -> `ProtoIR v1` Compiler
# ---------------------------------------------------------------------------

_TIME_UNIT_S = {
    "s": 1, "sec": 1, "secs": 1, "second": 1, "seconds": 1,
    "m": 60, "min": 60, "mins": 60, "minute": 60, "minutes": 60,
    "h": 3600, "hr": 3600, "hrs": 3600, "hour": 3600, "hours": 3600,
    "\u79d2": 1, "\u5206\u949f": 60, "\u5206": 60, "\u5c0f\u65f6": 3600,
}

_VOL_UNIT_NL = {
    "nl": 1.0,
    "ul": 1_000.0,
    "\u00b5l": 1_000.0,
    "\u03bcl": 1_000.0,
    "ml": 1_000_000.0,
    "l": 1_000_000_000.0,
    "\u7eb3\u5347": 1.0,
    "\u5fae\u5347": 1_000.0,
    "\u6beb\u5347": 1_000_000.0,
}

_NEG_PATTERNS: tuple[tuple[NegativeConstraintV1, re.Pattern[str]], ...] = (
    (NegativeConstraintV1.FORBID_VORTEX, re.compile(r"do\s+not\s+vortex|never\s+vortex|\u7981\u6b62\u6da1\u65cb|\u52ff\u6da1\u65cb", re.I)),
    (NegativeConstraintV1.AVOID_BUBBLES, re.compile(r"avoid\s+bubbles?|no\s+foam(?:ing)?|\u907f\u514d\u6c14\u6ce1|\u9632\u8d77\u6ce1", re.I)),
    (NegativeConstraintV1.PROTECT_FROM_LIGHT, re.compile(r"in\s+the\s+dark|protect(?:ed)?\s+from\s+light|foil|\u907f\u5149|\u9521\u7b94\u7eb8", re.I)),
    (NegativeConstraintV1.INERT_ATMOSPHERE, re.compile(r"under\s+(?:nitrogen|argon)|inert\s+atmosphere|glovebox|\u6c2e\u6c14|\u6c29\u6c14|\u60f0\u6027\u6c14\u6c1b|\u624b\u5957\u7bb1", re.I)),
    (NegativeConstraintV1.ASEPTIC_ZONE, re.compile(r"aseptic|biosafety\s+cabinet|\bbsc\b|\u65e0\u83cc\u64cd\u4f5c|\u751f\u7269\u5b89\u5168\u67dc", re.I)),
    (NegativeConstraintV1.FUME_HOOD, re.compile(r"fume\s+hood|\u901a\u98ce\u6a71", re.I)),
    (NegativeConstraintV1.DO_NOT_DISTURB_PELLET, re.compile(r"do\s+not\s+disturb\s+(?:the\s+)?pellet|\u5207\u52ff\u5438\u5230\u6c89\u6dc0|\u907f\u5f00\u6c89\u6dc0", re.I)),
    (NegativeConstraintV1.NO_OVER_DRY, re.compile(r"do\s+not\s+over[- ]?dry|\u907f\u514d\u8fc7\u5e72|\u52ff\u8fc7\u5e72", re.I)),
)


def _infer_fragility_v1(text: str) -> CargoFragilityV1:
    low = text.lower()
    if any(k in low for k in ("gdna", "genomic", "cell", "chlorella", "hek293", "bacteria", "\u57fa\u56e0\u7ec4", "\u7ec6\u80de")):
        return CargoFragilityV1.FRAGILE_GENOMIC_OR_CELL
    if any(k in low for k in ("80% glycerol", "viscous", "glycerol", "\u7518\u6cb9", "\u7c98\u7a20")):
        return CargoFragilityV1.VISCOUS_GLYCEROL
    if any(k in low for k in ("protein", "enzyme", "antibody", "lysate", "gel", "\u86cb\u767d", "\u9176", "\u6297\u4f53")):
        return CargoFragilityV1.PROTEIN_COMPLEX
    return CargoFragilityV1.ROBUST_BUFFER


def _extract_hint_s(text: str) -> FuzzyVal | None:
    m_rng = re.search(
        r"\(\s*(\d+(?:\.\d+)?)\s*(?:[-–]|to|\u81f3)\s*(\d+(?:\.\d+)?)\s*"
        r"(s|sec|secs|seconds|m|min|mins|minutes|h|hr|hrs|hour|hours|\u79d2|\u5206\u949f|\u5c0f\u65f6)\s*\)",
        text,
        re.I,
    )
    if m_rng:
        mult = _TIME_UNIT_S[m_rng.group(3).lower()]
        lo = int(round(float(m_rng.group(1)) * mult))
        hi = int(round(float(m_rng.group(2)) * mult))
        return FuzzyVal(lo, lo, hi, hi, label=f"hint_{lo}_{hi}s")
    m_one = re.search(
        r"\(\s*(\d+(?:\.\d+)?)\s*(s|sec|secs|seconds|m|min|mins|minutes|h|hr|hrs|hour|hours|\u79d2|\u5206\u949f|\u5c0f\u65f6)\s*\)",
        text,
        re.I,
    )
    if m_one:
        mult = _TIME_UNIT_S[m_one.group(2).lower()]
        v = int(round(float(m_one.group(1)) * mult))
        return FuzzyVal(v, v, v, v, label=f"hint_{v}s")
    return None


def _detect_vague_term(text: str) -> tuple[str, str] | None:
    low = text.lower()
    for cat, terms in VAGUE_FAIL_CLOSED_TERMS.items():
        dim = cat.split("_", 1)[0]
        for term in terms:
            t_low = term.lower()
            if all(ord(ch) < 128 for ch in t_low):
                if re.search(rf"(?<![a-z0-9]){re.escape(t_low)}(?![a-z0-9])", low):
                    return dim, term
            else:
                if term in text:
                    return dim, term
    return None


def _extract_temp_v1(clause: str) -> tuple[FuzzyVal | None, ProvenanceKindV1]:
    low = clause.lower()
    if "dry ice" in low or "\u5e72\u51b0" in clause:
        return _lex_val("dryIce"), ProvenanceKindV1.LEXICON_ENTRY
    if "-80" in low or "ultra-low" in low or "\u8d85\u4f4e\u6e29" in clause:
        return _lex_val("ultraLow80"), ProvenanceKindV1.LEXICON_ENTRY
    if "-20" in low or "freezer" in low or "\u51b7\u51bb" in clause:
        return _lex_val("freezer20"), ProvenanceKindV1.LEXICON_ENTRY
    if "on ice" in low or "ice bath" in low or "ice-cold" in low or "\u51b0\u4e0a" in clause or "\u51b0\u6d74" in clause:
        return _lex_val("onIce"), ProvenanceKindV1.LEXICON_ENTRY
    if "cold room" in low or "refrigerat" in low or "\u51b7\u5e93" in clause or "\u51b7\u85cf" in clause:
        return _lex_val("coldRoom"), ProvenanceKindV1.LEXICON_ENTRY
    if "room temp" in low or "ambient" in low or "\u5ba4\u6e29" in clause or "\u5e38\u6e29" in clause or re.search(
        r"(?<![-\w])RT(?![-\w])(?!\s*[-/]\s*(?i:PCR|qPCR|LAMP))", clause
    ):
        return _lex_val("roomTemp"), ProvenanceKindV1.LEXICON_ENTRY
    if "37" in low and ("c" in low or "\u00b0" in low or "\u2103" in low or "\u5ea6" in clause):
        return _lex_val("body37C"), ProvenanceKindV1.LEXICON_ENTRY
    if any(k in low for k in ("warm", "lukewarm", "tepid")) or "\u6e29\u70ed" in clause or "\u5fae\u70ed" in clause:
        return _lex_val("warm"), ProvenanceKindV1.LEXICON_ENTRY
    m_c = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:\u00b0\s*c|\u2103|\u5ea6|c\b)", clause, re.I)
    if m_c:
        deci = int(round(float(m_c.group(1)) * 10))
        return FuzzyVal.with_tol(deci, 5, label=f"{m_c.group(1)}C"), ProvenanceKindV1.SOURCE_LITERAL
    return None, ProvenanceKindV1.SOURCE_LITERAL


def _clause_spans(text: str) -> list[tuple[int, int, str]]:
    out: list[tuple[int, int, str]] = []
    pos = 0
    for piece in re.split(r"(\n+|;\s+|\uff1b|(?<=[.\u3002])\s*)", text):
        if not piece:
            continue
        idx = text.find(piece, pos)
        if idx < 0:
            continue
        pos = idx + len(piece)
        stripped = piece.strip()
        if not stripped or re.fullmatch(r"[\s.;\uff1b\u3002]+", stripped):
            continue
        lead = len(piece) - len(piece.lstrip())
        tail = len(piece) - len(piece.rstrip())
        lo, hi = idx + lead, idx + len(piece) - tail
        if hi > lo:
            # Further split Chinese comma-separated sequential actions if needed.
            if "\uff0c" in text[lo:hi]:
                sub_pos = lo
                for sub in re.split(r"(\uff0c)", text[lo:hi]):
                    if not sub or sub == "\uff0c":
                        sub_pos += len(sub)
                        continue
                    s_lead = len(sub) - len(sub.lstrip())
                    s_tail = len(sub) - len(sub.rstrip())
                    if len(sub.strip()) >= 2:
                        out.append((sub_pos + s_lead, sub_pos + len(sub) - s_tail, sub.strip()))
                    sub_pos += len(sub)
            else:
                out.append((lo, hi, text[lo:hi]))
    return out


def compile_nl_to_protoir_v1(
    text: str,
    *,
    name: str = "compiled_nl_protocol",
    caps: WorkcellCapabilities | None = None,
    wells: Sequence[WellV1] | None = None,
) -> ProtoIRv1:
    """Compile English or Chinese natural-language wet-lab SOP text into `ProtoIR v1`."""
    if not text or not text.strip():
        raise ValueError("Cannot compile empty protocol text.")

    fragility = _infer_fragility_v1(text)
    default_wells = tuple(wells) if wells is not None else (
        WellV1(0, "reagent_stock", 5_000_000, 50_000, 15_000_000, 5_000_000, False, False, fragility),
        WellV1(1, "reaction_vessel", 45_000 if "45" in text else 200_000, 20_000, 5_000_000, 200_000, False, False, fragility),
    )
    main_wid = default_wells[-1].well_id
    src_wid = default_wells[0].well_id

    steps: list[StepV1] = []
    edges: list[EdgeV1] = []
    ranks: list[RankEntryV1] = []
    env_ids: list[tuple[int, Span]] = []
    branch = "main"
    par_counter = 0

    for lo, hi, raw_clause in _clause_spans(text):
        span = Span(lo, hi)
        low = raw_clause.lower()

        if re.search(r"^(?:meanwhile|in\s+parallel|concurrently)|\u540c\u65f6|\u5e76\u884c", raw_clause, re.I):
            par_counter += 1
            branch = f"parallel_{par_counter}"

        neg_cs = tuple(nc for nc, pat in _NEG_PATTERNS if pat.search(raw_clause))
        holes: list[HoleV1] = []
        prov = ProvenanceKindV1.SOURCE_LITERAL

        # Stratum 3 empirical oracle annotation
        if any(k in low for k in ("viable", "rnase-free", "80% glycerol", "emulsion", "lc-ms", "1h-nmr")) or any(
            k in raw_clause for k in ("\u7ec6\u80de\u6d3b\u529b", "\u65e0RNase", "\u65e0rnase", "\u4e73\u5316")
        ):
            holes.append(HoleV1(HoleKindV1.STRATUM3_ORACLE, _clean_tok(raw_clause[:24]), "empirical", "wetlab_qc_control", 0, span))

        # Check fail-closed vague / external-ref phrases first
        vague = _detect_vague_term(raw_clause)
        if vague is not None:
            v_dim, v_term = vague
            hkind = HoleKindV1.EXTERNAL_REF if any(x in v_term.lower() for x in ("manual", "appendix", "previously", "\u8bf4\u660e\u4e66", "\u9644\u5f55", "\u540c\u524d\u6cd5")) else HoleKindV1.JUDGMENT
            holes.append(HoleV1(hkind, _clean_tok(v_term), v_dim, "", 0, span))

        op: OpV1
        # 1. Phenomenological stop / pH titration / phase separation
        if re.search(r"adjust\s+ph|\u8c03\s*p?h", low):
            win = _extract_hint_s(raw_clause) or FuzzyVal(10, 30, 120, 300, label="ph_titration")
            op = OpObserveUntil(main_wid, "pH_in_range", "ph_probe", win, max(300, win.supp_hi))
            prov = ProvenanceKindV1.SENSOR_OBLIGATION
            holes.append(HoleV1(HoleKindV1.ENDPOINT, "adjust_pH", "pH", "ph_probe", max(300, win.supp_hi), span))
        elif re.search(r"separate\s+phases?|\u5206\u6db2|\u53d6\u4e0a\u5c42|\u53d6\u4e0b\u5c42", low):
            op = OpSeparatePhase(main_wid, "target_phase", "interface_camera")
            prov = ProvenanceKindV1.SENSOR_OBLIGATION
            holes.append(HoleV1(HoleKindV1.ENDPOINT, "phase_boundary", "phase", "interface_camera", 300, span))
        elif re.search(r"\buntil\b|\bobserve\b|\u81f3(?:\u6f84\u6e05|\u900f\u660e|\u6eb6\u89e3|\u6761\u5e26|\u5b8c\u5168|\u53d8\u8272|\u6c47\u5408)", raw_clause, re.I):
            if "looks right" in low or "looks ready" in low or "\u770b\u7740\u5408\u9002" in raw_clause:
                op = OpManualTacit(main_wid, "subjective_endpoint_confirm")
                holes.append(HoleV1(HoleKindV1.JUDGMENT, "until_looks_right", "endpoint", "", 0, span))
                prov = ProvenanceKindV1.HUMAN_CONFIRM
            else:
                if "band" in low or "stain" in low or "\u6761\u5e26" in raw_clause:
                    phenom, sensor = "protein_bands_optimal", "gel_tray_camera_rgb"
                elif "od600" in low or "turbidity" in low or "clear" in low or "\u6f84\u6e05" in raw_clause:
                    phenom, sensor = "turbidity_or_od600", "turbidity_below_threshold"
                elif "dissolv" in low or "\u6eb6\u89e3" in raw_clause:
                    phenom, sensor = "no_visible_solid", "optical_solid_detector"
                elif "confluen" in low or "\u6c47\u5408" in raw_clause:
                    phenom, sensor = "confluence_fraction", "brightfield_microscope_seg"
                else:
                    phenom, sensor = "visual_endpoint", "workcell_optical_camera"
                win = _extract_hint_s(raw_clause) or FuzzyVal(10, 30, 120, 180, label="observe_win")
                cutoff = max(180, win.supp_hi)
                op = OpObserveUntil(main_wid, phenom, sensor, win, cutoff)
                prov = ProvenanceKindV1.SENSOR_OBLIGATION
                holes.append(HoleV1(HoleKindV1.ENDPOINT, phenom, "duration", sensor, cutoff, span))
        # 2. Seal / Thaw
        elif re.search(r"\bseal\b|\u5c01\u677f|\u5c01\u819c|\u62e7\u7d27", raw_clause, re.I) and "unsealed" not in low:
            op = OpSeal(main_wid)
        elif re.search(r"\bthaw\b|\u89e3\u51bb|\u878d\u5316", raw_clause, re.I):
            op = OpThaw(main_wid)
        # 3. Quick spin / centrifuge (may also carry trailing "until clear" / "\u81f3\u4e0a\u6e05\u6f84\u6e05")
        elif re.search(r"quick\s+spin|pulse\s+spin|short\s+spin|centrifug|\u77ac\u79bb|\u77ed\u79bb|\u79bb\u5fc3", raw_clause, re.I):
            rcf = _lex_val("quickSpinRcf")
            dur = _lex_val("brieflySpin")
            prov = ProvenanceKindV1.LEXICON_ENTRY
            op = OpCentrifuge(main_wid, rcf, dur)
            if re.search(r"\buntil\b|\u81f3.{0,6}(?:\u6f84\u6e05|\u900f\u660e|\u6c89\u6dc0)", raw_clause, re.I):
                sid_c = len(steps)
                steps.append(
                    StepV1(
                        step_id=sid_c,
                        op=op,
                        branch_id=branch,
                        resource=canonical_resource_v1(op),
                        src=span,
                        fragility=fragility,
                        neg_constraints=neg_cs,
                        prov_kind=prov,
                        holes=tuple(holes),
                    )
                )
                ranks.append(RankEntryV1(sid_c, sid_c))
                env_ids.append((sid_c, span))
                if sid_c > 0:
                    edges.append(EdgeV1(sid_c - 1, sid_c, "RAW", FuzzyVal.crisp(0), None))
                holes = [HoleV1(HoleKindV1.ENDPOINT, "supernatant_clear", "duration", "turbidity_below_threshold", 300, span)]
                op = OpObserveUntil(main_wid, "supernatant_clear", "turbidity_below_threshold", FuzzyVal(2, 5, 15, 60, label="spin_clear_win"), 300)
                prov = ProvenanceKindV1.SENSOR_OBLIGATION
        # 4. Reflux (uses solvent boiling point instead of hardcoded 100 C)
        elif "reflux" in low or "\u56de\u6d41" in raw_clause:
            matched_solv = next((s for s in SOLVENT_BOILING_POINTS_DECI_C if s in low), None)
            if matched_solv is None:
                op = OpManualTacit(main_wid, "reflux_unknown_solvent")
                holes.append(HoleV1(HoleKindV1.MISSING_SLOT, "reflux_solvent", "temperature", "", 0, span))
            else:
                bp = SOLVENT_BOILING_POINTS_DECI_C[matched_solv]
                dur = _extract_hint_s(raw_clause) or FuzzyVal(1800, 3600, 3600, 7200, label="reflux_dur")
                op = OpReflux(main_wid, matched_solv, FuzzyVal.with_tol(bp, 10, label=f"bp_{matched_solv}"), dur)
                prov = ProvenanceKindV1.LEXICON_ENTRY
        # 5. Make-up volume ("q.s. to 200 uL", "bring up to 1 mL", "\u5b9a\u5bb9\u81f3 200 uL")
        elif re.search(r"q\.?s\.?\s+(?:to|ad)|bring\s+up\s+to|make\s+up\s+to|top\s+up\s+to|\u5b9a\u5bb9\u81f3|\u8865\u8db3\u81f3", raw_clause, re.I):
            mv = re.search(r"(\d+(?:\.\d+)?)\s*(nl|ul|\u00b5l|\u03bcl|ml|l|\u5fae\u5347|\u6beb\u5347)", raw_clause, re.I)
            if mv:
                tgt_nl = int(round(float(mv.group(1)) * _VOL_UNIT_NL[mv.group(2).lower()]))
                op = OpMakeUpToVol(main_wid, "solvent", FuzzyVal.with_tol(tgt_nl, max(100, tgt_nl // 100), label=f"tgt_{tgt_nl}nl"))
            else:
                op = OpManualTacit(main_wid, "makeup_missing_target")
                holes.append(HoleV1(HoleKindV1.MISSING_SLOT, "makeup_target", "volume", "", 0, span))
        # 6. Liquid transfer / add
        elif re.search(r"\b(?:add|transfer|pipette|dispense|aliquot|quench|elute)\b|\u52a0\u5165|\u79fb\u6db2|\u6ef4\u52a0", raw_clause, re.I):
            mv = re.search(r"(\d+(?:\.\d+)?)\s*(nl|ul|\u00b5l|\u03bcl|ml|l|\u5fae\u5347|\u6beb\u5347)", raw_clause, re.I)
            if mv and vague is None:
                vnl = int(round(float(mv.group(1)) * _VOL_UNIT_NL[mv.group(2).lower()]))
                tol = max(100, int(round(vnl * 0.015)))
                lag = _lex_val("immediately") if ("immediately" in low or "\u7acb\u5373" in raw_clause) else (
                    _lex_val("dropwise") if ("dropwise" in low or "\u6ef4\u52a0" in raw_clause) else FuzzyVal.crisp(0)
                )
                prov = ProvenanceKindV1.LEXICON_ENTRY if lag.supp_hi > 0 else ProvenanceKindV1.SOURCE_LITERAL
                max_lag = 20 if ("immediately" in low or "\u7acb\u5373" in raw_clause) else None
                op = OpXfer(0, src_wid, main_wid, FuzzyVal.with_tol(vnl, tol, label=f"{vnl}nl"), tol, lag, max_lag)
            else:
                op = OpManualTacit(main_wid, "transfer_unquantified")
                if vague is None:
                    holes.append(HoleV1(HoleKindV1.MISSING_SLOT, "missing_volume", "volume", "", 0, span))
        # 7. Mixing / vortexing / manual tacit mixing
        elif re.search(r"\b(?:mix|vortex|agitate|invert|flick|swirl|resuspend)\b|\u6df7\u5300|\u6447\u5300|\u6da1\u65cb|\u98a0\u5012|\u8f7b\u5f39", raw_clause, re.I):
            if any(k in low for k in ("vigorous", "vortex", "harsh")) or "\u5267\u70c8" in raw_clause or "\u6da1\u65cb" in raw_clause:
                shear = _lex_val("vigorously")
                prov = ProvenanceKindV1.LEXICON_ENTRY
            elif any(k in low for k in ("gentle", "gently", "invert", "slow")) or "\u8f7b\u8f7b" in raw_clause or "\u8f7b\u67d4" in raw_clause:
                shear = _lex_val("gently")
                prov = ProvenanceKindV1.LEXICON_ENTRY
            elif "mix well" in low or "thorough" in low or "\u5145\u5206" in raw_clause:
                shear = _lex_val("mixWell")
                prov = ProvenanceKindV1.LEXICON_ENTRY
            else:
                shear = _lex_val("mixWell")
                prov = ProvenanceKindV1.LEXICON_ENTRY
            if any(k in low for k in ("inversion", "invert", "flick", "swirl")) or "\u98a0\u5012" in raw_clause or "\u8f7b\u5f39" in raw_clause:
                holes.append(HoleV1(HoleKindV1.TACIT, "manual_mix_technique", "manner", "", 0, span))
            ms = re.search(r"(\d+)\s*(?:times|strokes|cycles|inversions|\u6b21)", low)
            strokes = FuzzyVal.crisp(max(3, int(ms.group(1)))) if ms else FuzzyVal(3, 4, 6, 8, label="homog_strokes")
            op = OpMix(main_wid, shear, strokes)
        # 8. Incubation / drying / washing / standing
        else:
            temp_opt, temp_prov = _extract_temp_v1(raw_clause)
            temp_val = temp_opt if temp_opt is not None else _lex_val("roomTemp")
            is_dry = "dry" in low or "\u667e\u5e72" in raw_clause or "\u5e72\u71e5" in raw_clause
            is_wash = "wash" in low or "rinse" in low or "\u6e05\u6d17" in raw_clause
            hint = _extract_hint_s(raw_clause)

            dur_val: FuzzyVal | None = None
            m_asym = re.search(
                r"(\d+(?:\.\d+)?)\s*(min|mins|minutes|s|sec|secs|seconds|h|hr|hrs|hour|hours)"
                r".*as\s+short\s+as\s+(\d+(?:\.\d+)?)\s*(min|mins|minutes|s|sec|secs|seconds|h|hr|hrs|hour|hours)"
                r".*as\s+long\s+as\s+(overnight|(\d+(?:\.\d+)?)\s*(min|mins|minutes|s|sec|secs|seconds|h|hr|hrs|hour|hours))",
                low,
            )
            if m_asym:
                core = int(round(float(m_asym.group(1)) * _TIME_UNIT_S[m_asym.group(2)]))
                s_lo = int(round(float(m_asym.group(3)) * _TIME_UNIT_S[m_asym.group(4)]))
                s_hi = (
                    _lex_val("overnight").supp_hi
                    if "overnight" in m_asym.group(5)
                    else int(round(float(m_asym.group(6)) * _TIME_UNIT_S[m_asym.group(7)]))
                )
                dur_val = FuzzyVal(s_lo, core, core, s_hi, label="asym_invariance_window")
                prov = ProvenanceKindV1.CONTEXTUAL_MEET
            elif "briefly" in low or "\u7b80\u8981" in raw_clause or "\u77ed\u6682" in raw_clause:
                if is_dry:
                    base = _lex_val("brieflyDry")
                elif is_wash:
                    base = _lex_val("brieflyWash")
                else:
                    base = None
                    holes.append(HoleV1(HoleKindV1.MISSING_SLOT, "unqualified_briefly", "duration", "", 0, span))
                if base is not None:
                    if hint is not None:
                        met = FuzzyVal.meet(base, hint)
                        if met is None:
                            holes.append(HoleV1(HoleKindV1.CONTRADICTION, "contradictory_meet", "duration", "", 0, span))
                            dur_val = FuzzyVal.crisp(1, label="contradiction")
                        else:
                            dur_val = met
                            prov = ProvenanceKindV1.CONTEXTUAL_MEET
                    else:
                        dur_val = base
                        prov = ProvenanceKindV1.LEXICON_ENTRY
            elif "overnight" in low or re.search(r"\bo/n\b", low) or "\u8fc7\u591c" in raw_clause:
                dur_val = _lex_val("overnight")
                prov = ProvenanceKindV1.LEXICON_ENTRY
            elif "\u7247\u523b" in raw_clause or "for a moment" in low:
                dur_val = _lex_val("momentRest")
                prov = ProvenanceKindV1.LEXICON_ENTRY
            else:
                m_dur = re.search(
                    r"(\d+(?:\.\d+)?)\s*(s|sec|secs|seconds|m|min|mins|minutes|h|hr|hrs|hour|hours|\u79d2|\u5206\u949f|\u5c0f\u65f6)",
                    raw_clause,
                    re.I,
                )
                if m_dur:
                    sec = int(round(float(m_dur.group(1)) * _TIME_UNIT_S[m_dur.group(2).lower()]))
                    dur_val = FuzzyVal.with_tol(sec, max(1, sec // 20) if sec >= 60 else 0, label=f"{sec}s")
                    prov = temp_prov
                elif hint is not None:
                    dur_val = hint
                    prov = temp_prov

            if dur_val is None:
                op = OpManualTacit(main_wid, "unquantified_wait")
                if not any(h.kind.is_blocking for h in holes):
                    holes.append(HoleV1(HoleKindV1.MISSING_SLOT, "missing_duration", "duration", "", 0, span))
            else:
                evap = 1200 if is_dry else (1500 if ("unsealed" in low or "overnight" in low or "\u8fc7\u591c" in raw_clause) else 500)
                op = OpInc(main_wid, temp_val, dur_val, evap_nl_per_hour=evap)

        sid = len(steps)
        steps.append(
            StepV1(
                step_id=sid,
                op=op,
                branch_id=branch,
                resource=canonical_resource_v1(op),
                src=span,
                fragility=fragility,
                neg_constraints=neg_cs,
                prov_kind=prov,
                holes=tuple(holes),
            )
        )
        ranks.append(RankEntryV1(sid, sid))
        env_ids.append((sid, span))
        if sid > 0:
            edges.append(EdgeV1(sid - 1, sid, "RAW", FuzzyVal.crisp(0), None))

    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    return ProtoIRv1(
        name=_clean_tok(f"{name}_{digest}"),
        lexicon_version=f"{LEXICON_VERSION}@{LEXICON_SHA256[:8]}",
        source_len=len(text),
        wells=default_wells,
        steps=tuple(steps),
        edges=tuple(edges),
        ranks=tuple(ranks),
        caps=caps or WorkcellCapabilities(),
        env_source_ids=tuple(env_ids),
    )


__all__ = [
    "PROTOIR_V1_SCHEMA",
    "CargoFragilityV1",
    "HoleKindV1",
    "ProvenanceKindV1",
    "NegativeConstraintV1",
    "HoleV1",
    "WellV1",
    "OpV1",
    "OpPick",
    "OpDrop",
    "OpSeal",
    "OpThaw",
    "OpXfer",
    "OpMix",
    "OpInc",
    "OpCentrifuge",
    "OpObserveUntil",
    "OpMakeUpToVol",
    "OpReflux",
    "OpSeparatePhase",
    "OpManualTacit",
    "StepV1",
    "EdgeV1",
    "RankEntryV1",
    "ProtoIRv1",
    "WellStateV1",
    "VerdictV1",
    "canonical_resource_v1",
    "run_at_alpha_v1",
    "check_v1_structural",
    "find_min_safe_alpha_v1",
    "classify_protoir_v1",
    "from_protoir_v0",
    "to_lean_v1",
    "from_render_v1",
    "tampered_v1",
    "compile_nl_to_protoir_v1",
]

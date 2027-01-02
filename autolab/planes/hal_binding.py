"""Deterministic binding of ``autolab.oplist/v1`` protocols to HAL commands and a deck.

Shared by the Governance Plane (to run the HAL dry-run and pre-hardware decoder
checks and to derive envelope bounds) and the Actuation Plane (to compile the
protocol it is about to run). Both planes call the same pure function, so the
command stream Governance verified is exactly the one Actuation dispatches.

The Proposal Plane must never import this module: it imports ``autolab.hardware``.

``autolab.oplist/v1`` is a JSON list of steps. Accepted steps and keys:

- ``{"op": "pick_up_tip"}``
- ``{"op": "drop_tip"}``
- ``{"op": "aspirate" | "dispense", "loc": <well>, "vol": <uL>}``
- ``{"op": "mix", "loc": <well>, "vol": <uL>, "reps": <int, optional, default 1>}``

Wells are ``plate:A1``..``plate:H12`` and ``res:1``..``res:12``. Anything else
(unknown op, unknown key, unknown well, non-numeric volume) is a compile error,
never a silent default.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

from autolab.hardware.hal import (
    HalCommand,
    HalOpcode,
    PipetteSpec,
    WellSpec,
    build_standard_96well_deck,
)
from autolab.rehearsal.core import RES_DEAD_VOL, RES_MAX, START

from .contracts import ExecutionBounds

_PLATE_ROWS = "ABCDEFGH"
_TIP_ROWS = "ABCDEFGH"
SUPPORTED_OPS = ("aspirate", "dispense", "drop_tip", "mix", "pick_up_tip")
_STEP_KEYS = {
    "pick_up_tip": (frozenset({"op"}), frozenset()),
    "drop_tip": (frozenset({"op"}), frozenset()),
    "aspirate": (frozenset({"op", "loc", "vol"}), frozenset()),
    "dispense": (frozenset({"op", "loc", "vol"}), frozenset()),
    "mix": (frozenset({"op", "loc", "vol"}), frozenset({"reps"})),
}
TRASH_WELL = "trash:A1"
MAX_TIPS = 96


class ProtocolCompileError(ValueError):
    """The protocol cannot be lowered to HAL commands without guessing."""

    def __init__(self, step: int, code: str, detail: str) -> None:
        super().__init__(f"step {step}: {code}: {detail}")
        self.step = step
        self.code = code
        self.detail = detail


def _reservoir_wells() -> list[WellSpec]:
    """Reservoir ``res:1``..``res:12`` mirroring the lab-rehearsal default deck contents."""
    wells: list[WellSpec] = []
    for col in range(1, 13):
        loc = f"res:{col}"
        init = START.get(loc)
        vol, tag = (float(init[0]), str(init[1])) if init is not None else (0.0, "")
        wells.append(
            WellSpec(
                well_id=loc,
                x_mm=20.0 + 9.0 * col,
                y_mm=300.0,
                bottom_z_mm=8.5,
                top_z_mm=40.0,
                clearance_mm=1.5,
                max_volume_ul=float(RES_MAX),
                initial_volume_ul=vol,
                dead_volume_ul=float(RES_DEAD_VOL) if vol > 0.0 else 0.0,
                reagent_tag=tag,
                labware_id="nest_12_reservoir_15ml_planes",
                well_name=f"A{col}",
            )
        )
    return wells


def build_planes_deck() -> tuple[WellSpec, ...]:
    """Standard 96-well deck plus ``res:N`` reservoirs (``res:1`` buffer, ``res:2`` sample)."""
    return tuple(build_standard_96well_deck(tip_count=MAX_TIPS)) + tuple(_reservoir_wells())


def default_pipette() -> PipetteSpec:
    return PipetteSpec()


def _valid_loc(loc: Any) -> bool:
    if type(loc) is not str:
        return False
    if loc.startswith("plate:") and len(loc) in (8, 9):
        row, col = loc[6], loc[7:]
        return row in _PLATE_ROWS and col.isdigit() and 1 <= int(col) <= 12 and str(int(col)) == col
    if loc.startswith("res:"):
        col = loc[4:]
        return col.isdigit() and 1 <= int(col) <= 12 and str(int(col)) == col
    return False


def _volume(step_no: int, value: Any) -> float:
    if type(value) not in (int, float) or not math.isfinite(float(value)) or value <= 0:
        raise ProtocolCompileError(step_no, "invalid_volume", f"vol={value!r}")
    return float(value)


def compile_oplist(protocol: Any) -> tuple[HalCommand, ...]:
    """Lower an ``autolab.oplist/v1`` protocol to a deterministic ``HalCommand`` tuple.

    The stream always starts with ``HOME``. Tips are taken from ``tiprack:A1`` onward
    in row-major order and dropped into ``trash:A1``. Target coordinates are left as
    NaN so the HAL gate resolves them from the calibrated deck.
    """
    if type(protocol) is not list or not protocol:
        raise ProtocolCompileError(0, "invalid_protocol_root", "protocol must be a non-empty JSON list")
    cmds: list[HalCommand] = [HalCommand(opcode=HalOpcode.HOME)]
    tips_used = 0
    for idx, step in enumerate(protocol, 1):
        if type(step) is not dict:
            raise ProtocolCompileError(idx, "invalid_step", "step must be an object")
        op = step.get("op")
        if op not in _STEP_KEYS:
            raise ProtocolCompileError(idx, "unknown_op", f"op={op!r}")
        required, optional = _STEP_KEYS[op]
        keys = set(step)
        if not required <= keys or not keys <= (required | optional):
            raise ProtocolCompileError(idx, "invalid_step_keys", f"{op} has keys {sorted(keys)}")
        if op == "pick_up_tip":
            if tips_used >= MAX_TIPS:
                raise ProtocolCompileError(idx, "tips_exhausted", f"more than {MAX_TIPS} tips")
            well = f"tiprack:{_TIP_ROWS[tips_used // 12]}{tips_used % 12 + 1}"
            tips_used += 1
            cmds.append(HalCommand(opcode=HalOpcode.PICK_UP_TIP, well_id=well))
            continue
        if op == "drop_tip":
            cmds.append(HalCommand(opcode=HalOpcode.DROP_TIP, well_id=TRASH_WELL))
            continue
        loc = step["loc"]
        if not _valid_loc(loc):
            raise ProtocolCompileError(idx, "unknown_location", f"loc={loc!r}")
        vol = _volume(idx, step["vol"])
        if op == "aspirate":
            cmds.append(HalCommand(opcode=HalOpcode.ASPIRATE, well_id=loc, volume_ul=vol))
        elif op == "dispense":
            cmds.append(HalCommand(opcode=HalOpcode.DISPENSE, well_id=loc, volume_ul=vol))
        else:
            reps = step.get("reps", 1)
            if type(reps) is not int or not 1 <= reps <= 100:
                raise ProtocolCompileError(idx, "invalid_mix_reps", f"reps={reps!r}")
            cmds.append(HalCommand(opcode=HalOpcode.MIX, well_id=loc, volume_ul=vol, repetitions=reps))
    return tuple(cmds)


_OPCODE_NAME = {
    HalOpcode.HOME: "home",
    HalOpcode.PICK_UP_TIP: "pick_up_tip",
    HalOpcode.DROP_TIP: "drop_tip",
    HalOpcode.ASPIRATE: "aspirate",
    HalOpcode.DISPENSE: "dispense",
    HalOpcode.MIX: "mix",
}


def command_op_name(cmd: HalCommand) -> str:
    return _OPCODE_NAME.get(HalOpcode(int(cmd.opcode)), f"opcode_{int(cmd.opcode)}")


def derive_bounds(commands: Sequence[HalCommand]) -> ExecutionBounds:
    """Tight capability bounds for exactly this command stream."""
    ops = sorted({command_op_name(c) for c in commands})
    liquid = [float(c.volume_ul) for c in commands if int(c.opcode) in (4, 5, 6)]
    total_asp = sum(float(c.volume_ul) for c in commands if int(c.opcode) == int(HalOpcode.ASPIRATE))
    return ExecutionBounds(
        max_commands=len(commands),
        allowed_ops=tuple(ops),
        max_total_aspirate_ul=float(total_asp),
        min_volume_ul=min(liquid) if liquid else 0.0,
        max_volume_ul=max(liquid) if liquid else 0.0,
    )


def bounds_violation(commands: Sequence[HalCommand], bounds: ExecutionBounds) -> str | None:
    """Return a reason if ``commands`` exceed ``bounds``, else ``None``."""
    if len(commands) > bounds.max_commands:
        return f"{len(commands)} commands > max_commands {bounds.max_commands}"
    allowed = set(bounds.allowed_ops)
    total_asp = 0.0
    for i, c in enumerate(commands):
        name = command_op_name(c)
        if name not in allowed:
            return f"command {i} op {name!r} not in allowed_ops"
        if int(c.opcode) in (4, 5, 6):
            v = float(c.volume_ul)
            if not (bounds.min_volume_ul - 1e-9 <= v <= bounds.max_volume_ul + 1e-9):
                return f"command {i} volume {v:g} uL outside [{bounds.min_volume_ul:g}, {bounds.max_volume_ul:g}]"
        if int(c.opcode) == int(HalOpcode.ASPIRATE):
            total_asp += float(c.volume_ul)
    if total_asp > bounds.max_total_aspirate_ul + 1e-9:
        return f"total aspirate {total_asp:g} uL > {bounds.max_total_aspirate_ul:g} uL"
    return None


__all__ = [
    "MAX_TIPS",
    "SUPPORTED_OPS",
    "TRASH_WELL",
    "ProtocolCompileError",
    "bounds_violation",
    "build_planes_deck",
    "command_op_name",
    "compile_oplist",
    "default_pipette",
    "derive_bounds",
]

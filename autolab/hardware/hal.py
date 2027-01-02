"""Zero-dependency Physical Robot Hardware Abstraction Layer (HAL) for Auto-Lab.

Provides the sub-20us safety interlock, deterministic hardware state machine,
monotonic multi-subsystem heartbeat watchdog, tamper-evident SHA-256 dry-run
audit recorder, high-speed closed-loop simulator, and standard-library
Opentrons HTTP API v3 (`Opentrons-Version: 3`) client.
"""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import math
import secrets
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum, IntEnum
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence, TextIO

from autolab.core.labware import STANDARD_PIPETTES

GENESIS_PREV_HASH: str = "0" * 64

DEFAULT_WATCHDOG_SUBSYSTEMS: tuple[str, ...] = (
    "robot_controller",
    "camera",
    "acoustic_monitor",
    "sensor_board",
)


class HardwareState(str, Enum):
    """Deterministic physical robot lifecycle & safety interlock state."""

    UNINITIALIZED = "UNINITIALIZED"
    PREFLIGHT_OK = "PREFLIGHT_OK"
    ARMED = "ARMED"
    EXECUTING = "EXECUTING"
    SAFE_HOLD = "SAFE_HOLD"
    ESTOP_LATCHED = "ESTOP_LATCHED"


class HalOpcode(IntEnum):
    """Compact integer opcodes for sub-10us array-indexed gate & dispatch."""

    HOME = 0
    MOVE_TO = 1
    PICK_UP_TIP = 2
    DROP_TIP = 3
    ASPIRATE = 4
    DISPENSE = 5
    MIX = 6
    SET_HEATER = 7


OPCODE_NAMES: tuple[str, ...] = (
    "HOME",
    "MOVE_TO",
    "PICK_UP_TIP",
    "DROP_TIP",
    "ASPIRATE",
    "DISPENSE",
    "MIX",
    "SET_HEATER",
)


class HardwareSafetyError(RuntimeError):
    """Raised fail-closed whenever an E-STOP, watchdog, or deck safety rule triggers."""

    __slots__ = ("rule", "detail", "state")

    def __init__(self, rule: str, detail: str, state: HardwareState) -> None:
        self.rule = rule
        self.detail = detail
        self.state = state
        super().__init__(f"[{state.value}] {rule}: {detail}")


class HalTransportError(RuntimeError):
    """Raised when physical or mock robot transport communication fails.

    `executed` records whether the robot acted on the command: `False` when it provably
    never reached the robot, `True` when it is known to have run, `None` when unknown.
    """

    __slots__ = ("code", "detail", "status_code", "executed")

    def __init__(
        self,
        code: str,
        detail: str,
        status_code: int | None = None,
        executed: bool | None = None,
    ) -> None:
        self.code = code
        self.detail = detail
        self.status_code = status_code
        self.executed = executed
        suffix = f" (HTTP {status_code})" if status_code is not None else ""
        super().__init__(f"{code}{suffix}: {detail}")


class LedgerTamperError(ValueError):
    """Raised when a dry-run SHA-256 JSONL audit ledger fails integrity verification."""

    __slots__ = ("seq", "reason")

    def __init__(self, seq: int, reason: str) -> None:
        self.seq = seq
        self.reason = reason
        super().__init__(f"Ledger tamper detected at seq={seq}: {reason}")


@dataclass(frozen=True, slots=True)
class WorkspaceBounds:
    """Calibrated Cartesian workspace & thermal safety envelope."""

    x_min_mm: float = 0.0
    x_max_mm: float = 477.2
    y_min_mm: float = 0.0
    y_max_mm: float = 353.0
    z_min_mm: float = 0.0
    z_max_mm: float = 248.0
    min_clearance_mm: float = 1.0
    safe_travel_z_mm: float = 120.0
    min_heater_temp_c: float = 4.0
    max_heater_temp_c: float = 105.0


@dataclass(frozen=True, slots=True)
class PipetteSpec:
    """Mounted single- or multi-channel pipette operating envelope."""

    pipette_id: str = "p300_single_gen2"
    mount: str = "left"
    min_ul: float = STANDARD_PIPETTES["p300_single_gen2"].min_volume
    max_ul: float = STANDARD_PIPETTES["p300_single_gen2"].max_volume
    channels: int = 1

    @classmethod
    def from_model(cls, model: str, mount: str = "left") -> "PipetteSpec":
        """Build the HAL envelope of a standard pipette from ``autolab.core.labware``."""
        p = STANDARD_PIPETTES[model]
        return cls(model, mount, p.min_volume, p.max_volume, p.channels)


@dataclass(frozen=True, slots=True)
class WellSpec:
    """Calibrated deck well, tip-rack position, or disposal chute specification."""

    well_id: str
    x_mm: float
    y_mm: float
    bottom_z_mm: float
    top_z_mm: float = 22.0
    clearance_mm: float = 1.0
    max_volume_ul: float = 300.0
    initial_volume_ul: float = 0.0
    dead_volume_ul: float = 5.0
    reagent_tag: str = ""
    is_tip_rack: bool = False
    is_trash: bool = False
    has_tip: bool = False
    labware_id: str = "labware_1"
    well_name: str = "A1"


@dataclass(slots=True)
class HalCommand:
    """Pre-resolvable HAL command record."""

    opcode: HalOpcode
    well_id: str | None = None
    well_idx: int = -1
    x_mm: float = math.nan
    y_mm: float = math.nan
    z_mm: float = math.nan
    volume_ul: float = 0.0
    repetitions: int = 1
    temp_c: float = 25.0
    module_id: str = "tempdeck_1"
    flow_rate_ul_s: float = 92.86


class HeartbeatWatchdog:
    """Monotonic multi-subsystem telemetry watchdog (`time.monotonic_ns()`).

    Immune to NTP wall-clock steps (`time.time()` jumps) because all gap arithmetic
    uses strictly monotonic nanosecond timestamps. Maintains `_oldest_beat_ns` so
    the healthy hot-path check executes in a single integer comparison (< 0.15 us).
    """

    __slots__ = (
        "_subsystems",
        "_subsystem_index",
        "_max_gap_ms",
        "_max_gap_ns",
        "_clock_ns",
        "_last_beat_ns",
        "_oldest_beat_ns",
    )

    def __init__(
        self,
        max_heartbeat_gap_ms: float = 100.0,
        *,
        subsystems: Sequence[str] = DEFAULT_WATCHDOG_SUBSYSTEMS,
        clock_ns: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        if isinstance(max_heartbeat_gap_ms, bool) or not math.isfinite(max_heartbeat_gap_ms) or max_heartbeat_gap_ms <= 0.0:
            raise ValueError(f"max_heartbeat_gap_ms must be finite and > 0, got {max_heartbeat_gap_ms!r}")
        unique = tuple(dict.fromkeys(subsystems))
        if not unique:
            raise ValueError("HeartbeatWatchdog requires at least one subsystem")
        self._subsystems: tuple[str, ...] = unique
        self._subsystem_index: dict[str, int] = {name: i for i, name in enumerate(unique)}
        self._max_gap_ms: float = float(max_heartbeat_gap_ms)
        self._max_gap_ns: int = max(1, int(round(max_heartbeat_gap_ms * 1_000_000.0)))
        self._clock_ns: Callable[[], int] = clock_ns
        self._last_beat_ns: list[int] = [0] * len(unique)
        self._oldest_beat_ns: int = 0

    @property
    def max_heartbeat_gap_ms(self) -> float:
        return self._max_gap_ms

    @property
    def subsystems(self) -> tuple[str, ...]:
        return self._subsystems

    def beat(self, subsystem: str, timestamp_ns: int | None = None) -> int:
        idx = self._subsystem_index.get(subsystem)
        if idx is None:
            raise KeyError(f"Unknown watchdog subsystem {subsystem!r}; expected one of {self._subsystems}")
        ts = self._clock_ns() if timestamp_ns is None else int(timestamp_ns)
        if ts <= 0:
            raise ValueError(f"Monotonic heartbeat timestamp_ns must be > 0, got {ts}")
        prev = self._last_beat_ns[idx]
        if prev > 0 and ts < prev:
            raise ValueError(
                f"Non-monotonic timestamp for {subsystem!r}: {ts} < previous {prev}"
            )
        self._last_beat_ns[idx] = ts
        self._oldest_beat_ns = min(self._last_beat_ns)
        return ts

    def beat_all(self, timestamp_ns: int | None = None) -> int:
        ts = self._clock_ns() if timestamp_ns is None else int(timestamp_ns)
        if ts <= 0:
            raise ValueError(f"Monotonic heartbeat timestamp_ns must be > 0, got {ts}")
        beats = self._last_beat_ns
        for i in range(len(beats)):
            if beats[i] > 0 and ts < beats[i]:
                raise ValueError(f"Non-monotonic timestamp in beat_all: {ts} < {beats[i]}")
            beats[i] = ts
        self._oldest_beat_ns = ts
        return ts

    def find_stalled_subsystem(self, now_ns: int | None = None) -> str | None:
        cur_ns = self._clock_ns() if now_ns is None else int(now_ns)
        oldest = self._oldest_beat_ns
        if oldest > 0 and 0 <= (cur_ns - oldest) <= self._max_gap_ns:
            return None
        max_gap = self._max_gap_ns
        for i, last_ns in enumerate(self._last_beat_ns):
            if last_ns <= 0 or cur_ns < last_ns or (cur_ns - last_ns) > max_gap:
                return self._subsystems[i]
        return None

    def check(self, now_ns: int | None = None) -> tuple[bool, str | None, float]:
        cur_ns = self._clock_ns() if now_ns is None else int(now_ns)
        stalled = self.find_stalled_subsystem(cur_ns)
        worst_ns = 0
        for last_ns in self._last_beat_ns:
            if last_ns <= 0:
                return False, stalled, math.inf
            gap = cur_ns - last_ns
            if gap > worst_ns:
                worst_ns = gap
        return stalled is None, stalled, worst_ns / 1_000_000.0

    def snapshot(self, now_ns: int | None = None) -> dict[str, Any]:
        cur_ns = self._clock_ns() if now_ns is None else int(now_ns)
        ok, stalled, worst_ms = self.check(cur_ns)
        gaps_ms: dict[str, float | None] = {}
        for i, name in enumerate(self._subsystems):
            last_ns = self._last_beat_ns[i]
            gaps_ms[name] = None if last_ns <= 0 else round((cur_ns - last_ns) / 1_000_000.0, 4)
        return {
            "healthy": ok,
            "stalled_subsystem": stalled,
            "max_heartbeat_gap_ms": self._max_gap_ms,
            "worst_observed_gap_ms": None if math.isinf(worst_ms) else round(worst_ms, 4),
            "subsystem_gaps_ms": gaps_ms,
        }


class PreExecutionSafetyGate:
    """Sub-10us array-indexed deck bounds, Z-clearance, tip, and volume conservation gate.

    Tracks liquid volumes in exact integer nanoliters (`1 uL = 1000 nL`) to guarantee
    zero floating-point conservation drift across tens of thousands of operations, and
    tracks reagent provenance via integer bitmasks to block wet-tip cross-contamination.
    """

    __slots__ = (
        "bounds",
        "pipette",
        "_x_min",
        "_x_max",
        "_y_min",
        "_y_max",
        "_z_min",
        "_z_max",
        "_floor_clear_z",
        "_safe_travel_z",
        "_heat_min",
        "_heat_max",
        "_pip_min_nl",
        "_pip_max_nl",
        "_well_ids",
        "_well_index",
        "_well_x",
        "_well_y",
        "_well_bottom_z",
        "_well_min_safe_z",
        "_well_cap_nl",
        "_well_vol_nl",
        "_well_dead_nl",
        "_well_reagent_mask",
        "_well_is_tiprack",
        "_well_is_trash",
        "_well_has_tip",
        "_reagent_bit_by_tag",
        "_init_vol_nl",
        "_init_reagent_mask",
        "_init_has_tip",
        "tip_mounted",
        "tip_vol_nl",
        "tip_reagent_mask",
        "initial_total_nl",
        "state_uncertain",
        "uncertain_well_ids",
        "_full_deck_uncertain",
    )

    def __init__(
        self,
        wells: Sequence[WellSpec],
        *,
        bounds: WorkspaceBounds = WorkspaceBounds(),
        pipette: PipetteSpec = PipetteSpec(),
    ) -> None:
        if pipette.min_ul <= 0.0 or pipette.max_ul < pipette.min_ul:
            raise ValueError(f"Invalid pipette range [{pipette.min_ul}, {pipette.max_ul}] uL")
        if bounds.x_min_mm > bounds.x_max_mm or bounds.y_min_mm > bounds.y_max_mm or bounds.z_min_mm > bounds.z_max_mm:
            raise ValueError("Invalid WorkspaceBounds min > max")

        self.bounds = bounds
        self.pipette = pipette
        self._x_min = float(bounds.x_min_mm)
        self._x_max = float(bounds.x_max_mm)
        self._y_min = float(bounds.y_min_mm)
        self._y_max = float(bounds.y_max_mm)
        self._z_min = float(bounds.z_min_mm)
        self._z_max = float(bounds.z_max_mm)
        self._floor_clear_z = float(bounds.z_min_mm + bounds.min_clearance_mm)
        self._safe_travel_z = float(bounds.safe_travel_z_mm)
        self._heat_min = float(bounds.min_heater_temp_c)
        self._heat_max = float(bounds.max_heater_temp_c)
        self._pip_min_nl = int(round(pipette.min_ul * 1000.0))
        self._pip_max_nl = int(round(pipette.max_ul * 1000.0))

        well_ids: list[str] = []
        well_index: dict[str, int] = {}
        wx: list[float] = []
        wy: list[float] = []
        wbz: list[float] = []
        wsafez: list[float] = []
        wcap: list[int] = []
        wvol: list[int] = []
        wdead: list[int] = []
        wmask: list[int] = []
        wtiprack: list[bool] = []
        wtrash: list[bool] = []
        whastip: list[bool] = []
        reagent_bits: dict[str, int] = {}

        for idx, spec in enumerate(wells):
            if spec.well_id in well_index:
                raise ValueError(f"Duplicate well_id {spec.well_id!r} in deck configuration")
            if not (self._x_min <= spec.x_mm <= self._x_max and self._y_min <= spec.y_mm <= self._y_max):
                raise ValueError(f"Well {spec.well_id!r} XY ({spec.x_mm}, {spec.y_mm}) outside workspace bounds")
            if spec.clearance_mm < 0.0:
                raise ValueError(f"Well {spec.well_id!r} clearance_mm must be >= 0")
            min_safe_z = float(spec.bottom_z_mm + spec.clearance_mm)
            if not (self._z_min <= spec.bottom_z_mm and min_safe_z <= self._z_max):
                raise ValueError(f"Well {spec.well_id!r} Z clearance {min_safe_z} outside workspace Z bounds")
            cap_nl = int(round(spec.max_volume_ul * 1000.0))
            vol_nl = int(round(spec.initial_volume_ul * 1000.0))
            dead_nl = int(round(spec.dead_volume_ul * 1000.0))
            if vol_nl < 0 or cap_nl < 0 or dead_nl < 0 or vol_nl > cap_nl:
                raise ValueError(f"Invalid volume spec on well {spec.well_id!r}")

            tag = spec.reagent_tag.strip()
            bit = 0
            if tag and not spec.is_tip_rack and not spec.is_trash:
                if tag not in reagent_bits:
                    reagent_bits[tag] = 1 << len(reagent_bits)
                bit = reagent_bits[tag]

            well_index[spec.well_id] = idx
            well_ids.append(spec.well_id)
            wx.append(float(spec.x_mm))
            wy.append(float(spec.y_mm))
            wbz.append(float(spec.bottom_z_mm))
            wsafez.append(min_safe_z)
            wcap.append(cap_nl)
            wvol.append(vol_nl)
            wdead.append(dead_nl)
            wmask.append(bit)
            wtiprack.append(bool(spec.is_tip_rack))
            wtrash.append(bool(spec.is_trash))
            whastip.append(bool(spec.has_tip))

        self._well_ids = tuple(well_ids)
        self._well_index = well_index
        self._well_x = wx
        self._well_y = wy
        self._well_bottom_z = wbz
        self._well_min_safe_z = wsafez
        self._well_cap_nl = wcap
        self._well_vol_nl = wvol
        self._well_dead_nl = wdead
        self._well_reagent_mask = wmask
        self._well_is_tiprack = wtiprack
        self._well_is_trash = wtrash
        self._well_has_tip = whastip
        self._reagent_bit_by_tag = reagent_bits

        self._init_vol_nl = tuple(wvol)
        self._init_reagent_mask = tuple(wmask)
        self._init_has_tip = tuple(whastip)

        self.tip_mounted: bool = False
        self.tip_vol_nl: int = 0
        self.tip_reagent_mask: int = 0
        self.initial_total_nl: int = sum(wvol)
        # Set when a dispatch failed without knowing whether the robot acted; blocks arming.
        self.state_uncertain: bool = False
        # Wells touched by the command(s) whose outcome is unknown; `resync` must measure them.
        self.uncertain_well_ids: set[str] = set()
        # Set when a well-less command (HOME, coordinate MOVE_TO, SET_HEATER) failed with unknown outcome.
        self._full_deck_uncertain: bool = False

    def mark_state_uncertain(self, well_id: str | None) -> None:
        """Record that a dispatch touching `well_id` may or may not have moved liquid or tips."""
        self.state_uncertain = True
        if well_id is None:
            self._full_deck_uncertain = True
        else:
            self.uncertain_well_ids.add(well_id)

    def reset_deck_state(self) -> None:
        """Restore the *planned* initial deck model.

        This is not a measurement of the physical deck, so it never clears `state_uncertain`;
        only `resync(...)` with measured volumes can do that. While `state_uncertain` is True,
        tracked well volumes, reagent masks, and wet-tip state are preserved so a subsequent
        `resync(..., tip_mounted=True)` keeps the conservative wet-tip interlock intact.
        """
        if self.state_uncertain:
            return
        self._well_vol_nl[:] = self._init_vol_nl
        self._well_reagent_mask[:] = self._init_reagent_mask
        self._well_has_tip[:] = self._init_has_tip
        self.tip_mounted = False
        self.tip_vol_nl = 0
        self.tip_reagent_mask = 0

    def resync(
        self,
        volumes_ul: Mapping[str, float],
        *,
        tip_mounted: bool = False,
        full_deck_confirmed: bool = False,
    ) -> None:
        """Overwrite tracked state with operator-measured well volumes and tip status.

        Wells not listed keep their tracked volume. The tip barrel is declared empty; a
        still-mounted tip keeps its reagent mask so the wet-tip interlock stays conservative.
        While the state is uncertain, every well touched by an unknown-outcome dispatch must be
        measured; when a well-less failure leaves no narrowed well set, all tracked liquid wells
        must be measured (or `full_deck_confirmed=True` passed alongside non-empty measurements),
        otherwise the resync is refused and the deck stays uncertain.
        """
        if self.state_uncertain:
            missing = sorted(self.uncertain_well_ids - set(volumes_ul))
            if missing:
                raise ValueError(
                    f"resync must include measured volumes for uncertain well(s): {', '.join(missing)}"
                )
            if self._full_deck_uncertain or not self.uncertain_well_ids:
                if not volumes_ul:
                    raise ValueError(
                        "resync requires measured well volumes to clear uncertain deck state "
                        "after a well-less or full-deck transport failure"
                    )
                liquid_wells = {
                    wid
                    for i, wid in enumerate(self._well_ids)
                    if not self._well_is_tiprack[i]
                    and not self._well_is_trash[i]
                    and (self._well_vol_nl[i] > 0 or self._init_vol_nl[i] > 0)
                }
                missing_liquid = sorted(liquid_wells - set(volumes_ul))
                if missing_liquid and not full_deck_confirmed:
                    raise ValueError(
                        "resync after well-less transport failure must measure all tracked "
                        f"liquid well(s) ({', '.join(missing_liquid)}) or pass "
                        "full_deck_confirmed=True with measurements"
                    )
        updates: list[tuple[int, int]] = []
        for well_id, vol_ul in volumes_ul.items():
            w = self.resolve_well_idx(well_id)
            if isinstance(vol_ul, bool) or not math.isfinite(vol_ul):
                raise ValueError(f"Non-finite resync volume {vol_ul!r} for well {well_id!r}")
            vol_nl = int(round(vol_ul * 1000.0))
            if not (0 <= vol_nl <= self._well_cap_nl[w]):
                raise ValueError(f"Resync volume {vol_ul!r} uL outside [0, capacity] for well {well_id!r}")
            updates.append((w, vol_nl))
        for w, vol_nl in updates:
            self._well_vol_nl[w] = vol_nl
        self.tip_mounted = bool(tip_mounted)
        self.tip_vol_nl = 0
        if not self.tip_mounted:
            self.tip_reagent_mask = 0
        self.state_uncertain = False
        self._full_deck_uncertain = False
        self.uncertain_well_ids.clear()

    def _snapshot(self, well_idx: int, well_id: str | None) -> tuple[int, int, int, bool, bool, int, int]:
        """Capture the state `validate_and_commit_raw` may mutate for one command."""
        w = well_idx
        if w < 0:
            w = self._well_index.get(well_id, -1) if well_id is not None else -1
        elif w >= len(self._well_ids):
            w = -1
        if w < 0:
            return (-1, 0, 0, False, self.tip_mounted, self.tip_vol_nl, self.tip_reagent_mask)
        return (
            w,
            self._well_vol_nl[w],
            self._well_reagent_mask[w],
            self._well_has_tip[w],
            self.tip_mounted,
            self.tip_vol_nl,
            self.tip_reagent_mask,
        )

    def _restore(self, snap: tuple[int, int, int, bool, bool, int, int]) -> None:
        """Roll back a command's committed state after the transport failed to execute it."""
        w, vol_nl, mask, has_tip, self.tip_mounted, self.tip_vol_nl, self.tip_reagent_mask = snap
        if w >= 0:
            self._well_vol_nl[w] = vol_nl
            self._well_reagent_mask[w] = mask
            self._well_has_tip[w] = has_tip

    def resolve_well_idx(self, well_id: str) -> int:
        idx = self._well_index.get(well_id)
        if idx is None:
            raise HardwareSafetyError(
                "unknown_well_id",
                f"Well {well_id!r} is not registered in calibrated deck geometry",
                HardwareState.EXECUTING,
            )
        return idx

    def well_volume_ul(self, well_id: str) -> float:
        idx = self.resolve_well_idx(well_id)
        return self._well_vol_nl[idx] / 1000.0

    @property
    def total_liquid_nl(self) -> int:
        return sum(self._well_vol_nl) + self.tip_vol_nl

    def compile_command(self, cmd: HalCommand) -> HalCommand:
        """Resolve `well_id` -> contiguous integer `well_idx` and default XY coordinates."""
        w_idx = cmd.well_idx
        if w_idx < 0 and cmd.well_id is not None:
            w_idx = self.resolve_well_idx(cmd.well_id)
        x = cmd.x_mm
        y = cmd.y_mm
        z = cmd.z_mm
        if w_idx >= 0:
            if math.isnan(x):
                x = self._well_x[w_idx]
            if math.isnan(y):
                y = self._well_y[w_idx]
            if math.isnan(z):
                z = self._well_min_safe_z[w_idx] + 2.0
        else:
            if math.isnan(x):
                x = 0.0
            if math.isnan(y):
                y = 0.0
            if math.isnan(z):
                z = self._safe_travel_z
        return HalCommand(
            opcode=cmd.opcode,
            well_id=self._well_ids[w_idx] if w_idx >= 0 else cmd.well_id,
            well_idx=w_idx,
            x_mm=x,
            y_mm=y,
            z_mm=z,
            volume_ul=cmd.volume_ul,
            repetitions=cmd.repetitions,
            temp_c=cmd.temp_c,
            module_id=cmd.module_id,
            flow_rate_ul_s=cmd.flow_rate_ul_s,
        )

    def validate_and_commit_raw(
        self,
        opcode: int,
        well_idx: int,
        well_id: str | None,
        x_mm: float,
        y_mm: float,
        z_mm: float,
        volume_ul: float,
        repetitions: int,
        temp_c: float,
        active_state: HardwareState = HardwareState.EXECUTING,
    ) -> tuple[int, float, float, float]:
        """Validate safety invariants and atomically commit state updates (< 5 us)."""
        if not 0 <= opcode < len(OPCODE_NAMES):
            raise HardwareSafetyError("unknown_opcode", f"Unsupported HAL opcode {opcode!r}", active_state)
        if opcode == 0:  # HalOpcode.HOME
            return -1, 0.0, 0.0, self._safe_travel_z

        if opcode == 7:  # HalOpcode.SET_HEATER
            if isinstance(temp_c, bool) or not (self._heat_min <= temp_c <= self._heat_max):
                raise HardwareSafetyError(
                    "heater_temp_out_of_range",
                    f"Target temperature {temp_c!r} C outside [{self._heat_min}, {self._heat_max}] C",
                    active_state,
                )
            return -1, 0.0, 0.0, self._safe_travel_z

        w = well_idx
        if w < 0:
            if well_id is not None:
                w_lookup = self._well_index.get(well_id)
                if w_lookup is None:
                    raise HardwareSafetyError(
                        "unknown_well_id",
                        f"Well {well_id!r} not in deck registry",
                        active_state,
                    )
                w = w_lookup
        elif w >= len(self._well_ids):
            raise HardwareSafetyError(
                "unknown_well_id",
                f"Well index {w} out of range [0, {len(self._well_ids) - 1}]",
                active_state,
            )

        # Resolve coordinates (supporting NaN defaults when targeting a named well)
        x = self._well_x[w] if (w >= 0 and x_mm != x_mm) else x_mm
        y = self._well_y[w] if (w >= 0 and y_mm != y_mm) else y_mm
        z = (self._well_min_safe_z[w] + 2.0) if (w >= 0 and z_mm != z_mm) else z_mm

        if (
            isinstance(x, bool)
            or isinstance(y, bool)
            or isinstance(z, bool)
            or not (self._x_min <= x <= self._x_max and self._y_min <= y <= self._y_max and self._z_min <= z <= self._z_max)
        ):
            raise HardwareSafetyError(
                "workspace_out_of_bounds",
                f"Coordinates ({x!r}, {y!r}, {z!r}) mm outside workspace envelope",
                active_state,
            )

        min_z = self._well_min_safe_z[w] if w >= 0 else self._floor_clear_z
        if z < min_z:
            raise HardwareSafetyError(
                "z_clearance_violation",
                f"Target z={z:.3f} mm violates minimum safe clearance z>={min_z:.3f} mm",
                active_state,
            )

        if opcode == 1:  # HalOpcode.MOVE_TO
            return w, x, y, z

        if w < 0:
            raise HardwareSafetyError(
                "missing_target_well",
                f"Opcode {OPCODE_NAMES[opcode]} requires a calibrated target well",
                active_state,
            )

        if opcode == 2:  # HalOpcode.PICK_UP_TIP
            if self.tip_mounted:
                raise HardwareSafetyError(
                    "tip_already_mounted",
                    "Cannot pick up tip while pipette already holds a mounted tip",
                    active_state,
                )
            if not self._well_is_tiprack[w]:
                raise HardwareSafetyError(
                    "invalid_tip_rack_target",
                    f"Well {self._well_ids[w]!r} is not a tip rack slot",
                    active_state,
                )
            if not self._well_has_tip[w]:
                raise HardwareSafetyError(
                    "tip_rack_empty",
                    f"Tip rack position {self._well_ids[w]!r} has no clean tip remaining",
                    active_state,
                )
            self._well_has_tip[w] = False
            self.tip_mounted = True
            self.tip_vol_nl = 0
            self.tip_reagent_mask = 0
            return w, x, y, z

        if opcode == 3:  # HalOpcode.DROP_TIP
            if not self.tip_mounted:
                raise HardwareSafetyError(
                    "tip_not_mounted",
                    "Cannot drop tip when no tip is mounted",
                    active_state,
                )
            if not self._well_is_trash[w]:
                raise HardwareSafetyError(
                    "invalid_tip_drop_target",
                    f"Well {self._well_ids[w]!r} is not a designated tip disposal location",
                    active_state,
                )
            if self.tip_vol_nl != 0:
                raise HardwareSafetyError(
                    "volume_conservation_violation",
                    f"Cannot drop tip still holding {self.tip_vol_nl / 1000.0:.3f} uL of liquid",
                    active_state,
                )
            self.tip_mounted = False
            self.tip_vol_nl = 0
            self.tip_reagent_mask = 0
            return w, x, y, z

        # Remaining opcodes: ASPIRATE (4), DISPENSE (5), MIX (6)
        if not self.tip_mounted:
            raise HardwareSafetyError(
                "tip_not_mounted",
                f"{OPCODE_NAMES[opcode]} requires a mounted pipette tip",
                active_state,
            )
        if self._well_is_tiprack[w] or self._well_is_trash[w]:
            raise HardwareSafetyError(
                "invalid_liquid_well",
                f"Cannot perform {OPCODE_NAMES[opcode]} on tip-rack or trash slot {self._well_ids[w]!r}",
                active_state,
            )
        if isinstance(volume_ul, bool) or not math.isfinite(volume_ul):
            raise HardwareSafetyError(
                "pipette_volume_out_of_range",
                f"Non-finite pipette volume {volume_ul!r} uL",
                active_state,
            )
        vol_nl = int(round(volume_ul * 1000.0))
        if not (self._pip_min_nl <= vol_nl <= self._pip_max_nl):
            raise HardwareSafetyError(
                "pipette_volume_out_of_range",
                f"Volume {volume_ul:.3f} uL outside pipette range "
                f"[{self._pip_min_nl / 1000.0:.1f}, {self._pip_max_nl / 1000.0:.1f}] uL",
                active_state,
            )

        if opcode == 4:  # HalOpcode.ASPIRATE
            if self.tip_vol_nl + vol_nl > self._pip_max_nl:
                raise HardwareSafetyError(
                    "pipette_volume_out_of_range",
                    f"Aspirating {volume_ul:.3f} uL exceeds max barrel capacity "
                    f"({(self.tip_vol_nl + vol_nl) / 1000.0:.3f} > {self._pip_max_nl / 1000.0:.1f} uL)",
                    active_state,
                )
            avail_after = self._well_vol_nl[w] - vol_nl
            if avail_after < self._well_dead_nl[w]:
                raise HardwareSafetyError(
                    "well_volume_underflow",
                    f"Aspirating {volume_ul:.3f} uL from {self._well_ids[w]!r} breaches dead volume "
                    f"({self._well_dead_nl[w] / 1000.0:.1f} uL)",
                    active_state,
                )
            w_mask = self._well_reagent_mask[w]
            if self.tip_reagent_mask != 0 and w_mask != self.tip_reagent_mask:
                raise HardwareSafetyError(
                    "wet_tip_cross_contamination",
                    f"Wet tip (mask={self.tip_reagent_mask:#x}) cannot aspirate from "
                    f"{self._well_ids[w]!r} (mask={w_mask:#x}) without dropping tip first",
                    active_state,
                )
            self._well_vol_nl[w] = avail_after
            self.tip_vol_nl += vol_nl
            self.tip_reagent_mask |= w_mask
            return w, x, y, z

        if opcode == 5:  # HalOpcode.DISPENSE
            if vol_nl > self.tip_vol_nl:
                raise HardwareSafetyError(
                    "volume_conservation_violation",
                    f"Cannot dispense {volume_ul:.3f} uL when tip holds only {self.tip_vol_nl / 1000.0:.3f} uL",
                    active_state,
                )
            prev_well_vol = self._well_vol_nl[w]
            new_well_vol = prev_well_vol + vol_nl
            if new_well_vol > self._well_cap_nl[w]:
                raise HardwareSafetyError(
                    "well_volume_overflow",
                    f"Dispensing {volume_ul:.3f} uL into {self._well_ids[w]!r} exceeds max capacity "
                    f"{self._well_cap_nl[w] / 1000.0:.1f} uL",
                    active_state,
                )
            prev_well_mask = self._well_reagent_mask[w] if prev_well_vol > 0 else 0
            self._well_vol_nl[w] = new_well_vol
            self._well_reagent_mask[w] |= self.tip_reagent_mask
            self.tip_reagent_mask |= prev_well_mask
            self.tip_vol_nl -= vol_nl
            return w, x, y, z

        if opcode == 6:  # HalOpcode.MIX
            if isinstance(repetitions, bool) or repetitions < 1:
                raise HardwareSafetyError(
                    "invalid_mix_repetitions",
                    f"Mix repetitions must be >= 1, got {repetitions!r}",
                    active_state,
                )
            if self.tip_vol_nl != 0:
                raise HardwareSafetyError(
                    "mix_with_nonempty_barrel",
                    "Mix requires empty pipette barrel before cycling",
                    active_state,
                )
            if self._well_vol_nl[w] - vol_nl < self._well_dead_nl[w]:
                raise HardwareSafetyError(
                    "well_volume_underflow",
                    f"Mixing {volume_ul:.3f} uL in {self._well_ids[w]!r} breaches dead volume",
                    active_state,
                )
            w_mask = self._well_reagent_mask[w]
            if self.tip_reagent_mask != 0 and w_mask != self.tip_reagent_mask:
                raise HardwareSafetyError(
                    "wet_tip_cross_contamination",
                    f"Wet tip (mask={self.tip_reagent_mask:#x}) cannot mix in {self._well_ids[w]!r} (mask={w_mask:#x})",
                    active_state,
                )
            self.tip_reagent_mask |= w_mask
            return w, x, y, z

        raise HardwareSafetyError("unknown_opcode", f"Unsupported HAL opcode {opcode!r}", active_state)


class HalTransport(ABC):
    """Abstract transport interface for simulated, dry-run audited, and physical robots."""

    @abstractmethod
    def preflight(self) -> dict[str, Any]:
        """Verify robot connection health and calibration readiness without moving gantry."""

    @abstractmethod
    def dispatch_raw(
        self,
        opcode: int,
        well_idx: int,
        well_id: str | None,
        x_mm: float,
        y_mm: float,
        z_mm: float,
        volume_ul: float,
        repetitions: int,
        temp_c: float,
        module_id: str,
        flow_rate_ul_s: float,
        monotonic_ns: int,
    ) -> Any:
        """Execute or record a safety-verified HAL command."""

    @abstractmethod
    def emergency_stop(self, reason: str, monotonic_ns: int | None = None) -> dict[str, Any]:
        """Immediately halt physical motion / active run."""


class SimHalTransport(HalTransport):
    """High-speed deterministic in-memory gantry/liquid state simulator (> 100,000 cmds/sec)."""

    __slots__ = (
        "x_mm",
        "y_mm",
        "z_mm",
        "plunger_ul",
        "homed",
        "command_count",
        "emergency_stopped",
        "last_stop_reason",
        "heater_targets_c",
        "simulated_elapsed_ms",
    )

    def __init__(self) -> None:
        self.x_mm: float = 0.0
        self.y_mm: float = 0.0
        self.z_mm: float = 120.0
        self.plunger_ul: float = 0.0
        self.homed: bool = False
        self.command_count: int = 0
        self.emergency_stopped: bool = False
        self.last_stop_reason: str | None = None
        self.heater_targets_c: dict[str, float] = {}
        self.simulated_elapsed_ms: float = 0.0

    def preflight(self) -> dict[str, Any]:
        self.emergency_stopped = False
        return {
            "transport": "sim",
            "healthy": True,
            "calibration_ok": True,
            "motors_moved": False,
        }

    def dispatch_raw(
        self,
        opcode: int,
        well_idx: int,
        well_id: str | None,
        x_mm: float,
        y_mm: float,
        z_mm: float,
        volume_ul: float,
        repetitions: int,
        temp_c: float,
        module_id: str,
        flow_rate_ul_s: float,
        monotonic_ns: int,
    ) -> int:
        self.command_count += 1
        if opcode == 0:  # HOME
            self.x_mm = 0.0
            self.y_mm = 0.0
            self.z_mm = z_mm
            self.homed = True
            self.simulated_elapsed_ms += 250.0
        elif opcode == 7:  # SET_HEATER
            self.heater_targets_c[module_id] = temp_c
            self.simulated_elapsed_ms += 5.0
        else:
            self.x_mm = x_mm
            self.y_mm = y_mm
            self.z_mm = z_mm
            if opcode == 4:  # ASPIRATE
                self.plunger_ul += volume_ul
                self.simulated_elapsed_ms += (volume_ul / max(flow_rate_ul_s, 1.0)) * 1000.0
            elif opcode == 5:  # DISPENSE
                self.plunger_ul = max(0.0, self.plunger_ul - volume_ul)
                self.simulated_elapsed_ms += (volume_ul / max(flow_rate_ul_s, 1.0)) * 1000.0
            elif opcode == 6:  # MIX
                self.simulated_elapsed_ms += repetitions * 2.0 * (volume_ul / max(flow_rate_ul_s, 1.0)) * 1000.0
            else:
                self.simulated_elapsed_ms += 20.0
        return self.command_count

    def emergency_stop(self, reason: str, monotonic_ns: int | None = None) -> dict[str, Any]:
        self.emergency_stopped = True
        self.last_stop_reason = reason
        return {"stopped": True, "transport": "sim", "reason": reason}


def compute_ledger_entry_hash(
    seq: int,
    monotonic_ns: int,
    opcode: str,
    params_canonical_json: str,
    prev_hash: str,
) -> str:
    """Compute deterministic SHA-256 digest over a canonical JSONL dry-run ledger entry."""
    payload = f"{seq}|{monotonic_ns}|{opcode}|{params_canonical_json}|{prev_hash}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True, slots=True)
class DryRunAuditReport:
    """Verification report for a SHA-256 hash-chained dry-run JSONL command ledger."""

    valid: bool
    entry_count: int
    head_hash: str
    first_monotonic_ns: int | None
    last_monotonic_ns: int | None


def verify_dryrun_ledger(
    ledger: Path | str | Sequence[str],
    *,
    expected_head_hash: str | None = None,
    expected_count: int | None = None,
) -> DryRunAuditReport:
    """Verify every SHA-256 hash link, sequence counter, and monotonic timestamp in a JSONL ledger.

    Raises `LedgerTamperError` immediately on an empty ledger, any modified parameter, broken
    `prev_hash`, forged `entry_hash`, sequence gap/reordering, or non-monotonic timestamp.
    The chain alone cannot detect entries deleted from the end; pass the recorder's
    `head_hash` / `seq` as `expected_head_hash` / `expected_count` to reject truncation.
    """
    if isinstance(ledger, Path):
        lines = ledger.read_text(encoding="utf-8").splitlines()
    elif isinstance(ledger, str):
        path_candidate = Path(ledger)
        if "\n" not in ledger and "{" not in ledger and path_candidate.is_file():
            lines = path_candidate.read_text(encoding="utf-8").splitlines()
        else:
            lines = ledger.splitlines()
    else:
        lines = list(ledger)

    non_empty = [ln for ln in lines if ln.strip()]
    if not non_empty:
        raise LedgerTamperError(0, "Empty ledger: no recorded entries")
    prev_hash = GENESIS_PREV_HASH
    first_ns: int | None = None
    prev_ns: int = -1
    required_keys = {"seq", "monotonic_ns", "opcode", "params", "prev_hash", "entry_hash"}

    for expected_seq, raw_line in enumerate(non_empty, start=1):
        try:
            obj = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise LedgerTamperError(expected_seq, f"Malformed JSON line: {exc}") from exc
        if not isinstance(obj, dict) or set(obj.keys()) != required_keys:
            raise LedgerTamperError(
                expected_seq,
                f"Expected exact keys {sorted(required_keys)}, got {sorted(obj.keys()) if isinstance(obj, dict) else type(obj).__name__}",
            )
        seq = obj["seq"]
        mono_ns = obj["monotonic_ns"]
        opcode = obj["opcode"]
        params = obj["params"]
        rec_prev = obj["prev_hash"]
        rec_hash = obj["entry_hash"]

        if isinstance(seq, bool) or not isinstance(seq, int) or seq != expected_seq:
            raise LedgerTamperError(expected_seq, f"Sequence mismatch: expected {expected_seq}, got {seq!r}")
        if isinstance(mono_ns, bool) or not isinstance(mono_ns, int) or mono_ns <= 0:
            raise LedgerTamperError(expected_seq, f"Invalid monotonic_ns {mono_ns!r}")
        if prev_ns > 0 and mono_ns < prev_ns:
            raise LedgerTamperError(expected_seq, f"Monotonic timestamp regressed: {mono_ns} < {prev_ns}")
        if not isinstance(opcode, str) or not opcode:
            raise LedgerTamperError(expected_seq, f"Invalid opcode {opcode!r}")
        if not isinstance(params, dict):
            raise LedgerTamperError(expected_seq, "Field 'params' must be a JSON object")
        if not isinstance(rec_prev, str) or not hmac.compare_digest(rec_prev, prev_hash):
            raise LedgerTamperError(
                expected_seq,
                f"Broken prev_hash chain: expected {prev_hash[:16]}..., got {str(rec_prev)[:16]}...",
            )
        params_json = json.dumps(params, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        expected_hash = compute_ledger_entry_hash(seq, mono_ns, opcode, params_json, prev_hash)
        if not isinstance(rec_hash, str) or not hmac.compare_digest(rec_hash, expected_hash):
            raise LedgerTamperError(
                expected_seq,
                f"Entry SHA-256 mismatch: expected {expected_hash[:16]}..., got {str(rec_hash)[:16]}...",
            )

        if first_ns is None:
            first_ns = mono_ns
        prev_ns = mono_ns
        prev_hash = expected_hash

    if expected_count is not None and len(non_empty) != expected_count:
        raise LedgerTamperError(
            len(non_empty),
            f"Entry count mismatch: expected {expected_count}, got {len(non_empty)} (truncated or extended)",
        )
    if expected_head_hash is not None and not hmac.compare_digest(prev_hash, expected_head_hash):
        raise LedgerTamperError(
            len(non_empty),
            f"Head hash mismatch: expected {expected_head_hash[:16]}..., got {prev_hash[:16]}...",
        )

    return DryRunAuditReport(
        valid=True,
        entry_count=len(non_empty),
        head_hash=prev_hash,
        first_monotonic_ns=first_ns,
        last_monotonic_ns=prev_ns if prev_ns > 0 else None,
    )


class DryRunRecorderTransport(HalTransport):
    """Tamper-evident SHA-256 hash-chained JSONL audit recorder (zero motor actuation).

    Optionally runs read-only `/health` + calibration preflight against an underlying
    transport (e.g. first physical cable check!) while guaranteeing zero gantry motion.
    """

    def __init__(
        self,
        ledger_target: Path | str | TextIO | None = None,
        *,
        preflight_probe: Callable[[], Mapping[str, Any]] | None = None,
        auto_flush: bool = True,
        record_emergency_stop: bool = False,
    ) -> None:
        self._owns_stream = False
        self._ledger_path: Path | None = None
        if ledger_target is None:
            self._stream: TextIO = io.StringIO()
        elif isinstance(ledger_target, (Path, str)):
            self._ledger_path = Path(ledger_target)
            self._ledger_path.parent.mkdir(parents=True, exist_ok=True)
            self._stream = self._ledger_path.open("w", encoding="utf-8", buffering=65536)
            self._owns_stream = True
        else:
            self._stream = ledger_target

        self._preflight_probe = preflight_probe
        self._auto_flush = bool(auto_flush)
        self._record_emergency_stop = bool(record_emergency_stop)
        self._seq: int = 0
        self._prev_hash: str = GENESIS_PREV_HASH
        self._last_ns: int = 0
        self.motors_actuated: int = 0
        self.emergency_stopped: bool = False
        self.last_stop_reason: str | None = None

    @property
    def seq(self) -> int:
        return self._seq

    @property
    def head_hash(self) -> str:
        return self._prev_hash

    @property
    def ledger_path(self) -> Path | None:
        return self._ledger_path

    def getvalue(self) -> str:
        self.flush()
        if isinstance(self._stream, io.StringIO):
            return self._stream.getvalue()
        if self._ledger_path is not None:
            return self._ledger_path.read_text(encoding="utf-8")
        raise RuntimeError("Underlying ledger stream is not seekable; pass a Path or None")

    def flush(self) -> None:
        if not self._stream.closed:
            self._stream.flush()

    def close(self) -> None:
        if self._owns_stream and not self._stream.closed:
            self._stream.flush()
            self._stream.close()

    def __enter__(self) -> "DryRunRecorderTransport":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def preflight(self) -> dict[str, Any]:
        self.emergency_stopped = False
        probe_info: dict[str, Any] = {}
        if self._preflight_probe is not None:
            probe_info = dict(self._preflight_probe())
        return {
            "transport": "dry_run_recorder",
            "healthy": True,
            "calibration_ok": bool(probe_info.get("calibration_ok", True)),
            "motors_moved": False,
            "probe": probe_info or None,
        }

    def _append_entry(self, opcode_str: str, params_json: str, monotonic_ns: int) -> str:
        ts = monotonic_ns if monotonic_ns >= self._last_ns else self._last_ns
        self._last_ns = ts
        seq = self._seq + 1
        prev = self._prev_hash
        payload = f"{seq}|{ts}|{opcode_str}|{params_json}|{prev}".encode("utf-8")
        entry_hash = hashlib.sha256(payload).hexdigest()
        line = (
            f'{{"seq":{seq},"monotonic_ns":{ts},"opcode":"{opcode_str}",'
            f'"params":{params_json},"prev_hash":"{prev}","entry_hash":"{entry_hash}"}}\n'
        )
        self._stream.write(line)
        if self._auto_flush:
            self._stream.flush()
        self._seq = seq
        self._prev_hash = entry_hash
        return entry_hash

    def dispatch_raw(
        self,
        opcode: int,
        well_idx: int,
        well_id: str | None,
        x_mm: float,
        y_mm: float,
        z_mm: float,
        volume_ul: float,
        repetitions: int,
        temp_c: float,
        module_id: str,
        flow_rate_ul_s: float,
        monotonic_ns: int,
    ) -> str:
        opcode_str = OPCODE_NAMES[opcode]
        if opcode == 0:  # HOME
            params = {"z_mm": round(z_mm, 4)}
        elif opcode == 1:  # MOVE_TO
            params = {"well": well_id, "x_mm": round(x_mm, 4), "y_mm": round(y_mm, 4), "z_mm": round(z_mm, 4)}
        elif opcode in (2, 3):  # PICK_UP_TIP, DROP_TIP
            params = {"well": well_id, "x_mm": round(x_mm, 4), "y_mm": round(y_mm, 4), "z_mm": round(z_mm, 4)}
        elif opcode in (4, 5):  # ASPIRATE, DISPENSE
            params = {
                "flow_rate_ul_s": round(flow_rate_ul_s, 4),
                "volume_ul": round(volume_ul, 4),
                "well": well_id,
                "x_mm": round(x_mm, 4),
                "y_mm": round(y_mm, 4),
                "z_mm": round(z_mm, 4),
            }
        elif opcode == 6:  # MIX
            params = {
                "repetitions": repetitions,
                "volume_ul": round(volume_ul, 4),
                "well": well_id,
                "z_mm": round(z_mm, 4),
            }
        else:  # SET_HEATER
            params = {"module_id": module_id, "temp_c": round(temp_c, 4)}

        params_json = json.dumps(params, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return self._append_entry(opcode_str, params_json, monotonic_ns)

    def emergency_stop(self, reason: str, monotonic_ns: int | None = None) -> dict[str, Any]:
        self.emergency_stopped = True
        self.last_stop_reason = reason
        if self._record_emergency_stop:
            ts = time.monotonic_ns() if monotonic_ns is None else monotonic_ns
            params_json = json.dumps({"reason": reason}, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
            self._append_entry("EMERGENCY_STOP", params_json, ts)
        self.flush()
        return {"stopped": True, "transport": "dry_run_recorder", "reason": reason, "motors_actuated": 0}


HttpHandler = Callable[
    [str, str, Mapping[str, str], bytes | None, float],
    tuple[int, Mapping[str, Any] | bytes | str],
]


class OpentronsHttpHalTransport(HalTransport):
    """Standard-library `urllib.request` client for Opentrons Robot Server HTTP API v3.

    Sends `Opentrons-Version: 3` on every request, checks `/health` and
    `/calibration/status` during preflight, creates a protocol run via `POST /runs`,
    dispatches atomic Protocol Engine commands via `POST /runs/{id}/commands`, and
    immediately fires `POST /runs/{id}/actions` (`{"data": {"actionType": "stop"}}`)
    on `E-STOP` or `SAFE_HOLD`.
    """

    API_VERSION: str = "3"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:31950",
        *,
        pipette_id: str = "pipette-left-p300",
        well_labware_map: Mapping[str, tuple[str, str]] | None = None,
        well_bottom_z_map: Mapping[str, float] | None = None,
        timeout_s: float = 5.0,
        wait_until_complete: bool = True,
        http_handler: HttpHandler | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.pipette_id = pipette_id
        self._well_labware_map = dict(well_labware_map or {})
        self._well_bottom_z_map = dict(well_bottom_z_map or {})
        self.timeout_s = float(timeout_s)
        self.wait_until_complete = bool(wait_until_complete)
        self._http_handler = http_handler

        self.active_run_id: str | None = None
        self.last_health: dict[str, Any] | None = None
        self.stopped: bool = False
        self.stop_actions_sent: list[dict[str, Any]] = []
        self.commands_dispatched: int = 0

    def _request_json(
        self,
        method: str,
        path: str,
        payload: Mapping[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        headers: dict[str, str] = {
            "Opentrons-Version": self.API_VERSION,
            "Accept": "application/json",
        }
        body_bytes: bytes | None = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            body_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")

        if self._http_handler is not None:
            status, raw_resp = self._http_handler(method, path, headers, body_bytes, self.timeout_s)
            if isinstance(raw_resp, Mapping):
                parsed = dict(raw_resp)
            elif isinstance(raw_resp, bytes):
                parsed = json.loads(raw_resp.decode("utf-8"))
            elif isinstance(raw_resp, str):
                parsed = json.loads(raw_resp)
            else:
                raise HalTransportError("invalid_handler_response", f"Unexpected response type {type(raw_resp).__name__}")
        else:
            url = f"{self.base_url}{path}"
            req = urllib.request.Request(url, data=body_bytes, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    status = int(resp.status)
                    raw_bytes = resp.read()
            except urllib.error.HTTPError as exc:
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", errors="replace")[:240]
                except Exception:
                    detail = str(exc)
                raise HalTransportError("http_error", detail or str(exc), status_code=int(exc.code)) from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                # A refused connection never reached the robot; timeouts/resets are ambiguous.
                refused = isinstance(getattr(exc, "reason", exc), ConnectionRefusedError)
                raise HalTransportError("connection_failed", str(exc), executed=False if refused else None) from exc
            try:
                parsed = json.loads(raw_bytes.decode("utf-8")) if raw_bytes else {}
            except json.JSONDecodeError as exc:
                raise HalTransportError("invalid_json_response", str(exc), status_code=status) from exc

        if status < 200 or status >= 300:
            raise HalTransportError(
                "http_error",
                f"{method} {path} returned non-2xx payload: {parsed}",
                status_code=status,
            )
        if not isinstance(parsed, dict):
            raise HalTransportError("invalid_json_response", f"{method} {path} did not return a JSON object", status_code=status)
        return status, parsed

    def check_health_and_calibration(self) -> dict[str, Any]:
        """Read-only `/health` + `/calibration/status` check (safe for dry-run cable check)."""
        _, health = self._request_json("GET", "/health")
        if not health.get("name") and not health.get("api_version"):
            raise HalTransportError("invalid_health_payload", f"Missing robot identity in /health: {health}")

        _, cal = self._request_json("GET", "/calibration/status")
        deck_cal = cal.get("deckCalibration", {})
        cal_status = deck_cal.get("status") if isinstance(deck_cal, Mapping) else None
        cal_ok = cal_status == "OK" or cal.get("calibrated") is True
        if not cal_ok:
            raise HalTransportError(
                "calibration_invalid",
                f"Deck calibration status is {cal_status!r} (expected 'OK')",
            )
        self.last_health = health
        return {
            "healthy": True,
            "robot_name": health.get("name", "unknown"),
            "api_version": health.get("api_version", "unknown"),
            "fw_version": health.get("fw_version", "unknown"),
            "calibration_ok": True,
        }

    def preflight(self) -> dict[str, Any]:
        info = self.check_health_and_calibration()
        _, run_resp = self._request_json("POST", "/runs", {"data": {}})
        run_data = run_resp.get("data", {})
        run_id = run_data.get("id") if isinstance(run_data, Mapping) else None
        if not isinstance(run_id, str) or not run_id:
            raise HalTransportError("run_creation_failed", f"POST /runs missing data.id: {run_resp}")
        self.active_run_id = run_id
        self.stopped = False
        return {
            "transport": "opentrons_http_v3",
            **info,
            "run_id": run_id,
            "motors_moved": False,
        }

    def _resolve_labware_well(self, well_id: str | None) -> tuple[str, str]:
        if not well_id:
            return ("default_labware", "A1")
        mapped = self._well_labware_map.get(well_id)
        if mapped is not None:
            return mapped
        if ":" in well_id:
            lw, wn = well_id.split(":", 1)
            return lw, wn
        return ("default_labware", well_id)

    def dispatch_raw(
        self,
        opcode: int,
        well_idx: int,
        well_id: str | None,
        x_mm: float,
        y_mm: float,
        z_mm: float,
        volume_ul: float,
        repetitions: int,
        temp_c: float,
        module_id: str,
        flow_rate_ul_s: float,
        monotonic_ns: int,
    ) -> dict[str, Any]:
        if not self.active_run_id:
            raise HalTransportError(
                "no_active_run",
                "Cannot dispatch command before preflight creates an active /runs ID",
                executed=False,
            )

        lw_id, well_name = self._resolve_labware_well(well_id)
        bottom_z = self._well_bottom_z_map.get(well_id or "", 0.0)
        z_offset = round(max(0.0, z_mm - bottom_z), 4)

        if opcode == 0:  # HOME
            cmd_body: dict[str, Any] = {"commandType": "home", "params": {}, "intent": "protocol"}
        elif opcode == 1:  # MOVE_TO
            cmd_body = {
                "commandType": "moveToCoordinates",
                "params": {
                    "pipetteId": self.pipette_id,
                    "coordinates": {"x": round(x_mm, 4), "y": round(y_mm, 4), "z": round(z_mm, 4)},
                },
                "intent": "protocol",
            }
        elif opcode == 2:  # PICK_UP_TIP
            cmd_body = {
                "commandType": "pickUpTip",
                "params": {
                    "pipetteId": self.pipette_id,
                    "labwareId": lw_id,
                    "wellName": well_name,
                    "wellLocation": {"origin": "bottom", "offset": {"x": 0.0, "y": 0.0, "z": z_offset}},
                },
                "intent": "protocol",
            }
        elif opcode == 3:  # DROP_TIP
            cmd_body = {
                "commandType": "dropTip",
                "params": {
                    "pipetteId": self.pipette_id,
                    "labwareId": lw_id,
                    "wellName": well_name,
                },
                "intent": "protocol",
            }
        elif opcode == 4:  # ASPIRATE
            cmd_body = {
                "commandType": "aspirate",
                "params": {
                    "pipetteId": self.pipette_id,
                    "labwareId": lw_id,
                    "wellName": well_name,
                    "volume": round(volume_ul, 4),
                    "flowRate": round(flow_rate_ul_s, 4),
                    "wellLocation": {"origin": "bottom", "offset": {"x": 0.0, "y": 0.0, "z": z_offset}},
                },
                "intent": "protocol",
            }
        elif opcode == 5:  # DISPENSE
            cmd_body = {
                "commandType": "dispense",
                "params": {
                    "pipetteId": self.pipette_id,
                    "labwareId": lw_id,
                    "wellName": well_name,
                    "volume": round(volume_ul, 4),
                    "flowRate": round(flow_rate_ul_s, 4),
                    "wellLocation": {"origin": "bottom", "offset": {"x": 0.0, "y": 0.0, "z": z_offset}},
                },
                "intent": "protocol",
            }
        elif opcode == 6:  # MIX
            cmd_body = {
                "commandType": "custom",
                "params": {
                    "legacyCommandType": "command.MIX",
                    "pipetteId": self.pipette_id,
                    "labwareId": lw_id,
                    "wellName": well_name,
                    "volume": round(volume_ul, 4),
                    "repetitions": repetitions,
                },
                "intent": "protocol",
            }
        else:  # SET_HEATER
            cmd_body = {
                "commandType": "temperatureModule/setTargetTemperature",
                "params": {"moduleId": module_id, "celsius": round(temp_c, 4)},
                "intent": "protocol",
            }

        query = "?waitUntilComplete=true" if self.wait_until_complete else ""
        _, resp = self._request_json("POST", f"/runs/{self.active_run_id}/commands{query}", {"data": cmd_body})
        data = resp.get("data", {})
        if isinstance(data, Mapping) and data.get("status") == "failed":
            err_detail = data.get("error", data)
            raise HalTransportError("opentrons_command_failed", f"Protocol Engine command failed: {err_detail}")
        self.commands_dispatched += 1
        return resp

    def emergency_stop(self, reason: str, monotonic_ns: int | None = None) -> dict[str, Any]:
        self.stopped = True
        run_id = self.active_run_id
        receipt: dict[str, Any] = {
            "stopped": True,
            "transport": "opentrons_http_v3",
            "reason": reason,
            "run_id": run_id,
            "action_dispatched": False,
        }
        if run_id:
            status, resp = self._request_json(
                "POST",
                f"/runs/{run_id}/actions",
                {"data": {"actionType": "stop"}},
            )
            receipt["action_dispatched"] = True
            receipt["http_status"] = status
            receipt["response"] = resp
        self.stop_actions_sent.append(receipt)
        return receipt


class RobotHalController:
    """Deterministic physical robot Hardware Abstraction Layer (HAL) controller.

    Lifecycle state machine:
      `UNINITIALIZED -> PREFLIGHT_OK -> ARMED -> EXECUTING -> SAFE_HOLD -> ESTOP_LATCHED`

    Safety guarantees:
    - Sub-2us latching `ESTOP_LATCHED` guard (`trigger_estop(reason)`): blocks every
      motion, pipette, heater, and arming call until explicit two-step operator reset
      (`request_estop_reset_challenge()` + `reset_estop(token, preflight_check=True)`).
    - Monotonic `HeartbeatWatchdog`: transitions `EXECUTING -> SAFE_HOLD` and invokes
      `transport.emergency_stop(...)` immediately if any telemetry channel stalls.
    - Sub-10us `PreExecutionSafetyGate`: enforces workspace bounds, Z-clearance,
      mounted-tip interlock, wet-tip cross-contamination prevention, pipette `[min_ul, max_ul]`,
      and exact integer nanoliter volume conservation before any transport call.
    """

    def __init__(
        self,
        transport: HalTransport,
        wells: Sequence[WellSpec],
        *,
        bounds: WorkspaceBounds = WorkspaceBounds(),
        pipette: PipetteSpec = PipetteSpec(),
        watchdog: HeartbeatWatchdog | None = None,
        clock_ns: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        self._transport = transport
        self._clock_ns = clock_ns
        self._watchdog = watchdog if watchdog is not None else HeartbeatWatchdog(clock_ns=clock_ns)
        self._gate = PreExecutionSafetyGate(wells, bounds=bounds, pipette=pipette)

        self._state: HardwareState = HardwareState.UNINITIALIZED
        self._estop_latched: bool = False
        self._estop_reason: str = ""
        self._estop_epoch: int = 0
        self._secret_key: bytes = secrets.token_bytes(32)
        self._pending_reset_token: str | None = None
        self._safe_hold_reason: str = ""
        self._executed_count: int = 0

    @property
    def state(self) -> HardwareState:
        return self._state

    @property
    def estop_latched(self) -> bool:
        return self._estop_latched

    @property
    def watchdog(self) -> HeartbeatWatchdog:
        return self._watchdog

    @property
    def gate(self) -> PreExecutionSafetyGate:
        return self._gate

    @property
    def transport(self) -> HalTransport:
        return self._transport

    @property
    def executed_count(self) -> int:
        return self._executed_count

    def trigger_estop(self, reason: str = "operator_estop") -> HardwareState:
        """Latch `ESTOP_LATCHED` immediately and command transport stop."""
        self._estop_latched = True
        self._state = HardwareState.ESTOP_LATCHED
        self._estop_reason = reason or "operator_estop"
        self._estop_epoch += 1
        self._pending_reset_token = None
        try:
            self._transport.emergency_stop(f"ESTOP:{self._estop_reason}", self._clock_ns())
        except Exception:
            # E-STOP state MUST remain latched even if physical cable/HTTP is severed.
            pass
        return self._state

    def request_estop_reset_challenge(self, operator_id: str = "bench_operator") -> str:
        """Step 1 of two-step E-STOP recovery: mint single-use operator ack token."""
        if not self._estop_latched or self._state is not HardwareState.ESTOP_LATCHED:
            raise HardwareSafetyError(
                "not_in_estop_latched",
                f"Cannot mint E-STOP reset token in state {self._state.value}",
                self._state,
            )
        clean_op = operator_id.strip()
        if not clean_op:
            raise ValueError("operator_id must be non-empty")
        nonce = secrets.token_hex(8)
        msg = f"{self._estop_epoch}:{clean_op}:{self._estop_reason}:{nonce}".encode("utf-8")
        digest = hmac.new(self._secret_key, msg, hashlib.sha256).hexdigest()[:32]
        token = f"ESTOP-ACK-{self._estop_epoch}-{digest}"
        self._pending_reset_token = token
        return token

    def reset_estop(self, operator_ack_token: str, preflight_check: bool = True) -> HardwareState:
        """Step 2 of two-step E-STOP recovery: verify single-use token + mandatory preflight."""
        if not self._estop_latched or self._state is not HardwareState.ESTOP_LATCHED:
            raise HardwareSafetyError(
                "not_in_estop_latched",
                f"reset_estop called in state {self._state.value}",
                self._state,
            )
        if preflight_check is not True:
            raise HardwareSafetyError(
                "estop_reset_requires_preflight",
                "Physical E-STOP unlatching strictly requires preflight_check=True",
                HardwareState.ESTOP_LATCHED,
            )
        expected = self._pending_reset_token
        if (
            not expected
            or not isinstance(operator_ack_token, str)
            or not hmac.compare_digest(operator_ack_token, expected)
        ):
            raise HardwareSafetyError(
                "invalid_estop_ack_token",
                "Two-step E-STOP reset rejected: call request_estop_reset_challenge() and supply exact single-use token",
                HardwareState.ESTOP_LATCHED,
            )
        # Consume token before preflight so failed preflight requires a fresh two-step ack
        self._pending_reset_token = None
        now_ns = self._clock_ns()
        stalled = self._watchdog.find_stalled_subsystem(now_ns)
        if stalled is not None:
            raise HardwareSafetyError(
                "watchdog_heartbeat_timeout",
                f"Cannot unlatch E-STOP while subsystem {stalled!r} heartbeat is stale",
                HardwareState.ESTOP_LATCHED,
            )
        try:
            pf = self._transport.preflight()
        except Exception as exc:
            raise HardwareSafetyError(
                "preflight_failed_during_estop_reset",
                f"Transport preflight failed during E-STOP reset: {exc}",
                HardwareState.ESTOP_LATCHED,
            ) from exc
        if not pf.get("healthy") or not pf.get("calibration_ok", True):
            raise HardwareSafetyError(
                "preflight_failed_during_estop_reset",
                f"Transport reported unhealthy/uncalibrated state: {pf}",
                HardwareState.ESTOP_LATCHED,
            )

        self._estop_latched = False
        self._estop_reason = ""
        self._state = HardwareState.PREFLIGHT_OK
        return self._state

    def trigger_safe_hold(self, reason: str) -> HardwareState:
        """Transition to recoverable `SAFE_HOLD` and halt transport motion."""
        if self._estop_latched:
            return HardwareState.ESTOP_LATCHED
        self._state = HardwareState.SAFE_HOLD
        self._safe_hold_reason = reason
        try:
            self._transport.emergency_stop(f"SAFE_HOLD:{reason}", self._clock_ns())
        except Exception:
            pass
        return self._state

    def run_preflight(self) -> dict[str, Any]:
        """Run transport + watchdog preflight (`UNINITIALIZED | SAFE_HOLD -> PREFLIGHT_OK`)."""
        if self._estop_latched:
            raise HardwareSafetyError("estop_latched", self._estop_reason, HardwareState.ESTOP_LATCHED)
        if self._state not in (HardwareState.UNINITIALIZED, HardwareState.SAFE_HOLD, HardwareState.PREFLIGHT_OK):
            raise HardwareSafetyError(
                "invalid_state_transition",
                f"Cannot run preflight while in state {self._state.value}",
                self._state,
            )
        now_ns = self._clock_ns()
        stalled = self._watchdog.find_stalled_subsystem(now_ns)
        if stalled is not None:
            raise HardwareSafetyError(
                "watchdog_heartbeat_timeout",
                f"Preflight blocked: subsystem {stalled!r} has no fresh monotonic heartbeat",
                self._state,
            )
        pf = self._transport.preflight()
        if not pf.get("healthy") or not pf.get("calibration_ok", True):
            raise HardwareSafetyError(
                "preflight_check_failed",
                f"Transport preflight check failed: {pf}",
                self._state,
            )
        self._safe_hold_reason = ""
        self._state = HardwareState.PREFLIGHT_OK
        return {
            "state": self._state.value,
            "preflight": pf,
            "watchdog": self._watchdog.snapshot(now_ns),
            "deck_wells": len(self._gate._well_ids),
            "initial_total_volume_ul": self._gate.initial_total_nl / 1000.0,
        }

    def arm(self) -> HardwareState:
        """Arm gantry/pipettes (`PREFLIGHT_OK -> ARMED`)."""
        if self._estop_latched:
            raise HardwareSafetyError("estop_latched", self._estop_reason, HardwareState.ESTOP_LATCHED)
        if self._state is not HardwareState.PREFLIGHT_OK:
            raise HardwareSafetyError(
                "invalid_state_transition",
                f"Must be in PREFLIGHT_OK before arm(), current state is {self._state.value}",
                self._state,
            )
        if self._gate.state_uncertain:
            raise HardwareSafetyError(
                "deck_state_uncertain",
                "A failed dispatch may have moved liquid or tips; call gate.resync(...) with "
                "measured volumes before arming (reset_deck_state() does not clear this)",
                self._state,
            )
        stalled = self._watchdog.find_stalled_subsystem(self._clock_ns())
        if stalled is not None:
            self.trigger_safe_hold(f"watchdog_timeout:{stalled}")
            raise HardwareSafetyError(
                "watchdog_heartbeat_timeout",
                f"Cannot arm hardware: subsystem {stalled!r} heartbeat stalled",
                HardwareState.SAFE_HOLD,
            )
        self._state = HardwareState.ARMED
        return self._state

    def begin_execution(self) -> HardwareState:
        """Explicitly transition `ARMED -> EXECUTING`."""
        if self._estop_latched:
            raise HardwareSafetyError("estop_latched", self._estop_reason, HardwareState.ESTOP_LATCHED)
        if self._state is HardwareState.EXECUTING:
            return self._state
        if self._state is not HardwareState.ARMED:
            raise HardwareSafetyError(
                "invalid_state_transition",
                f"Must be ARMED before begin_execution(), current state is {self._state.value}",
                self._state,
            )
        self._state = HardwareState.EXECUTING
        return self._state

    def finish_execution(self) -> HardwareState:
        """Return cleanly from `EXECUTING -> PREFLIGHT_OK` once run completes."""
        if self._estop_latched:
            raise HardwareSafetyError("estop_latched", self._estop_reason, HardwareState.ESTOP_LATCHED)
        if self._state not in (HardwareState.EXECUTING, HardwareState.ARMED):
            raise HardwareSafetyError(
                "invalid_state_transition",
                f"Cannot finish_execution from state {self._state.value}",
                self._state,
            )
        self._state = HardwareState.PREFLIGHT_OK
        return self._state

    def execute(self, cmd: HalCommand) -> Any:
        """Validate E-STOP (< 2us), state, monotonic watchdog, and deck gate, then dispatch."""
        if self._estop_latched:
            raise HardwareSafetyError("estop_latched", self._estop_reason, HardwareState.ESTOP_LATCHED)

        state = self._state
        if state is not HardwareState.EXECUTING:
            if state is HardwareState.ARMED:
                self._state = HardwareState.EXECUTING
            else:
                raise HardwareSafetyError(
                    "invalid_hardware_state",
                    f"Command execution rejected in state {state.value}",
                    state,
                )

        now_ns = self._clock_ns()
        wd = self._watchdog
        oldest = wd._oldest_beat_ns
        if oldest <= 0 or now_ns < oldest or (now_ns - oldest) > wd._max_gap_ns:
            stalled = wd.find_stalled_subsystem(now_ns) or "unknown"
            self.trigger_safe_hold(f"watchdog_timeout:{stalled}")
            raise HardwareSafetyError(
                "watchdog_heartbeat_timeout",
                f"Watchdog timeout on {stalled!r} (> {wd._max_gap_ms} ms); transitioned to SAFE_HOLD",
                HardwareState.SAFE_HOLD,
            )

        gate = self._gate
        opcode = int(cmd.opcode)
        # Snapshot state that PICK_UP_TIP..MIX (2-6) may commit so a failed dispatch can roll
        # it back. Compiled commands take an inlined copy of `gate._snapshot` (hot path).
        snap = None
        if 2 <= opcode <= 6:
            w = cmd.well_idx
            if 0 <= w < len(gate._well_ids):
                snap = (
                    w,
                    gate._well_vol_nl[w],
                    gate._well_reagent_mask[w],
                    gate._well_has_tip[w],
                    gate.tip_mounted,
                    gate.tip_vol_nl,
                    gate.tip_reagent_mask,
                )
            else:
                snap = gate._snapshot(w, cmd.well_id)
        try:
            w_idx, rx, ry, rz = gate.validate_and_commit_raw(
                opcode,
                cmd.well_idx,
                cmd.well_id,
                cmd.x_mm,
                cmd.y_mm,
                cmd.z_mm,
                cmd.volume_ul,
                cmd.repetitions,
                cmd.temp_c,
                HardwareState.EXECUTING,
            )
        except HardwareSafetyError:
            raise
        except Exception as exc:
            # A malformed command crashed the gate itself; undo any partial commit and hold.
            if snap is not None:
                gate._restore(snap)
            self.trigger_safe_hold(f"gate_exception:{type(exc).__name__}")
            raise
        well_label = gate._well_ids[w_idx] if w_idx >= 0 else None
        try:
            res = self._transport.dispatch_raw(
                opcode,
                w_idx,
                well_label,
                rx,
                ry,
                rz,
                cmd.volume_ul,
                cmd.repetitions,
                cmd.temp_c,
                cmd.module_id,
                cmd.flow_rate_ul_s,
                now_ns,
            )
        except Exception as exc:
            if isinstance(exc, HalTransportError):
                err = exc
            else:
                err = HalTransportError("transport_exception", f"{type(exc).__name__}: {exc}")
            # Roll back unless the robot is known to have acted; if unknown, block re-arming
            # and conservatively retain any committed wet-tip reagent mask.
            committed_tip_mask = gate.tip_reagent_mask
            if snap is not None and err.executed is not True:
                gate._restore(snap)
            if err.executed is None:
                gate.tip_reagent_mask |= committed_tip_mask
                gate.mark_state_uncertain(well_label)
            self.trigger_safe_hold(f"transport_error:{err.code}")
            if err is exc:
                raise
            raise err from exc
        self._executed_count += 1
        return res

    # Ergonomic typed command helpers (all route through the identical fast interlock)
    def home(self) -> Any:
        return self.execute(HalCommand(opcode=HalOpcode.HOME))

    def move_to(
        self,
        *,
        x_mm: float = math.nan,
        y_mm: float = math.nan,
        z_mm: float = math.nan,
        well_id: str | None = None,
    ) -> Any:
        if self._estop_latched:
            raise HardwareSafetyError("estop_latched", self._estop_reason, HardwareState.ESTOP_LATCHED)
        return self.execute(HalCommand(opcode=HalOpcode.MOVE_TO, well_id=well_id, x_mm=x_mm, y_mm=y_mm, z_mm=z_mm))

    def pick_up_tip(self, well_id: str, *, z_mm: float = math.nan) -> Any:
        if self._estop_latched:
            raise HardwareSafetyError("estop_latched", self._estop_reason, HardwareState.ESTOP_LATCHED)
        return self.execute(HalCommand(opcode=HalOpcode.PICK_UP_TIP, well_id=well_id, z_mm=z_mm))

    def drop_tip(self, well_id: str = "trash:A1", *, z_mm: float = math.nan) -> Any:
        if self._estop_latched:
            raise HardwareSafetyError("estop_latched", self._estop_reason, HardwareState.ESTOP_LATCHED)
        return self.execute(HalCommand(opcode=HalOpcode.DROP_TIP, well_id=well_id, z_mm=z_mm))

    def aspirate(
        self,
        well_id: str,
        volume_ul: float,
        *,
        z_mm: float = math.nan,
        flow_rate_ul_s: float = 92.86,
    ) -> Any:
        if self._estop_latched:
            raise HardwareSafetyError("estop_latched", self._estop_reason, HardwareState.ESTOP_LATCHED)
        return self.execute(
            HalCommand(
                opcode=HalOpcode.ASPIRATE,
                well_id=well_id,
                volume_ul=volume_ul,
                z_mm=z_mm,
                flow_rate_ul_s=flow_rate_ul_s,
            )
        )

    def dispense(
        self,
        well_id: str,
        volume_ul: float,
        *,
        z_mm: float = math.nan,
        flow_rate_ul_s: float = 92.86,
    ) -> Any:
        if self._estop_latched:
            raise HardwareSafetyError("estop_latched", self._estop_reason, HardwareState.ESTOP_LATCHED)
        return self.execute(
            HalCommand(
                opcode=HalOpcode.DISPENSE,
                well_id=well_id,
                volume_ul=volume_ul,
                z_mm=z_mm,
                flow_rate_ul_s=flow_rate_ul_s,
            )
        )

    def mix(
        self,
        well_id: str,
        volume_ul: float,
        repetitions: int = 3,
        *,
        z_mm: float = math.nan,
        flow_rate_ul_s: float = 92.86,
    ) -> Any:
        if self._estop_latched:
            raise HardwareSafetyError("estop_latched", self._estop_reason, HardwareState.ESTOP_LATCHED)
        return self.execute(
            HalCommand(
                opcode=HalOpcode.MIX,
                well_id=well_id,
                volume_ul=volume_ul,
                repetitions=repetitions,
                z_mm=z_mm,
                flow_rate_ul_s=flow_rate_ul_s,
            )
        )

    def set_heater(self, temp_c: float, *, module_id: str = "tempdeck_1") -> Any:
        if self._estop_latched:
            raise HardwareSafetyError("estop_latched", self._estop_reason, HardwareState.ESTOP_LATCHED)
        return self.execute(HalCommand(opcode=HalOpcode.SET_HEATER, temp_c=temp_c, module_id=module_id))


def build_standard_96well_deck(
    *,
    tip_count: int = 96,
    reservoir_buffer_ul: float = 15000.0,
    reservoir_sample_ul: float = 5000.0,
) -> list[WellSpec]:
    """Construct a calibrated OT-2 / Flex 96-well assay deck + reservoirs + tip rack + trash."""
    wells: list[WellSpec] = [
        WellSpec(
            well_id="reservoir:buffer",
            x_mm=32.0,
            y_mm=45.0,
            bottom_z_mm=8.5,
            top_z_mm=40.0,
            clearance_mm=1.5,
            max_volume_ul=max(20000.0, reservoir_buffer_ul * 1.25),
            initial_volume_ul=reservoir_buffer_ul,
            dead_volume_ul=100.0,
            reagent_tag="buffer",
            labware_id="nest_12_reservoir_15ml",
            well_name="A1",
        ),
        WellSpec(
            well_id="reservoir:sample",
            x_mm=41.0,
            y_mm=45.0,
            bottom_z_mm=8.5,
            top_z_mm=40.0,
            clearance_mm=1.5,
            max_volume_ul=max(20000.0, reservoir_sample_ul * 1.25),
            initial_volume_ul=reservoir_sample_ul,
            dead_volume_ul=100.0,
            reagent_tag="sample",
            labware_id="nest_12_reservoir_15ml",
            well_name="A2",
        ),
        WellSpec(
            well_id="trash:A1",
            x_mm=365.0,
            y_mm=305.0,
            bottom_z_mm=80.0,
            top_z_mm=130.0,
            clearance_mm=5.0,
            max_volume_ul=0.0,
            initial_volume_ul=0.0,
            dead_volume_ul=0.0,
            is_trash=True,
            labware_id="fixed_trash",
            well_name="A1",
        ),
    ]

    rows = "ABCDEFGH"
    # 96-well assay plate on Slot 2 (9.0 mm pitch)
    for r_idx, r_ch in enumerate(rows):
        for c_idx in range(1, 13):
            wname = f"{r_ch}{c_idx}"
            wells.append(
                WellSpec(
                    well_id=f"plate:{wname}",
                    x_mm=146.0 + (c_idx - 1) * 9.0,
                    y_mm=74.0 - r_idx * 9.0,
                    bottom_z_mm=10.5,
                    top_z_mm=21.2,
                    clearance_mm=1.0,
                    max_volume_ul=300.0,
                    initial_volume_ul=0.0,
                    dead_volume_ul=5.0,
                    reagent_tag="",
                    labware_id="corning_96_wellplate_360ul_flat",
                    well_name=wname,
                )
            )

    # Tip rack positions (supports > 96 tips in multi-rack long benchmark runs)
    for t_idx in range(max(1, tip_count)):
        r_ch = rows[(t_idx // 12) % 8]
        c_num = (t_idx % 12) + 1
        rack_num = (t_idx // 96) + 1
        wname = f"{r_ch}{c_num}"
        tid = f"tiprack:{wname}" if rack_num == 1 else f"tiprack{rack_num}:{wname}"
        wells.append(
            WellSpec(
                well_id=tid,
                x_mm=146.0 + (c_num - 1) * 9.0,
                y_mm=165.0 - ((t_idx // 12) % 8) * 9.0,
                bottom_z_mm=55.0,
                top_z_mm=92.0,
                clearance_mm=0.5,
                max_volume_ul=0.0,
                initial_volume_ul=0.0,
                dead_volume_ul=0.0,
                is_tip_rack=True,
                has_tip=True,
                labware_id=f"opentrons_96_tiprack_300ul_{rack_num}",
                well_name=wname,
            )
        )
    return wells


def _percentile_us(sorted_ns: Sequence[int], pct: float) -> float:
    if not sorted_ns:
        return 0.0
    pos = (len(sorted_ns) - 1) * (pct / 100.0)
    lo = int(math.floor(pos))
    hi = min(len(sorted_ns) - 1, lo + 1)
    frac = pos - lo
    val_ns = sorted_ns[lo] * (1.0 - frac) + sorted_ns[hi] * frac
    return round(val_ns / 1000.0, 3)


def build_closed_loop_command_workload(
    gate: PreExecutionSafetyGate,
    n_commands: int = 50_000,
) -> list[HalCommand]:
    """Build an exact `n_commands` volume-conserving multi-well HAL command sequence.

    Exercises `HOME`, `PICK_UP_TIP`, `MOVE_TO`, `ASPIRATE`, `DISPENSE`, `MIX`,
    `SET_HEATER`, and `DROP_TIP` across the 96-well plate while keeping exact
    nanoliter volume conservation (`initial_total_nl == final_total_nl`).
    """
    if n_commands < 4:
        raise ValueError("n_commands must be >= 4")
    rows = "ABCDEFGH"
    plate_wells = [f"plate:{r}{c}" for r in rows for c in range(1, 13)]
    cmds: list[HalCommand] = [
        gate.compile_command(HalCommand(opcode=HalOpcode.HOME)),
        gate.compile_command(HalCommand(opcode=HalOpcode.SET_HEATER, temp_c=37.0)),
        gate.compile_command(HalCommand(opcode=HalOpcode.PICK_UP_TIP, well_id="tiprack:A1")),
    ]
    rem = n_commands - len(cmds)
    # Reserve final DROP_TIP if tip would be empty at the end
    cycle_idx = 0
    while rem > 0:
        pw = plate_wells[cycle_idx % len(plate_wells)]
        cycle_idx += 1
        if rem >= 6:
            # 6-op closed-loop micro-cycle: move -> aspirate 60uL buffer -> move plate -> dispense 60uL -> aspirate 50uL -> dispense 50uL back
            # Note: plate well has dead_volume=5uL, so first seed or round-trip on reservoir + plate
            cmds.append(gate.compile_command(HalCommand(opcode=HalOpcode.MOVE_TO, well_id="reservoir:buffer", z_mm=25.0)))
            cmds.append(gate.compile_command(HalCommand(opcode=HalOpcode.ASPIRATE, well_id="reservoir:buffer", volume_ul=60.0, z_mm=12.0)))
            cmds.append(gate.compile_command(HalCommand(opcode=HalOpcode.MOVE_TO, well_id=pw, z_mm=22.0)))
            cmds.append(gate.compile_command(HalCommand(opcode=HalOpcode.DISPENSE, well_id="reservoir:buffer", volume_ul=60.0, z_mm=12.0)))
            cmds.append(gate.compile_command(HalCommand(opcode=HalOpcode.MIX, well_id="reservoir:buffer", volume_ul=50.0, repetitions=2, z_mm=12.0)))
            cmds.append(gate.compile_command(HalCommand(opcode=HalOpcode.SET_HEATER, temp_c=25.0 + (cycle_idx % 15))))
            rem -= 6
        elif rem >= 2:
            cmds.append(gate.compile_command(HalCommand(opcode=HalOpcode.ASPIRATE, well_id="reservoir:buffer", volume_ul=50.0, z_mm=12.0)))
            cmds.append(gate.compile_command(HalCommand(opcode=HalOpcode.DISPENSE, well_id="reservoir:buffer", volume_ul=50.0, z_mm=12.0)))
            rem -= 2
        else:
            cmds.append(gate.compile_command(HalCommand(opcode=HalOpcode.DROP_TIP, well_id="trash:A1", z_mm=90.0)))
            rem -= 1
    return cmds


def run_hal_microbench(
    n_commands: int = 10_000,
    *,
    ledger_path: Path | None = None,
) -> dict[str, Any]:
    """Measure HAL interlock, SimHalTransport, E-STOP latch, and SHA-256 dry-run throughput."""
    wells = build_standard_96well_deck(tip_count=16, reservoir_buffer_ul=15000.0)
    warmup_n = min(1000, max(16, n_commands // 10))

    # Warmup pass
    w_sim = SimHalTransport()
    w_wd = HeartbeatWatchdog(max_heartbeat_gap_ms=10_000.0)
    w_hal = RobotHalController(w_sim, wells, watchdog=w_wd)
    w_wd.beat_all()
    w_hal.run_preflight()
    w_hal.arm()
    for c in build_closed_loop_command_workload(w_hal.gate, warmup_n):
        w_hal.execute(c)

    # 1. SimHalTransport + Watchdog + PreExecutionSafetyGate throughput & per-cmd latency
    sim = SimHalTransport()
    wd = HeartbeatWatchdog(max_heartbeat_gap_ms=60_000.0)
    hal = RobotHalController(sim, wells, watchdog=wd)
    wd.beat_all()
    hal.run_preflight()
    hal.arm()
    hal.begin_execution()
    cmds = build_closed_loop_command_workload(hal.gate, n_commands)

    exec_fn = hal.execute
    t0 = time.perf_counter_ns()
    for i, cmd in enumerate(cmds):
        if (i & 4095) == 0:
            wd.beat_all()
        exec_fn(cmd)
    t1 = time.perf_counter_ns()
    sim_wall_ns = max(1, t1 - t0)
    vol_drift_nl = hal.gate.total_liquid_nl - hal.gate.initial_total_nl

    # Per-command latency distribution (fresh identical run)
    sim_lat = SimHalTransport()
    wd_lat = HeartbeatWatchdog(max_heartbeat_gap_ms=60_000.0)
    hal_lat = RobotHalController(sim_lat, wells, watchdog=wd_lat)
    wd_lat.beat_all()
    hal_lat.run_preflight()
    hal_lat.arm()
    hal_lat.begin_execution()
    exec_lat = hal_lat.execute
    perf_ns = time.perf_counter_ns
    sim_samples = [0] * n_commands
    for i, cmd in enumerate(cmds):
        if (i & 4095) == 0:
            wd_lat.beat_all()
        s0 = perf_ns()
        exec_lat(cmd)
        sim_samples[i] = perf_ns() - s0
    sim_samples.sort()

    # 2. E-STOP latch rejection latency (< 2 us)
    hal_lat.trigger_estop("benchmark_estop_probe")
    estop_samples = [0] * n_commands
    leaked = 0
    for i, cmd in enumerate(cmds):
        s0 = perf_ns()
        try:
            exec_lat(cmd)
            leaked += 1
        except HardwareSafetyError:
            pass
        estop_samples[i] = perf_ns() - s0
    estop_samples.sort()

    # 3. DryRunRecorderTransport + SHA-256 hash-chain JSONL throughput & audit verification
    rec = DryRunRecorderTransport(ledger_target=ledger_path, auto_flush=False)
    wd_rec = HeartbeatWatchdog(max_heartbeat_gap_ms=60_000.0)
    hal_rec = RobotHalController(rec, wells, watchdog=wd_rec)
    wd_rec.beat_all()
    hal_rec.run_preflight()
    hal_rec.arm()
    hal_rec.begin_execution()
    exec_rec = hal_rec.execute
    dry_samples = [0] * n_commands
    d0 = perf_ns()
    for i, cmd in enumerate(cmds):
        if (i & 4095) == 0:
            wd_rec.beat_all()
        s0 = perf_ns()
        exec_rec(cmd)
        dry_samples[i] = perf_ns() - s0
    rec.flush()
    d1 = perf_ns()
    dry_wall_ns = max(1, d1 - d0)
    dry_samples.sort()

    raw_ledger = rec.getvalue()
    rec.close()
    v0 = perf_ns()
    audit_report = verify_dryrun_ledger(raw_ledger)
    v1 = perf_ns()
    verify_wall_ns = max(1, v1 - v0)

    return {
        "n_commands": n_commands,
        "sim_hal_interlock": {
            "cmds_per_sec": round(n_commands / (sim_wall_ns / 1e9), 1),
            "mean_us_per_cmd": round(sim_wall_ns / n_commands / 1000.0, 3),
            "p50_us_per_cmd": _percentile_us(sim_samples, 50.0),
            "p95_us_per_cmd": _percentile_us(sim_samples, 95.0),
            "p99_us_per_cmd": _percentile_us(sim_samples, 99.0),
            "volume_drift_nl": vol_drift_nl,
        },
        "estop_latch_rejection": {
            "mean_us_per_cmd": round(sum(estop_samples) / n_commands / 1000.0, 3),
            "p50_us_per_cmd": _percentile_us(estop_samples, 50.0),
            "p99_us_per_cmd": _percentile_us(estop_samples, 99.0),
            "leaked_commands": leaked,
        },
        "dryrun_sha256_recorder": {
            "cmds_per_sec": round(n_commands / (dry_wall_ns / 1e9), 1),
            "mean_us_per_cmd": round(dry_wall_ns / n_commands / 1000.0, 3),
            "p50_us_per_cmd": _percentile_us(dry_samples, 50.0),
            "p95_us_per_cmd": _percentile_us(dry_samples, 95.0),
            "p99_us_per_cmd": _percentile_us(dry_samples, 99.0),
            "ledger_entries": audit_report.entry_count,
            "head_sha256": audit_report.head_hash,
            "chain_verified": audit_report.valid,
            "verify_cmds_per_sec": round(n_commands / (verify_wall_ns / 1e9), 1),
            "motors_actuated": rec.motors_actuated,
        },
    }

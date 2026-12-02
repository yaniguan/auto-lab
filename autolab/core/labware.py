"""Single source of truth for standard labware and pipettes.

The Opentrons compiler (``autolab.hardware.opentrons.catalog``), the motion planner
(``autolab.hardware.motion.labware``) and the HAL (``autolab.hardware.hal``) all build their
own views from these tables, so a load name, grid, capacity or pipette range is defined once.
"""

from __future__ import annotations

from dataclasses import dataclass

FALCON_4X50_6X15 = "opentrons_10_tuberack_falcon_4x50ml_6x15ml_conical"


def row_label(row: int) -> str:
    """0-based row index -> Opentrons row label (0 -> 'A', 25 -> 'Z', 26 -> 'AA')."""
    if row < 0:
        raise ValueError(f"row index must be >= 0, got {row}")
    chars: list[str] = []
    n = row + 1
    while n > 0:
        n, rem = divmod(n - 1, 26)
        chars.append(chr(ord("A") + rem))
    return "".join(reversed(chars))


def row_index(label: str) -> int:
    """Opentrons row label -> 0-based row index ('A' -> 0, 'AA' -> 26)."""
    val = 0
    for ch in label:
        val = val * 26 + (ord(ch) - ord("A") + 1)
    return val - 1


@dataclass(frozen=True)
class LabwareDef:
    """Grid, capacity and well pitch of one standard labware load name."""

    load_name: str
    rows: int
    cols: int
    max_volume_ul: float
    pitch_m: tuple[float, float] = (0.009, 0.009)
    origin_xy_m: tuple[float, float] = (0.20, 0.05)
    is_tiprack: bool = False
    touch_tip_disabled: bool = False


def _lw(name: str, rows: int, cols: int, vol: float, pitch: float = 0.009, **kw: object) -> LabwareDef:
    pitch_xy = kw.pop("pitch_xy", (pitch, pitch))
    return LabwareDef(name, rows, cols, vol, pitch_m=pitch_xy, **kw)  # type: ignore[arg-type]


_RES1 = {"pitch_xy": (0.0, 0.0), "origin_xy_m": (0.25, 0.02), "touch_tip_disabled": True}

STANDARD_LABWARE: dict[str, LabwareDef] = {
    d.load_name: d
    for d in (
        _lw("corning_96_wellplate_360ul_flat", 8, 12, 360.0),
        _lw("corning_384_wellplate_112ul_flat", 16, 24, 112.0, 0.0045),
        _lw("corning_24_wellplate_3.4ml_flat", 4, 6, 3400.0, 0.0193),
        _lw("corning_12_wellplate_6.9ml_flat", 3, 4, 6900.0, 0.026),
        _lw("corning_6_wellplate_16.8ml_flat", 2, 3, 16800.0, 0.03912),
        _lw("nest_96_wellplate_200ul_flat", 8, 12, 200.0),
        _lw("nest_96_wellplate_100ul_pcr_full_skirt", 8, 12, 100.0),
        _lw("nest_96_wellplate_2ml_deep", 8, 12, 2000.0),
        _lw("nest_12_reservoir_15ml", 1, 12, 15000.0, touch_tip_disabled=True),
        _lw("nest_1_reservoir_195ml", 1, 1, 195000.0, **_RES1),
        _lw("usascientific_12_reservoir_22ml", 1, 12, 22000.0, touch_tip_disabled=True),
        _lw("agilent_1_reservoir_290ml", 1, 1, 290000.0, **_RES1),
        _lw("opentrons_24_tuberack_eppendorf_1.5ml_safelock_snapcap", 4, 6, 1500.0, pitch_xy=(0.01989, 0.01928)),
        _lw("opentrons_24_tuberack_nest_1.5ml_snapcap", 4, 6, 1500.0, pitch_xy=(0.01989, 0.01928)),
        _lw("opentrons_15_tuberack_falcon_15ml_conical", 3, 5, 15000.0, 0.025),
        _lw("opentrons_6_tuberack_falcon_50ml_conical", 2, 3, 50000.0, 0.035),
        _lw(FALCON_4X50_6X15, 3, 4, 50000.0, 0.025),
        _lw("opentrons_96_tiprack_300ul", 8, 12, 300.0, is_tiprack=True),
        _lw("opentrons_96_tiprack_20ul", 8, 12, 20.0, is_tiprack=True),
        _lw("opentrons_96_tiprack_10ul", 8, 12, 10.0, is_tiprack=True),
        _lw("opentrons_96_tiprack_1000ul", 8, 12, 1000.0, is_tiprack=True),
        _lw("opentrons_96_filtertiprack_200ul", 8, 12, 200.0, is_tiprack=True),
        _lw("opentrons_96_filtertiprack_20ul", 8, 12, 20.0, is_tiprack=True),
        _lw("opentrons_96_filtertiprack_1000ul", 8, 12, 1000.0, is_tiprack=True),
        _lw("opentrons_flex_96_tiprack_50ul", 8, 12, 50.0, is_tiprack=True),
        _lw("opentrons_flex_96_tiprack_200ul", 8, 12, 200.0, is_tiprack=True),
        _lw("opentrons_flex_96_tiprack_1000ul", 8, 12, 1000.0, is_tiprack=True),
        _lw("opentrons_flex_96_filtertiprack_50ul", 8, 12, 50.0, is_tiprack=True),
        _lw("opentrons_flex_96_filtertiprack_200ul", 8, 12, 200.0, is_tiprack=True),
        _lw("opentrons_flex_96_filtertiprack_1000ul", 8, 12, 1000.0, is_tiprack=True),
    )
}

# Mixed tube rack: 6 x 15 mL tubes (columns 1-2) and 4 x 50 mL tubes (columns 3-4).
FALCON_4X50_6X15_WELLS: tuple[tuple[str, int, int, float], ...] = (
    ("A1", 0, 0, 15000.0), ("B1", 1, 0, 15000.0), ("C1", 2, 0, 15000.0),
    ("A2", 0, 1, 15000.0), ("B2", 1, 1, 15000.0), ("C2", 2, 1, 15000.0),
    ("A3", 0, 2, 50000.0), ("B3", 1, 2, 50000.0),
    ("A4", 0, 3, 50000.0), ("B4", 1, 3, 50000.0),
)


@dataclass(frozen=True)
class PipetteDef:
    """Volume range, channel count and default flow rates (uL/s) of one pipette model."""

    model: str
    min_volume: float
    max_volume: float
    channels: int = 1
    aspirate_rate: float = 92.86
    dispense_rate: float = 92.86
    blow_out_rate: float = 92.86


STANDARD_PIPETTES: dict[str, PipetteDef] = {
    p.model: p
    for p in (
        PipetteDef("p10_single", 1.0, 10.0, 1, 5.0, 10.0, 1000.0),
        PipetteDef("p10_multi", 1.0, 10.0, 8, 5.0, 10.0, 1000.0),
        PipetteDef("p20_single_gen2", 1.0, 20.0, 1, 7.56, 7.56, 7.56),
        PipetteDef("p20_multi_gen2", 1.0, 20.0, 8, 7.6, 7.6, 7.6),
        PipetteDef("p50_single", 5.0, 50.0, 1, 25.0, 50.0, 1000.0),
        PipetteDef("p50_multi", 5.0, 50.0, 8, 25.0, 50.0, 1000.0),
        PipetteDef("p300_single", 30.0, 300.0, 1, 150.0, 300.0, 1000.0),
        PipetteDef("p300_multi", 30.0, 300.0, 8, 150.0, 300.0, 1000.0),
        PipetteDef("p300_single_gen2", 20.0, 300.0, 1, 92.86, 92.86, 92.86),
        PipetteDef("p300_multi_gen2", 20.0, 300.0, 8, 94.0, 94.0, 94.0),
        PipetteDef("p1000_single", 100.0, 1000.0, 1, 500.0, 1000.0, 1000.0),
        PipetteDef("p1000_single_gen2", 100.0, 1000.0, 1, 274.7, 274.7, 274.7),
        PipetteDef("flex_1channel_50", 5.0, 50.0, 1, 35.0, 57.0, 57.0),
        PipetteDef("flex_1channel_1000", 5.0, 1000.0, 1, 716.0, 716.0, 716.0),
        PipetteDef("flex_8channel_50", 5.0, 50.0, 8, 35.0, 57.0, 57.0),
        PipetteDef("flex_8channel_1000", 5.0, 1000.0, 8, 716.0, 716.0, 716.0),
    )
}


@dataclass(frozen=True)
class LiquidClassSpec:
    """Calibrated rheology profile scaling pipette flow rates, air gaps, and settle delays."""

    name: str
    aspirate_scale: float
    dispense_scale: float
    air_gap_fraction: float = 0.0
    min_air_gap_ul: float = 0.0
    max_air_gap_ul: float = 0.0
    touch_tip: bool = False
    aspirate_delay_s: float = 0.0


LIQUID_CLASS_CATALOG: dict[str, LiquidClassSpec] = {
    "aqueous": LiquidClassSpec(
        name="aqueous",
        aspirate_scale=1.0,
        dispense_scale=1.0,
        air_gap_fraction=0.0,
        min_air_gap_ul=0.0,
        max_air_gap_ul=0.0,
        touch_tip=False,
        aspirate_delay_s=0.0,
    ),
    "viscous_glycerol": LiquidClassSpec(
        name="viscous_glycerol",
        aspirate_scale=0.25,
        dispense_scale=0.30,
        air_gap_fraction=0.0,
        min_air_gap_ul=0.0,
        max_air_gap_ul=0.0,
        touch_tip=True,
        aspirate_delay_s=2.0,
    ),
    "volatile_ethanol": LiquidClassSpec(
        name="volatile_ethanol",
        aspirate_scale=0.60,
        dispense_scale=0.85,
        air_gap_fraction=0.10,
        min_air_gap_ul=2.0,
        max_air_gap_ul=20.0,
        touch_tip=False,
        aspirate_delay_s=0.2,
    ),
    "serum": LiquidClassSpec(
        name="serum",
        aspirate_scale=0.50,
        dispense_scale=0.50,
        air_gap_fraction=0.0,
        min_air_gap_ul=0.0,
        max_air_gap_ul=0.0,
        touch_tip=True,
        aspirate_delay_s=0.5,
    ),
}

LIQUID_CLASS_ALIASES: dict[str, str] = {
    "glycerol_80pct": "viscous_glycerol",
    "ethanol_volatile": "volatile_ethanol",
    "dmso": "serum",
    "fragile_cells": "serum",
}

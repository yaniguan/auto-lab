"""Opentrons views of the shared labware, pipette and liquid-class tables in ``autolab.core``."""

from __future__ import annotations

import re
from typing import Any

from autolab.core.labware import (
    FALCON_4X50_6X15,
    FALCON_4X50_6X15_WELLS,
    LIQUID_CLASS_ALIASES,
    LIQUID_CLASS_CATALOG,
    STANDARD_LABWARE,
    STANDARD_PIPETTES,
    LiquidClassSpec,
)
from autolab.core.labware import row_label as row_index_to_label
from autolab.hardware.opentrons.models import (
    DeckSlot,
    LabwareSpec,
    PipetteConfig,
    PipetteSpec,
    RheologySpec,
)

__all__ = ["LIQUID_CLASS_CATALOG", "LiquidClassSpec", "row_index_to_label"]


def _grid_spec(
    load_name: str,
    rows: int,
    cols: int,
    max_volume: float,
    *,
    is_tiprack: bool = False,
    touch_tip_disabled: bool = False,
) -> LabwareSpec:
    wells: list[str] = []
    well_grid: dict[str, tuple[int, int]] = {}
    for col in range(cols):
        for row in range(rows):
            name = f"{row_index_to_label(row)}{col + 1}"
            wells.append(name)
            well_grid[name] = (row, col)
    return LabwareSpec(
        load_name=load_name,
        wells=tuple(wells),
        well_grid=well_grid,
        max_volume=max_volume,
        is_tiprack=is_tiprack,
        well_volumes={w: max_volume for w in wells},
        touch_tip_disabled=touch_tip_disabled,
    )


def _falcon_4x50_6x15_spec() -> LabwareSpec:
    return LabwareSpec(
        load_name=FALCON_4X50_6X15,
        wells=tuple(name for name, _, _, _ in FALCON_4X50_6X15_WELLS),
        well_grid={name: (r, c) for name, r, c, _ in FALCON_4X50_6X15_WELLS},
        max_volume=50000.0,
        is_tiprack=False,
        well_volumes={name: vol for name, _, _, vol in FALCON_4X50_6X15_WELLS},
    )


LABWARE_CATALOG: dict[str, LabwareSpec] = {
    name: (
        _falcon_4x50_6x15_spec()
        if name == FALCON_4X50_6X15
        else _grid_spec(
            name,
            d.rows,
            d.cols,
            d.max_volume_ul,
            is_tiprack=d.is_tiprack,
            touch_tip_disabled=d.touch_tip_disabled,
        )
    )
    for name, d in STANDARD_LABWARE.items()
}


PIPETTE_CATALOG: dict[str, PipetteSpec] = {
    m: PipetteSpec(m, p.min_volume, p.max_volume, p.channels, p.aspirate_rate, p.dispense_rate, p.blow_out_rate)
    for m, p in STANDARD_PIPETTES.items()
}



def normalize_liquid_class_name(name: str) -> str | None:
    """Resolve canonical liquid-class profile name (`aqueous | viscous_glycerol | volatile_ethanol | serum`)."""
    token = name.strip()
    if token in LIQUID_CLASS_CATALOG:
        return token
    return LIQUID_CLASS_ALIASES.get(token)


def build_rheology_spec(
    pip: PipetteConfig,
    volume_ul: float,
    *,
    liquid_class: str = "aqueous",
    aspirate_flow_rate: float | None = None,
    dispense_flow_rate: float | None = None,
    air_gap_ul: float | None = None,
    touch_tip: bool | None = None,
    aspirate_delay_s: float | None = None,
    allow_air_gap: bool = True,
) -> RheologySpec:
    """Compute calibrated `RheologySpec` for `pip` and `volume_ul` under `liquid_class`."""
    canonical = normalize_liquid_class_name(liquid_class)
    if canonical is None:
        raise ValueError(f"Unknown liquid_class {liquid_class!r}")
    profile = LIQUID_CLASS_CATALOG[canonical]

    asp_rate = (
        round(max(0.5, pip.spec.nominal_aspirate_rate * profile.aspirate_scale), 2)
        if aspirate_flow_rate is None
        else round(aspirate_flow_rate, 4)
    )
    disp_rate = (
        round(max(0.5, pip.spec.nominal_dispense_rate * profile.dispense_scale), 2)
        if dispense_flow_rate is None
        else round(dispense_flow_rate, 4)
    )

    if not allow_air_gap:
        resolved_air_gap = 0.0
    elif air_gap_ul is not None:
        resolved_air_gap = round(air_gap_ul, 4)
    elif profile.air_gap_fraction > 0.0:
        raw_ag = min(
            profile.max_air_gap_ul,
            max(profile.min_air_gap_ul, volume_ul * profile.air_gap_fraction),
        )
        max_headroom = max(0.0, pip.effective_max_volume - pip.spec.min_volume)
        resolved_air_gap = round(min(raw_ag, max_headroom * 0.5), 2)
    else:
        resolved_air_gap = 0.0

    resolved_touch = profile.touch_tip if touch_tip is None else bool(touch_tip)
    resolved_delay = (
        profile.aspirate_delay_s if aspirate_delay_s is None else round(aspirate_delay_s, 4)
    )
    return RheologySpec(
        liquid_class=canonical,
        aspirate_flow_rate=asp_rate,
        dispense_flow_rate=disp_rate,
        air_gap_ul=resolved_air_gap,
        touch_tip=resolved_touch,
        aspirate_delay_s=resolved_delay,
    )


DEFAULT_API_LEVEL = "2.16"
FLEX_DEFAULT_API_LEVEL = "2.18"
DEFAULT_FLEX_TRASH_SLOT = "A3"

FLEX_WORKING_SLOTS: frozenset[str] = frozenset(
    f"{row}{col}" for row in ("A", "B", "C", "D") for col in (1, 2, 3)
)
FLEX_STAGING_SLOTS: frozenset[str] = frozenset(
    f"{row}4" for row in ("A", "B", "C", "D")
)
FLEX_ALL_SLOTS: frozenset[str] = FLEX_WORKING_SLOTS | FLEX_STAGING_SLOTS

_FLEX_SLOT_RE = re.compile(r"^([A-D])([1-4])$")


def is_flex_pipette(model: str) -> bool:
    """Return True if a pipette model belongs to the Opentrons Flex instrument family."""
    return model.startswith("flex_")


def is_flex_tiprack(load_name: str) -> bool:
    """Return True if a tip-rack load name belongs to the Opentrons Flex tip family."""
    return load_name.startswith("opentrons_flex_")


def is_valid_flex_slot(slot: Any, *, allow_staging: bool = True) -> bool:
    """Return True if `slot` is a canonical Opentrons Flex deck coordinate ('A1'..'D3' or 'A4'..'D4')."""
    if not isinstance(slot, str):
        return False
    allowed = FLEX_ALL_SLOTS if allow_staging else FLEX_WORKING_SLOTS
    return slot in allowed


def deck_slot_sort_key(slot: DeckSlot) -> tuple[int, int, int, str]:
    """Deterministic sort key ordering OT-2 integer slots (1..11) then Flex coordinates (A1..D4)."""
    if isinstance(slot, int) and not isinstance(slot, bool):
        return (0, slot, 0, "")
    s = str(slot)
    match = _FLEX_SLOT_RE.match(s)
    if match:
        row_ch, col_s = match.groups()
        return (1, ord(row_ch) - ord("A"), int(col_s), s)
    return (2, 0, 0, s)


def is_tip_rack_compatible(pip_spec: PipetteSpec, rack_spec: LabwareSpec) -> bool:
    """Return True if a tip rack's nozzle/volume family matches the pipette."""
    if not rack_spec.is_tiprack:
        return False
    pip_flex = is_flex_pipette(pip_spec.model)
    rack_flex = is_flex_tiprack(rack_spec.load_name)
    if pip_flex != rack_flex:
        return False
    tip_vol = rack_spec.max_volume
    if pip_flex:
        if pip_spec.max_volume <= 50.0:
            return abs(tip_vol - 50.0) <= 1e-6
        return 50.0 <= tip_vol <= 1000.0
    if pip_spec.max_volume <= 20.0:
        return 1.0 <= tip_vol <= 20.0
    if pip_spec.max_volume <= 300.0:
        return 50.0 <= tip_vol <= 300.0
    return tip_vol > 300.0


def expected_tip_family_description(pip_spec: PipetteSpec) -> str:
    """Return human-readable compatible tip-rack volume range for error diagnostics."""
    if is_flex_pipette(pip_spec.model):
        if pip_spec.max_volume <= 50.0:
            return "Opentrons Flex 50 uL"
        return "Opentrons Flex 50-1000 uL"
    if pip_spec.max_volume <= 20.0:
        return "10-20 uL"
    if pip_spec.max_volume <= 300.0:
        return "50-300 uL (e.g. 200 uL filter or 300 uL standard)"
    return "1000 uL"


def get_labware_spec(load_name: str) -> LabwareSpec | None:
    """Return a LabwareSpec for a standard Opentrons labware load name."""
    if load_name in LABWARE_CATALOG:
        return LABWARE_CATALOG[load_name]
    try:
        from opentrons_shared_data.errors import PythonException
        from opentrons_shared_data.labware import load_definition
    except ImportError:
        return None
    defn: dict[str, Any] | None = None
    load_fn: Any = load_definition
    try:
        defn = dict(load_fn(load_name))
    except TypeError:
        for version in (3, 2, 1):
            try:
                defn = dict(load_fn(load_name, version))
                break
            except (FileNotFoundError, KeyError, ValueError, PythonException):
                continue
    except (FileNotFoundError, KeyError, ValueError, PythonException):
        return None
    if defn is None:
        return None
    wells: list[str] = []
    well_grid: dict[str, tuple[int, int]] = {}
    for col_idx, col_wells in enumerate(defn["ordering"]):
        for row_idx, well_name in enumerate(col_wells):
            wells.append(well_name)
            well_grid[well_name] = (row_idx, col_idx)
    well_volumes = {
        w: float(defn["wells"][w]["totalLiquidVolume"]) for w in wells
    }
    params = defn["parameters"]
    is_tiprack = bool(params["isTiprack"])
    quirks = params.get("quirks", [])
    touch_tip_disabled = isinstance(quirks, list) and "touchTipDisabled" in quirks
    if not well_volumes:
        max_volume = 0.0
    elif is_tiprack:
        max_volume = min(well_volumes.values())
    else:
        max_volume = max(well_volumes.values())
    return LabwareSpec(
        load_name=load_name,
        wells=tuple(wells),
        well_grid=well_grid,
        max_volume=max_volume,
        is_tiprack=is_tiprack,
        well_volumes=well_volumes,
        touch_tip_disabled=touch_tip_disabled,
    )


def get_pipette_spec(model: str) -> PipetteSpec | None:
    """Return a PipetteSpec for a standard Opentrons pipette model."""
    return PIPETTE_CATALOG.get(model)


def parse_api_level(api_level: str) -> tuple[int, int]:
    """Split an 'X.Y' API level string into an integer (major, minor) tuple."""
    major, minor = api_level.split(".")
    return int(major), int(minor)


def installed_max_api_level() -> tuple[int, int] | None:
    """Return the highest API level the installed opentrons supports, or None."""
    try:
        from opentrons.protocol_api import MAX_SUPPORTED_VERSION
    except ImportError:
        return None
    return int(MAX_SUPPORTED_VERSION.major), int(MAX_SUPPORTED_VERSION.minor)

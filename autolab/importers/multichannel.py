"""Per-channel lane expansion for protocols that mix 1-channel and 8-channel pipettes.

The base importer models an 8-channel-only protocol "per nozzle" (it tracks the row-A well and
divides trough capacity by 8). That shortcut is unsound once a 1-channel pipette shares the
deck, because the 1-channel pipette can touch rows B-H that the per-nozzle model never tracks,
so those protocols are rejected with `mixed_single_and_multichannel_pipettes`.

`expand_mixed_multichannel_runlog` rewrites such a runlog so that every 8-channel tip cycle
(`pick_up_tip` .. `drop_tip`) becomes 8 single-channel lanes, one per channel:

- lane `k` acts on row `k` of the addressed column (8-row plates), on every other row starting
  at the addressed row (16-row 384-well plates), or on the same well for all lanes (1-row
  troughs, which therefore receive 8 separate draws of the per-channel volume);
- every lane keeps the per-channel volume, so each channel is checked against the pipette
  range, the source dead volume and the destination capacity on its own well;
- lanes of one tip cycle are emitted one after another. Each lane has its own tip, and lanes
  only interact through shared trough wells, whose totals do not depend on lane order.

Anything the expansion cannot place on a well grid (other row counts, other pipettes or module
commands inside an 8-channel tip cycle, unexpanded composite transfers) raises
`UnsupportedProtocolStepError` instead of being dropped.
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from autolab.importers.opentrons_runlog import (
    DISPENSE_HEIGHT_KEY,
    UnsupportedProtocolStepError,
    _build_command_tree,
    _classify_node,
    _dispense_height_class,
    _extract_instrument_info,
    _is_disposal_object,
    _RunlogNode,
)

N_CHANNELS = 8

_COMPOSITE_KINDS = frozenset(
    {
        "COMPOSITE_TRANSFER",
        "TRANSFER",
        "DISTRIBUTE",
        "CONSOLIDATE",
        "TRANSFER_WITH_LIQUID_CLASS",
        "DISTRIBUTE_WITH_LIQUID_CLASS",
        "CONSOLIDATE_WITH_LIQUID_CLASS",
    }
)
# Instrument-free commands that may sit inside an 8-channel tip cycle; they are kept once (lane 0).
_LANE_SAFE_GLOBAL_KINDS = frozenset({"COMMENT", "DELAY", "HOME", "RESUME", "TASK_SYNC"})
_LIQUID_KINDS = frozenset({"ASPIRATE", "DISPENSE", "MIX", "AIR_GAP"})
_WELL_NAME_RE = re.compile(r"^(?P<row>[A-Z]{1,2})(?P<col>\d{1,2})$")
_LOCATION_KEYS = ("location", "aspirate_start_location")
# Commands whose location is a liquid target that each channel reaches in its own well
_LANE_SHIFTED_KINDS = frozenset(
    {"ASPIRATE", "DISPENSE", "DISPENSE_IN_DISPOSAL_LOCATION", "BLOW_OUT", "BLOW_OUT_IN_DISPOSAL_LOCATION", "MIX"}
)


def _row_index(row: str) -> int:
    idx = 0
    for ch in row:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def _row_name(idx: int) -> str:
    out = ""
    idx += 1
    while idx > 0:
        idx, rem = divmod(idx - 1, 26)
        out = chr(ord("A") + rem) + out
    return out


def _lane_rows(start_row: int, n_rows: int, where: str) -> list[int]:
    if n_rows == 1:
        return [0] * N_CHANNELS
    if n_rows == N_CHANNELS and start_row == 0:
        return list(range(N_CHANNELS))
    if n_rows == 2 * N_CHANNELS and start_row in (0, 1):
        return [start_row + 2 * k for k in range(N_CHANNELS)]
    raise UnsupportedProtocolStepError(
        "multichannel_unsupported_labware_geometry",
        f"8-channel head addressed row {start_row} of a {n_rows}-row labware at {where}",
    )


def lane_locations(loc: Any) -> list[Any]:
    """Return the 8 per-channel targets of an 8-channel command addressed at `loc`."""
    if loc is None:
        raise UnsupportedProtocolStepError("missing_well_location", "8-channel command without a location")
    if _is_disposal_object(loc):
        return [loc] * N_CHANNELS

    if isinstance(loc, Mapping):
        m = _WELL_NAME_RE.match(str(loc.get("well", "")))
        if not m:
            raise UnsupportedProtocolStepError("unrecognized_location_object", f"Cannot resolve well from {loc!r}")
        rows = _lane_rows(_row_index(m.group("row")), int(loc.get("rows", N_CHANNELS)), repr(loc))
        return [{**loc, "well": f"{_row_name(r)}{m.group('col')}"} for r in rows]

    well = loc
    if not hasattr(loc, "well_name"):
        holder = getattr(loc, "labware", None)
        try:
            well = holder.as_well()
        except Exception as exc:
            raise UnsupportedProtocolStepError(
                "non_well_location_target", f"8-channel location does not point to a well: {loc!r}"
            ) from exc
    labware = getattr(well, "parent", None)
    try:
        columns = labware.columns()
    except Exception as exc:
        raise UnsupportedProtocolStepError(
            "multichannel_unsupported_labware_geometry", f"Cannot read columns of {labware!r}"
        ) from exc
    for column in columns:
        names = [str(w.well_name) for w in column]
        if str(well.well_name) in names:
            rows = _lane_rows(names.index(str(well.well_name)), len(column), str(well))
            return [column[r] for r in rows]
    raise UnsupportedProtocolStepError("multichannel_unsupported_labware_geometry", f"{well} not found in its labware columns")


def _subtree_entries(node: _RunlogNode, level: int = 0) -> list[dict[str, Any]]:
    entry: dict[str, Any] = {"level": level, "payload": node.payload}
    if node.name is not None:
        entry["name"] = node.name
    out = [entry]
    for ch in node.children:
        out.extend(_subtree_entries(ch, level + 1))
    return out


def _flatten_units(nodes: Sequence[_RunlogNode]) -> list[_RunlogNode]:
    """Inline composite transfers (the importer only visits their children) into atomic units."""
    out: list[_RunlogNode] = []
    for node in nodes:
        if _classify_node(node) in _COMPOSITE_KINDS and node.children:
            out.extend(_flatten_units(node.children))
        else:
            out.append(node)
    return out


def _unit_mount(node: _RunlogNode) -> tuple[str | None, int]:
    inst = node.payload.get("instrument")
    if inst is None:
        return None, 0
    mount, _, _, _, ch = _extract_instrument_info(inst)
    return mount, ch


def _lane_proxy(inst: Any) -> dict[str, Any]:
    mount, model, min_v, max_v, _ = _extract_instrument_info(inst)
    return {"mount": mount, "model": model, "min_volume": min_v, "max_volume": max_v, "channels": 1}


def _with_lane_proxy(node: _RunlogNode) -> list[dict[str, Any]]:
    out = []
    for entry in _subtree_entries(node):
        payload = dict(entry["payload"])
        if "instrument" in payload:
            payload["instrument"] = _lane_proxy(payload["instrument"])
        out.append({**entry, "payload": payload})
    return out


def _lane_entries(node: _RunlogNode, tag_dispense_height: bool) -> list[list[dict[str, Any]]]:
    """Return `N_CHANNELS` copies of a unit's runlog entries, one per channel lane."""
    kind = _classify_node(node)
    entries = _subtree_entries(node)
    lanes: list[list[dict[str, Any]]] = [[] for _ in range(N_CHANNELS)]
    for entry in entries:
        payload = dict(entry["payload"])
        if "instrument" in payload:
            payload["instrument"] = _lane_proxy(payload["instrument"])
        if tag_dispense_height and entry is entries[0] and kind == "DISPENSE":
            payload[DISPENSE_HEIGHT_KEY] = _dispense_height_class(entry["payload"])
        shifted = {
            key: lane_locations(payload[key])
            for key in _LOCATION_KEYS
            if key in payload and kind in _LANE_SHIFTED_KINDS
        }
        for k in range(N_CHANNELS):
            lane_payload = dict(payload)
            for key, targets in shifted.items():
                lane_payload[key] = targets[k]
            lanes[k].append({**entry, "payload": lane_payload})
    return lanes


def expand_mixed_multichannel_runlog(
    runlog: Sequence[Mapping[str, Any]], *, tag_dispense_height: bool = False
) -> list[dict[str, Any]] | None:
    """Lane-expand 8-channel tip cycles when a runlog mixes 1- and 8-channel pipettes.

    Returns `None` (leave the runlog unchanged) unless both pipette kinds are used.
    """
    units = _flatten_units(_build_command_tree(runlog))
    channels = {ch for _, ch in (_unit_mount(u) for u in units) if ch}
    if not (1 in channels and N_CHANNELS in channels):
        return None

    out: list[dict[str, Any]] = []
    i = 0
    while i < len(units):
        unit = units[i]
        mount, ch = _unit_mount(unit)
        kind = _classify_node(unit)
        if ch != N_CHANNELS:
            out.extend(_subtree_entries(unit))
            i += 1
            continue
        if kind in _COMPOSITE_KINDS:
            raise UnsupportedProtocolStepError(
                "unexpanded_multiwell_composite_transfer",
                "8-channel composite transfer has no expanded atomic child commands",
            )
        if kind != "PICK_UP_TIP":
            if kind in _LIQUID_KINDS:
                raise UnsupportedProtocolStepError(
                    "multichannel_liquid_command_without_tip", f"8-channel {kind} outside a tip cycle"
                )
            # Tip-free 8-channel commands (homing, moves, tip return) keep one lane-proxy copy
            out.extend(_with_lane_proxy(unit))
            i += 1
            continue

        # Collect one 8-channel tip cycle: pick_up_tip .. drop_tip of the same mount
        cycle: list[_RunlogNode] = []
        while i < len(units):
            cur = units[i]
            cur_mount, cur_ch = _unit_mount(cur)
            cur_kind = _classify_node(cur)
            if cur_mount is None:
                if cur_kind not in _LANE_SAFE_GLOBAL_KINDS:
                    raise UnsupportedProtocolStepError(
                        "multichannel_cycle_contains_module_command",
                        f"{cur_kind} inside an 8-channel tip cycle cannot be split per channel",
                    )
            elif cur_mount != mount or cur_ch != N_CHANNELS:
                raise UnsupportedProtocolStepError(
                    "multichannel_cycle_interleaves_other_pipette",
                    f"Pipette on {cur_mount!r} acts inside the 8-channel tip cycle of {mount!r}",
                )
            cycle.append(cur)
            i += 1
            if cur_mount == mount and cur_kind in ("DROP_TIP", "DROP_TIP_IN_DISPOSAL_LOCATION", "RETURN_TIP"):
                break

        lanes: list[list[dict[str, Any]]] = [[] for _ in range(N_CHANNELS)]
        for cur in cycle:
            if _unit_mount(cur)[0] is None:
                lanes[0].extend(_subtree_entries(cur))
                continue
            for k, entries in enumerate(_lane_entries(cur, tag_dispense_height)):
                lanes[k].extend(entries)
        for lane in lanes:
            out.extend(lane)
    return out

"""Tests for the capability-typed importer and `REHEARSAL_CAP` kernel (issues #20 and #22)."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import pytest

from autolab.importers.multichannel import expand_mixed_multichannel_runlog, lane_locations
from autolab.importers.opentrons_runlog import ImportCapabilities, UnsupportedProtocolStepError, import_runlog
from autolab.rehearsal_capabilities import (
    check_imported_cap,
    first_failing_step,
    format_rehearsal_cap_tsv,
    py_check_rehearsal_cap,
    replay_cap_rehearsal,
)
from autolab.trust_regime import LeanBatchKernel, py_check_rehearsal

RESULTS_DIR = Path(__file__).resolve().parents[1] / "benchmarks" / "results"


def _pip(mount: str = "left", model: str = "p300_single_gen2", min_v: float = 20.0, max_v: float = 300.0, ch: int = 1) -> dict:
    return {"mount": mount, "model": model, "min_volume": min_v, "max_volume": max_v, "channels": ch}


def _well(slot: str, well: str, *, labware: str = "corning_96_wellplate_360ul_flat", max_volume: float = 360.0, **extra) -> dict:
    return {"slot": slot, "well": well, "labware": labware, "max_volume": max_volume, "module": None, **extra}


def _cmd(inst: dict, text: str, level: int = 0, **payload) -> dict:
    return {"level": level, "payload": {"instrument": inst, "text": text, **payload}}


TRASH = {"kind": "trash"}


def _lean_kernel_or_skip() -> LeanBatchKernel:
    kernel = LeanBatchKernel()
    if not kernel.available:
        if os.environ.get("AUTOLAB_REQUIRE_LEAN") == "1":
            pytest.fail("autolab-lean binary not built (AUTOLAB_REQUIRE_LEAN=1)", pytrace=False)
        pytest.skip("autolab-lean binary not built (run `lake build` in lean/)")
    return kernel


# ---------------------------------------------------------------------------
# Importer lowering (offline mock runlogs)
# ---------------------------------------------------------------------------
def _disposal_blowout_runlog() -> list[dict]:
    inst = _pip()
    src = _well("1", "A1", labware="nest_12_reservoir_15ml", max_volume=15000.0)
    return [
        _cmd(inst, "Picking up tip from A1", location=_well("4", "A1")),
        _cmd(inst, "Aspirating 120.0 uL from A1", volume=120.0, location=src),
        _cmd(inst, "Dispensing 50.0 uL into A1", volume=50.0, location=_well("2", "A1")),
        _cmd(inst, "Dispensing 50.0 uL into A2", volume=50.0, location=_well("2", "A2")),
        _cmd(inst, "Blowing out into Trash Bin", location=TRASH),
        _cmd(inst, "Dropping tip into Trash Bin", location=TRASH),
    ]


def test_default_capabilities_leave_import_unchanged() -> None:
    with pytest.raises(UnsupportedProtocolStepError) as exc:
        import_runlog(_disposal_blowout_runlog(), capabilities=ImportCapabilities())
    assert exc.value.reason == "residual_disposal_volume_blown_out_to_trash"


def test_trash_sink_routes_disposal_volume_blowout_to_waste() -> None:
    imp = import_runlog(_disposal_blowout_runlog(), capabilities=ImportCapabilities(trash_sink=True))
    # The 20 uL residual leaves the source at the aspiration that drew it
    assert imp.steps == [("pick",), ("waste", 1, 200), ("xfer", 1, 2, 500), ("xfer", 1, 3, 500), ("drop",)]
    assert imp.capabilities_used == ("trash_sink",)
    v = check_imported_cap(imp)
    # `deck_total:wasted`: the deck loses exactly the wasted volume
    assert v.allowed and v.extra == f"{sum(w['vol'] for w in imp.wells) - 200}:200"


def test_trash_sink_dispense_into_trash_and_overdraw_fails_closed() -> None:
    inst = _pip()
    src = _well("1", "A1", labware="nest_12_reservoir_15ml", max_volume=15000.0)
    log = [
        _cmd(inst, "Picking up tip from A1", location=_well("4", "A1")),
        _cmd(inst, "Aspirating 100.0 uL from A1", volume=100.0, location=src),
        _cmd(inst, "Dispensing 100.0 uL into Trash Bin", volume=100.0, location=TRASH),
        _cmd(inst, "Dropping tip into Trash Bin", location=TRASH),
    ]
    imp = import_runlog(log, capabilities=ImportCapabilities(trash_sink=True))
    assert imp.steps == [("pick",), ("waste", 1, 1000), ("drop",)]
    log[2] = _cmd(inst, "Dispensing 150.0 uL into Trash Bin", volume=150.0, location=TRASH)
    with pytest.raises(UnsupportedProtocolStepError) as exc:
        import_runlog(log, capabilities=ImportCapabilities(trash_sink=True))
    assert exc.value.reason == "dispense_exceeds_aspirated_barrel_volume"


def test_dispense_height_air_keeps_source_lineage() -> None:
    inst = _pip()
    cells = _well("1", "A1", labware="nest_12_reservoir_15ml", max_volume=15000.0)
    log = [_cmd(inst, "Picking up tip from A1", location=_well("4", "A1"))]
    for dest in ("A1", "A2"):
        log += [
            _cmd(inst, "Aspirating 50.0 uL from A1", volume=50.0, location=cells),
            _cmd(inst, f"Dispensing 50.0 uL into {dest}", volume=50.0, location=_well("2", dest, dispense_height="air")),
        ]
    log.append(_cmd(inst, "Dropping tip into Trash Bin", location=TRASH))
    initial = {("2", "A1"): {"volume_ul": 100.0, "has_buffer": True}, ("2", "A2"): {"volume_ul": 100.0, "has_buffer": True}}
    initial[("1", "A1")] = {"volume_ul": 1000.0, "has_sample": True}

    contact = import_runlog(log, initial_liquids=initial)
    air = import_runlog(log, initial_liquids=initial, capabilities=ImportCapabilities(dispense_height=True))
    assert [st[0] for st in air.steps] == ["pick", "xfera", "xfera", "drop"]
    assert check_imported_cap(air).allowed
    # Without the height class the tip carries destination lineage back into the source
    base = py_check_rehearsal(contact.pip_min, contact.pip_max, contact.proto_hash, contact.failed_hashes, contact.wells, contact.steps)
    assert base.rule == "no_tip_cross_contamination"


def test_same_well_return_replaces_self_transfer() -> None:
    inst = _pip()
    src = _well("1", "A1", labware="nest_12_reservoir_15ml", max_volume=15000.0)
    log = [
        _cmd(inst, "Picking up tip from A1", location=_well("4", "A1")),
        _cmd(inst, "Aspirating 100.0 uL from A1", volume=100.0, location=src),
        _cmd(inst, "Dispensing 100.0 uL into A1", volume=100.0, location=src),  # pre-wet stroke
        _cmd(inst, "Aspirating 100.0 uL from A1", volume=100.0, location=src),
        _cmd(inst, "Dispensing 100.0 uL into A1", volume=100.0, location=_well("2", "A1")),
        _cmd(inst, "Dropping tip into Trash Bin", location=TRASH),
    ]
    base = import_runlog(log)
    assert py_check_rehearsal(base.pip_min, base.pip_max, base.proto_hash, base.failed_hashes, base.wells, base.steps).rule == (
        "distinct_transfer_wells"
    )
    imp = import_runlog(log, capabilities=ImportCapabilities(same_well_return=True))
    assert imp.steps == [("pick",), ("ret", 1, 1000), ("xfer", 1, 2, 1000), ("drop",)]
    assert check_imported_cap(imp).allowed


def test_undeclared_destination_volume_is_reported() -> None:
    inst = _pip()
    log = [
        _cmd(inst, "Picking up tip from A1", location=_well("4", "A1")),
        _cmd(inst, "Aspirating 100.0 uL from A1", volume=100.0, location=_well("1", "A1", labware="nest_12_reservoir_15ml", max_volume=15000.0)),
        _cmd(inst, "Dispensing 100.0 uL into A1", volume=100.0, location=_well("2", "A1")),
        _cmd(inst, "Dropping tip into Trash Bin", location=TRASH),
    ]
    imp = import_runlog(log)
    dest_id = next(wid for wid, label in imp.well_labels.items() if label.startswith("2:"))
    assert imp.undeclared_volume_well_ids == (dest_id,)


# ---------------------------------------------------------------------------
# Multichannel lane expansion
# ---------------------------------------------------------------------------
def _mixed_pipette_runlog() -> list[dict]:
    single, multi = _pip("left"), _pip("right", "p300_multi_gen2", ch=8)
    trough = _well("1", "A1", labware="nest_12_reservoir_15ml", max_volume=15000.0, rows=1)
    return [
        _cmd(multi, "Picking up tip from A1", location=_well("4", "A1", rows=8)),
        _cmd(multi, "Aspirating 50.0 uL from A1", volume=50.0, location=trough),
        _cmd(multi, "Dispensing 50.0 uL into A1", volume=50.0, location=_well("2", "A1", rows=8)),
        _cmd(multi, "Dropping tip into Trash Bin", location=TRASH),
        _cmd(single, "Picking up tip from B1", location=_well("5", "B1")),
        _cmd(single, "Aspirating 20.0 uL from H1", volume=20.0, location=_well("2", "H1")),
        _cmd(single, "Dispensing 20.0 uL into H2", volume=20.0, location=_well("2", "H2")),
        _cmd(single, "Dropping tip into Trash Bin", location=TRASH),
    ]


def test_lane_locations_cover_column_and_trough() -> None:
    lanes = lane_locations(_well("2", "A3", rows=8))
    assert [loc["well"] for loc in lanes] == [f"{r}3" for r in "ABCDEFGH"]
    assert [loc["well"] for loc in lane_locations(_well("2", "B1", rows=16))] == [f"{r}1" for r in "BDFHJLNP"]
    assert all(loc["well"] == "A1" for loc in lane_locations(_well("1", "A1", rows=1)))
    with pytest.raises(UnsupportedProtocolStepError) as exc:
        lane_locations(_well("2", "C1", rows=8))
    assert exc.value.reason == "multichannel_unsupported_labware_geometry"


def test_mixed_pipettes_fail_closed_by_default_and_expand_per_channel() -> None:
    log = _mixed_pipette_runlog()
    with pytest.raises(UnsupportedProtocolStepError) as exc:
        import_runlog(log)
    assert exc.value.reason == "mixed_single_and_multichannel_pipettes"

    assert expand_mixed_multichannel_runlog(log[:4]) is None  # 8-channel only: left to the per-nozzle model
    imp = import_runlog(log, capabilities=ImportCapabilities(expand_multichannel=True))
    assert imp.channel_mode == "8_channel_lanes"
    xfers = [st for st in imp.steps if st[0] == "xfer"]
    assert len(xfers) == 9 and all(st[3] == 500 for st in xfers[:8])
    assert len({st[2] for st in xfers[:8]}) == 8  # one destination well per channel
    assert imp.steps.count(("pick",)) == 9
    assert check_imported_cap(imp).allowed


def test_multichannel_cycle_interleaved_with_other_pipette_fails_closed() -> None:
    log = _mixed_pipette_runlog()
    single = _pip("left")
    log.insert(3, _cmd(single, "Picking up tip from C1", location=_well("5", "C1")))
    with pytest.raises(UnsupportedProtocolStepError) as exc:
        import_runlog(log, capabilities=ImportCapabilities(expand_multichannel=True))
    assert exc.value.reason == "multichannel_cycle_interleaves_other_pipette"


# ---------------------------------------------------------------------------
# REHEARSAL_CAP kernel: Python mirror, base embedding and Lean parity
# ---------------------------------------------------------------------------
def _random_cap_case(rng: random.Random, base_only: bool = False) -> tuple:
    ids = rng.sample(range(1, 6), rng.randint(1, 4))
    wells = []
    for wid in ids:
        cap = rng.choice([1000, 3000])
        vol = rng.choice([0, 300, 1000, cap])
        wells.append(
            {
                "wellId": wid,
                "vol": vol,
                "cap": cap,
                "deadVol": rng.choice([0, 50]),
                "soluteAmt": rng.choice([0, vol // 2]),
                "hasBuffer": rng.random() < 0.5,
                "hasSample": rng.random() < 0.5,
                "frozen": rng.random() < 0.15,
                "sealed": rng.random() < 0.15,
            }
        )
    ops = ["pick", "drop", "xfer", "mix", "inc", "seal", "thaw"]
    if not base_only:
        ops += ["xfera", "xferb", "ret", "waste"] * 2
    wids = ids + [9]
    steps: list[tuple] = [("pick",)]
    for _ in range(rng.randint(0, 10)):
        op = rng.choice(ops)
        if op in ("pick", "drop"):
            steps.append((op,))
        elif op in ("xfer", "xfera", "xferb"):
            steps.append((op, rng.choice(wids), rng.choice(wids), rng.choice([0, 5, 100, 500, 2900, 3500])))
        elif op in ("ret", "waste"):
            steps.append((op, rng.choice(wids), rng.choice([0, 5, 100, 500, 3500])))
        elif op == "mix":
            steps.append((op, rng.choice(wids), rng.choice([100, 500]), rng.randint(0, 2)))
        elif op == "inc":
            steps.append((op, rng.choice(wids), rng.choice([37, 95]), 300))
        else:
            steps.append((op, rng.choice(wids)))
    if rng.random() < 0.8:
        steps.append(("drop",))
    return 100, 3000, rng.randint(1, 20), [rng.randint(1, 20)] if rng.random() < 0.1 else [], wells, steps


def test_base_programs_get_identical_verdicts_from_both_mirrors() -> None:
    rng = random.Random(20)
    for _ in range(3000):
        case = _random_cap_case(rng, base_only=True)
        a, b = py_check_rehearsal(*case), py_check_rehearsal_cap(*case)
        assert (a.allowed, a.rule) == (b.allowed, b.rule), case
        if a.allowed:
            assert b.extra == f"{a.extra}:0"


def test_waste_conserves_deck_plus_wasted_volume() -> None:
    rng = random.Random(22)
    checked = 0
    for _ in range(3000):
        case = _random_cap_case(rng)
        verdict, wmap, wasted = replay_cap_rehearsal(*case)
        if verdict.allowed:
            assert sum(w["vol"] for w in wmap.values()) + wasted == sum(w["vol"] for w in case[4])
            checked += 1
    assert checked > 50


def test_first_failing_step_matches_linear_scan() -> None:
    rng = random.Random(7)
    for _ in range(500):
        case = _random_cap_case(rng)
        found = first_failing_step(*case)
        steps = case[5]
        linear = None
        for k in range(1, len(steps) + 1):
            v = py_check_rehearsal_cap(*case[:5], steps[:k])
            if not v.allowed and v.rule != "tip_dropped_at_end":
                linear = (k - 1, v.rule)
                break
        assert (None if found is None else (found[0], found[1].rule)) == linear


def test_lean_and_python_rehearsal_cap_agree_on_random_programs() -> None:
    kernel = _lean_kernel_or_skip()
    rng = random.Random(2022)
    cases = [_random_cap_case(rng) for _ in range(5000)]
    py = [py_check_rehearsal_cap(*case) for case in cases]
    lean = kernel.eval_lines([format_rehearsal_cap_tsv(*case) for case in cases])
    assert sum((p.allowed, p.rule, p.extra) != (q.allowed, q.rule, q.extra) for p, q in zip(py, lean)) == 0
    rules = {v.rule for v in py}
    for rule in ("valid", "waste_recoverable_volume", "return_sufficient_well_volume", "distinct_transfer_wells"):
        assert rule in rules, rules


# ---------------------------------------------------------------------------
# Committed benchmark results
# ---------------------------------------------------------------------------
def test_capability_rehearsal_results_integrity() -> None:
    res = json.loads((RESULTS_DIR / "opentrons_capability_rehearsal.json").read_text(encoding="utf-8"))
    base_ref = json.loads((RESULTS_DIR / "opentrons_library_rehearsal.json").read_text(encoding="utf-8"))["summary"]
    arms = res["arms"]
    base = arms["baseline"]["summary"]
    # The baseline arm reproduces the published real-protocol rehearsal
    for key in ("n_total", "n_imported", "n_unsupported", "n_allowed", "n_denied"):
        assert base[key] == base_ref[key]
    assert base["audited_false_alarm_rate_pct_among_labeled_denies"] == base_ref["audited_false_alarm_rate_pct"]
    assert sum(1 for tag in res["false_alarm_gap_tags"].values()) == base_ref["audited_false_alarm_count"]
    for name, arm in arms.items():
        s = arm["summary"]
        assert s["lean_python_mirror_mismatches"] == 0, name
        assert s["n_imported"] + s["n_unsupported"] == s["n_total"]
        assert s["n_allowed"] + s["n_denied"] == s["n_imported"]
        assert s["audited_true_hazards_still_denied"] == s["audited_true_hazards_total"], name
        assert sum(arm["unsupported_by_reason"].values()) == s["n_unsupported"]
        assert arm["volume_accounting"]["lowered_exceeds_aspirated"] == 0
        assert arm["volume_accounting"]["checked"] == s["n_imported"]
        assert s["audited_denies_count"] + s["pending_manual_audit_count"] == s["n_denied"]

"""T6 Tier M crosses partitions without experiment semantics; T7 audit records allow and deny."""

from __future__ import annotations

import json

import pytest

from autolab.cross_memory import Tier
from autolab.cross_memory.errors import AccessDenied, IntegrityError
from autolab.cross_memory.machine_state import MachineStateSchemaError, MachineStateStore

MACHINE = "ot2-deck-01"


def test_t6_machine_state_written_by_a_is_read_by_b(lab):
    lab.a.write_machine_state(MACHINE, {
        "deck_epoch": 7,
        "tip_inventory": {"slot_1": 40},
        "contamination_flags": {"slot_3": True},
        "thermal_history": [{"block": "thermal_block", "max_temp_bin_c": 90, "cycles": 2}],
        "calibration_dates": {"pipette_left": "2026-12-30"},
        "wear_counters": {"gripper": 1200},
    })
    state = lab.b.machine_state(MACHINE)
    assert state["deck_epoch"] == 7 and state["contamination_flags"] == {"slot_3": True}
    lab.b.write_machine_state(MACHINE, {"deck_epoch": 8, "contamination_flags": {"slot_3": False}})
    assert lab.a.machine_state(MACHINE)["deck_epoch"] == 8
    state["deck_epoch"] = 99  # returned state is a copy
    assert lab.b.machine_state(MACHINE)["deck_epoch"] == 8


@pytest.mark.parametrize("update", [
    {"reagent": "glycerol_80"},
    {"well_contents": {"A1": "OCC(O)CO"}},
    {"objective": "maximize yield"},
    {"notes": "ran the screen"},
    {"deck_epoch": 3, "notes": "x"},
    {"contamination_flags": {"glycerol spill": True}},
    {"tip_inventory": {"slot_1": "96 tips"}},
    {"deck_epoch": "7"},
    {"deck_epoch": True},
    {"calibration_dates": {"deck": "2026-12-30T10:15"}},
    {"thermal_history": [{"block": "thermal_block", "max_temp_bin_c": 87, "cycles": 1}]},
    {"thermal_history": [{"block": "thermal_block", "max_temp_bin_c": 90, "cycles": 1, "sample": "S-1"}]},
    {"wear_counters": {"pipette_of_tenant_a": 3}},
    {},
    "deck_epoch=7",
])
def test_t6_semantic_or_free_text_writes_are_rejected(lab, update):
    with pytest.raises(MachineStateSchemaError):
        lab.a.write_machine_state(MACHINE, update)
    last = lab.store.audit.events()[-1]
    assert last.action == "machine_write" and last.outcome == "DENY"
    assert lab.b.machine_state(MACHINE) == {}


def test_t6_tier_m_entries_do_not_identify_the_writing_partition(lab, helpers):
    lab.a.write_machine_state(MACHINE, {"deck_epoch": 1})
    history = lab.store.machine.history(MACHINE)
    assert set(history[0]) == {"seq", "machine_id", "fields", "prev_hash", "entry_hash"}
    dumped = json.dumps(history)
    assert helpers.A.tenant_id not in dumped and "agent-a" not in dumped


def test_t6_tier_m_chain_tamper_is_detected(tmp_path):
    path = tmp_path / "machine.jsonl"
    store = MachineStateStore(path)
    store.write(MACHINE, {"deck_epoch": 1})
    store.write(MACHINE, {"deck_epoch": 2})
    lines = path.read_text().splitlines()
    obj = json.loads(lines[0])
    obj["fields"]["deck_epoch"] = 5
    lines[0] = json.dumps(obj)
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(IntegrityError):
        MachineStateStore(path)


def test_t7_audit_records_allow_and_deny(lab, helpers):
    rid = lab.a.write(Tier.EPISODIC, "transcript", {"raw_events": ["aspirate(200, glycerol_80)"]})
    lab.a.get(rid)
    with pytest.raises(AccessDenied):
        lab.b.get(rid)
    events = lab.store.audit.events()
    allow = [e for e in events if e.action == "get" and e.outcome == "ALLOW"]
    deny = [e for e in events if e.action == "get" and e.outcome == "DENY"]
    assert allow and deny
    assert allow[-1].requester == "agent-a" and allow[-1].requester_partition == str(helpers.A)
    assert allow[-1].tier == "T1" and allow[-1].target_partition == str(helpers.A)
    assert deny[-1].requester == "agent-b" and deny[-1].requester_partition == str(helpers.B)
    assert deny[-1].tier == "T1" and "without capability" in deny[-1].reason
    assert lab.store.audit.verify() == (True, "ok")
    assert "glycerol_80" not in json.dumps([e.__dict__ for e in events])


def test_t7_unknown_ids_forged_handles_and_promotions_are_audited(lab):
    with pytest.raises(AccessDenied):
        lab.b.get("0" * 64)
    assert lab.store.audit.events()[-1].reason == "unknown record id"
    ids = lab.seed()
    lab.promote(lab.a, ids["a_cand"])
    actions = [(e.action, e.outcome) for e in lab.store.audit.events()]
    assert ("commit_semantic", "ALLOW") in actions and ("promote", "ALLOW") in actions

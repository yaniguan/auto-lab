"""T1 same-experiment reads work; T2 cross-experiment raw reads are denied by default."""

from __future__ import annotations

import copy
import json
import os
import pickle

import pytest

from autolab.cross_memory import GLOBAL_SEMANTIC_PARTITION, PartitionKey, PartitionKeyError, Tier
from autolab.cross_memory.errors import AccessDenied
from autolab.cross_memory.store import DENIAL_MESSAGE, PartitionedMemoryStore, PartitionHandle, Role

RAW_TIERS = (Tier.WORKING, Tier.EPISODIC, Tier.REFLECTION)


def _seed_all_tiers(handle, reagent="glycerol_80"):
    return {
        Tier.WORKING: handle.write(Tier.WORKING, "deck_plan", {"reagent": reagent, "well": "B7"}),
        Tier.EPISODIC: handle.write(Tier.EPISODIC, "transcript", {"raw_events": [f"aspirate(200, {reagent})"]}),
        Tier.REFLECTION: handle.write(Tier.REFLECTION, "lesson", {"summary": f"{reagent} needs slow aspirate"}),
    }


# --- T1 -------------------------------------------------------------------------------------


def test_t1_handle_reads_its_own_tiers(lab):
    ids = _seed_all_tiers(lab.a)
    for tier, rid in ids.items():
        rec = lab.a.get(rid)
        assert rec.tier is tier and rec.partition == lab.a.partition
        assert [r.record_id for r in lab.a.list(tier)] == [rid]
    assert {r.record_id for r in lab.a} == set(ids.values())
    exported = lab.a.export()
    assert {r["record_id"] for r in exported["records"]} == set(ids.values())


def test_t1_second_handle_on_same_partition_shares_memory(lab, helpers):
    ids = _seed_all_tiers(lab.a)
    again = lab.store.open_partition(helpers.A, "agent-a-restart")
    for rid in ids.values():
        assert again.get(rid).record_id == rid


def test_t1_returned_records_are_copies(lab):
    rid = lab.a.write(Tier.WORKING, "deck_plan", {"wells": ["A1"]})
    rec = lab.a.get(rid)
    rec.payload["wells"].append("TAMPERED")
    rec.payload["new"] = 1
    assert lab.a.get(rid).payload == {"wells": ["A1"]}
    assert lab.store.verify_integrity()[str(lab.a.partition)] == (True, "ok")


# --- T2 -------------------------------------------------------------------------------------


@pytest.fixture(params=["different_tenant", "different_project", "different_campaign"])
def intruder(request, lab, helpers):
    key = {"different_tenant": helpers.B, "different_project": helpers.A_PROJ,
           "different_campaign": helpers.A_SIB}[request.param]
    return lab.store.open_partition(key, "agent-intruder")


def test_t2_get_by_record_id_is_denied(lab, intruder):
    ids = _seed_all_tiers(lab.a)
    for rid in ids.values():
        with pytest.raises(AccessDenied):
            intruder.get(rid)


def test_t2_listing_other_partition_is_denied(lab, intruder):
    _seed_all_tiers(lab.a)
    for tier in RAW_TIERS:
        with pytest.raises(AccessDenied):
            intruder.list(tier, lab.a.partition)


def test_t2_own_listing_iteration_and_export_never_include_other_partition(lab, intruder):
    ids = _seed_all_tiers(lab.a)
    _seed_all_tiers(intruder, reagent="sorbitol_70")
    seen = {r.record_id for t in RAW_TIERS for r in intruder.list(t)} | {r.record_id for r in intruder}
    assert seen.isdisjoint(ids.values())
    dumped = json.dumps(intruder.export())
    assert all(rid not in dumped for rid in ids.values())
    assert "glycerol_80" not in dumped and "sorbitol_70" in dumped
    assert str(lab.a.partition) not in dumped


def test_t2_guessed_ids_and_forbidden_ids_are_indistinguishable(lab, intruder):
    ids = _seed_all_tiers(lab.a)
    with pytest.raises(AccessDenied) as forbidden:
        intruder.get(ids[Tier.EPISODIC])
    with pytest.raises(AccessDenied) as unknown:
        intruder.get(os.urandom(32).hex())
    assert str(forbidden.value) == str(unknown.value) == DENIAL_MESSAGE
    for bogus in (None, 17, "", "../../etc/passwd", {"record_id": ids[Tier.WORKING]}):
        with pytest.raises(AccessDenied):
            intruder.get(bogus)


def test_t2_handles_and_store_refuse_serialization(lab):
    _seed_all_tiers(lab.a)
    for obj in (lab.a, lab.store):
        with pytest.raises(TypeError):
            pickle.dumps(obj)
        with pytest.raises(TypeError):
            copy.deepcopy(obj)
    assert "glycerol" not in repr(lab.store) and "glycerol" not in repr(lab.a)


def test_t2_default_is_deny_without_grant_and_grant_is_tier1_only(lab, helpers):
    ids = _seed_all_tiers(lab.a)
    sib = lab.store.open_partition(helpers.A_SIB, "agent-sib")
    with pytest.raises(AccessDenied):
        sib.get(ids[Tier.EPISODIC])
    lab.store.grant_episodic(helpers.A, helpers.A_SIB)
    assert sib.get(ids[Tier.EPISODIC]).record_id == ids[Tier.EPISODIC]
    assert [r.record_id for r in sib.list(Tier.EPISODIC, helpers.A)] == [ids[Tier.EPISODIC]]
    with pytest.raises(AccessDenied):  # Tier 0 still needs an exact match
        sib.get(ids[Tier.WORKING])
    with pytest.raises(AccessDenied):  # grants are directional
        lab.a.list(Tier.EPISODIC, helpers.A_SIB)
    lab.store.revoke_episodic(helpers.A, helpers.A_SIB)
    with pytest.raises(AccessDenied):
        sib.get(ids[Tier.EPISODIC])


@pytest.mark.parametrize("grantee_name", ["A_PROJ", "B"])
def test_t2_tier1_grants_cannot_cross_project_or_tenant(lab, helpers, grantee_name):
    with pytest.raises(PermissionError):
        lab.store.grant_episodic(helpers.A, getattr(helpers, grantee_name))


def test_t2_staging_role_allows_same_tenant_tier2_only(lab, helpers):
    ids = _seed_all_tiers(lab.a)
    reviewer = lab.store.open_partition(helpers.A_PROJ, "reviewer", roles=[Role.STAGING_REVIEWER])
    assert reviewer.get(ids[Tier.REFLECTION]).record_id == ids[Tier.REFLECTION]
    for tier in (Tier.WORKING, Tier.EPISODIC):
        with pytest.raises(AccessDenied):
            reviewer.get(ids[tier])
    foreign = lab.store.open_partition(helpers.B, "reviewer-b", roles=[Role.STAGING_REVIEWER])
    with pytest.raises(AccessDenied):
        foreign.get(ids[Tier.REFLECTION])


def test_t2_exception_inside_access_check_denies(lab, monkeypatch):
    ids = _seed_all_tiers(lab.a)

    def boom(*args, **kwargs):
        raise RuntimeError("policy backend down")

    monkeypatch.setattr(lab.store, "_policy", boom)
    with pytest.raises(AccessDenied):
        lab.a.get(ids[Tier.WORKING])  # even the owner is denied when the check fails
    last = lab.store.audit.events()[-1]
    assert last.outcome == "DENY" and "RuntimeError" in last.reason


def test_t2_audit_failure_denies(lab, monkeypatch):
    ids = _seed_all_tiers(lab.a)

    def broken_append(**kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(lab.store.audit, "append", broken_append)
    with pytest.raises(AccessDenied):
        lab.a.get(ids[Tier.WORKING])


def test_t2_forged_foreign_closed_and_mutated_handles_are_denied(lab, helpers):
    ids = _seed_all_tiers(lab.a)
    forged = PartitionHandle(lab.store, "deadbeef", "00" * 32, helpers.A, "evil")
    with pytest.raises(AccessDenied):
        forged.get(ids[Tier.WORKING])
    other_store = PartitionedMemoryStore()
    foreign = other_store.open_partition(helpers.A, "agent-a")
    with pytest.raises(AccessDenied):
        lab.store._get(foreign, ids[Tier.WORKING])
    with pytest.raises(AttributeError):
        lab.b._partition = helpers.A  # type: ignore[misc]
    intruder = lab.store.open_partition(helpers.B, "agent-b2")
    object.__setattr__(intruder, "_partition", helpers.A)  # bypass immutability: still bound to B
    with pytest.raises(AccessDenied):
        intruder.get(ids[Tier.WORKING])
    lab.a.close()
    with pytest.raises(AccessDenied):
        lab.a.get(ids[Tier.WORKING])


def test_t2_malformed_or_reserved_targets_are_denied(lab, helpers):
    _seed_all_tiers(lab.a)
    for target in ("t-alpha/p-viscous/c-001", {"tenant_id": "t-alpha"}, GLOBAL_SEMANTIC_PARTITION):
        with pytest.raises(AccessDenied):
            lab.b.list(Tier.WORKING, target)
    with pytest.raises(AccessDenied):
        lab.b.list("T9")
    with pytest.raises(PartitionKeyError):
        lab.store.open_partition(GLOBAL_SEMANTIC_PARTITION, "agent")
    with pytest.raises(PartitionKeyError):
        lab.store.open_partition(PartitionKey("t", "p", "c"), "Bad Requester")


def test_t2_handles_cannot_write_tier3_or_gate_records(lab):
    with pytest.raises(AccessDenied):
        lab.a.write(Tier.SEMANTIC, "semantic_invariant", {"x": 1})
    with pytest.raises(AccessDenied):
        lab.a.write(Tier.MACHINE, "machine", {"deck_epoch": 1})
    with pytest.raises(AccessDenied):
        lab.a.write(Tier.REFLECTION, "gate_evaluation", {"concept_id": "x", "clauses": {}})
    assert lab.a.semantic() == []

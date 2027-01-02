"""Regression tests for cross-experiment memory security, isolation, and durability fixes."""

from __future__ import annotations

import concurrent.futures
import json
import os
import threading
import time

import pytest

from autolab.cross_memory import CausalValidity, PartitionKey, PartitionKeyError, Tier, user_partition
from autolab.cross_memory.audit import ALLOW, AuditLog
from autolab.cross_memory.errors import AccessDenied, IntegrityError, ReceiptError
from autolab.cross_memory.gate import (
    GateConfig,
    ReplicationEvidence,
    ReplicationRun,
    SimulatorDerivation,
)
from autolab.cross_memory.machine_state import MachineStateSchemaError, MachineStateStore, validate_machine_state
from autolab.cross_memory.partition import validate_identifier
from autolab.cross_memory.scrub import coarsen_range, is_coarse_scalar, is_on_bin_grid, scrub_candidate
from autolab.cross_memory.store import PartitionedMemoryStore


# --- Bug 1: G9 k-anonymity bypasses ---------------------------------------------------------


def test_bug1_empty_reagents_denied_in_g9_and_commit_semantic(lab, helpers):
    lab.seed()
    for bad_reagents in ([], None):
        cand = helpers.make_candidate(
            helpers.A_IDENTITIES,
            statement="Dead volume scales with log viscosity in air-displacement pipettes.",
            reagents=bad_reagents,
        )
        cid = lab.a.stage_candidate(cand)
        out = lab.promote(lab.a, cid)
        assert not out.promoted
        assert out.evaluation.first_violated_clause == "G9"
        g9 = out.evaluation.clause("G9")
        assert not g9.passed
        assert g9.details.get("k_anonymity") is not None
        assert g9.details.get("k_anonymity_met") is False

    # Defense in depth: even with a minted receipt, empty reagent_classes cannot commit to Tier 3.
    cand = helpers.make_candidate(
        helpers.A_IDENTITIES,
        statement="Dead volume scales with log viscosity in air-displacement pipettes.",
        reagents=[],
    )
    cid = lab.a.stage_candidate(cand)
    inv = lab.a.prepare_promotion(cid)["invariant"]
    assert inv["reagent_classes"] == []
    receipt = lab.store._mint_receipt(cid, inv, "ab" * 32, CausalValidity.MECHANISTIC_DERIVED)
    with pytest.raises(ReceiptError):
        lab.store.commit_semantic(
            receipt,
            {"invariant": inv, "causal_validity": "MECHANISTIC_DERIVED", "gate_hash": "ab" * 32, "evidence_summary": {}},
        )


def test_bug1_unverified_drafts_and_failed_candidates_do_not_satisfy_k_anonymity(helpers):
    lab = helpers.Lab(PartitionedMemoryStore(gate=helpers.make_gate()))
    a_cand = lab.a.stage_candidate(helpers.make_candidate(["glycerol_80", "peg_400"]))

    # Tenant B stages 4 reagents with ZERO recorded evidence: must NOT count.
    b_draft = lab.b.stage_candidate(
        helpers.make_candidate(["sorbitol_70", "xylitol_40", "mannitol_20", "erythritol_10"])
    )
    out = lab.promote(lab.a, a_cand)
    assert not out.promoted and out.evaluation.first_violated_clause == "G9"

    # Tenant B records failing evidence (insufficient replication G5): still must NOT count.
    bad_ev = helpers.full_evidence(
        replication=ReplicationEvidence((ReplicationRun("r1", 1, "op-1"), ReplicationRun("r2", 2, "op-2")))
    )
    lab.record(lab.b, b_draft, bad_ev)
    out_failed_ev = lab.promote(lab.a, a_cand)
    assert not out_failed_ev.promoted and out_failed_ev.evaluation.first_violated_clause == "G9"

    # Once tenant B records valid G1-G7 evidence, those verified members count and A promotes.
    lab.record(lab.b, b_draft, helpers.full_evidence())
    out_ok = lab.promote(lab.a, a_cand)
    assert out_ok.promoted


def test_bug1_same_tenant_sibling_campaign_and_project_sybil_denied(helpers):
    lab = helpers.Lab(PartitionedMemoryStore(gate=helpers.make_gate()))
    a_cand = lab.a.stage_candidate(helpers.make_candidate(["glycerol_80"]))

    # Single tenant opens sibling campaign and sibling project and stages fabricated reagents.
    sib = lab.store.open_partition(helpers.A_SIB, "agent-sib")
    proj = lab.store.open_partition(helpers.A_PROJ, "agent-proj")
    sib_cand = sib.stage_candidate(helpers.make_candidate(["fake_1", "fake_2", "fake_3", "fake_4"]))
    proj_cand = proj.stage_candidate(helpers.make_candidate(["fake_5", "fake_6"]))

    # Zero-evidence sibling drafts denied.
    out_draft = lab.promote(lab.a, a_cand)
    assert not out_draft.promoted and out_draft.evaluation.first_violated_clause == "G9"

    # Even with valid evidence recorded in sibling campaign/project of the SAME tenant,
    # distinct tenant count is still 1 < k_min_partitions (2), so G9 MUST deny.
    lab.record(sib, sib_cand, helpers.full_evidence())
    lab.record(proj, proj_cand, helpers.full_evidence())
    out_same_tenant = lab.promote(lab.a, a_cand)
    assert not out_same_tenant.promoted and out_same_tenant.evaluation.first_violated_clause == "G9"


# --- Bug 2: Zero-cost cross-tenant membership and count oracle ------------------------------


def test_bug2_zero_evidence_probe_is_indistinguishable_across_stores(helpers):
    # Store 1: tenant B does not exist at all.
    lab_empty = helpers.Lab(PartitionedMemoryStore(gate=helpers.make_gate()))
    a_empty = lab_empty.a.stage_candidate(helpers.make_candidate(["probe_compound"], concept_id="secret_concept_x"))
    out_empty = lab_empty.a.request_promotion(a_empty, ())

    # Store 2: tenant B passed G1-G7 for secret_concept_x and has 6 verified reagents in polyol_aqueous.
    lab_pop = helpers.Lab(PartitionedMemoryStore(gate=helpers.make_gate()))
    b_cand = lab_pop.b.stage_candidate(
        helpers.make_candidate(
            ["cmp_1", "cmp_2", "cmp_3", "cmp_4", "cmp_5", "cmp_6"],
            concept_id="secret_concept_x",
        )
    )
    lab_pop.promote(lab_pop.b, b_cand, evidence=helpers.full_evidence(derivation=None))

    a_pop = lab_pop.a.stage_candidate(helpers.make_candidate(["probe_compound"], concept_id="secret_concept_x"))
    out_pop = lab_pop.a.request_promotion(a_pop, ())

    assert not out_empty.promoted and not out_pop.promoted
    assert out_empty.evaluation.dp_epsilon_cost == 0.0
    assert out_pop.evaluation.dp_epsilon_cost == 0.0
    # Zero bits of cross-tenant information leaked: every clause, summary, and validity matches.
    empty_dict = out_empty.evaluation.to_dict()
    pop_dict = out_pop.evaluation.to_dict()
    assert empty_dict["clauses"] == pop_dict["clauses"]
    assert empty_dict["causal_validity"] == pop_dict["causal_validity"] is None
    assert empty_dict["evidence_summary"] == pop_dict["evidence_summary"]
    assert empty_dict["clauses"]["G8"]["details"]["replicating_tenants"] == "redacted"
    assert empty_dict["clauses"]["G9"]["details"]["k_anonymity"] == "redacted_below_threshold"


def test_bug2_denied_promotion_redacts_exact_cross_tenant_counts_even_with_evidence(helpers):
    lab = helpers.Lab(PartitionedMemoryStore(gate=helpers.make_gate()))
    b_cand = lab.b.stage_candidate(helpers.make_candidate(["sorbitol_70", "xylitol_40"]))
    lab.promote(lab.b, b_cand, evidence=helpers.full_evidence(derivation=None))

    a_cand = lab.a.stage_candidate(helpers.make_candidate(["glycerol_80"]))
    # Probe with recorded evidence (no derivation) and NO signatures: G11 fails, G8 must NOT leak B's replication.
    out_nosig = lab.promote(lab.a, a_cand, evidence=helpers.full_evidence(derivation=None), signatures=())
    assert not out_nosig.promoted
    g8_nosig = out_nosig.evaluation.clause("G8")
    g9_nosig = out_nosig.evaluation.clause("G9")
    assert not g8_nosig.passed
    assert g8_nosig.details["replicating_tenants"] == "redacted"
    assert g9_nosig.details["k_anonymity"] == "redacted_below_threshold"
    assert not any(isinstance(v, int) and not isinstance(v, bool) and v == 3 for v in g9_nosig.details.values())
    assert out_nosig.evaluation.evidence_summary["replicating_tenants"] == 1

    # Stored Tier 2 evaluation record also carries only redacted details.
    stored = lab.a.get(out_nosig.evaluation_record_id).payload
    assert stored["clauses"]["G8"]["details"]["replicating_tenants"] == "redacted"
    assert stored["clauses"]["G9"]["details"]["k_anonymity"] == "redacted_below_threshold"


# --- Bug 3: G2 '<mixed>' primary_modality sentinel & cross-run pooling ----------------------


def test_bug3_mixed_primary_modality_same_modality_readout_denied(lab, helpers):
    ids = lab.seed()
    payload = helpers.evidence_payload()
    # Mix primary modalities across runs, and make run 1 ambiguous with Raman -> Raman readout.
    payload["runs"][0]["primary_modality"] = "fluorescence"
    payload["runs"][1]["primary_modality"] = "Raman"
    payload["runs"][1]["telemetry"]["detector_calibrated"] = False
    payload["runs"][1]["orthogonal_readout"] = {
        "modality": "Raman",
        "instrument_calibrated": True,
        "orthogonal_snr_tenths": 100,
        "selectivity_clean": True,
        "target_confirmed": True,
    }
    payload["runs"][2]["primary_modality"] = "fluorescence"

    lab.record(lab.a, ids["a_cand"], payload)
    out = lab.a.request_promotion(ids["a_cand"], lab.signatures(lab.a, ids["a_cand"]))
    assert not out.promoted
    assert out.evaluation.first_violated_clause == "G2"
    assert not out.evaluation.clause("G2").passed


def test_bug3_unrelated_run_readout_cannot_discharge_different_ambiguous_run(lab, helpers):
    ids = lab.seed()
    payload = helpers.evidence_payload()
    # Run 0 is NOT ambiguous but attaches an unrelated LC-MS readout.
    payload["runs"][0]["primary_modality"] = "fluorescence"
    payload["runs"][0]["orthogonal_readout"] = {
        "modality": "LC-MS",
        "instrument_calibrated": True,
        "orthogonal_snr_tenths": 100,
        "selectivity_clean": True,
        "target_confirmed": True,
    }
    # Run 1 IS ambiguous and only has a non-independent Raman -> Raman readout.
    payload["runs"][1]["primary_modality"] = "Raman"
    payload["runs"][1]["telemetry"]["detector_calibrated"] = False
    payload["runs"][1]["orthogonal_readout"] = {
        "modality": "Raman",
        "instrument_calibrated": True,
        "orthogonal_snr_tenths": 100,
        "selectivity_clean": True,
        "target_confirmed": True,
    }
    # Run 2 IS ambiguous and legitimately resolved by LC-MS.
    payload["runs"][2]["primary_modality"] = "fluorescence"
    payload["runs"][2]["telemetry"]["detector_calibrated"] = False
    payload["runs"][2]["orthogonal_readout"] = {
        "modality": "LC-MS",
        "instrument_calibrated": True,
        "orthogonal_snr_tenths": 100,
        "selectivity_clean": True,
        "target_confirmed": True,
    }

    lab.record(lab.a, ids["a_cand"], payload)
    out = lab.a.request_promotion(ids["a_cand"], lab.signatures(lab.a, ids["a_cand"]))
    assert not out.promoted
    assert out.evaluation.first_violated_clause == "G2"
    assert not out.evaluation.clause("G2").passed


def test_bug3_mixed_primary_modalities_promote_when_each_ambiguous_run_is_independent(lab, helpers):
    ids = lab.seed()
    payload = helpers.evidence_payload()
    payload["runs"][0]["primary_modality"] = "fluorescence"
    payload["runs"][1]["primary_modality"] = "Raman"
    payload["runs"][1]["telemetry"]["detector_calibrated"] = False
    payload["runs"][1]["orthogonal_readout"] = {
        "modality": "LC-MS",
        "instrument_calibrated": True,
        "orthogonal_snr_tenths": 100,
        "selectivity_clean": True,
        "target_confirmed": True,
    }
    payload["runs"][2]["primary_modality"] = "fluorescence"

    lab.record(lab.a, ids["a_cand"], payload)
    out = lab.a.request_promotion(ids["a_cand"], lab.signatures(lab.a, ids["a_cand"]))
    assert out.promoted
    assert out.evaluation.clause("G2").passed


# --- Bug 4: Tier M write ordering vs fail-closed audit --------------------------------------


def test_bug4_tier_m_not_mutated_on_audit_failure(tmp_path, helpers, monkeypatch):
    store = PartitionedMemoryStore(tmp_path, gate=helpers.make_gate())
    lab = helpers.Lab(store)
    machine_id = "ot2-deck-01"
    lab.a.write_machine_state(machine_id, {"deck_epoch": 1})
    machine_file = tmp_path / "global" / "machine.jsonl"
    before_bytes = machine_file.read_bytes()
    before_history = store.machine.history(machine_id)

    def broken_audit(**kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(store.audit, "append", broken_audit)
    with pytest.raises(AccessDenied):
        lab.a.write_machine_state(machine_id, {"deck_epoch": 99})

    assert store.machine.current(machine_id) == {"deck_epoch": 1}
    assert store.machine.history(machine_id) == before_history
    assert machine_file.read_bytes() == before_bytes
    store.close()


def test_bug4_tier_m_not_mutated_when_handle_revoked(tmp_path, helpers):
    store = PartitionedMemoryStore(tmp_path, gate=helpers.make_gate())
    lab = helpers.Lab(store)
    machine_id = "ot2-deck-01"
    lab.a.write_machine_state(machine_id, {"deck_epoch": 1})
    machine_file = tmp_path / "global" / "machine.jsonl"
    before_bytes = machine_file.read_bytes()

    lab.a.close()
    with pytest.raises(AccessDenied):
        lab.a.write_machine_state(machine_id, {"deck_epoch": 2})

    assert store.machine.current(machine_id) == {"deck_epoch": 1}
    assert machine_file.read_bytes() == before_bytes
    store.close()


# --- Bug 5: DP budget TOCTOU race and crash ordering ----------------------------------------


def test_bug5_dp_spend_persisted_before_semantic_commit(tmp_path, helpers, monkeypatch):
    config = GateConfig(dp_epsilon_budget=0.2, dp_epsilon_per_promotion=0.1)
    store = PartitionedMemoryStore(tmp_path, gate=helpers.make_gate(config=config))
    lab = helpers.Lab(store)
    ids = lab.seed()
    lab.record(lab.a, ids["a_cand"])
    sigs = lab.signatures(lab.a, ids["a_cand"])

    journal_path = tmp_path / "control" / "journal.jsonl"
    semantic_path = tmp_path / "global" / "semantic.jsonl"
    observed = {}

    def crash_before_semantic(receipt, payload):
        entries = [json.loads(line) for line in journal_path.read_text(encoding="utf-8").splitlines()]
        observed["dp_spend_already_on_disk"] = any(e["type"] == "dp_spend" for e in entries)
        observed["semantic_exists_yet"] = semantic_path.exists()
        raise RuntimeError("simulated crash before Tier 3 commit")

    monkeypatch.setattr(store, "commit_semantic", crash_before_semantic)
    with pytest.raises(RuntimeError, match="simulated crash"):
        lab.a.request_promotion(ids["a_cand"], sigs)

    assert observed == {"dp_spend_already_on_disk": True, "semantic_exists_yet": False}
    store.close()

    # After restart, Tier 3 has 0 records and DP spend of 0.1 was durably debited.
    reopened = PartitionedMemoryStore(tmp_path, gate=helpers.make_gate(config=config))
    lab2 = helpers.Lab(reopened)
    assert lab2.a.semantic() == []
    assert reopened._dp_spent[(helpers.A.tenant_id, helpers.A.project_id)] == pytest.approx(0.1)
    # Only 0.1 budget remains: one promotion succeeds, the next is denied.
    c1 = lab2.a.stage_candidate(helpers.make_candidate(helpers.A_IDENTITIES))
    c2 = lab2.a.stage_candidate(helpers.make_candidate(helpers.A_IDENTITIES))
    assert lab2.promote(lab2.a, c1).promoted
    out2 = lab2.promote(lab2.a, c2)
    assert not out2.promoted and out2.evaluation.first_violated_clause == "G9"
    assert "budget" in out2.evaluation.clause("G9").reason
    reopened.close()


def test_bug5_concurrent_promotions_cannot_exceed_dp_budget(tmp_path, helpers, monkeypatch):
    config = GateConfig(dp_epsilon_budget=0.2, dp_epsilon_per_promotion=0.1)
    store = PartitionedMemoryStore(tmp_path, gate=helpers.make_gate(config=config))
    lab = helpers.Lab(store)
    lab.seed()

    n_workers = 8
    items = []
    for i in range(n_workers):
        cid = lab.a.stage_candidate(
            helpers.make_candidate(
                helpers.A_IDENTITIES,
                statement=f"Dead volume for {helpers.A_IDENTITIES[0]} variant {i} scales with viscosity.",
            )
        )
        lab.record(lab.a, cid)
        items.append((cid, lab.signatures(lab.a, cid)))

    # Slow down gate evaluation slightly to maximize contention if locking were missing.
    orig_evaluate = store.gate.evaluate

    def slow_evaluate(*args, **kwargs):
        time.sleep(0.01)
        return orig_evaluate(*args, **kwargs)

    monkeypatch.setattr(store.gate, "evaluate", slow_evaluate)
    barrier = threading.Barrier(n_workers)

    def worker(pair):
        cid, sigs = pair
        barrier.wait()
        return lab.a.request_promotion(cid, sigs)

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
        outcomes = list(pool.map(worker, items))

    promoted = [o for o in outcomes if o.promoted]
    denied = [o for o in outcomes if not o.promoted]
    assert len(promoted) == 2
    assert len(denied) == n_workers - 2
    assert all("budget" in o.evaluation.clause("G9").reason for o in denied)
    assert len(lab.a.semantic()) == 2
    assert store._dp_spent[(helpers.A.tenant_id, helpers.A.project_id)] == pytest.approx(0.2)
    store.close()

    reopened = PartitionedMemoryStore(tmp_path, gate=helpers.make_gate(config=config))
    assert reopened._dp_spent[(helpers.A.tenant_id, helpers.A.project_id)] == pytest.approx(0.2)
    assert len(reopened.open_partition(helpers.A, "agent-a").semantic()) == 2
    reopened.close()


# --- Bug 6: fsync, torn/empty/corrupt lines, lock ordering, FD leak -------------------------


def test_bug6_audit_and_machine_state_fsync_every_append(tmp_path, monkeypatch):
    fsync_calls = 0
    real_fsync = os.fsync

    def counting_fsync(fd):
        nonlocal fsync_calls
        fsync_calls += 1
        return real_fsync(fd)

    monkeypatch.setattr(os, "fsync", counting_fsync)

    audit = AuditLog(tmp_path / "audit.jsonl")
    audit.append(
        requester="agent-a", requester_partition="t/p/c", action="get", tier="T0",
        target_partition="t/p/c", record_id=None, outcome=ALLOW, reason="ok",
    )
    after_audit_1 = fsync_calls
    assert after_audit_1 >= 2  # file fsync + parent dir fsync on creation
    audit.append(
        requester="agent-a", requester_partition="t/p/c", action="get", tier="T0",
        target_partition="t/p/c", record_id=None, outcome=ALLOW, reason="ok",
    )
    assert fsync_calls > after_audit_1

    machine = MachineStateStore(tmp_path / "machine.jsonl")
    before_machine = fsync_calls
    machine.write("ot2-deck-01", {"deck_epoch": 1})
    after_machine_1 = fsync_calls
    assert after_machine_1 >= before_machine + 2
    machine.write("ot2-deck-01", {"deck_epoch": 2})
    assert fsync_calls > after_machine_1


@pytest.mark.parametrize("corruption", ["torn", "empty_line", "corrupt_json", "missing_key", "bad_utf8"])
def test_bug6_audit_log_rejects_corrupt_and_torn_files_with_integrity_error(tmp_path, corruption):
    path = tmp_path / "audit.jsonl"
    log = AuditLog(path)
    log.append(
        requester="agent-a", requester_partition="t/p/c", action="get", tier="T0",
        target_partition="t/p/c", record_id=None, outcome=ALLOW, reason="ok",
    )
    raw = path.read_bytes()
    if corruption == "torn":
        path.write_bytes(raw[:-1])  # drop trailing newline
    elif corruption == "empty_line":
        path.write_bytes(raw + b"\n")
    elif corruption == "corrupt_json":
        path.write_bytes(raw + b"{not-json\n")
    elif corruption == "missing_key":
        path.write_bytes(raw + b'{"seq":1}\n')
    elif corruption == "bad_utf8":
        path.write_bytes(raw + b"\xff\xfe\n")
    with pytest.raises(IntegrityError):
        AuditLog(path)


@pytest.mark.parametrize("corruption", ["torn", "empty_line", "corrupt_json", "missing_key", "bad_utf8"])
def test_bug6_machine_state_rejects_corrupt_and_torn_files_with_integrity_error(tmp_path, corruption):
    path = tmp_path / "machine.jsonl"
    ms = MachineStateStore(path)
    ms.write("ot2-deck-01", {"deck_epoch": 1})
    raw = path.read_bytes()
    if corruption == "torn":
        path.write_bytes(raw[:-1])
    elif corruption == "empty_line":
        path.write_bytes(raw + b"   \n")
    elif corruption == "corrupt_json":
        path.write_bytes(raw + b"not-json\n")
    elif corruption == "missing_key":
        path.write_bytes(raw + b'{"seq":1,"machine_id":"ot2-deck-01"}\n')
    elif corruption == "bad_utf8":
        path.write_bytes(raw + b"\xff\xfe\n")
    with pytest.raises(IntegrityError):
        MachineStateStore(path)


def test_bug6_chain_file_rejects_torn_and_empty_lines(tmp_path, helpers):
    store = PartitionedMemoryStore(tmp_path, gate=helpers.make_gate())
    lab = helpers.Lab(store)
    lab.a.write(Tier.WORKING, "deck_plan", {"x": 1})
    store.close()

    chain_file = tmp_path / "partitions" / helpers.A.tenant_id / helpers.A.project_id / f"{helpers.A.campaign_id}.jsonl"
    original = chain_file.read_bytes()

    chain_file.write_bytes(original[:-1])
    with pytest.raises(IntegrityError):
        PartitionedMemoryStore(tmp_path, gate=helpers.make_gate())

    chain_file.write_bytes(original + b"\n")
    with pytest.raises(IntegrityError):
        PartitionedMemoryStore(tmp_path, gate=helpers.make_gate())

    # Restore valid file: store reopens cleanly, proving neither failed open leaked the root lock FD.
    chain_file.write_bytes(original)
    reopened = PartitionedMemoryStore(tmp_path, gate=helpers.make_gate())
    reopened.close()


def test_bug6_lock_acquired_before_journal_replay_and_released_on_init_error(tmp_path, helpers):
    store = PartitionedMemoryStore(tmp_path, gate=helpers.make_gate())
    lab = helpers.Lab(store)
    lab.seed()
    store.close()

    journal_path = tmp_path / "control" / "journal.jsonl"
    valid_journal = journal_path.read_bytes()
    audit_path = tmp_path / "audit.jsonl"
    valid_audit = audit_path.read_bytes()

    # 1. Lock is acquired BEFORE ControlJournal replays journal.jsonl:
    # while store1 holds the lock, corrupting journal.jsonl and opening store2 must fail on the lock.
    store1 = PartitionedMemoryStore(tmp_path, gate=helpers.make_gate())
    journal_path.write_bytes(valid_journal[:-3])
    with pytest.raises(IntegrityError, match="locked by another process"):
        PartitionedMemoryStore(tmp_path, gate=helpers.make_gate())
    store1.close()

    # 2. Failed init (corrupt journal) must close/release the lock FD so reopening after repair succeeds.
    with pytest.raises(IntegrityError, match="torn line"):
        PartitionedMemoryStore(tmp_path, gate=helpers.make_gate())
    journal_path.write_bytes(valid_journal)
    reopened = PartitionedMemoryStore(tmp_path, gate=helpers.make_gate())
    reopened.close()

    # 3. Failed init (corrupt audit log) must also close/release the lock FD.
    audit_path.write_bytes(valid_audit[:-1])
    with pytest.raises(IntegrityError, match="torn line"):
        PartitionedMemoryStore(tmp_path, gate=helpers.make_gate())
    audit_path.write_bytes(valid_audit)
    reopened2 = PartitionedMemoryStore(tmp_path, gate=helpers.make_gate())
    reopened2.close()


# --- Bug 7 & Additional Notes: Regex trailing newline, bool/inf, law match, replay ----------


def test_bug7_trailing_newline_rejected_everywhere(lab, helpers):
    with pytest.raises(PartitionKeyError):
        user_partition("tenant_a\n", "proj_1", "camp_1")
    with pytest.raises(PartitionKeyError):
        user_partition("tenant_a", "proj_1\n", "camp_1")
    with pytest.raises(PartitionKeyError):
        user_partition("tenant_a", "proj_1", "camp_1\n")
    with pytest.raises(PartitionKeyError):
        PartitionKey("__global__\n", "__semantic__", "__promoted__")
    with pytest.raises(PartitionKeyError):
        validate_identifier("agent_a\n", "requester")
    with pytest.raises(ValueError):
        lab.a.write(Tier.WORKING, "deck_plan\n", {"x": 1})
    with pytest.raises(MachineStateSchemaError):
        validate_machine_state({"calibration_dates": {"deck": "2026-12-30\n"}})

    bad_concept = helpers.make_candidate(helpers.A_IDENTITIES, concept_id="viscous_dead_volume_scaling\n")
    assert not scrub_candidate(bad_concept).clean
    bad_labware = helpers.make_candidate(helpers.A_IDENTITIES, labware_classes=["sbs_96_well\n"])
    assert not scrub_candidate(bad_labware).clean
    bad_reagent_cls = helpers.make_candidate(
        helpers.A_IDENTITIES,
        reagents=[{"identity": "glycerol_80", "reagent_class": "polyol_aqueous\n"}],
    )
    assert not scrub_candidate(bad_reagent_cls).clean


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dp_epsilon_budget": float("inf")},
        {"dp_epsilon_budget": float("nan")},
        {"dp_epsilon_per_promotion": float("inf")},
        {"sw2_margin": float("inf")},
        {"min_bayes_factor_10": float("inf")},
        {"max_dispense_error_permille": True},
        {"max_dispense_error_permille": False},
        {"max_dispense_error_permille": -1},
        {"dp_epsilon_budget": True},
        {"sw2_margin": True},
    ],
)
def test_gate_config_rejects_bool_and_non_finite_values(kwargs):
    with pytest.raises(ValueError):
        GateConfig(**kwargs)


def test_scrub_rejects_bool_and_string_envelopes(helpers):
    assert is_coarse_scalar(True) is False
    assert is_coarse_scalar(False) is False
    assert is_on_bin_grid("ph", True) is False
    assert is_on_bin_grid("temp_c", False) is False
    with pytest.raises(ValueError):
        coarsen_range("ph", False, True)
    with pytest.raises(ValueError):
        coarsen_range("ph", "1", "2")
    bad_env = helpers.make_candidate(helpers.A_IDENTITIES, envelope={"ph": "12"})
    assert not scrub_candidate(bad_env).clean


def test_g8_rejects_mismatched_derivation_law(lab, helpers):
    ids = lab.seed()
    wrong_law = SimulatorDerivation("Arrhenius", reproduced=True, residual=0.01, calibrated_residual_band=0.05)
    out = lab.promote(lab.a, ids["a_cand"], evidence=helpers.full_evidence(derivation=wrong_law))
    assert not out.promoted
    assert out.evaluation.first_violated_clause == "G8"


def test_repromoting_same_candidate_with_replayed_signatures_is_denied(tmp_path, helpers):
    store = PartitionedMemoryStore(tmp_path, gate=helpers.make_gate())
    lab = helpers.Lab(store)
    ids = lab.seed()
    lab.record(lab.a, ids["a_cand"])
    sigs = lab.signatures(lab.a, ids["a_cand"])

    first = lab.a.request_promotion(ids["a_cand"], sigs)
    assert first.promoted
    assert len(lab.a.semantic()) == 1
    spent_after_first = store._dp_spent[(helpers.A.tenant_id, helpers.A.project_id)]

    # Replaying the exact same candidate_id and signatures must be denied without spending budget.
    replay = lab.a.request_promotion(ids["a_cand"], sigs)
    assert not replay.promoted
    assert replay.evaluation.first_violated_clause == "G11"
    assert "already promoted" in replay.evaluation.clause("G11").reason
    assert len(lab.a.semantic()) == 1
    assert store._dp_spent[(helpers.A.tenant_id, helpers.A.project_id)] == pytest.approx(spent_after_first)
    store.close()

    # Replay protection survives restart as well.
    reopened = PartitionedMemoryStore(tmp_path, gate=helpers.make_gate())
    a2 = reopened.open_partition(helpers.A, "agent-a")
    replay2 = a2.request_promotion(ids["a_cand"], sigs)
    assert not replay2.promoted
    assert replay2.evaluation.first_violated_clause == "G11"
    assert len(a2.semantic()) == 1
    reopened.close()

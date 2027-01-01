"""Durability across restart, and promotion evidence recorded outside the requester's control."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from autolab.cross_memory import Tier
from autolab.cross_memory.errors import AccessDenied, IntegrityError
from autolab.cross_memory.evidence import EvidenceFormatError
from autolab.cross_memory.store import PartitionedMemoryStore

REPO = Path(__file__).resolve().parents[2]


def _open(root, helpers):
    return PartitionedMemoryStore(root, gate=helpers.make_gate())


def _semantic(handle):
    return [r.record_id for r in handle.semantic()]


def test_restart_preserves_records_promotions_and_evidence(tmp_path, helpers):
    store = _open(tmp_path, helpers)
    lab = helpers.Lab(store)
    ids = lab.seed()
    out = lab.promote(lab.a, ids["a_cand"])
    assert out.promoted
    store.close()

    again = _open(tmp_path, helpers)
    a = again.open_partition(helpers.A, "agent-a")
    b = again.open_partition(helpers.B, "agent-b")
    assert a.get(ids["a_t1"]).payload["smiles"] == "OCC(O)CO"
    assert _semantic(b) == [out.semantic_record_id]
    assert set(again.registered_partitions()) >= {helpers.A, helpers.B}
    with pytest.raises(AccessDenied):
        b.get(ids["a_t1"])
    again.close()


def test_restart_preserves_tier1_grants_and_revocations(tmp_path, helpers):
    store = _open(tmp_path, helpers)
    lab = helpers.Lab(store)
    ids = lab.seed()
    store.grant_episodic(helpers.A, helpers.A_SIB)
    store.close()

    again = _open(tmp_path, helpers)
    sib = again.open_partition(helpers.A_SIB, "agent-sib")
    assert sib.get(ids["a_t1"]).record_id == ids["a_t1"]
    again.revoke_episodic(helpers.A, helpers.A_SIB)
    again.close()

    third = _open(tmp_path, helpers)
    sib = third.open_partition(helpers.A_SIB, "agent-sib")
    with pytest.raises(AccessDenied):
        sib.get(ids["a_t1"])
    third.close()


def test_restart_does_not_reset_the_privacy_budget(tmp_path, helpers):
    from autolab.cross_memory.gate import GateConfig

    config = GateConfig(dp_epsilon_budget=0.1, dp_epsilon_per_promotion=0.1)
    store = PartitionedMemoryStore(tmp_path, gate=helpers.make_gate(config=config))
    lab = helpers.Lab(store)
    ids = lab.seed()
    assert lab.promote(lab.a, ids["a_cand"]).promoted
    store.close()

    again = PartitionedMemoryStore(tmp_path, gate=helpers.make_gate(config=config))
    lab2 = helpers.Lab(again)
    more = lab2.a.stage_candidate(helpers.make_candidate(helpers.A_IDENTITIES))
    out = lab2.promote(lab2.a, more)
    assert not out.promoted and out.evaluation.first_violated_clause == "G9"
    assert "budget" in out.evaluation.clause("G9").reason
    again.close()


def test_restart_preserves_k_anonymity_counts(tmp_path, helpers):
    store = _open(tmp_path, helpers)
    lab = helpers.Lab(store)
    ids = lab.seed()
    store.close()

    again = _open(tmp_path, helpers)
    lab2 = helpers.Lab(again)
    out = lab2.promote(lab2.a, ids["a_cand"])
    assert out.promoted  # class members staged by A and B before the restart still count
    again.close()


def test_state_survives_a_real_process_restart(tmp_path, helpers):
    store = _open(tmp_path, helpers)
    lab = helpers.Lab(store)
    ids = lab.seed()
    out = lab.promote(lab.a, ids["a_cand"])
    store.grant_episodic(helpers.A, helpers.A_SIB)
    store.close()
    script = f'''
import json, sys
sys.path.insert(0, {str(REPO)!r})
from autolab.cross_memory.store import PartitionedMemoryStore
from autolab.cross_memory.partition import PartitionKey
from autolab.cross_memory.errors import AccessDenied
from autolab.cross_memory.gate import PromotionGate, SignerRegistry
store = PartitionedMemoryStore({str(tmp_path)!r}, gate=PromotionGate(signers=SignerRegistry()))
A = PartitionKey("t-alpha", "p-viscous", "c-001")
SIB = PartitionKey("t-alpha", "p-viscous", "c-002")
B = PartitionKey("t-beta", "p-screen", "c-001")
b = store.open_partition(B, "agent-b")
sib = store.open_partition(SIB, "agent-sib")
res = {{"semantic": len(b.semantic()), "grant": sib.get({ids["a_t1"]!r}).record_id == {ids["a_t1"]!r}}}
try:
    b.get({ids["a_t1"]!r}); res["cross"] = "allowed"
except AccessDenied:
    res["cross"] = "denied"
print(json.dumps(res))
'''
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    assert res == {"semantic": 1, "grant": True, "cross": "denied"}
    assert out.promoted


def test_second_process_cannot_open_a_locked_root(tmp_path, helpers):
    store = _open(tmp_path, helpers)
    with pytest.raises(IntegrityError):
        _open(tmp_path, helpers)
    store.close()
    _open(tmp_path, helpers).close()


@pytest.mark.parametrize("mutation", ["edit", "delete", "truncate", "unknown_type"])
def test_control_journal_tampering_refuses_to_open(tmp_path, helpers, mutation):
    store = _open(tmp_path, helpers)
    lab = helpers.Lab(store)
    lab.seed()
    store.grant_episodic(helpers.A, helpers.A_SIB)
    store.revoke_episodic(helpers.A, helpers.A_SIB)
    store.close()
    path = tmp_path / "control" / "journal.jsonl"
    lines = path.read_text().splitlines()
    if mutation == "edit":
        idx = next(i for i, ln in enumerate(lines) if json.loads(ln)["type"] == "grant_episodic")
        obj = json.loads(lines[idx])
        obj["body"]["grantee"]["campaign_id"] = "c-999"
        lines[idx] = json.dumps(obj, sort_keys=True, separators=(",", ":"))
        path.write_text("\n".join(lines) + "\n")
    elif mutation == "delete":
        del lines[next(i for i, ln in enumerate(lines) if json.loads(ln)["type"] == "grant_episodic")]
        path.write_text("\n".join(lines) + "\n")
    elif mutation == "truncate":
        path.write_text(path.read_text()[:-5])
    else:
        obj = json.loads(lines[0])
        obj["type"] = "grant_everything"
        lines[0] = json.dumps(obj)
        path.write_text("\n".join(lines) + "\n")
    with pytest.raises(IntegrityError):
        _open(tmp_path, helpers)


def test_unregistered_partition_chain_refuses_to_open(tmp_path, helpers):
    store = _open(tmp_path, helpers)
    lab = helpers.Lab(store)
    lab.seed()
    store.close()
    (tmp_path / "control" / "journal.jsonl").unlink()
    with pytest.raises(IntegrityError):
        _open(tmp_path, helpers)


# --- evidence provenance -------------------------------------------------------------------


def test_requester_cannot_supply_or_write_evidence(lab, helpers):
    ids = lab.seed()
    with pytest.raises(TypeError):
        lab.a.request_promotion(ids["a_cand"], helpers.full_evidence(), lab.signatures(lab.a, ids["a_cand"]))
    with pytest.raises(AccessDenied):
        lab.a.write(Tier.REFLECTION, "promotion_evidence", helpers.evidence_payload())
    out = lab.promote(lab.a, ids["a_cand"], evidence=False)
    assert not out.promoted


def test_recorder_is_bound_to_its_partition_and_candidate(lab, helpers):
    ids = lab.seed()
    rec_b = lab.store.open_evidence_recorder(helpers.B, "recorder-b")
    with pytest.raises(AccessDenied):
        rec_b.record(ids["a_cand"], helpers.evidence_payload())
    rec_a = lab.store.open_evidence_recorder(helpers.A, "recorder-a")
    with pytest.raises(AccessDenied):
        rec_a.record(ids["a_t1"], helpers.evidence_payload())  # not a staged candidate
    object.__setattr__(rec_a, "_partition", helpers.B)
    with pytest.raises(AccessDenied):
        rec_a.record(ids["a_cand"], helpers.evidence_payload())
    with pytest.raises(TypeError):
        import pickle
        pickle.dumps(rec_b)


def test_recorded_evidence_is_recomputed_not_trusted(lab, helpers):
    ids = lab.seed()
    payload = helpers.evidence_payload()
    payload["derivation"] = {"law": "Hagen-Poiseuille", "predicted": 1.0, "simulated": 1.5,
                             "calibrated_residual_band": 0.05, "reproduced": True}
    lab.record(lab.a, ids["a_cand"], payload)
    out = lab.a.request_promotion(ids["a_cand"], lab.signatures(lab.a, ids["a_cand"]))
    assert not out.promoted and out.evaluation.first_violated_clause == "G8"


def test_latest_recorded_evidence_wins(lab, helpers):
    ids = lab.seed()
    bad = helpers.evidence_payload(helpers.full_evidence(derivation=None))
    lab.record(lab.a, ids["a_cand"], bad)
    held = lab.a.request_promotion(ids["a_cand"], lab.signatures(lab.a, ids["a_cand"]))
    assert not held.promoted and held.evaluation.first_violated_clause == "G8"
    lab.record(lab.a, ids["a_cand"], helpers.evidence_payload())
    out = lab.a.request_promotion(ids["a_cand"], lab.signatures(lab.a, ids["a_cand"]))
    assert out.promoted


def test_malformed_evidence_is_refused(lab, helpers):
    ids = lab.seed()
    payload = helpers.evidence_payload()
    payload["runs"][0]["telemetry"]["dispense_error_permille"] = "low"
    with pytest.raises(EvidenceFormatError):
        lab.record(lab.a, ids["a_cand"], payload)

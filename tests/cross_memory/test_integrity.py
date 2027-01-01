"""T5 partition integrity: tampering and relabeling break verification; encryption at rest."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from autolab.cross_memory import Tier
from autolab.cross_memory.errors import IntegrityError
from autolab.cross_memory.store import PartitionedMemoryStore

MASTER = b"master-key-for-tests-0123456789ab"


def _tamper_in_memory(store, key, index, **changes):
    chain = store._chains[key]
    chain._records[index] = replace(chain._records[index], **changes)


def test_t5_payload_tamper_in_memory_is_detected(lab, helpers):
    rid = lab.a.write(Tier.EPISODIC, "transcript", {"yield": 0.42})
    _tamper_in_memory(lab.store, helpers.A, 0, payload={"yield": 0.99})
    ok, reason = lab.store.verify_integrity()[str(helpers.A)]
    assert not ok and "record id" in reason
    with pytest.raises(IntegrityError):
        lab.a.get(rid)


def test_t5_partition_relabel_in_memory_is_detected(lab, helpers):
    lab.a.write(Tier.WORKING, "deck_plan", {"x": 1})
    _tamper_in_memory(lab.store, helpers.A, 0, partition=helpers.B)
    ok, reason = lab.store.verify_integrity()[str(helpers.A)]
    assert not ok and "partition" in reason


def test_t5_relabeled_record_cannot_be_appended_to_another_chain(lab, helpers):
    lab.a.write(Tier.WORKING, "deck_plan", {"x": 1})
    rec = lab.store._chains[helpers.A].at(0)
    lab.b.write(Tier.WORKING, "deck_plan", {"y": 2})
    with pytest.raises(IntegrityError):
        lab.store._chains[helpers.B].append(replace(rec, partition=helpers.B, seq=1))


def _file_store(tmp_path, master=MASTER, helpers=None):
    return PartitionedMemoryStore(tmp_path, master_key=master, gate=helpers.make_gate() if helpers else None)


def _chain_file(tmp_path: Path, key) -> Path:
    return tmp_path / "partitions" / key.tenant_id / key.project_id / f"{key.campaign_id}.jsonl"


def test_t5_file_backed_round_trip_and_layout(tmp_path, helpers):
    store = _file_store(tmp_path, helpers=helpers)
    lab = helpers.Lab(store)
    ids = lab.seed()
    assert lab.promote(lab.a, ids["a_cand"]).promoted
    store.close()
    reopened = _file_store(tmp_path, helpers=helpers)
    assert all(ok for ok, _ in reopened.verify_integrity().values())
    again = reopened.open_partition(helpers.A, "agent-a")
    assert again.get(ids["a_t1"]).payload["smiles"] == "OCC(O)CO"
    assert len(again.semantic()) == 1
    assert _chain_file(tmp_path, helpers.A).exists() and _chain_file(tmp_path, helpers.B).exists()
    assert (tmp_path / "global" / "semantic.jsonl").exists() and (tmp_path / "audit.jsonl").exists()


def test_t5_encryption_at_rest_hides_identities(tmp_path, helpers):
    lab = helpers.Lab(_file_store(tmp_path, helpers=helpers))
    lab.seed()
    raw = _chain_file(tmp_path, helpers.A).read_text()
    for secret in ("glycerol_80", "OCC(O)CO", "LOT-7781", "S-0001", "aspirate("):
        assert secret not in raw
    audit = (tmp_path / "audit.jsonl").read_text()
    assert "glycerol_80" not in audit and "LOT-7781" not in audit


def _rewrite_line(path: Path, index: int, mutate) -> None:
    lines = path.read_text().splitlines()
    obj = json.loads(lines[index])
    mutate(obj)
    lines[index] = json.dumps(obj, sort_keys=True, separators=(",", ":"))
    path.write_text("\n".join(lines) + "\n")


@pytest.mark.parametrize("mutation", ["partition", "ciphertext", "tier", "seq"])
def test_t5_file_tampering_is_detected_on_open(tmp_path, helpers, mutation):
    lab = helpers.Lab(_file_store(tmp_path, helpers=helpers))
    lab.seed()
    path = _chain_file(tmp_path, helpers.A)

    def mutate(obj):
        if mutation == "partition":
            obj["partition"] = helpers.A_SIB.to_dict()
        elif mutation == "ciphertext":
            ct = obj["payload_enc"]["ct"]
            obj["payload_enc"]["ct"] = ("A" if ct[0] != "A" else "B") + ct[1:]
        elif mutation == "tier":
            obj["tier"] = "T0" if obj["tier"] != "T0" else "T1"
        else:
            obj["seq"] += 1

    _rewrite_line(path, 0, mutate)
    with pytest.raises(IntegrityError):
        _file_store(tmp_path, helpers=helpers)


def test_t5_moving_a_record_file_to_another_partition_is_detected(tmp_path, helpers):
    lab = helpers.Lab(_file_store(tmp_path, helpers=helpers))
    lab.seed()
    src = _chain_file(tmp_path, helpers.A)
    dst = _chain_file(tmp_path, helpers.A_SIB)
    dst.write_text(src.read_text())
    with pytest.raises(IntegrityError):
        _file_store(tmp_path, helpers=helpers)


def test_t5_plaintext_store_payload_tamper_is_detected(tmp_path, helpers):
    store = PartitionedMemoryStore(tmp_path)
    handle = store.open_partition(helpers.A, "agent-a")
    handle.write(Tier.EPISODIC, "transcript", {"yield": 0.42})
    _rewrite_line(_chain_file(tmp_path, helpers.A), 0, lambda o: o["payload"].update({"yield": 0.99}))
    with pytest.raises(IntegrityError):
        store.close()
        PartitionedMemoryStore(tmp_path)


def test_t5_wrong_or_missing_master_key_fails_closed(tmp_path, helpers):
    lab = helpers.Lab(_file_store(tmp_path, helpers=helpers))
    lab.seed()
    with pytest.raises(IntegrityError):
        PartitionedMemoryStore(tmp_path, master_key=b"another-master-key-0123456789abc")
    with pytest.raises(IntegrityError):
        PartitionedMemoryStore(tmp_path)


def test_t5_semantic_and_audit_tamper_is_detected(tmp_path, helpers):
    lab = helpers.Lab(_file_store(tmp_path, helpers=helpers))
    ids = lab.seed()
    assert lab.promote(lab.a, ids["a_cand"]).promoted
    sem = tmp_path / "global" / "semantic.jsonl"
    original = sem.read_text()
    _rewrite_line(sem, 0, lambda o: o.update({"causal_validity": "EMPIRICAL_CORRELATION"}))
    with pytest.raises(IntegrityError):
        _file_store(tmp_path, helpers=helpers)
    sem.write_text(original)
    _rewrite_line(tmp_path / "audit.jsonl", 0, lambda o: o.update({"outcome": "DENY"}))
    with pytest.raises(IntegrityError):
        _file_store(tmp_path, helpers=helpers)

"""Partition keys are validated, frozen, canonical, and bound into record hashes."""

from __future__ import annotations

import dataclasses

import pytest

from autolab.cross_memory import GLOBAL_SEMANTIC_PARTITION, PartitionKey, PartitionKeyError, Tier
from autolab.cross_memory.records import PartitionChain
from autolab.cross_memory.tiers import Sensitivity


def test_canonical_serialization_and_round_trip():
    key = PartitionKey("t-alpha", "p-viscous", "c-001")
    assert key.canonical() == '{"campaign_id":"c-001","project_id":"p-viscous","tenant_id":"t-alpha"}'
    assert PartitionKey.from_dict(key.to_dict()) == key
    assert PartitionKey.parse(str(key)) == key
    assert key.digest() == PartitionKey("t-alpha", "p-viscous", "c-001").digest()
    assert key.digest() != PartitionKey("t-alpha", "p-viscous", "c-002").digest()


def test_key_is_frozen():
    key = PartitionKey("t-alpha", "p-viscous", "c-001")
    with pytest.raises(dataclasses.FrozenInstanceError):
        key.tenant_id = "t-beta"  # type: ignore[misc]


@pytest.mark.parametrize(
    "parts",
    [
        ("T-Alpha", "p", "c"),
        ("t/a", "p", "c"),
        ("..", "p", "c"),
        ("", "p", "c"),
        ("t a", "p", "c"),
        ("t", "p", "c" * 65),
        ("__global__", "p", "c"),
        ("__global__", "__semantic__", "c-1"),
        (1, "p", "c"),
        ("t", None, "c"),
    ],
)
def test_malformed_keys_are_rejected(parts):
    with pytest.raises(PartitionKeyError):
        PartitionKey(*parts)


def test_from_dict_rejects_extra_or_missing_fields():
    with pytest.raises(PartitionKeyError):
        PartitionKey.from_dict({"tenant_id": "t", "project_id": "p"})
    with pytest.raises(PartitionKeyError):
        PartitionKey.from_dict({"tenant_id": "t", "project_id": "p", "campaign_id": "c", "x": "y"})


def test_reserved_global_partitions():
    assert GLOBAL_SEMANTIC_PARTITION.is_reserved
    assert not PartitionKey("t", "p", "c").is_reserved


def test_partition_is_part_of_record_identity():
    payload = {"lesson": "same content"}
    r1 = PartitionChain(PartitionKey("t-a", "p", "c")).build(Tier.WORKING, "note", payload, Sensitivity.PUBLIC)
    r2 = PartitionChain(PartitionKey("t-b", "p", "c")).build(Tier.WORKING, "note", payload, Sensitivity.PUBLIC)
    assert r1.record_id != r2.record_id
    assert r1.entry_hash != r2.entry_hash
    assert r1.primary_key == (PartitionKey("t-a", "p", "c"), Tier.WORKING, r1.record_id)

"""Memory records and per-partition append-only hash chains.

Every record's id is a SHA-256 over its canonical body, and the body contains the partition
key, tier, kind, sequence number, and payload. Every chain's genesis hash commits to the
partition key, and each entry hash links ``prev_hash``, ``record_id`` and the partition. So:

* editing the payload changes the record id (detected);
* relabeling the partition changes the record id and no longer matches the chain (detected);
* moving a record into another partition's chain breaks the link (detected).

The primary key of a stored record is ``(partition, tier, record_id)``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any, Mapping

from autolab.cross_memory._canonical import SCHEMA_VERSION, canonical_json, json_copy, sha256_hex
from autolab.cross_memory.errors import IntegrityError
from autolab.cross_memory.partition import PartitionKey
from autolab.cross_memory.tiers import CausalValidity, PromotionState, Sensitivity, Tier

KIND_RE = re.compile(r"\A[a-z][a-z0-9_]{1,63}\Z")


def genesis_hash(partition: PartitionKey) -> str:
    return sha256_hex(f"{SCHEMA_VERSION}|genesis|" + partition.canonical())


def record_body(
    *,
    partition: PartitionKey,
    tier: Tier,
    kind: str,
    seq: int,
    payload: Mapping[str, Any],
    sensitivity: Sensitivity,
    causal_validity: CausalValidity | None,
    promotion_state: PromotionState | None,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "partition": partition.to_dict(),
        "tier": tier.value,
        "kind": kind,
        "seq": seq,
        "payload": payload,
        "sensitivity": sensitivity.value,
        "causal_validity": causal_validity.value if causal_validity else None,
        "promotion_state": promotion_state.value if promotion_state else None,
    }


def compute_record_id(body: Mapping[str, Any]) -> str:
    return sha256_hex(f"{SCHEMA_VERSION}|record|" + canonical_json(body))


def compute_entry_hash(prev_hash: str, record_id: str, partition: PartitionKey) -> str:
    return sha256_hex(f"{SCHEMA_VERSION}|entry|{prev_hash}|{record_id}|" + partition.canonical())


@dataclass(frozen=True)
class MemoryRecord:
    record_id: str
    tier: Tier
    partition: PartitionKey
    kind: str
    seq: int
    payload: Mapping[str, Any]
    sensitivity: Sensitivity
    prev_hash: str
    entry_hash: str
    causal_validity: CausalValidity | None = None
    promotion_state: PromotionState | None = None

    @property
    def primary_key(self) -> tuple[PartitionKey, Tier, str]:
        return (self.partition, self.tier, self.record_id)

    def body(self) -> dict[str, Any]:
        return record_body(
            partition=self.partition,
            tier=self.tier,
            kind=self.kind,
            seq=self.seq,
            payload=self.payload,
            sensitivity=self.sensitivity,
            causal_validity=self.causal_validity,
            promotion_state=self.promotion_state,
        )

    def copy(self) -> MemoryRecord:
        """Detached copy: mutating the returned payload never touches stored state."""
        return replace(self, payload=json_copy(dict(self.payload)))

    def to_dict(self) -> dict[str, Any]:
        return {
            **json_copy(self.body()),
            "record_id": self.record_id,
            "prev_hash": self.prev_hash,
            "entry_hash": self.entry_hash,
        }

    def verify_against(self, chain_partition: PartitionKey, prev_hash: str) -> tuple[bool, str]:
        if self.partition != chain_partition:
            return False, "record partition label does not match its chain"
        if self.prev_hash != prev_hash:
            return False, "broken prev_hash link"
        try:
            rid = compute_record_id(self.body())
        except Exception:
            return False, "record body is not canonical JSON"
        if rid != self.record_id:
            return False, "record id does not match its body"
        if compute_entry_hash(self.prev_hash, self.record_id, chain_partition) != self.entry_hash:
            return False, "entry hash mismatch"
        return True, "ok"


class PartitionChain:
    """Append-only hash chain of records for exactly one partition key."""

    def __init__(self, partition: PartitionKey) -> None:
        self.partition = partition
        self._records: list[MemoryRecord] = []

    def __len__(self) -> int:
        return len(self._records)

    @property
    def head_hash(self) -> str:
        return self._records[-1].entry_hash if self._records else genesis_hash(self.partition)

    def build(
        self,
        tier: Tier,
        kind: str,
        payload: Mapping[str, Any],
        sensitivity: Sensitivity,
        causal_validity: CausalValidity | None = None,
        promotion_state: PromotionState | None = None,
    ) -> MemoryRecord:
        """Construct (but do not append) the next record of this chain."""
        if not isinstance(kind, str) or not KIND_RE.fullmatch(kind):
            raise ValueError("record kind must match [a-z][a-z0-9_]{1,63}")
        if not isinstance(payload, Mapping):
            raise ValueError("payload must be a JSON object")
        payload = json_copy(dict(payload))
        seq = len(self._records)
        body = record_body(
            partition=self.partition,
            tier=tier,
            kind=kind,
            seq=seq,
            payload=payload,
            sensitivity=sensitivity,
            causal_validity=causal_validity,
            promotion_state=promotion_state,
        )
        rid = compute_record_id(body)
        prev = self.head_hash
        return MemoryRecord(
            record_id=rid,
            tier=tier,
            partition=self.partition,
            kind=kind,
            seq=seq,
            payload=payload,
            sensitivity=sensitivity,
            prev_hash=prev,
            entry_hash=compute_entry_hash(prev, rid, self.partition),
            causal_validity=causal_validity,
            promotion_state=promotion_state,
        )

    def append(self, record: MemoryRecord) -> None:
        ok, reason = record.verify_against(self.partition, self.head_hash)
        if not ok or record.seq != len(self._records):
            raise IntegrityError(f"refusing to append: {reason}")
        self._records.append(record)

    def at(self, index: int) -> MemoryRecord:
        return self._records[index]

    def records(self) -> tuple[MemoryRecord, ...]:
        return tuple(self._records)

    def verify_record(self, index: int) -> tuple[bool, str]:
        rec = self._records[index]
        prev = self._records[index - 1].entry_hash if index > 0 else genesis_hash(self.partition)
        if rec.seq != index:
            return False, "sequence gap"
        return rec.verify_against(self.partition, prev)

    def verify(self) -> tuple[bool, str]:
        for i in range(len(self._records)):
            ok, reason = self.verify_record(i)
            if not ok:
                return False, f"seq {i}: {reason}"
        return True, "ok"

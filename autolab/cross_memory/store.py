"""Partitioned memory store with capability handles, default-deny reads, and an audit log.

The store is the only component that holds records. Callers never receive the store's
record tables; they receive a :class:`PartitionHandle` bound to exactly one partition, and
every read or write goes through the store's access check:

==========  ===================================================================
Tier        Read rule for a handle bound to partition ``p``
==========  ===================================================================
T0 working  target == ``p``
T1 episodic target == ``p``, or same ``(tenant_id, project_id)`` plus an explicit grant
T2 reflect. target == ``p``, or same ``tenant_id`` plus the ``STAGING_REVIEWER`` role
T3 semantic global read; writes only via :meth:`PartitionedMemoryStore.commit_semantic`
            with an unspent receipt minted by the promotion gate
TM machine  global read/write through the strict machine-state schema
==========  ===================================================================

Anything else is denied: unknown or forged handles, unknown record ids (indistinguishable from
forbidden ones), malformed partition keys, reserved partitions, and any exception raised while
deciding. Every decision is appended to the hash-chained audit log. Returned records are
detached copies.

Storage is in memory, optionally mirrored to disk under ``root``::

    root/partitions/<tenant_id>/<project_id>/<campaign_id>.jsonl   Tier 0-2 chain per partition
    root/global/semantic.jsonl                                     Tier 3 chain
    root/global/machine.jsonl                                      Tier M chain
    root/audit.jsonl                                               audit chain

With a ``master_key`` every Tier 0-2 payload is encrypted with a key derived per
``(tenant_id, project_id)``.
"""

from __future__ import annotations

import json
import math
import os
import threading
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

from autolab.cross_memory._canonical import (
    canonical_bytes,
    canonical_json,
    constant_time_equal,
    digest,
    hmac_hex,
    json_copy,
    sha256_hex,
)
from autolab.cross_memory.audit import ALLOW, DENY, AuditLog
from autolab.cross_memory.crypto import PayloadCipher, derive_key
from autolab.cross_memory.durable import ControlJournal, durable_append_line
from autolab.cross_memory.evidence import EvidenceFormatError, derive_evidence, validate_evidence_payload
from autolab.cross_memory.errors import AccessDenied, IntegrityError, ReceiptError
from autolab.cross_memory.machine_state import MachineStateSchemaError, MachineStateStore, validate_machine_state
from autolab.cross_memory.partition import (
    GLOBAL_SEMANTIC_PARTITION,
    PartitionKey,
    PartitionKeyError,
    validate_identifier,
)
from autolab.cross_memory.records import MemoryRecord, PartitionChain
from autolab.cross_memory.scrub import scan_residual_identifiers, validate_invariant_shape
from autolab.cross_memory.tiers import (
    DEFAULT_SENSITIVITY,
    PARTITION_SCOPED_TIERS,
    PROMOTABLE_VALIDITY,
    CausalValidity,
    PromotionState,
    Sensitivity,
    Tier,
)

DENIAL_MESSAGE = "not found or not permitted"

KIND_IDENTITY_REGISTRY = "identity_registry"
KIND_CANDIDATE = "reflection_candidate"
KIND_GATE_EVALUATION = "gate_evaluation"
KIND_SEMANTIC = "semantic_invariant"
KIND_EVIDENCE = "promotion_evidence"
GATE_WRITTEN_KINDS = frozenset({KIND_GATE_EVALUATION, KIND_SEMANTIC})
RECORDER_WRITTEN_KINDS = frozenset({KIND_EVIDENCE})

SEMANTIC_PAYLOAD_FIELDS = frozenset({"invariant", "causal_validity", "gate_hash", "evidence_summary"})


def member_digest(identity: str) -> str:
    """Opaque digest of a reagent identity used only for k-anonymity counting."""
    return sha256_hex("autolab-memory/v2|member|" + " ".join(identity.lower().split()))


def _coerce_tier(tier: Any) -> Tier | None:
    try:
        return Tier(tier)
    except Exception:
        return None


class Role(str, Enum):
    STAGING_REVIEWER = "STAGING_REVIEWER"


@dataclass(frozen=True)
class _Binding:
    handle_id: str
    partition: PartitionKey
    requester: str
    roles: frozenset[Role]


@dataclass(frozen=True)
class GateReceipt:
    """Proof that the promotion gate returned PROMOTE for one specific invariant.

    Minted only inside the store after a PROMOTE verdict. The MAC uses a store-held secret that
    is never exposed, the receipt is bound to the invariant hash and gate hash, and it is
    single-use.
    """

    receipt_id: str
    candidate_record_id: str
    invariant_hash: str
    gate_hash: str
    causal_validity: str
    mac: str

    def fields(self) -> dict[str, str]:
        d = asdict(self)
        d.pop("mac")
        return d


class PartitionHandle:
    """Capability bound to one partition. All access is mediated and audited by the store."""

    __slots__ = ("_store", "_handle_id", "_token", "_partition", "_requester")

    def __init__(self, store: PartitionedMemoryStore, handle_id: str, token: str, partition: PartitionKey,
                 requester: str) -> None:
        object.__setattr__(self, "_store", store)
        object.__setattr__(self, "_handle_id", handle_id)
        object.__setattr__(self, "_token", token)
        object.__setattr__(self, "_partition", partition)
        object.__setattr__(self, "_requester", requester)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("PartitionHandle is immutable")

    def __reduce__(self):
        raise TypeError("partition handles are capabilities and cannot be serialized")

    def __repr__(self) -> str:
        return f"PartitionHandle(partition={self._partition}, requester={self._requester})"

    @property
    def partition(self) -> PartitionKey:
        return self._partition

    @property
    def requester(self) -> str:
        return self._requester

    # --- writes -------------------------------------------------------------------------------

    def write(self, tier: Tier, kind: str, payload: Mapping[str, Any], *,
              sensitivity: Sensitivity | None = None) -> str:
        """Append a Tier 0/1/2 record to this handle's own partition; returns the record id."""
        return self._store._write(self, tier, kind, payload, sensitivity)

    def stage_candidate(self, candidate: Mapping[str, Any]) -> str:
        """Stage a reflection candidate (Tier 2) for later promotion review."""
        return self._store._write(self, Tier.REFLECTION, KIND_CANDIDATE, candidate, None, PromotionState.STAGED)

    def register_identities(self, identities: Iterable[str]) -> str:
        """Register identity strings (Tier 1) that must never appear in promoted records."""
        values = sorted({i for i in identities if isinstance(i, str) and i.strip()})
        return self._store._write(self, Tier.EPISODIC, KIND_IDENTITY_REGISTRY, {"identities": values}, None)

    def write_machine_state(self, machine_id: str, update: Mapping[str, Any]) -> str:
        return self._store._machine_write(self, machine_id, update)

    # --- reads --------------------------------------------------------------------------------

    def get(self, record_id: str) -> MemoryRecord:
        return self._store._get(self, record_id)

    def list(self, tier: Tier, partition: PartitionKey | None = None) -> list[MemoryRecord]:
        """Records of ``tier`` in ``partition`` (default: own partition, or Tier 3 globally)."""
        return self._store._list(self, tier, partition)

    def __iter__(self) -> Iterator[MemoryRecord]:
        for tier in (Tier.WORKING, Tier.EPISODIC, Tier.REFLECTION):
            yield from self.list(tier)

    def semantic(self, concept_id: str | None = None) -> list[MemoryRecord]:
        recs = self._store._list(self, Tier.SEMANTIC, None)
        if concept_id is None:
            return recs
        return [r for r in recs if r.payload.get("invariant", {}).get("concept_id") == concept_id]

    def export(self) -> dict[str, Any]:
        """JSON-ready export of this partition's own Tier 0-2 records plus Tier 3 (never others)."""
        return self._store._export(self)

    def machine_state(self, machine_id: str) -> dict[str, Any]:
        return self._store._machine_read(self, machine_id)

    # --- promotion ----------------------------------------------------------------------------

    def prepare_promotion(self, candidate_id: str) -> dict[str, Any]:
        """Scrub an own Tier 2 candidate and return the proposed invariant and its record hash."""
        return self._store._prepare_promotion(self, candidate_id)

    def request_promotion(self, candidate_id: str, signatures: Iterable[Any] = ()) -> Any:
        """Run the store's promotion gate over an own Tier 2 candidate.

        The request carries no evidence. The gate uses the evidence recorded for this
        candidate by an EvidenceRecorder; a candidate without recorded evidence is denied.
        """
        return self._store._promote(self, candidate_id, tuple(signatures))

    def close(self) -> None:
        self._store.revoke_handle(self)


class EvidenceRecorder:
    """Capability that records promotion evidence for candidates of one partition.

    Issued by PartitionedMemoryStore.open_evidence_recorder to the data-acquisition
    side. It can only append evidence records; it cannot read memory or request promotion.
    """

    __slots__ = ("_store", "_partition", "_recorder_id", "_token")

    def __init__(self, store: "PartitionedMemoryStore", partition: PartitionKey, recorder_id: str, token: str) -> None:
        object.__setattr__(self, "_store", store)
        object.__setattr__(self, "_partition", partition)
        object.__setattr__(self, "_recorder_id", recorder_id)
        object.__setattr__(self, "_token", token)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("EvidenceRecorder is immutable")

    def __reduce__(self):
        raise TypeError("evidence recorders are capabilities and cannot be serialized")

    def __repr__(self) -> str:
        return f"EvidenceRecorder(partition={self._partition})"

    @property
    def partition(self) -> PartitionKey:
        return self._partition

    def record(self, candidate_id: str, evidence: Mapping[str, Any]) -> str:
        """Append evidence for candidate_id; the latest record for a candidate is used."""
        return self._store._record_evidence(self, candidate_id, evidence)


class PartitionedMemoryStore:
    def __init__(self, root: str | Path | None = None, *, master_key: bytes | None = None, gate: Any = None) -> None:
        self._lock = threading.RLock()
        self._secret = os.urandom(32)
        self._handle_key = derive_key(self._secret, "handle")
        self._receipt_key = derive_key(self._secret, "receipt")
        self._master_key = bytes(master_key) if master_key is not None else None
        if self._master_key is not None:
            derive_key(self._master_key, "check")
        self._root = Path(root) if root is not None else None
        self._chains: dict[PartitionKey, PartitionChain] = {}
        self._index: dict[str, tuple[PartitionKey, int]] = {}
        self._grants: set[tuple[PartitionKey, PartitionKey]] = set()
        self._bindings: dict[str, _Binding] = {}
        self._spent_receipts: set[str] = set()
        self._dp_spent: dict[tuple[str, str], float] = {}
        self._gate = gate
        self._recorders: dict[str, PartitionKey] = {}
        self._lock_fh = None
        if self._root is not None:
            self._acquire_root_lock()
        try:
            self._control = ControlJournal(self._root / "control" / "journal.jsonl" if self._root else None)
            self.audit = AuditLog(self._root / "audit.jsonl" if self._root else None)
            self.machine = MachineStateStore(self._root / "global" / "machine.jsonl" if self._root else None)
            self._chains[GLOBAL_SEMANTIC_PARTITION] = PartitionChain(GLOBAL_SEMANTIC_PARTITION)
            if self._root is not None:
                self._load()
                self._replay_control()
        except Exception:
            self.close()
            raise

    def __reduce__(self):
        raise TypeError("PartitionedMemoryStore cannot be serialized")

    def __repr__(self) -> str:
        return f"PartitionedMemoryStore(partitions={len(self._chains) - 1})"

    @property
    def gate(self) -> Any:
        if self._gate is None:
            from autolab.cross_memory.gate import PromotionGate

            self._gate = PromotionGate()
        return self._gate

    # --- administration -----------------------------------------------------------------------

    def open_partition(self, partition: PartitionKey, requester: str,
                       roles: Iterable[Role] = ()) -> PartitionHandle:
        """Issue a capability handle bound to ``partition`` for ``requester``."""
        if not isinstance(partition, PartitionKey) or partition.is_reserved:
            raise PartitionKeyError("handles can only be issued for user partitions")
        requester = validate_identifier(requester, "requester")
        role_set = frozenset(Role(r) for r in roles)
        handle_id = os.urandom(16).hex()
        with self._lock:
            self._bindings[handle_id] = _Binding(handle_id, partition, requester, role_set)
            self._register_partition(partition)
        token = hmac_hex(self._handle_key, f"{handle_id}|{partition.canonical()}|{requester}".encode())
        return PartitionHandle(self, handle_id, token, partition, requester)

    def revoke_handle(self, handle: PartitionHandle) -> None:
        with self._lock:
            self._bindings.pop(getattr(handle, "_handle_id", None), None)

    def grant_episodic(self, source: PartitionKey, grantee: PartitionKey) -> None:
        """Allow ``grantee`` to read ``source``'s Tier 1. Only within one ``(tenant, project)``."""
        if not (isinstance(source, PartitionKey) and isinstance(grantee, PartitionKey)):
            raise PartitionKeyError("grants need partition keys")
        if source.is_reserved or grantee.is_reserved or source == grantee or not source.same_project(grantee):
            raise PermissionError("Tier 1 grants are only possible between campaigns of one (tenant, project)")
        with self._lock:
            self._control.append("grant_episodic", {"source": source.to_dict(), "grantee": grantee.to_dict()})
            self._grants.add((source, grantee))

    def revoke_episodic(self, source: PartitionKey, grantee: PartitionKey) -> None:
        if not (isinstance(source, PartitionKey) and isinstance(grantee, PartitionKey)):
            raise PartitionKeyError("grants need partition keys")
        with self._lock:
            self._control.append("revoke_episodic", {"source": source.to_dict(), "grantee": grantee.to_dict()})
            self._grants.discard((source, grantee))

    def verify_integrity(self) -> dict[str, tuple[bool, str]]:
        with self._lock:
            report = {str(k): c.verify() for k, c in self._chains.items()}
        report["__audit__"] = self.audit.verify()
        report["__machine__"] = self.machine.verify()
        return report

    # --- access control -----------------------------------------------------------------------

    def _binding(self, handle: Any) -> _Binding | None:
        try:
            if not isinstance(handle, PartitionHandle) or handle._store is not self:
                return None
            binding = self._bindings.get(handle._handle_id)
            if binding is None:
                return None
            expected = hmac_hex(
                self._handle_key, f"{binding.handle_id}|{binding.partition.canonical()}|{binding.requester}".encode()
            )
            if not constant_time_equal(expected, handle._token):
                return None
            return binding
        except Exception:
            return None

    def _policy(self, b: _Binding, tier: Tier, target: Any) -> tuple[bool, str]:
        if tier is Tier.SEMANTIC:
            return (target == GLOBAL_SEMANTIC_PARTITION, "tier 3 global read")
        if tier is Tier.MACHINE:
            return True, "tier M global"
        if not isinstance(target, PartitionKey) or target.is_reserved or tier not in PARTITION_SCOPED_TIERS:
            return False, "invalid target partition or tier"
        req = b.partition
        if req == target:
            return True, "own partition"
        if tier is Tier.EPISODIC and req.same_project(target) and (target, req) in self._grants:
            return True, "explicit tier 1 grant within (tenant, project)"
        if tier is Tier.REFLECTION and req.same_tenant(target) and Role.STAGING_REVIEWER in b.roles:
            return True, "staging role within tenant"
        return False, f"cross-partition {tier.value} read without capability"

    def _decide(self, handle: Any, action: str, tier: Tier | None, target: Any, record_id: str | None = None,
                *, force_deny: str | None = None) -> _Binding:
        """Fail-closed access decision; always audited. Returns the binding or raises AccessDenied."""
        binding = self._binding(handle)
        allow, reason = False, "unverified handle"
        if binding is not None:
            if force_deny is not None:
                reason = force_deny
            else:
                try:
                    allow, reason = self._policy(binding, tier, target)
                    allow = allow is True
                except Exception as exc:
                    allow, reason = False, f"access check raised {type(exc).__name__}"
        try:
            self.audit.append(
                requester=binding.requester if binding else "<unverified>",
                requester_partition=str(binding.partition) if binding else "<unverified>",
                action=action,
                tier=tier.value if isinstance(tier, Tier) else "?",
                target_partition=str(target) if isinstance(target, PartitionKey) else None,
                record_id=record_id if isinstance(record_id, str) else None,
                outcome=ALLOW if allow else DENY,
                reason=reason,
            )
        except Exception:
            allow = False
        if not allow or binding is None:
            raise AccessDenied(DENIAL_MESSAGE)
        return binding

    # --- handle operations --------------------------------------------------------------------

    def _write(self, handle: PartitionHandle, tier: Any, kind: str, payload: Mapping[str, Any],
               sensitivity: Sensitivity | None, state: PromotionState | None = None) -> str:
        tier = _coerce_tier(tier)
        if tier not in PARTITION_SCOPED_TIERS:
            reason = "tier 3 is written only through the promotion gate" if tier is Tier.SEMANTIC else (
                "tier M is written through write_machine_state")
            self._decide(handle, "write", tier if isinstance(tier, Tier) else None, None, force_deny=reason)
        if kind in GATE_WRITTEN_KINDS:
            self._decide(handle, "write", tier, None, force_deny=f"kind {kind} is written by the gate only")
        if kind in RECORDER_WRITTEN_KINDS:
            self._decide(handle, "write", tier, None,
                         force_deny=f"kind {kind} is written only by an evidence recorder")
        binding = self._decide(handle, "write", tier, getattr(handle, "_partition", None))
        target = binding.partition
        sens = Sensitivity(sensitivity) if sensitivity is not None else DEFAULT_SENSITIVITY[tier]
        return self._append(target, tier, kind, payload, sens, state=state).record_id

    def _append(self, partition: PartitionKey, tier: Tier, kind: str, payload: Mapping[str, Any],
                sensitivity: Sensitivity, *, state: PromotionState | None = None,
                validity: CausalValidity | None = None) -> MemoryRecord:
        with self._lock:
            chain = self._chains.setdefault(partition, PartitionChain(partition))
            record = chain.build(tier, kind, payload, sensitivity, validity, state)
            self._persist(record)
            chain.append(record)
            self._index[record.record_id] = (partition, record.seq)
            return record

    def _stored(self, record_id: Any) -> tuple[PartitionChain, int] | None:
        if not isinstance(record_id, str):
            return None
        loc = self._index.get(record_id)
        if loc is None:
            return None
        return self._chains[loc[0]], loc[1]

    def _get(self, handle: PartitionHandle, record_id: str) -> MemoryRecord:
        with self._lock:
            found = self._stored(record_id)
            if found is None:
                self._decide(handle, "get", None, None, record_id, force_deny="unknown record id")
            chain, idx = found
            rec = chain.at(idx)
            self._decide(handle, "get", rec.tier, chain.partition, record_id)
            return self._verified_copy(chain, idx)

    def _verified_copy(self, chain: PartitionChain, idx: int) -> MemoryRecord:
        ok, reason = chain.verify_record(idx)
        if not ok:
            raise IntegrityError(f"stored record failed verification: {reason}")
        return chain.at(idx).copy()

    def _list(self, handle: PartitionHandle, tier: Any, partition: PartitionKey | None) -> list[MemoryRecord]:
        tier = _coerce_tier(tier)
        if not isinstance(tier, Tier) or tier is Tier.MACHINE:
            self._decide(handle, "list", tier if isinstance(tier, Tier) else None, partition,
                         force_deny="list needs a record tier")
        if tier is Tier.SEMANTIC:
            target = GLOBAL_SEMANTIC_PARTITION
        elif partition is None:
            target = getattr(handle, "_partition", None)
            binding = self._binding(handle)
            target = binding.partition if binding else target
        else:
            target = partition
        self._decide(handle, "list", tier, target)
        with self._lock:
            chain = self._chains.get(target)
            if chain is None:
                return []
            return [self._verified_copy(chain, i) for i, r in enumerate(chain.records()) if r.tier is tier]

    def _export(self, handle: PartitionHandle) -> dict[str, Any]:
        binding = self._decide(handle, "export", Tier.WORKING, getattr(handle, "_partition", None))
        records = [r.to_dict() for t in (Tier.WORKING, Tier.EPISODIC, Tier.REFLECTION)
                   for r in self._list(handle, t, binding.partition)]
        semantic = [r.to_dict() for r in self._list(handle, Tier.SEMANTIC, None)]
        return json_copy({"partition": binding.partition.to_dict(), "records": records, "semantic": semantic})

    def _machine_read(self, handle: PartitionHandle, machine_id: str) -> dict[str, Any]:
        self._decide(handle, "machine_read", Tier.MACHINE, None)
        return self.machine.current(machine_id)

    def _machine_write(self, handle: PartitionHandle, machine_id: str, update: Mapping[str, Any]) -> str:
        with self._lock:
            binding = self._binding(handle)
            if binding is None:
                self._decide(handle, "machine_write", Tier.MACHINE, None)
            try:
                machine_id = validate_identifier(machine_id, "machine_id")
                validated = validate_machine_state(update)
            except (MachineStateSchemaError, PartitionKeyError) as exc:
                try:
                    self._decide(handle, "machine_write", Tier.MACHINE, None, force_deny=f"schema: {exc}")
                except AccessDenied:
                    pass
                raise
            self._decide(handle, "machine_write", Tier.MACHINE, None)
            return self.machine.write(machine_id, validated)

    def _source_identities(self, partition: PartitionKey) -> frozenset[str]:
        with self._lock:
            chain = self._chains.get(partition)
            out: set[str] = set()
            if chain is not None:
                for r in chain.records():
                    if r.tier is Tier.EPISODIC and r.kind == KIND_IDENTITY_REGISTRY:
                        out.update(i for i in r.payload.get("identities", []) if isinstance(i, str))
            return frozenset(out)

    # --- Tier 3 -------------------------------------------------------------------------------

    def _receipt_mac(self, fields: Mapping[str, str]) -> str:
        return hmac_hex(self._receipt_key, canonical_bytes({"domain": "gate-receipt", **fields}))

    def _mint_receipt(self, candidate_record_id: str, invariant: Mapping[str, Any], gate_hash: str,
                      causal_validity: CausalValidity) -> GateReceipt:
        fields = {
            "receipt_id": os.urandom(16).hex(),
            "candidate_record_id": candidate_record_id,
            "invariant_hash": digest(invariant),
            "gate_hash": gate_hash,
            "causal_validity": causal_validity.value,
        }
        return GateReceipt(**fields, mac=self._receipt_mac(fields))

    def commit_semantic(self, receipt: Any, payload: Mapping[str, Any]) -> str:
        """The only Tier 3 write path. Requires a valid, unspent receipt bound to ``payload``."""
        try:
            record = self._commit_semantic(receipt, payload)
        except Exception as exc:
            self.audit.append(requester="<gate>", requester_partition="<gate>", action="commit_semantic",
                              tier=Tier.SEMANTIC.value, target_partition=str(GLOBAL_SEMANTIC_PARTITION),
                              record_id=None, outcome=DENY, reason=str(exc)[:200])
            if isinstance(exc, ReceiptError):
                raise
            raise ReceiptError(f"tier 3 write refused: {exc}") from None
        self.audit.append(requester="<gate>", requester_partition="<gate>", action="commit_semantic",
                          tier=Tier.SEMANTIC.value, target_partition=str(GLOBAL_SEMANTIC_PARTITION),
                          record_id=record.record_id, outcome=ALLOW, reason="gate receipt verified")
        return record.record_id

    def _commit_semantic(self, receipt: Any, payload: Mapping[str, Any]) -> MemoryRecord:
        if type(receipt) is not GateReceipt:
            raise ReceiptError("missing gate receipt")
        if not constant_time_equal(self._receipt_mac(receipt.fields()), str(receipt.mac)):
            raise ReceiptError("receipt MAC does not verify")
        with self._lock:
            if receipt.receipt_id in self._spent_receipts:
                raise ReceiptError("receipt already spent")
            if not isinstance(payload, Mapping) or set(payload) != SEMANTIC_PAYLOAD_FIELDS:
                raise ReceiptError("tier 3 payload has the wrong fields")
            payload = json_copy(dict(payload))
            if digest(payload["invariant"]) != receipt.invariant_hash or payload["gate_hash"] != receipt.gate_hash:
                raise ReceiptError("receipt is bound to a different invariant")
            validity = CausalValidity(payload["causal_validity"])
            if validity.value != receipt.causal_validity or validity not in PROMOTABLE_VALIDITY:
                raise ReceiptError("causal validity is not promotable")
            problems = validate_invariant_shape(payload["invariant"])
            if problems:
                raise ReceiptError(f"invariant shape: {problems[0]}")
            if not payload["invariant"].get("reagent_classes"):
                raise ReceiptError("invariant must declare at least one reagent class")
            source = self._index.get(receipt.candidate_record_id)
            identities = self._source_identities(source[0]) if source else frozenset()
            if scan_residual_identifiers(payload, identities):
                raise ReceiptError("residual identifiers in tier 3 payload")
            self._spent_receipts.add(receipt.receipt_id)
            return self._append(GLOBAL_SEMANTIC_PARTITION, Tier.SEMANTIC, KIND_SEMANTIC, payload, Sensitivity.PUBLIC,
                                state=PromotionState.PROMOTED, validity=validity)

    # --- promotion (wired to autolab.cross_memory.gate) ---------------------------------------

    def _own_candidate(self, handle: PartitionHandle, candidate_id: str) -> tuple[_Binding, MemoryRecord]:
        rec = self._get(handle, candidate_id)
        binding = self._binding(handle)
        if binding is None or rec.partition != binding.partition or rec.tier is not Tier.REFLECTION \
                or rec.kind != KIND_CANDIDATE:
            self._decide(handle, "promote", Tier.REFLECTION, rec.partition, candidate_id,
                         force_deny="only the owning partition can promote its own staged candidate")
        return binding, rec

    def _prepare_promotion(self, handle: PartitionHandle, candidate_id: str) -> dict[str, Any]:
        binding, rec = self._own_candidate(handle, candidate_id)
        return self.gate.prepare(rec, self._source_identities(binding.partition))

    def _cross_partition_context(self, source: PartitionKey, candidate: MemoryRecord) -> Any:
        """Identity-free counts the gate needs from other partitions (G8 and G9).

        Computed here, from the store's own verified records, so callers cannot assert them:
        the number of other tenants whose gate evaluations for the same concept passed G1-G7,
        and, per disclosed reagent class, the number of distinct members and distinct tenants
        across verified, evidence-backed candidates. Unverified drafts and failed evaluations
        never count, and sibling campaigns of the same tenant count as one tenant. Only counts
        leave this method.
        """
        from autolab.cross_memory.gate import WITHIN_PARTITION_CLAUSES, CrossPartitionContext

        concept = candidate.payload.get("concept_id")
        raw_reagents = candidate.payload.get("reagents")
        if not isinstance(raw_reagents, (list, tuple)):
            raw_reagents = ()
        classes = {
            r.get("reagent_class")
            for r in raw_reagents
            if isinstance(r, Mapping) and isinstance(r.get("reagent_class"), str)
        }
        tenants: set[str] = set()
        members: dict[str, set[str]] = {}
        tenants_by_class: dict[str, set[str]] = {}
        with self._lock:
            for key, chain in self._chains.items():
                if key.is_reserved:
                    continue
                candidates: list[MemoryRecord] = []
                latest_ev: dict[str, tuple[int, MemoryRecord]] = {}
                latest_eval: dict[str, tuple[int, MemoryRecord]] = {}
                for i, r in enumerate(chain.records()):
                    if r.tier is not Tier.REFLECTION or not chain.verify_record(i)[0]:
                        continue
                    if r.kind == KIND_CANDIDATE:
                        candidates.append(r)
                    elif r.kind == KIND_EVIDENCE:
                        cid = r.payload.get("candidate_id")
                        if isinstance(cid, str):
                            latest_ev[cid] = (i, r)
                    elif r.kind == KIND_GATE_EVALUATION:
                        cid = r.payload.get("candidate_record_id")
                        if isinstance(cid, str):
                            latest_eval[cid] = (i, r)
                if key.tenant_id != source.tenant_id:
                    for cid, (eval_seq, eval_rec) in latest_eval.items():
                        if eval_rec.payload.get("concept_id") != concept:
                            continue
                        if eval_rec.payload.get("verdict") == "REJECT":
                            continue
                        clauses = eval_rec.payload.get("clauses") or {}
                        if not all((clauses.get(c) or {}).get("pass") is True for c in WITHIN_PARTITION_CLAUSES):
                            continue
                        ev_entry = latest_ev.get(cid)
                        if ev_entry is not None and ev_entry[0] > eval_seq:
                            # Newer evidence superseded this evaluation; require it to pass G1-G7 too.
                            cand_rec = next((c for c in candidates if c.record_id == cid), None)
                            if cand_rec is None:
                                continue
                            try:
                                fresh_ev = derive_evidence(ev_entry[1].payload)
                            except Exception:
                                continue
                            if not self.gate.passes_within_partition(cand_rec.payload, fresh_ev):
                                continue
                        tenants.add(key.tenant_id)
                if not classes:
                    continue
                for r in candidates:
                    ev_entry = latest_ev.get(r.record_id)
                    if ev_entry is None:
                        continue
                    ev_seq, ev_rec = ev_entry
                    try:
                        derived_ev = derive_evidence(ev_rec.payload)
                    except Exception:
                        continue
                    if r.record_id != candidate.record_id:
                        eval_entry = latest_eval.get(r.record_id)
                        if eval_entry is not None and eval_entry[0] > ev_seq:
                            ev_payload = eval_entry[1].payload
                            ev_clauses = ev_payload.get("clauses") or {}
                            if ev_payload.get("verdict") == "REJECT" or not all(
                                (ev_clauses.get(c) or {}).get("pass") is True for c in WITHIN_PARTITION_CLAUSES
                            ):
                                continue
                        if not self.gate.passes_within_partition(r.payload, derived_ev):
                            continue
                    r_reagents = r.payload.get("reagents")
                    if not isinstance(r_reagents, (list, tuple)):
                        continue
                    for reagent in r_reagents:
                        if not isinstance(reagent, Mapping):
                            continue
                        cls, ident = reagent.get("reagent_class"), reagent.get("identity")
                        if cls in classes and isinstance(ident, str) and ident.strip():
                            members.setdefault(cls, set()).add(member_digest(ident))
                            tenants_by_class.setdefault(cls, set()).add(key.tenant_id)
        return CrossPartitionContext(
            replicating_tenants=len(tenants),
            class_members={c: len(v) for c, v in members.items()},
            class_partitions={c: len(v) for c, v in tenants_by_class.items()},
        )

    def _candidate_already_promoted(self, partition: PartitionKey, candidate_id: str) -> bool:
        chain = self._chains.get(partition)
        sem_chain = self._chains.get(GLOBAL_SEMANTIC_PARTITION)
        if chain is None or sem_chain is None:
            return False
        committed_hashes = {
            r.payload.get("gate_hash")
            for i, r in enumerate(sem_chain.records())
            if r.tier is Tier.SEMANTIC and r.kind == KIND_SEMANTIC and sem_chain.verify_record(i)[0]
        }
        for i, r in enumerate(chain.records()):
            if (
                r.tier is Tier.REFLECTION
                and r.kind == KIND_GATE_EVALUATION
                and r.payload.get("candidate_record_id") == candidate_id
                and r.payload.get("verdict") == "PROMOTE"
                and r.payload.get("gate_hash") in committed_hashes
                and chain.verify_record(i)[0]
            ):
                return True
        return False

    def _promote(self, handle: PartitionHandle, candidate_id: str, signatures: tuple) -> Any:
        from autolab.cross_memory.gate import CrossPartitionContext, PromotionOutcome

        with self._lock:
            binding, rec = self._own_candidate(handle, candidate_id)
            budget_key = (binding.partition.tenant_id, binding.partition.project_id)
            spent = self._dp_spent.get(budget_key, 0.0)
            evidence = self._recorded_evidence(binding.partition, rec.record_id)
            already_promoted = self._candidate_already_promoted(binding.partition, rec.record_id)
            # Never consult cross-tenant state when there is no recorded evidence (closes zero-cost probing).
            cross_ctx = (
                self._cross_partition_context(binding.partition, rec)
                if evidence is not None
                else CrossPartitionContext()
            )
            evaluation = self.gate.evaluate(
                rec, evidence, signatures,
                source_identities=self._source_identities(binding.partition),
                cross_partition=cross_ctx,
                dp_epsilon_spent=spent,
                already_promoted=already_promoted,
            )
            eval_id = self._append(binding.partition, Tier.REFLECTION, KIND_GATE_EVALUATION, evaluation.to_dict(),
                                   Sensitivity.TENANT_CONFIDENTIAL).record_id
            semantic_id = None
            if evaluation.verdict == "PROMOTE":
                cost = float(evaluation.dp_epsilon_cost)
                current_spent = self._dp_spent.get(budget_key, 0.0)
                if current_spent + cost > self.gate.config.dp_epsilon_budget + 1e-12:
                    raise ReceiptError("differential-privacy budget exhausted")
                receipt = self._mint_receipt(rec.record_id, evaluation.invariant, evaluation.gate_hash,
                                             CausalValidity(evaluation.causal_validity))
                # Debit DP budget durably BEFORE committing to global/semantic.jsonl so a crash
                # between the two can never commit to Tier 3 without debiting DP budget.
                self._control.append("dp_spend", {
                    "tenant_id": budget_key[0],
                    "project_id": budget_key[1],
                    "epsilon": cost,
                    "candidate_record_id": rec.record_id,
                    "gate_hash": evaluation.gate_hash,
                })
                self._dp_spent[budget_key] = current_spent + cost
                semantic_id = self.commit_semantic(receipt, evaluation.semantic_payload())
            self.audit.append(requester=binding.requester, requester_partition=str(binding.partition),
                              action="promote", tier=Tier.REFLECTION.value, target_partition=str(binding.partition),
                              record_id=rec.record_id, outcome=ALLOW if semantic_id else DENY,
                              reason=f"{evaluation.verdict}:{evaluation.first_violated_clause or '-'}")
            return PromotionOutcome(evaluation=evaluation, evaluation_record_id=eval_id, semantic_record_id=semantic_id)

    # --- durable control state ----------------------------------------------------------------

    def _acquire_root_lock(self) -> None:
        """Exclusive advisory lock: one process owns a durable store root at a time."""
        import fcntl

        assert self._root is not None
        self._root.mkdir(parents=True, exist_ok=True)
        fh = open(self._root / "store.lock", "a+")
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fh.close()
            raise IntegrityError("store root is locked by another process") from None
        self._lock_fh = fh

    def close(self) -> None:
        """Release the root lock."""
        fh = self._lock_fh
        if fh is not None:
            self._lock_fh = None
            import fcntl

            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            finally:
                fh.close()

    def _replay_control(self) -> None:
        registered: set[PartitionKey] = set()
        for e in self._control.entries():
            body = e["body"]
            try:
                if e["type"] == "partition_registered":
                    registered.add(PartitionKey.from_dict(body["partition"]))
                elif e["type"] == "grant_episodic":
                    self._grants.add((PartitionKey.from_dict(body["source"]), PartitionKey.from_dict(body["grantee"])))
                elif e["type"] == "revoke_episodic":
                    self._grants.discard((PartitionKey.from_dict(body["source"]), PartitionKey.from_dict(body["grantee"])))
                elif e["type"] == "dp_spend":
                    key = (str(body["tenant_id"]), str(body["project_id"]))
                    raw_eps = body["epsilon"]
                    if isinstance(raw_eps, bool) or not isinstance(raw_eps, (int, float)):
                        raise ValueError("non-numeric spend")
                    eps = float(raw_eps)
                    if not math.isfinite(eps) or eps < 0:
                        raise ValueError("invalid spend")
                    self._dp_spent[key] = self._dp_spent.get(key, 0.0) + eps
            except IntegrityError:
                raise
            except Exception:
                raise IntegrityError(f"control journal entry {e['seq']} is malformed") from None
        on_disk = {k for k in self._chains if not k.is_reserved}
        missing = on_disk - registered
        if missing:
            raise IntegrityError(f"partition chains without a registered partition key: {sorted(map(str, missing))}")
        for key in registered:
            self._chains.setdefault(key, PartitionChain(key))

    def _register_partition(self, partition: PartitionKey) -> None:
        if partition in self._chains:
            return
        self._control.append("partition_registered", {"partition": partition.to_dict()})
        self._chains[partition] = PartitionChain(partition)

    def registered_partitions(self) -> tuple[PartitionKey, ...]:
        with self._lock:
            return tuple(sorted((k for k in self._chains if not k.is_reserved), key=str))

    # --- evidence recorder --------------------------------------------------------------------

    def open_evidence_recorder(self, partition: PartitionKey, recorder_id: str) -> EvidenceRecorder:
        """Issue an evidence-recorder capability for one partition (data-acquisition side only)."""
        if not isinstance(partition, PartitionKey) or partition.is_reserved:
            raise PartitionKeyError("recorders can only be issued for user partitions")
        recorder_id = validate_identifier(recorder_id, "recorder_id")
        rid = os.urandom(16).hex()
        with self._lock:
            self._recorders[rid] = partition
            self._register_partition(partition)
        token = hmac_hex(self._handle_key, f"recorder|{rid}|{partition.canonical()}".encode())
        self.audit.append(requester=recorder_id, requester_partition=str(partition), action="open_recorder",
                          tier=Tier.REFLECTION.value, target_partition=str(partition), record_id=None,
                          outcome=ALLOW, reason="evidence recorder issued")
        return EvidenceRecorder(self, partition, rid, token)

    def _record_evidence(self, recorder: Any, candidate_id: str, evidence: Mapping[str, Any]) -> str:
        partition = None
        try:
            if isinstance(recorder, EvidenceRecorder) and recorder._store is self:
                bound = self._recorders.get(recorder._recorder_id)
                if bound is not None and bound == recorder._partition and constant_time_equal(
                    recorder._token,
                    hmac_hex(self._handle_key, f"recorder|{recorder._recorder_id}|{bound.canonical()}".encode()),
                ):
                    partition = bound
        except Exception:
            partition = None
        if partition is None:
            self.audit.append(requester="<recorder>", requester_partition="<unknown>", action="record_evidence",
                              tier=Tier.REFLECTION.value, target_partition=None, record_id=None,
                              outcome=DENY, reason="invalid evidence recorder")
            raise AccessDenied(DENIAL_MESSAGE)
        with self._lock:
            loc = self._index.get(candidate_id) if isinstance(candidate_id, str) else None
            cand = self._chains[loc[0]].at(loc[1]) if loc else None
        if cand is None or cand.partition != partition or cand.tier is not Tier.REFLECTION                 or cand.kind != KIND_CANDIDATE:
            self.audit.append(requester="<recorder>", requester_partition=str(partition), action="record_evidence",
                              tier=Tier.REFLECTION.value, target_partition=str(partition), record_id=None,
                              outcome=DENY, reason="candidate is not a staged candidate of this partition")
            raise AccessDenied(DENIAL_MESSAGE)
        body = dict(evidence) if isinstance(evidence, Mapping) else {}
        body["candidate_id"] = candidate_id
        try:
            body = validate_evidence_payload(body)
        except (EvidenceFormatError, ValueError, TypeError) as exc:
            self.audit.append(requester="<recorder>", requester_partition=str(partition), action="record_evidence",
                              tier=Tier.REFLECTION.value, target_partition=str(partition), record_id=candidate_id,
                              outcome=DENY, reason=f"malformed evidence: {exc}"[:200])
            raise EvidenceFormatError(str(exc)) from None
        rec = self._append(partition, Tier.REFLECTION, KIND_EVIDENCE, body, Sensitivity.TENANT_CONFIDENTIAL)
        self.audit.append(requester="<recorder>", requester_partition=str(partition), action="record_evidence",
                          tier=Tier.REFLECTION.value, target_partition=str(partition), record_id=rec.record_id,
                          outcome=ALLOW, reason="evidence recorded")
        return rec.record_id

    def _recorded_evidence(self, partition: PartitionKey, candidate_id: str) -> Any:
        """Derive gate evidence from the latest verified evidence record for the candidate."""
        latest = None
        with self._lock:
            chain = self._chains.get(partition)
            if chain is not None:
                for i, r in enumerate(chain.records()):
                    if r.kind == KIND_EVIDENCE and r.tier is Tier.REFLECTION                             and r.payload.get("candidate_id") == candidate_id and chain.verify_record(i)[0]:
                        latest = r
        if latest is None:
            return None
        try:
            return derive_evidence(latest.payload)
        except Exception:
            return None

    # --- persistence --------------------------------------------------------------------------

    def _chain_path(self, partition: PartitionKey) -> Path:
        assert self._root is not None
        if partition == GLOBAL_SEMANTIC_PARTITION:
            return self._root / "global" / "semantic.jsonl"
        return self._root / "partitions" / partition.tenant_id / partition.project_id / f"{partition.campaign_id}.jsonl"

    def _cipher(self, partition: PartitionKey) -> PayloadCipher | None:
        if self._master_key is None or partition.is_reserved:
            return None
        return PayloadCipher(derive_key(self._master_key, "partition", partition.tenant_id, partition.project_id))

    @staticmethod
    def _aad(line: Mapping[str, Any]) -> bytes:
        return canonical_bytes({k: line[k] for k in ("partition", "tier", "kind", "seq", "record_id")})

    def _persist(self, record: MemoryRecord) -> None:
        if self._root is None:
            return
        line = record.to_dict()
        cipher = self._cipher(record.partition)
        if cipher is not None:
            payload = line.pop("payload")
            line["payload_enc"] = cipher.seal(canonical_bytes(payload), self._aad(line))
        path = self._chain_path(record.partition)
        path.parent.mkdir(parents=True, exist_ok=True)
        durable_append_line(path, canonical_json(line))

    def _load(self) -> None:
        assert self._root is not None
        paths = [(GLOBAL_SEMANTIC_PARTITION, self._root / "global" / "semantic.jsonl")]
        for p in sorted((self._root / "partitions").glob("*/*/*.jsonl")):
            try:
                key = PartitionKey(p.parent.parent.name, p.parent.name, p.stem)
            except PartitionKeyError:
                raise IntegrityError(f"malformed partition path {p.name}") from None
            if key.is_reserved:
                raise IntegrityError("reserved partition found under partitions/")
            paths.append((key, p))
        for key, path in paths:
            if not path.exists():
                continue
            chain = self._chains.setdefault(key, PartitionChain(key))
            cipher = self._cipher(key)
            try:
                data = path.read_bytes()
            except OSError as exc:
                raise IntegrityError(f"chain file {path.name} unreadable: {exc}") from None
            if data and not data.endswith(b"\n"):
                raise IntegrityError(f"chain file {path.name} ends with a torn line; inspect before reopening")
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                raise IntegrityError(f"chain file {path.name} is not valid UTF-8") from None
            for i, raw in enumerate(text.splitlines()):
                if not raw.strip():
                    raise IntegrityError(f"chain file {path.name} has an empty line at seq {i}")
                try:
                    line = json.loads(raw)
                    if PartitionKey.from_dict(line["partition"]) != key:
                        raise IntegrityError("record partition label does not match its file (relabeled?)")
                    if "payload_enc" in line:
                        if cipher is None:
                            raise IntegrityError("encrypted record but no master key")
                        payload = json.loads(cipher.open(line["payload_enc"], self._aad(line)))
                    else:
                        if cipher is not None:
                            raise IntegrityError("plaintext record in an encrypted store")
                        payload = line["payload"]
                    rec = MemoryRecord(
                        record_id=line["record_id"],
                        tier=Tier(line["tier"]),
                        partition=key,
                        kind=line["kind"],
                        seq=line["seq"],
                        payload=payload,
                        sensitivity=Sensitivity(line["sensitivity"]),
                        prev_hash=line["prev_hash"],
                        entry_hash=line["entry_hash"],
                        causal_validity=CausalValidity(line["causal_validity"]) if line["causal_validity"] else None,
                        promotion_state=PromotionState(line["promotion_state"]) if line["promotion_state"] else None,
                    )
                    if (rec.tier is Tier.SEMANTIC) != (key == GLOBAL_SEMANTIC_PARTITION):
                        raise IntegrityError("tier does not match its chain")
                    chain.append(rec)
                except IntegrityError:
                    raise
                except Exception as exc:
                    raise IntegrityError(f"unreadable record in {path.name}: {type(exc).__name__}") from None
                self._index[rec.record_id] = (key, rec.seq)

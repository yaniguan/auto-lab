"""Partition keys: the unit of isolation for cross-experiment memory.

A :class:`PartitionKey` is ``(tenant_id, project_id, campaign_id)``. It participates in the
primary key of every stored record and in every record hash, so a record cannot be relabeled
into another partition without breaking integrity verification.

Identifiers are opaque: lowercase ASCII letters, digits, ``_`` and ``-``, 1-64 characters,
starting with a letter or digit. This keeps them filesystem-safe (one directory per
``(tenant_id, project_id)``), rules out path traversal, and discourages embedding names.
Identifiers starting with ``__`` are reserved for the store's own global partitions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping

from autolab.cross_memory._canonical import canonical_json, sha256_hex

_ID_RE = re.compile(r"\A[a-z0-9][a-z0-9_-]{0,63}\Z")
_RESERVED_RE = re.compile(r"\A__[a-z0-9_]{1,60}__\Z")


class PartitionKeyError(ValueError):
    """Raised for malformed or reserved partition identifiers."""


def validate_identifier(value: object, field: str, *, allow_reserved: bool = False) -> str:
    """Return ``value`` if it is a valid opaque identifier, else raise :class:`PartitionKeyError`."""
    if not isinstance(value, str):
        raise PartitionKeyError(f"{field} must be a string, got {type(value).__name__}")
    if allow_reserved and _RESERVED_RE.fullmatch(value):
        return value
    if not _ID_RE.fullmatch(value):
        raise PartitionKeyError(
            f"{field}={value!r} is not an opaque identifier (expected [a-z0-9][a-z0-9_-]{{0,63}})"
        )
    return value


@dataclass(frozen=True)
class PartitionKey:
    """``(tenant_id, project_id, campaign_id)``; frozen, validated, canonically serialized."""

    tenant_id: str
    project_id: str
    campaign_id: str

    def __post_init__(self) -> None:
        # Reserved identifiers are only legal as a complete reserved key (the store's globals).
        reserved = isinstance(self.tenant_id, str) and _RESERVED_RE.fullmatch(self.tenant_id) is not None
        validate_identifier(self.tenant_id, "tenant_id", allow_reserved=reserved)
        validate_identifier(self.project_id, "project_id", allow_reserved=reserved)
        validate_identifier(self.campaign_id, "campaign_id", allow_reserved=reserved)
        if reserved and not all(_RESERVED_RE.fullmatch(v) for v in (self.project_id, self.campaign_id)):
            raise PartitionKeyError("a reserved tenant_id requires reserved project_id and campaign_id")

    @property
    def is_reserved(self) -> bool:
        return _RESERVED_RE.fullmatch(self.tenant_id) is not None

    def to_dict(self) -> dict[str, str]:
        return {"tenant_id": self.tenant_id, "project_id": self.project_id, "campaign_id": self.campaign_id}

    def canonical(self) -> str:
        """Canonical JSON text; the exact bytes committed to by record and chain hashes."""
        return canonical_json(self.to_dict())

    def digest(self) -> str:
        """Stable SHA-256 of the canonical key (usable as an opaque partition reference)."""
        return sha256_hex("autolab-memory/v2|partition|" + self.canonical())

    def same_tenant(self, other: PartitionKey) -> bool:
        return self.tenant_id == other.tenant_id

    def same_project(self, other: PartitionKey) -> bool:
        return self.tenant_id == other.tenant_id and self.project_id == other.project_id

    def __str__(self) -> str:
        return f"{self.tenant_id}/{self.project_id}/{self.campaign_id}"

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PartitionKey:
        if not isinstance(data, Mapping):
            raise PartitionKeyError("partition must be a mapping")
        extra = set(data) - {"tenant_id", "project_id", "campaign_id"}
        if extra:
            raise PartitionKeyError(f"unexpected partition fields: {sorted(extra)}")
        try:
            return cls(data["tenant_id"], data["project_id"], data["campaign_id"])
        except KeyError as exc:
            raise PartitionKeyError(f"missing partition field {exc}") from None

    @classmethod
    def parse(cls, text: str) -> PartitionKey:
        """Parse the ``tenant/project/campaign`` form produced by ``str()``."""
        if not isinstance(text, str):
            raise PartitionKeyError("partition text must be a string")
        parts = text.split("/")
        if len(parts) != 3:
            raise PartitionKeyError(f"expected tenant/project/campaign, got {text!r}")
        return cls(*parts)


def user_partition(tenant_id: str, project_id: str, campaign_id: str) -> PartitionKey:
    """Build a non-reserved partition key (reserved ``__x__`` identifiers are refused)."""
    for name, value in (("tenant_id", tenant_id), ("project_id", project_id), ("campaign_id", campaign_id)):
        validate_identifier(value, name)
    return PartitionKey(tenant_id, project_id, campaign_id)


GLOBAL_SEMANTIC_PARTITION = PartitionKey("__global__", "__semantic__", "__promoted__")
"""Tier 3 records live here: global, read-only to every partition, written only by the gate."""

GLOBAL_MACHINE_PARTITION = PartitionKey("__global__", "__machine__", "__state__")
"""Tier M records live here: machine state that crosses partitions by design."""

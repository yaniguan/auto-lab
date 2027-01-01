"""Memory tiers, causal validity tags, and the static access policy table.

Tier semantics follow the layered lab memory design:

* Tier 0 ``WORKING``: intra-campaign state. Readable only under an exact partition match.
* Tier 1 ``EPISODIC``: raw trajectories, telemetry, spectra, operator logs, reagent identities.
  Hard partition. Readable by the owning partition; a sibling campaign in the same
  ``(tenant_id, project_id)`` needs an explicit grant; never readable across projects or tenants.
* Tier 2 ``REFLECTION``: candidate lessons under evidence and causal review. Partition-scoped
  staging. Readable by the owning partition; other partitions of the same tenant need the
  staging role; never readable across tenants.
* Tier 3 ``SEMANTIC``: validated, anonymized mechanistic invariants. Global and read-only;
  written exclusively through the promotion gate.
* Tier M ``MACHINE``: instrument physical state. Orthogonal to the tenant hierarchy; crosses
  every partition by design and carries no experiment semantics.
"""

from __future__ import annotations

from enum import Enum


class Tier(str, Enum):
    WORKING = "T0"
    EPISODIC = "T1"
    REFLECTION = "T2"
    SEMANTIC = "T3"
    MACHINE = "TM"

    @property
    def is_partition_scoped(self) -> bool:
        return self in PARTITION_SCOPED_TIERS


PARTITION_SCOPED_TIERS = frozenset({Tier.WORKING, Tier.EPISODIC, Tier.REFLECTION})
GLOBAL_READ_TIERS = frozenset({Tier.SEMANTIC, Tier.MACHINE})


class CausalValidity(str, Enum):
    """Causal-graph validity tag carried by every Tier 3 record."""

    MECHANISTIC_DERIVED = "MECHANISTIC_DERIVED"
    """Follows from a stated law and is reproduced by the simulator; extrapolation permitted."""
    MECHANISTIC_REPLICATED = "MECHANISTIC_REPLICATED"
    """Law stated and replicated across partitions; interpolation only, extrapolation flagged."""
    EMPIRICAL_CORRELATION = "EMPIRICAL_CORRELATION"
    """Replicated without a mechanism; interpolation only, never justifies a novel protocol."""
    CONFOUNDED_UNRESOLVED = "CONFOUNDED_UNRESOLVED"
    """Confounder check failed; Tier 2 only, never promoted, never injected into context."""


PROMOTABLE_VALIDITY = frozenset(
    {CausalValidity.MECHANISTIC_DERIVED, CausalValidity.MECHANISTIC_REPLICATED, CausalValidity.EMPIRICAL_CORRELATION}
)


class PromotionState(str, Enum):
    DRAFT = "DRAFT"
    STAGED = "STAGED"
    PROMOTED = "PROMOTED"
    CONTRADICTED = "CONTRADICTED"
    EXPIRED = "EXPIRED"
    RETRACTED = "RETRACTED"


class Sensitivity(str, Enum):
    PUBLIC = "PUBLIC"
    TENANT_CONFIDENTIAL = "TENANT_CONFIDENTIAL"
    PROJECT_RESTRICTED = "PROJECT_RESTRICTED"
    REGULATED_PERSONAL = "REGULATED_PERSONAL"


DEFAULT_SENSITIVITY = {
    Tier.WORKING: Sensitivity.PROJECT_RESTRICTED,
    Tier.EPISODIC: Sensitivity.PROJECT_RESTRICTED,
    Tier.REFLECTION: Sensitivity.TENANT_CONFIDENTIAL,
    Tier.SEMANTIC: Sensitivity.PUBLIC,
    Tier.MACHINE: Sensitivity.PUBLIC,
}


# Human-readable policy table (documentation and audit reasons); enforcement lives in store.py.
ACCESS_POLICY = {
    Tier.WORKING: "exact partition match",
    Tier.EPISODIC: "exact match, or same (tenant_id, project_id) plus an explicit grant",
    Tier.REFLECTION: "exact match, or same tenant_id plus the staging role",
    Tier.SEMANTIC: "global read; write only with a promotion-gate receipt",
    Tier.MACHINE: "global read and write; strict machine-state schema only",
}

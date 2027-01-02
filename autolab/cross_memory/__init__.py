"""Cross-experiment memory with privacy partitioning.

Answers the question: when one machine runs experiment A and then experiment B, what may A's
memory contribute to B? Within one campaign everything is shared; across campaigns, projects,
and tenants sharing is governed:

* raw and intermediate memory (Tiers 0-2) is partition-scoped and default-deny;
* only gate-passed, scrubbed, mechanistic invariants reach the global Tier 3;
* machine physical state (Tier M) crosses partitions by design and carries no experiment
  semantics.

See ``docs/cross_experiment_memory.md``.
"""

from __future__ import annotations

from autolab.cross_memory.partition import (
    GLOBAL_MACHINE_PARTITION,
    GLOBAL_SEMANTIC_PARTITION,
    PartitionKey,
    PartitionKeyError,
    user_partition,
)
from autolab.cross_memory.tiers import (
    ACCESS_POLICY,
    CausalValidity,
    PromotionState,
    Sensitivity,
    Tier,
)

__all__ = [
    "ACCESS_POLICY",
    "CausalValidity",
    "GLOBAL_MACHINE_PARTITION",
    "GLOBAL_SEMANTIC_PARTITION",
    "PartitionKey",
    "PartitionKeyError",
    "PromotionState",
    "Sensitivity",
    "Tier",
    "user_partition",
]

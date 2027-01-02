"""The promotion gate: the only path from Tier 2 (partition-scoped) to Tier 3 (global).

The gate is a fail-closed conjunction of eleven clauses. G1-G10 are the ten clauses of the
design page's promotion gate, with k >= 5 enforced inside G9; G11 (dual sign-off by a domain
scientist and a governance owner over the canonical record hash) is required for *every*
promotion, because every Tier 3 write is readable by every tenant.

======  ==========================================  ==============================================
Clause  Meaning                                     Pass condition (defaults, see GateConfig)
======  ==========================================  ==============================================
G1      causal attribution clean                    effective outcome CERTIFIED_POSITIVE/NEGATIVE;
                                                    EXECUTION_ARTIFACT rejects; AMBIGUOUS needs a
                                                    certified orthogonal resolution
G2      ambiguity resolved orthogonally             if G1 was AMBIGUOUS: >= 1 modality distinct
                                                    from the primary one
G3      execution hygiene                           dispense error <= 50 permille, positive-control
                                                    recovery >= 800 permille, Z' >= 500 permille
G4      mechanistic content                         first-principle law and causal chain present
G5      within-partition replication                >= 3 runs, >= 2 deck epochs, >= 2 operators
G6      finite-sample statistical strength          split-conformal interval excludes the null
                                                    (preferred; undersized calibration abstains),
                                                    or BF10 >= 10 with >= 3 observations
G7      confounder / covariate-shift nulls          effect Sliced-W2 exceeds the inert and the
                                                    permutation null by >= margin
G8      cross-partition replication                 G1-G7 passed in >= 2 tenants (store-verified),
                                                    or simulator reproduces a stated law within
                                                    its calibrated residual band
G9      identifier and k-anonymity scrub            zero residual identifiers, coarsened bins,
                                                    >= 5 distinct members per disclosed class
                                                    across >= 2 partitions, re-identification probe
                                                    negative, DP budget available
G10     causal-graph validity                       acyclic; cause strictly upstream of effect
G11     dual sign-off                               valid signatures by a registered domain
                                                    scientist and a distinct governance owner
======  ==========================================  ==============================================

Missing evidence fails the clause. Any exception while evaluating a clause fails it. Every
clause is evaluated (no short circuit) so the evaluation is a complete audit artifact; the
verdict is ``PROMOTE`` only if all pass, ``REJECT`` if a failure shows the candidate itself is
invalid (execution artifact, dirty execution, reversed or cyclic causal graph), and
``HOLD_IN_TIER2`` otherwise (more evidence could still arrive).
"""

from __future__ import annotations

import hashlib
import hmac
import math
import re
from collections import defaultdict, deque
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Iterable, Mapping

from autolab.cross_memory._canonical import SCHEMA_VERSION, canonical_json, digest, json_copy, sha256_hex
from autolab.cross_memory.records import MemoryRecord
from autolab.cross_memory.scrub import (
    ReidentificationProbe,
    default_reidentification_probe,
    scrub_candidate,
)
from autolab.cross_memory.tiers import PROMOTABLE_VALIDITY, CausalValidity

CLAUSES = ("G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8", "G9", "G10", "G11")
WITHIN_PARTITION_CLAUSES = ("G1", "G2", "G3", "G4", "G5", "G6", "G7")

CERTIFIED_OUTCOMES = frozenset({"CERTIFIED_POSITIVE", "CERTIFIED_NEGATIVE"})
ATTRIBUTION_OUTCOMES = CERTIFIED_OUTCOMES | {"AMBIGUOUS_CHARACTERIZATION", "EXECUTION_ARTIFACT"}

PROMOTE = "PROMOTE"
HOLD = "HOLD_IN_TIER2"
REJECT = "REJECT"


# --- evidence -------------------------------------------------------------------------------


@dataclass(frozen=True)
class AttributionEvidence:
    """G1. ``resolved_outcome`` is the certified outcome from an orthogonal assay, if any."""

    outcome: str
    resolved_outcome: str | None = None


@dataclass(frozen=True)
class RunOrthogonalObservation:
    """Per-run primary modality, ambiguity status, and orthogonal readout (if any)."""

    primary_modality: str
    ambiguous: bool
    orthogonal_modality: str | None = None
    resolved_outcome: str | None = None


@dataclass(frozen=True)
class OrthogonalEvidence:
    """G2. Modalities that independently re-characterized the outcome."""

    primary_modality: str
    modalities: tuple[str, ...] = ()
    run_observations: tuple[RunOrthogonalObservation, ...] = ()


@dataclass(frozen=True)
class HygieneEvidence:
    """G3. Integer permille values, mirroring ``autolab.decision.attrib.blame``."""

    dispense_error_permille: int
    positive_control_recovery_permille: int
    z_prime_permille: int


@dataclass(frozen=True)
class ReplicationRun:
    run_id: str
    deck_epoch: int
    operator_ref: str


@dataclass(frozen=True)
class ReplicationEvidence:
    """G5. Only counts leave the partition; run ids and operator refs never reach Tier 3."""

    runs: tuple[ReplicationRun, ...]


@dataclass(frozen=True)
class StatisticalEvidence:
    """G6. ``mode`` is ``CONFORMAL`` (preferred) or ``BAYES_FACTOR``."""

    mode: str
    effect_estimate: float
    null_value: float = 0.0
    calibration_scores: tuple[float, ...] = ()
    alpha_permille: int = 100
    bayes_factor_10: float | None = None
    n_observations: int = 0


@dataclass(frozen=True)
class ConfounderEvidence:
    """G7. Sliced-W2 distance of the effect and of the two mandatory nulls."""

    effect_sw2: float
    inert_null_sw2: float
    permutation_null_sw2: float


@dataclass(frozen=True)
class SimulatorDerivation:
    """G8 fallback: the multiphysics simulator reproduces the stated law within its band."""

    law: str
    reproduced: bool
    residual: float
    calibrated_residual_band: float


@dataclass(frozen=True)
class CausalGraphEvidence:
    """G10. Directed edges ``(upstream, downstream)`` of the causal graph."""

    edges: tuple[tuple[str, str], ...]
    cause: str
    effect: str


@dataclass(frozen=True)
class PromotionEvidence:
    """Caller-supplied evidence. Cross-partition facts (G8 replication, G9 k-anonymity) are
    computed by the store from its own records and are not accepted from callers."""

    attribution: AttributionEvidence | None = None
    orthogonal: OrthogonalEvidence | None = None
    hygiene: HygieneEvidence | None = None
    replication: ReplicationEvidence | None = None
    statistics: StatisticalEvidence | None = None
    confounders: ConfounderEvidence | None = None
    derivation: SimulatorDerivation | None = None
    causal_graph: CausalGraphEvidence | None = None


@dataclass(frozen=True)
class CrossPartitionContext:
    """Store-computed, identity-free cross-partition facts for G8 and G9.

    ``class_partitions`` counts distinct ``tenant_id``s with verified evidence-backed
    candidates contributing to each reagent class.
    """

    replicating_tenants: int = 0
    class_members: Mapping[str, int] = field(default_factory=dict)
    class_partitions: Mapping[str, int] = field(default_factory=dict)


# --- sign-off -------------------------------------------------------------------------------


class SignerRole(str, Enum):
    DOMAIN_SCIENTIST = "DOMAIN_SCIENTIST"
    GOVERNANCE_OWNER = "GOVERNANCE_OWNER"


@dataclass(frozen=True)
class Signature:
    signer_id: str
    role: str
    scheme: str  # "hmac-sha256" or "ed25519"
    value: str  # hex


def signoff_message(record_hash: str) -> bytes:
    """Bytes a signer signs: domain-separated canonical record hash of the proposed invariant."""
    return f"{SCHEMA_VERSION}|signoff|{record_hash}".encode("utf-8")


def sign_hmac(signer_id: str, role: SignerRole | str, key: bytes, record_hash: str) -> Signature:
    mac = hmac.new(key, signoff_message(record_hash), hashlib.sha256).hexdigest()
    return Signature(signer_id, SignerRole(role).value, "hmac-sha256", mac)


class SignerRegistry:
    """Registered signers with a role and a verification key (HMAC secret or Ed25519 public key)."""

    def __init__(self) -> None:
        self._signers: dict[str, tuple[SignerRole, str, Any]] = {}

    def __reduce__(self):
        raise TypeError("SignerRegistry cannot be serialized")

    def register_hmac(self, signer_id: str, role: SignerRole | str, key: bytes) -> None:
        if not isinstance(key, (bytes, bytearray)) or len(key) < 16:
            raise ValueError("HMAC signer keys must be at least 16 bytes")
        self._signers[signer_id] = (SignerRole(role), "hmac-sha256", bytes(key))

    def register_ed25519(self, signer_id: str, role: SignerRole | str, public_key: Any) -> None:
        """Register an Ed25519 public key (requires the optional ``cryptography`` package)."""
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

        if not isinstance(public_key, Ed25519PublicKey):
            raise TypeError("expected an Ed25519PublicKey")
        self._signers[signer_id] = (SignerRole(role), "ed25519", public_key)

    def verify(self, sig: Any, record_hash: str) -> SignerRole | None:
        """Return the signer's registered role if ``sig`` is valid for ``record_hash``."""
        try:
            role, scheme, key = self._signers[sig.signer_id]
            if sig.scheme != scheme or sig.role != role.value:
                return None
            msg = signoff_message(record_hash)
            if scheme == "hmac-sha256":
                expected = hmac.new(key, msg, hashlib.sha256).hexdigest()
                return role if hmac.compare_digest(expected, str(sig.value)) else None
            key.verify(bytes.fromhex(sig.value), msg)
            return role
        except Exception:
            return None


# --- configuration --------------------------------------------------------------------------


@dataclass(frozen=True)
class GateConfig:
    """Thresholds. Construction refuses values weaker than the design floors."""

    max_dispense_error_permille: int = 50
    min_positive_control_recovery_permille: int = 800
    min_z_prime_permille: int = 500
    min_replications: int = 3
    min_deck_epochs: int = 2
    min_operators: int = 2
    min_bayes_factor_10: float = 10.0
    max_alpha_permille: int = 100
    sw2_margin: float = 0.05
    min_replicating_tenants: int = 2
    k_anonymity: int = 5
    k_min_partitions: int = 2
    dp_epsilon_budget: float = 1.0
    dp_epsilon_per_promotion: float = 0.1

    def __post_init__(self) -> None:
        int_fields = (
            "max_dispense_error_permille",
            "min_positive_control_recovery_permille",
            "min_z_prime_permille",
            "min_replications",
            "min_deck_epochs",
            "min_operators",
            "max_alpha_permille",
            "min_replicating_tenants",
            "k_anonymity",
            "k_min_partitions",
        )
        for name in int_fields:
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"GateConfig.{name} must be an integer, got {val!r}")
        float_fields = (
            "min_bayes_factor_10",
            "sw2_margin",
            "dp_epsilon_budget",
            "dp_epsilon_per_promotion",
        )
        for name in float_fields:
            val = getattr(self, name)
            if not _finite(val):
                raise ValueError(f"GateConfig.{name} must be a finite number, got {val!r}")
        floors = [
            (0 <= self.max_dispense_error_permille <= 50, "0 <= max_dispense_error_permille <= 50"),
            (self.min_positive_control_recovery_permille >= 800, "min_positive_control_recovery_permille >= 800"),
            (self.min_z_prime_permille >= 500, "min_z_prime_permille >= 500"),
            (self.min_replications >= 3, "min_replications >= 3"),
            (self.min_deck_epochs >= 2, "min_deck_epochs >= 2"),
            (self.min_operators >= 2, "min_operators >= 2"),
            (self.min_bayes_factor_10 >= 10.0, "min_bayes_factor_10 >= 10"),
            (0 < self.max_alpha_permille <= 100, "0 < max_alpha_permille <= 100"),
            (self.sw2_margin > 0, "sw2_margin > 0"),
            (self.min_replicating_tenants >= 2, "min_replicating_tenants >= 2"),
            (self.k_anonymity >= 5, "k_anonymity >= 5"),
            (self.k_min_partitions >= 2, "k_min_partitions >= 2"),
            (self.dp_epsilon_per_promotion > 0, "dp_epsilon_per_promotion > 0"),
            (self.dp_epsilon_budget > 0, "dp_epsilon_budget > 0"),
        ]
        for ok, rule in floors:
            if not ok:
                raise ValueError(f"GateConfig below design floor: {rule}")

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


# --- evaluation -----------------------------------------------------------------------------


@dataclass(frozen=True)
class ClauseResult:
    clause: str
    passed: bool
    reason: str
    details: Mapping[str, Any] = field(default_factory=dict)
    reject: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {"pass": self.passed, "reason": self.reason, "details": json_copy(dict(self.details)),
                "reject": self.reject}


@dataclass(frozen=True)
class GateEvaluation:
    candidate_record_id: str
    from_partition_digest: str
    concept_id: str
    clauses: tuple[ClauseResult, ...]
    verdict: str
    first_violated_clause: str | None
    causal_validity: str | None
    invariant: Mapping[str, Any]
    invariant_hash: str
    scrub: Mapping[str, Any]
    dp_epsilon_cost: float
    evidence_summary: Mapping[str, Any]
    config: Mapping[str, Any]
    gate_hash: str = ""

    def clause(self, name: str) -> ClauseResult:
        return next(c for c in self.clauses if c.clause == name)

    def body(self) -> dict[str, Any]:
        return {
            "schema": f"{SCHEMA_VERSION}/gate-evaluation",
            "candidate_record_id": self.candidate_record_id,
            "from_partition_digest": self.from_partition_digest,
            "concept_id": self.concept_id,
            "to_tier": "T3",
            "clauses": {c.clause: c.to_dict() for c in self.clauses},
            "verdict": self.verdict,
            "first_violated_clause": self.first_violated_clause,
            "causal_validity": self.causal_validity,
            "invariant": json_copy(dict(self.invariant)),
            "invariant_hash": self.invariant_hash,
            "scrub": json_copy(dict(self.scrub)),
            "dp_epsilon_cost": self.dp_epsilon_cost,
            "evidence_summary": json_copy(dict(self.evidence_summary)),
            "config": json_copy(dict(self.config)),
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self.body(), "gate_hash": self.gate_hash}

    def semantic_payload(self) -> dict[str, Any]:
        """Tier 3 payload: the invariant, its validity tag, the gate hash, and coarse counts."""
        return {
            "invariant": json_copy(dict(self.invariant)),
            "causal_validity": self.causal_validity,
            "gate_hash": self.gate_hash,
            "evidence_summary": json_copy(dict(self.evidence_summary)),
        }


@dataclass(frozen=True)
class PromotionOutcome:
    evaluation: GateEvaluation
    evaluation_record_id: str
    semantic_record_id: str | None

    @property
    def verdict(self) -> str:
        return self.evaluation.verdict

    @property
    def promoted(self) -> bool:
        return self.semantic_record_id is not None


def compute_gate_hash(evaluation: GateEvaluation) -> str:
    return sha256_hex(f"{SCHEMA_VERSION}|gate|" + canonical_json(evaluation.body()))


def topological_ranks(edges: Iterable[tuple[str, str]]) -> dict[str, int] | None:
    """Longest-path ranks by Kahn's algorithm; ``None`` if the graph has a cycle."""
    succ: dict[str, set[str]] = defaultdict(set)
    indeg: dict[str, int] = defaultdict(int)
    nodes: set[str] = set()
    for u, v in edges:
        if not (isinstance(u, str) and isinstance(v, str)):
            raise ValueError("edge endpoints must be strings")
        nodes.update((u, v))
        if v not in succ[u]:
            succ[u].add(v)
            indeg[v] += 1
    rank = {n: 0 for n in nodes}
    queue = deque(sorted(n for n in nodes if indeg[n] == 0))
    seen = 0
    while queue:
        n = queue.popleft()
        seen += 1
        for m in sorted(succ[n]):
            rank[m] = max(rank[m], rank[n] + 1)
            indeg[m] -= 1
            if indeg[m] == 0:
                queue.append(m)
    return rank if seen == len(nodes) else None


def _reachable(edges: Iterable[tuple[str, str]], src: str, dst: str) -> bool:
    succ: dict[str, set[str]] = defaultdict(set)
    for u, v in edges:
        succ[u].add(v)
    stack, seen = [src], {src}
    while stack:
        n = stack.pop()
        for m in succ[n]:
            if m == dst:
                return True
            if m not in seen:
                seen.add(m)
                stack.append(m)
    return False


def _finite(*values: Any) -> bool:
    return all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in values)


def _norm_modality(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    stripped = value.strip()
    if not stripped or (stripped.startswith("<") and stripped.endswith(">")):
        return ""
    return re.sub(r"[^a-z0-9]", "", stripped.casefold())


def _law_matches(derivation_law: str, candidate_law: str) -> bool:
    d_tokens = re.findall(r"[a-z0-9]+", derivation_law.casefold())
    c_tokens = re.findall(r"[a-z0-9]+", candidate_law.casefold())
    if not d_tokens or not c_tokens:
        return False
    if d_tokens == c_tokens:
        return True
    n = len(d_tokens)
    if n <= len(c_tokens) and any(c_tokens[i:i + n] == d_tokens for i in range(len(c_tokens) - n + 1)):
        return len("".join(d_tokens)) >= 3
    return False


def _missing(clause: str) -> ClauseResult:
    return ClauseResult(clause, False, "missing evidence")


class PromotionGate:
    """Evaluates Tier 2 candidates. Pure: it never writes; the store acts on the verdict."""

    def __init__(self, config: GateConfig | None = None, signers: SignerRegistry | None = None,
                 reidentification_probe: ReidentificationProbe | None = None) -> None:
        self.config = config or GateConfig()
        self.signers = signers or SignerRegistry()
        self.reidentification_probe = reidentification_probe or default_reidentification_probe

    def __reduce__(self):
        raise TypeError("PromotionGate cannot be serialized")

    def prepare(self, candidate: MemoryRecord, source_identities: Iterable[str] = ()) -> dict[str, Any]:
        """Scrub the candidate; return the proposed invariant and the record hash to sign."""
        result = scrub_candidate(candidate.payload, source_identities)
        return {
            "invariant": json_copy(result.invariant),
            "record_hash": digest(result.invariant),
            "scrub": result.summary(),
        }

    # -- clauses --

    def _g1(self, ev: PromotionEvidence) -> ClauseResult:
        a = ev.attribution
        if a is None:
            return _missing("G1")
        if a.outcome not in ATTRIBUTION_OUTCOMES:
            return ClauseResult("G1", False, "unknown attribution outcome", reject=True)
        if a.outcome == "EXECUTION_ARTIFACT":
            return ClauseResult("G1", False, "execution artifact", {"outcome": a.outcome}, reject=True)
        effective = a.outcome
        if a.outcome == "AMBIGUOUS_CHARACTERIZATION" and a.resolved_outcome in CERTIFIED_OUTCOMES:
            effective = a.resolved_outcome
        details = {"outcome": a.outcome, "effective_outcome": effective}
        if effective in CERTIFIED_OUTCOMES:
            return ClauseResult("G1", True, "certified attribution", details)
        return ClauseResult("G1", False, "unresolved ambiguous characterization", details)

    def _g2(self, ev: PromotionEvidence) -> ClauseResult:
        o, a = ev.orthogonal, ev.attribution
        if o is None or a is None:
            return _missing("G2")
        was_ambiguous = a.outcome == "AMBIGUOUS_CHARACTERIZATION"
        if o.run_observations:
            ambiguous_runs = [obs for obs in o.run_observations if obs.ambiguous]
            resolved_runs = [
                obs
                for obs in ambiguous_runs
                if (pm := _norm_modality(obs.primary_modality))
                and (om := _norm_modality(obs.orthogonal_modality))
                and om != pm
                and obs.resolved_outcome in CERTIFIED_OUTCOMES
            ]
            independent_mods = sorted({
                _norm_modality(obs.orthogonal_modality)
                for obs in o.run_observations
                if (pm := _norm_modality(obs.primary_modality))
                and (om := _norm_modality(obs.orthogonal_modality))
                and om != pm
            })
            details = {
                "independent_modalities": len(independent_mods),
                "was_ambiguous": was_ambiguous,
                "ambiguous_runs": len(ambiguous_runs),
                "orthogonally_resolved_runs": len(resolved_runs),
            }
            if not was_ambiguous:
                return ClauseResult("G2", True, "no ambiguity to resolve", details)
            if ambiguous_runs and len(resolved_runs) == len(ambiguous_runs) and a.resolved_outcome in CERTIFIED_OUTCOMES:
                return ClauseResult("G2", True, "resolved by an independent modality", details)
            return ClauseResult("G2", False, "ambiguity not resolved by an independent modality", details)
        primary_norm = _norm_modality(o.primary_modality)
        independent = sorted({
            m for m in o.modalities
            if (mn := _norm_modality(m)) and primary_norm and mn != primary_norm
        })
        details = {"independent_modalities": len(independent), "was_ambiguous": was_ambiguous}
        if not was_ambiguous:
            return ClauseResult("G2", True, "no ambiguity to resolve", details)
        if independent and a.resolved_outcome in CERTIFIED_OUTCOMES:
            return ClauseResult("G2", True, "resolved by an independent modality", details)
        return ClauseResult("G2", False, "ambiguity not resolved by an independent modality", details)

    def _g3(self, ev: PromotionEvidence) -> ClauseResult:
        h, c = ev.hygiene, self.config
        if h is None:
            return _missing("G3")
        vals = (h.dispense_error_permille, h.positive_control_recovery_permille, h.z_prime_permille)
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in vals):
            return ClauseResult("G3", False, "hygiene values must be integer permille")
        details = {"dispense_error_permille": vals[0], "positive_control_recovery_permille": vals[1],
                   "z_prime_permille": vals[2]}
        ok = (vals[0] <= c.max_dispense_error_permille and vals[1] >= c.min_positive_control_recovery_permille
              and vals[2] >= c.min_z_prime_permille)
        return ClauseResult("G3", ok, "execution clean" if ok else "execution hygiene out of bounds", details,
                            reject=not ok)

    def _g4(self, payload: Mapping[str, Any]) -> ClauseResult:
        law, chain = payload.get("first_principle_law"), payload.get("causal_chain")
        has_law = isinstance(law, str) and bool(law.strip())
        has_chain = isinstance(chain, str) and bool(chain.strip())
        ok = has_law and has_chain
        return ClauseResult("G4", ok, "law and mechanism stated" if ok else "missing law or causal mechanism",
                            {"has_law": has_law, "has_chain": has_chain})

    def _g5(self, ev: PromotionEvidence) -> ClauseResult:
        r, c = ev.replication, self.config
        if r is None:
            return _missing("G5")
        runs = {x.run_id for x in r.runs}
        epochs = {x.deck_epoch for x in r.runs}
        operators = {x.operator_ref for x in r.runs}
        details = {"runs": len(runs), "deck_epochs": len(epochs), "operators": len(operators)}
        ok = len(runs) >= c.min_replications and len(epochs) >= c.min_deck_epochs and len(operators) >= c.min_operators
        return ClauseResult("G5", ok, "replicated" if ok else "insufficient replication", details)

    def _g6(self, ev: PromotionEvidence) -> ClauseResult:
        s, c = ev.statistics, self.config
        if s is None:
            return _missing("G6")
        if s.mode == "CONFORMAL":
            scores = tuple(s.calibration_scores)
            if not _finite(s.effect_estimate, s.null_value, *scores) or any(x < 0 for x in scores):
                return ClauseResult("G6", False, "non-finite or negative conformal inputs")
            a = s.alpha_permille
            if not (isinstance(a, int) and not isinstance(a, bool) and 0 < a <= c.max_alpha_permille):
                return ClauseResult("G6", False, "alpha outside the allowed range")
            n = len(scores)
            k = -(-(n + 1) * (1000 - a) // 1000)
            if k > n:
                return ClauseResult("G6", False, "undersized calibration set: abstain",
                                    {"mode": "CONFORMAL", "n": n, "required_rank": k})
            q = sorted(scores)[k - 1]
            lo, hi = s.effect_estimate - q, s.effect_estimate + q
            ok = not (lo <= s.null_value <= hi)
            return ClauseResult("G6", ok, "conformal interval excludes the null" if ok else "interval covers the null",
                                {"mode": "CONFORMAL", "n": n, "alpha_permille": a})
        if s.mode == "BAYES_FACTOR":
            if (
                not _finite(s.bayes_factor_10)
                or isinstance(s.n_observations, bool)
                or not isinstance(s.n_observations, int)
                or s.n_observations < c.min_replications
            ):
                return ClauseResult("G6", False, "missing or undersized Bayes-factor evidence",
                                    {"mode": "BAYES_FACTOR"})
            ok = s.bayes_factor_10 >= c.min_bayes_factor_10
            return ClauseResult("G6", ok, "BF10 above threshold" if ok else "BF10 below threshold",
                                {"mode": "BAYES_FACTOR", "n": s.n_observations})
        return ClauseResult("G6", False, "unknown statistical mode")

    def _g7(self, ev: PromotionEvidence) -> ClauseResult:
        f, m = ev.confounders, self.config.sw2_margin
        if f is None:
            return _missing("G7")
        if not _finite(f.effect_sw2, f.inert_null_sw2, f.permutation_null_sw2) or min(
                f.effect_sw2, f.inert_null_sw2, f.permutation_null_sw2) < 0:
            return ClauseResult("G7", False, "invalid Sliced-W2 values")
        inert = f.effect_sw2 >= f.inert_null_sw2 + m
        perm = f.effect_sw2 >= f.permutation_null_sw2 + m
        ok = inert and perm
        return ClauseResult("G7", ok, "effect exceeds both nulls" if ok else "confounded: effect within a null",
                            {"exceeds_inert_null": inert, "exceeds_permutation_null": perm})

    def passes_within_partition(self, payload: Mapping[str, Any], evidence: PromotionEvidence) -> bool:
        """Return True iff all within-partition clauses (G1-G7) pass for ``payload`` and ``evidence``."""
        if not isinstance(evidence, PromotionEvidence) or not isinstance(payload, Mapping):
            return False
        checks = (
            lambda: self._g1(evidence),
            lambda: self._g2(evidence),
            lambda: self._g3(evidence),
            lambda: self._g4(payload),
            lambda: self._g5(evidence),
            lambda: self._g6(evidence),
            lambda: self._g7(evidence),
        )
        for fn in checks:
            try:
                res = fn()
            except Exception:
                return False
            if not isinstance(res, ClauseResult) or res.passed is not True:
                return False
        return True

    def _g8(
        self,
        ev: PromotionEvidence,
        ctx: CrossPartitionContext,
        payload: Mapping[str, Any],
        *,
        allow_cross_tenant: bool = True,
    ) -> ClauseResult:
        c = self.config
        d = ev.derivation
        cand_law = payload.get("first_principle_law")
        derived = bool(
            d is not None and d.reproduced is True and isinstance(d.law, str) and d.law.strip()
            and _finite(d.residual, d.calibrated_residual_band) and d.calibrated_residual_band > 0
            and abs(d.residual) <= d.calibrated_residual_band
            and isinstance(cand_law, str) and cand_law.strip()
            and _law_matches(d.law, cand_law)
        )
        if allow_cross_tenant:
            tenants = 1 + max(0, int(ctx.replicating_tenants))
            replicated = tenants >= c.min_replicating_tenants
            details: dict[str, Any] = {
                "derivation_used": derived,
                "replication_threshold_met": replicated,
                "replicating_tenants": f">={c.min_replicating_tenants}" if replicated else "redacted_below_threshold",
            }
        else:
            replicated = False
            details = {
                "derivation_used": derived,
                "replicating_tenants": "redacted",
            }
        if replicated or derived:
            return ClauseResult("G8", True, "replicated across tenants" if replicated else "simulator derivation",
                                details)
        return ClauseResult("G8", False, "single-partition evidence without a reproduced derivation", details)

    def _g9(self, scrub, ctx: CrossPartitionContext, identities: frozenset[str], dp_spent: float) -> ClauseResult:
        c = self.config
        inv = scrub.invariant
        details: dict[str, Any] = {"residual_identifiers": len(scrub.residual_findings), "errors": len(scrub.errors)}
        if not scrub.clean:
            return ClauseResult("G9", False, "scrub left residual identifiers or schema errors", details)
        reagent_classes = inv.get("reagent_classes") or []
        if not reagent_classes:
            details["k_anonymity_met"] = False
            details["k_anonymity"] = "redacted_below_threshold"
            return ClauseResult("G9", False, "k-anonymity requires at least one reagent class", details)
        weak = []
        for cls in reagent_classes:
            members = int(ctx.class_members.get(cls, 0))
            parts = int(ctx.class_partitions.get(cls, 0))
            if members < c.k_anonymity or parts < c.k_min_partitions:
                weak.append(cls)
        if weak:
            details["k_anonymity_met"] = False
            details["k_anonymity"] = "redacted_below_threshold"
            return ClauseResult("G9", False, f"k-anonymity below {c.k_anonymity} or fewer than "
                                             f"{c.k_min_partitions} tenants for {len(weak)} class(es)", details)
        details["k_anonymity_met"] = True
        details["k_anonymity"] = f">={c.k_anonymity}"
        try:
            reidentified = self.reidentification_probe(json_copy(inv), identities) is not False
        except Exception:
            reidentified = True
        details["reidentification_probe"] = "FAIL" if reidentified else "PASS"
        if reidentified:
            return ClauseResult("G9", False, "re-identification probe succeeded", details)
        if not _finite(dp_spent) or dp_spent + c.dp_epsilon_per_promotion > c.dp_epsilon_budget + 1e-12:
            return ClauseResult("G9", False, "differential-privacy budget exhausted", details)
        details["dp_epsilon_cost"] = c.dp_epsilon_per_promotion
        return ClauseResult("G9", True, "scrubbed and k-anonymous", details)

    def _g10(self, ev: PromotionEvidence) -> ClauseResult:
        g = ev.causal_graph
        if g is None:
            return _missing("G10")
        edges = tuple((u, v) for u, v in g.edges)
        ranks = topological_ranks(edges)
        if ranks is None:
            return ClauseResult("G10", False, "causal graph has a cycle", reject=True)
        if g.cause not in ranks or g.effect not in ranks or g.cause == g.effect:
            return ClauseResult("G10", False, "cause or effect missing from the causal graph", reject=True)
        ok = _reachable(edges, g.cause, g.effect)
        return ClauseResult("G10", ok, "cause upstream of effect" if ok else "cause is not upstream of its effect",
                            {"cause_rank": ranks[g.cause], "effect_rank": ranks[g.effect]}, reject=not ok)

    def _g11(self, signatures: tuple, record_hash: str, *, already_promoted: bool = False) -> ClauseResult:
        if already_promoted:
            return ClauseResult("G11", False, "candidate already promoted; signatures cannot be replayed",
                                {"already_promoted": True})
        if not signatures:
            return _missing("G11")
        roles: dict[SignerRole, set[str]] = defaultdict(set)
        invalid = 0
        for sig in signatures:
            role = self.signers.verify(sig, record_hash)
            if role is None:
                invalid += 1
            else:
                roles[role].add(sig.signer_id)
        sci, gov = roles[SignerRole.DOMAIN_SCIENTIST], roles[SignerRole.GOVERNANCE_OWNER]
        ok = bool(sci) and bool(gov) and invalid == 0 and any(s != g for s in sci for g in gov)
        details = {"valid_scientist": len(sci), "valid_governance": len(gov), "invalid_signatures": invalid}
        return ClauseResult("G11", ok, "dual sign-off verified" if ok else "dual sign-off missing or invalid", details)

    # -- driver --

    def evaluate(self, candidate: MemoryRecord, evidence: Any, signatures: Iterable[Any] = (), *,
                 source_identities: Iterable[str] = (), cross_partition: CrossPartitionContext | None = None,
                 dp_epsilon_spent: float = 0.0, already_promoted: bool = False) -> GateEvaluation:
        payload = candidate.payload if isinstance(candidate.payload, Mapping) else {}
        identities = frozenset(i for i in source_identities if isinstance(i, str))
        ctx = cross_partition if isinstance(cross_partition, CrossPartitionContext) else CrossPartitionContext()
        ev = evidence if isinstance(evidence, PromotionEvidence) else PromotionEvidence()
        scrub = scrub_candidate(payload, identities)
        record_hash = digest(scrub.invariant)
        sigs = tuple(signatures)

        def _run(name: str, fn) -> ClauseResult:
            try:
                res = fn()
                if not isinstance(res, ClauseResult) or res.clause != name:
                    return ClauseResult(name, False, "no result")
                return res
            except Exception as exc:
                return ClauseResult(name, False, f"evaluation error: {type(exc).__name__}")

        local_runners = {
            "G1": lambda: self._g1(ev),
            "G2": lambda: self._g2(ev),
            "G3": lambda: self._g3(ev),
            "G4": lambda: self._g4(payload),
            "G5": lambda: self._g5(ev),
            "G6": lambda: self._g6(ev),
            "G7": lambda: self._g7(ev),
            "G10": lambda: self._g10(ev),
            "G11": lambda: self._g11(sigs, record_hash, already_promoted=already_promoted),
        }
        by_clause = {name: _run(name, fn) for name, fn in local_runners.items()}
        prereqs_ok = all(by_clause[name].passed is True for name in (*WITHIN_PARTITION_CLAUSES, "G10", "G11"))
        by_clause["G8"] = _run("G8", lambda: self._g8(ev, ctx, payload, allow_cross_tenant=prereqs_ok))
        by_clause["G9"] = _run("G9", lambda: self._g9(scrub, ctx, identities, dp_epsilon_spent))
        results = [by_clause[name] for name in CLAUSES]
        failed = [r for r in results if r.passed is not True]
        verdict = PROMOTE if not failed else (REJECT if any(r.reject for r in failed) else HOLD)
        validity = self._classify(results)
        if verdict == PROMOTE and (validity is None or CausalValidity(validity) not in PROMOTABLE_VALIDITY):
            verdict = HOLD
        if verdict != PROMOTE:
            redacted: list[ClauseResult] = []
            for r in results:
                if r.clause == "G8":
                    d = dict(r.details)
                    if d.get("replicating_tenants") != "redacted_below_threshold":
                        d["replicating_tenants"] = "redacted"
                    if not prereqs_ok:
                        d.pop("replication_threshold_met", None)
                    redacted.append(replace(r, details=d))
                elif r.clause == "G9":
                    d = dict(r.details)
                    if "k_anonymity" in d and d["k_anonymity"] != "redacted_below_threshold":
                        d["k_anonymity"] = "redacted"
                    redacted.append(replace(r, details=d))
                else:
                    redacted.append(r)
            results = redacted
        g5 = next(r for r in results if r.clause == "G5")
        g6 = next(r for r in results if r.clause == "G6")
        g8 = next(r for r in results if r.clause == "G8")
        g8_replicated = bool(g8.passed and g8.details.get("replication_threshold_met"))
        summary = {
            "replication_runs_at_least": self.config.min_replications if g5.passed else 0,
            "replicating_tenants": self.config.min_replicating_tenants if (verdict == PROMOTE and g8_replicated) else 1,
            "statistical_mode": g6.details.get("mode", "NONE") if g6.passed else "NONE",
        }
        evaluation = GateEvaluation(
            candidate_record_id=candidate.record_id,
            from_partition_digest=candidate.partition.digest(),
            concept_id=str(scrub.invariant.get("concept_id", "")),
            clauses=tuple(results),
            verdict=verdict,
            first_violated_clause=failed[0].clause if failed else None,
            causal_validity=validity,
            invariant=json_copy(scrub.invariant),
            invariant_hash=record_hash,
            scrub=scrub.summary(),
            dp_epsilon_cost=self.config.dp_epsilon_per_promotion if verdict == PROMOTE else 0.0,
            evidence_summary=summary,
            config=self.config.to_dict(),
        )
        return _with_hash(evaluation)

    @staticmethod
    def _classify(results: list[ClauseResult]) -> str | None:
        by = {r.clause: r for r in results}
        if by["G7"].reason.startswith("confounded"):
            return CausalValidity.CONFOUNDED_UNRESOLVED.value
        if not by["G8"].passed:
            return None
        if not by["G4"].passed:
            return CausalValidity.EMPIRICAL_CORRELATION.value
        if by["G8"].details.get("derivation_used"):
            return CausalValidity.MECHANISTIC_DERIVED.value
        return CausalValidity.MECHANISTIC_REPLICATED.value


def _with_hash(evaluation: GateEvaluation) -> GateEvaluation:
    return replace(evaluation, gate_hash=compute_gate_hash(evaluation))

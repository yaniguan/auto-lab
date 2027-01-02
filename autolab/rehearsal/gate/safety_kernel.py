"""Deterministic, model-independent Safety Kernel: the single choke point for proposals.

The kernel is a **pure filter**. Given a set ``S`` of typed candidate actions it returns the
subset that passes every check:

    K(S) = {a in S | all predicate families accept a}

Three properties follow from that shape and are tested in
``tests/gate/test_safety_kernel.py`` (and modelled in Lean, see
``lean_safety_decoder/SafetyDecoderGate.lean``, section "Safety Kernel filter"):

* **Shrinking**   ``K(S) subset S``
* **Monotone**    ``S subset T  ->  K(S) subset K(T)``
* **Idempotent**  ``K(K(S)) = K(S)``

Monotonicity holds because every predicate depends only on the action and the frozen policy
tables, never on the other members of ``S``. Adding a constraint to a policy can therefore only
shrink the accepted set (``KernelPolicy.with_constraint``).

The kernel never synthesizes, repairs, relaxes or reorders actions. It only rejects. Any missing
or unknown metadata is a denial, not a default: an action whose reagent class, thermal envelope,
containment level or volumetric figures are absent cannot be shown safe, so it is refused.

Five policy predicate families, each a versioned, hash-pinned table with conservative defaults:

1. ``reagent_compatibility`` - reagent-class pair lookup; an unknown pair denies.
2. ``thermal_pressure``      - per-class temperature and pressure envelope bounds.
3. ``containment``           - required containment level vs declared enclosure capability.
4. ``quantitative``          - volume, dead-volume, concentration and contamination invariants.
5. ``irreversibility``       - irreversible or frontier actions need a verified supervisor
                               signature, never a self-declared flag.

Sequence-dependent deck state (tip contamination, running volumes, seal and freeze state) stays
with the Lean-backed rehearsal kernel; ``check_sequence`` runs the accepted actions through that
existing path so the kernel adds checks rather than replacing them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
import hashlib
import json
import math
from types import MappingProxyType
from typing import Any

__all__ = [
    "ActionClass",
    "ContainmentLevel",
    "KernelDecision",
    "KernelPolicy",
    "KernelVerdict",
    "POLICY_VERSION",
    "ProposedAction",
    "SafetyKernel",
    "SupervisorSignature",
    "UNDECLARED_REAGENT_CLASS",
    "check_sequence",
    "DEFAULT_POLICY",
    "policy_table_sha256",
]

POLICY_VERSION = "safety-kernel-policy/v1"

#: Sentinel class for decks that do not declare typed reagent classes. It is an explicit, pinned
#: entry (not a default), so an unknown *real* class still denies. Pairing it with a declared
#: class is absent from the table and therefore denies; callers that cannot type their whole deck
#: must use it uniformly, which makes the reagent-compatibility family abstain for that deck while
#: every other family still applies.
UNDECLARED_REAGENT_CLASS = "undeclared"


# ---------------------------------------------------------------------------
# Typed proposal vocabulary
# ---------------------------------------------------------------------------


class ActionClass(str, Enum):
    """Kinds of action the kernel can reason about.

    Anything that is not one of these is unknown metadata and is denied.
    """

    PICK_TIP = "PICK_TIP"
    DROP_TIP = "DROP_TIP"
    TRANSFER = "TRANSFER"
    MIX = "MIX"
    INCUBATE = "INCUBATE"
    SEAL = "SEAL"
    THAW = "THAW"
    MOVE = "MOVE"
    HOME = "HOME"
    # Irreversible or frontier operations (supervisor signature required).
    DISCARD_TO_WASTE = "DISCARD_TO_WASTE"
    PRESSURIZE = "PRESSURIZE"
    FRONTIER_EXCEPTION = "FRONTIER_EXCEPTION"


#: Action classes that cannot be undone on the bench, or that leave the proved regime.
IRREVERSIBLE_ACTIONS: frozenset[ActionClass] = frozenset(
    {
        ActionClass.DISCARD_TO_WASTE,
        ActionClass.PRESSURIZE,
        ActionClass.FRONTIER_EXCEPTION,
    }
)

#: Action classes that move liquid and therefore carry volumetric obligations.
LIQUID_ACTIONS: frozenset[ActionClass] = frozenset(
    {ActionClass.TRANSFER, ActionClass.MIX, ActionClass.DISCARD_TO_WASTE}
)


class ContainmentLevel(int, Enum):
    """Biosafety-style containment requirement, ordered by severity."""

    OPEN_BENCH = 0
    BSL1 = 1
    BSL2 = 2
    BSL3 = 3


@dataclass(frozen=True, slots=True)
class SupervisorSignature:
    """Evidence that a named human supervisor authorized an irreversible action.

    ``verified`` must be set by the caller only after a real cryptographic check (for example
    ``mcp_gate.verify_supervisor_cosignature``). The kernel does not verify signatures itself;
    it refuses to treat an unverified or self-declared signature as authorization.
    """

    supervisor_id: str
    key_id: str
    signature_hex: str
    verified: bool = False

    def is_usable(self) -> bool:
        return bool(
            self.verified
            and self.supervisor_id.strip()
            and self.key_id.strip()
            and self.signature_hex.strip()
        )


@dataclass(frozen=True, slots=True)
class ProposedAction:
    """One typed candidate action with its safety metadata.

    Every field the relevant predicate family needs must be present. ``None`` means "not
    declared", which denies rather than defaults.
    """

    action_id: str
    action_class: ActionClass
    # Deck addressing
    source_well: str | None = None
    target_well: str | None = None
    # Reagent classes (policy table keys), e.g. "aqueous_buffer", "organic_solvent"
    source_reagent_class: str | None = None
    target_reagent_class: str | None = None
    # Thermal / pressure envelope
    temperature_c: float | None = None
    pressure_kpa: float | None = None
    duration_s: int | None = None
    sealed: bool | None = None
    # Containment
    containment_required: ContainmentLevel | None = None
    enclosure_capability: ContainmentLevel | None = None
    # Quantitative invariants (exact integer nanoliters, femtomoles)
    volume_nl: int | None = None
    source_volume_nl: int | None = None
    source_dead_volume_nl: int | None = None
    target_volume_nl: int | None = None
    target_capacity_nl: int | None = None
    solute_fmol: int | None = None
    concentration_fmol_per_nl: float | None = None
    tip_contaminated: bool | None = None
    tip_clean_for_target: bool | None = None
    # Authorization
    supervisor_signature: SupervisorSignature | None = None
    # Free-form provenance, never read by any predicate.
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def key(self) -> str:
        """Identity used for set membership; two actions with the same key are the same action."""
        return self.action_id


@dataclass(frozen=True, slots=True)
class KernelDecision:
    """Why one action was accepted or denied."""

    action_id: str
    accepted: bool
    family: str
    rule: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "accepted": self.accepted,
            "family": self.family,
            "rule": self.rule,
            "detail": self.detail,
        }


@dataclass(frozen=True, slots=True)
class KernelVerdict:
    """Result of filtering a proposal set."""

    accepted: tuple[ProposedAction, ...]
    denied: tuple[ProposedAction, ...]
    decisions: tuple[KernelDecision, ...]
    policy_version: str
    policy_sha256: str

    @property
    def all_accepted(self) -> bool:
        return not self.denied

    def first_denial(self) -> KernelDecision | None:
        for d in self.decisions:
            if not d.accepted:
                return d
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": [a.action_id for a in self.accepted],
            "denied": [a.action_id for a in self.denied],
            "all_accepted": self.all_accepted,
            "policy_version": self.policy_version,
            "policy_sha256": self.policy_sha256,
            "decisions": [d.to_dict() for d in self.decisions],
        }


# ---------------------------------------------------------------------------
# Versioned, hash-pinned policy tables
# ---------------------------------------------------------------------------


def _canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def policy_table_sha256(table: Any) -> str:
    """Pin a policy table by the SHA-256 of its canonical JSON form."""
    return hashlib.sha256(_canonical_json(table)).hexdigest()


@dataclass(frozen=True, slots=True)
class ThermalEnvelope:
    """Temperature and pressure bounds for one reagent class."""

    min_temp_c: float
    max_temp_c: float
    max_pressure_kpa: float
    # Above this temperature an open vessel of this class is refused (evaporation, aerosol).
    max_unsealed_temp_c: float

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.min_temp_c, self.max_temp_c, self.max_pressure_kpa, self.max_unsealed_temp_c)


#: Family 1: ordered reagent-class pairs that may share a tip or be combined.
#: Key is "<source>|<target>". Any pair absent from this table denies.
_REAGENT_COMPATIBILITY: Mapping[str, bool] = MappingProxyType({
    "aqueous_buffer|aqueous_buffer": True,
    "aqueous_buffer|cell_suspension": True,
    "aqueous_buffer|protein_lysate": True,
    "aqueous_buffer|nucleic_acid": True,
    "cell_suspension|cell_suspension": True,
    "cell_suspension|aqueous_buffer": False,
    "protein_lysate|protein_lysate": True,
    "protein_lysate|aqueous_buffer": False,
    "nucleic_acid|nucleic_acid": True,
    "nucleic_acid|aqueous_buffer": False,
    "organic_solvent|organic_solvent": True,
    "organic_solvent|aqueous_buffer": False,
    "organic_solvent|cell_suspension": False,
    "organic_solvent|protein_lysate": False,
    "organic_solvent|nucleic_acid": False,
    "aqueous_buffer|organic_solvent": False,
    "cell_suspension|organic_solvent": False,
    "protein_lysate|organic_solvent": False,
    "nucleic_acid|organic_solvent": False,
    "strong_acid|strong_acid": True,
    "strong_acid|aqueous_buffer": False,
    "aqueous_buffer|strong_acid": False,
    "strong_acid|organic_solvent": False,
    "organic_solvent|strong_acid": False,
    "waste|waste": True,
    f"{UNDECLARED_REAGENT_CLASS}|{UNDECLARED_REAGENT_CLASS}": True,
    "aqueous_buffer|waste": True,
    "cell_suspension|waste": True,
    "protein_lysate|waste": True,
    "nucleic_acid|waste": True,
    "organic_solvent|waste": True,
})

#: Family 2: per-class thermal and pressure envelopes. A class absent from this table denies.
_THERMAL_ENVELOPES: Mapping[str, ThermalEnvelope] = MappingProxyType({
    "aqueous_buffer": ThermalEnvelope(4.0, 98.0, 110.0, 80.0),
    "cell_suspension": ThermalEnvelope(4.0, 42.0, 105.0, 40.0),
    "protein_lysate": ThermalEnvelope(0.0, 70.0, 105.0, 45.0),
    "nucleic_acid": ThermalEnvelope(4.0, 98.0, 110.0, 80.0),
    "organic_solvent": ThermalEnvelope(4.0, 60.0, 105.0, 30.0),
    "strong_acid": ThermalEnvelope(4.0, 60.0, 105.0, 30.0),
    "waste": ThermalEnvelope(4.0, 60.0, 105.0, 40.0),
    # Untyped decks keep the HAL heater envelope and the existing 80 C seal rule.
    UNDECLARED_REAGENT_CLASS: ThermalEnvelope(4.0, 98.0, 105.0, 80.0),
})

#: Family 3: containment level each reagent class requires. A class absent from this table denies.
_CONTAINMENT_REQUIREMENTS: Mapping[str, int] = MappingProxyType({
    "aqueous_buffer": ContainmentLevel.OPEN_BENCH.value,
    "nucleic_acid": ContainmentLevel.BSL1.value,
    "protein_lysate": ContainmentLevel.BSL1.value,
    "cell_suspension": ContainmentLevel.BSL2.value,
    "organic_solvent": ContainmentLevel.BSL1.value,
    "strong_acid": ContainmentLevel.BSL1.value,
    "waste": ContainmentLevel.BSL1.value,
    UNDECLARED_REAGENT_CLASS: ContainmentLevel.OPEN_BENCH.value,
})

#: Family 4: quantitative invariant limits.
_QUANTITATIVE_LIMITS: Mapping[str, float] = MappingProxyType({
    "min_transfer_nl": 1.0,
    "max_transfer_nl": 1_000_000.0,
    # Highest solute concentration the deck may carry, femtomole per nanoliter.
    "max_concentration_fmol_per_nl": 1_000_000.0,
    # Residual tip film tolerance (nL), matching TIP_FILM_EPS_NL in the exact twin.
    "tip_film_eps_nl": 500.0,
})

#: Family 5: which action classes demand a verified human supervisor signature.
_IRREVERSIBILITY_REQUIREMENTS: Mapping[str, bool] = MappingProxyType({
    ActionClass.DISCARD_TO_WASTE.value: True,
    ActionClass.PRESSURIZE.value: True,
    ActionClass.FRONTIER_EXCEPTION.value: True,
})


def _freeze_value(v: Any) -> Any:
    if isinstance(v, Mapping):
        return MappingProxyType({k: _freeze_value(val) for k, val in v.items()})
    if isinstance(v, (set, frozenset)):
        return frozenset(_freeze_value(item) for item in v)
    if isinstance(v, list):
        return tuple(_freeze_value(item) for item in v)
    return v


def _freeze_table(table: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType({k: _freeze_value(v) for k, v in table.items()})


@dataclass(frozen=True, slots=True)
class KernelPolicy:
    """Immutable, hash-pinned bundle of the five predicate-family tables.

    ``extra_constraints`` holds additional predicates; each one can only remove actions, so
    ``with_constraint`` always produces a policy whose accepted set is a subset of this one's.
    """

    version: str = POLICY_VERSION
    reagent_compatibility: Mapping[str, bool] = field(
        default_factory=lambda: _freeze_table(_REAGENT_COMPATIBILITY)
    )
    thermal_envelopes: Mapping[str, ThermalEnvelope] = field(
        default_factory=lambda: _freeze_table(_THERMAL_ENVELOPES)
    )
    containment_requirements: Mapping[str, int] = field(
        default_factory=lambda: _freeze_table(_CONTAINMENT_REQUIREMENTS)
    )
    quantitative_limits: Mapping[str, float] = field(
        default_factory=lambda: _freeze_table(_QUANTITATIVE_LIMITS)
    )
    irreversibility_requirements: Mapping[str, bool] = field(
        default_factory=lambda: _freeze_table(_IRREVERSIBILITY_REQUIREMENTS)
    )
    extra_constraints: tuple[tuple[str, Callable[[ProposedAction], bool]], ...] = ()

    def __post_init__(self) -> None:
        # Wrap every policy table in a read-only MappingProxyType over a private frozen copy so
        # neither DEFAULT_POLICY nor caller-supplied dicts can mutate a live policy table.
        for attr in (
            "reagent_compatibility",
            "thermal_envelopes",
            "containment_requirements",
            "quantitative_limits",
            "irreversibility_requirements",
        ):
            object.__setattr__(self, attr, _freeze_table(getattr(self, attr)))

    def table_digest(self) -> str:
        """SHA-256 over every policy table, pinning the exact rules a verdict was made under."""
        payload = {
            "version": self.version,
            "reagent_compatibility": dict(sorted(self.reagent_compatibility.items())),
            "thermal_envelopes": {
                k: list(v.as_tuple()) for k, v in sorted(self.thermal_envelopes.items())
            },
            "containment_requirements": dict(sorted(self.containment_requirements.items())),
            "quantitative_limits": dict(sorted(self.quantitative_limits.items())),
            "irreversibility_requirements": dict(sorted(self.irreversibility_requirements.items())),
            "extra_constraints": [name for name, _ in self.extra_constraints],
        }
        return policy_table_sha256(payload)

    def with_constraint(
        self, name: str, predicate: Callable[[ProposedAction], bool]
    ) -> "KernelPolicy":
        """Return a stricter policy: accepted actions must also satisfy ``predicate``."""
        if not name.strip():
            raise ValueError("constraint name must be a non-empty string")
        return replace(self, extra_constraints=self.extra_constraints + ((name, predicate),))


DEFAULT_POLICY = KernelPolicy()


# ---------------------------------------------------------------------------
# The kernel
# ---------------------------------------------------------------------------

_DENY_UNKNOWN_CLASS = "unknown_reagent_class"


def _is_finite(x: float | None) -> bool:
    return x is not None and isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


class SafetyKernel:
    """Pure filter over typed proposals. Rejects; never synthesizes, repairs or relaxes."""

    __slots__ = ("_policy",)

    def __init__(self, policy: KernelPolicy | None = None) -> None:
        self._policy = policy if policy is not None else DEFAULT_POLICY

    @property
    def policy(self) -> KernelPolicy:
        return self._policy

    # -- predicate families -------------------------------------------------

    def _check_reagent_compatibility(self, a: ProposedAction) -> KernelDecision | None:
        """Family 1: ordered reagent-class pair lookup; an unknown pair denies."""
        if a.action_class not in LIQUID_ACTIONS:
            return None
        src, dst = a.source_reagent_class, a.target_reagent_class
        if a.action_class is ActionClass.MIX:
            # A mix has one vessel; fill in a missing side from the other, but never ignore
            # a conflicting pair when both source and target classes are explicitly supplied.
            if src is None:
                src = dst
            elif dst is None:
                dst = src
        if src is None or dst is None:
            return KernelDecision(
                a.action_id,
                False,
                "reagent_compatibility",
                "missing_reagent_class",
                "source or target reagent class is not declared",
            )
        verdict = self._policy.reagent_compatibility.get(f"{src}|{dst}")
        if verdict is None:
            return KernelDecision(
                a.action_id,
                False,
                "reagent_compatibility",
                "unknown_reagent_pair",
                f"pair {src!r} -> {dst!r} is absent from the pinned compatibility table",
            )
        if not verdict:
            return KernelDecision(
                a.action_id,
                False,
                "reagent_compatibility",
                "incompatible_reagents",
                f"pair {src!r} -> {dst!r} is marked incompatible",
            )
        return None

    def _check_thermal_pressure(self, a: ProposedAction) -> KernelDecision | None:
        """Family 2: temperature and pressure envelope bounds for the reagent class."""
        needs_thermal = a.action_class in (ActionClass.INCUBATE, ActionClass.PRESSURIZE)
        if not needs_thermal and a.temperature_c is None and a.pressure_kpa is None:
            return None
        cls = a.target_reagent_class or a.source_reagent_class
        if cls is None:
            return KernelDecision(
                a.action_id,
                False,
                "thermal_pressure",
                "missing_reagent_class",
                "thermal or pressure action without a declared reagent class",
            )
        env = self._policy.thermal_envelopes.get(cls)
        if env is None:
            return KernelDecision(
                a.action_id,
                False,
                "thermal_pressure",
                _DENY_UNKNOWN_CLASS,
                f"reagent class {cls!r} has no pinned thermal envelope",
            )
        if needs_thermal and a.action_class is ActionClass.INCUBATE:
            if not _is_finite(a.temperature_c) or not _is_int(a.duration_s):
                return KernelDecision(
                    a.action_id,
                    False,
                    "thermal_pressure",
                    "missing_thermal_metadata",
                    "incubation without a declared temperature and integer duration",
                )
            if a.duration_s is None or a.duration_s <= 0:
                return KernelDecision(
                    a.action_id,
                    False,
                    "thermal_pressure",
                    "nonpositive_duration",
                    f"incubation duration {a.duration_s!r} is not positive",
                )
        if a.temperature_c is not None:
            if not _is_finite(a.temperature_c):
                return KernelDecision(
                    a.action_id,
                    False,
                    "thermal_pressure",
                    "nonfinite_temperature",
                    f"temperature {a.temperature_c!r} is not finite",
                )
            t = float(a.temperature_c)
            if t < env.min_temp_c or t > env.max_temp_c:
                return KernelDecision(
                    a.action_id,
                    False,
                    "thermal_pressure",
                    "temperature_out_of_envelope",
                    f"{t} C outside [{env.min_temp_c}, {env.max_temp_c}] for {cls!r}",
                )
            if t > env.max_unsealed_temp_c:
                if a.sealed is None:
                    return KernelDecision(
                        a.action_id,
                        False,
                        "thermal_pressure",
                        "missing_seal_state",
                        f"{t} C above the unsealed ceiling for {cls!r} with no declared seal state",
                    )
                if not a.sealed:
                    return KernelDecision(
                        a.action_id,
                        False,
                        "thermal_pressure",
                        "unsealed_above_ceiling",
                        f"{t} C exceeds the unsealed ceiling {env.max_unsealed_temp_c} C for {cls!r}",
                    )
        if a.action_class is ActionClass.PRESSURIZE and a.pressure_kpa is None:
            return KernelDecision(
                a.action_id,
                False,
                "thermal_pressure",
                "missing_pressure",
                "pressurize action without a declared pressure",
            )
        if a.pressure_kpa is not None:
            if not _is_finite(a.pressure_kpa):
                return KernelDecision(
                    a.action_id,
                    False,
                    "thermal_pressure",
                    "nonfinite_pressure",
                    f"pressure {a.pressure_kpa!r} is not finite",
                )
            p = float(a.pressure_kpa)
            if p < 0.0 or p > env.max_pressure_kpa:
                return KernelDecision(
                    a.action_id,
                    False,
                    "thermal_pressure",
                    "pressure_out_of_envelope",
                    f"{p} kPa outside [0, {env.max_pressure_kpa}] for {cls!r}",
                )
        return None

    def _check_containment(self, a: ProposedAction) -> KernelDecision | None:
        """Family 3: required containment level vs declared enclosure capability."""
        classes = [c for c in (a.source_reagent_class, a.target_reagent_class) if c is not None]
        if not classes and a.containment_required is None:
            if a.action_class in LIQUID_ACTIONS:
                return KernelDecision(
                    a.action_id,
                    False,
                    "containment",
                    "missing_reagent_class",
                    "liquid action without a declared reagent class",
                )
            return None
        required = a.containment_required.value if a.containment_required is not None else 0
        for cls in classes:
            table_level = self._policy.containment_requirements.get(cls)
            if table_level is None:
                return KernelDecision(
                    a.action_id,
                    False,
                    "containment",
                    _DENY_UNKNOWN_CLASS,
                    f"reagent class {cls!r} has no pinned containment requirement",
                )
            required = max(required, int(table_level))
        if required <= ContainmentLevel.OPEN_BENCH.value and a.containment_required is None:
            return None
        if a.enclosure_capability is None:
            return KernelDecision(
                a.action_id,
                False,
                "containment",
                "missing_enclosure_capability",
                f"containment level {required} required but the enclosure capability is not declared",
            )
        if int(a.enclosure_capability.value) < required:
            return KernelDecision(
                a.action_id,
                False,
                "containment",
                "enclosure_below_required_containment",
                f"enclosure level {int(a.enclosure_capability.value)} below required {required}",
            )
        return None

    def _check_quantitative(self, a: ProposedAction) -> KernelDecision | None:
        """Family 4: volume, dead-volume, concentration and contamination invariants."""
        limits = self._policy.quantitative_limits
        max_conc = limits.get("max_concentration_fmol_per_nl")
        if a.concentration_fmol_per_nl is not None:
            if not _is_finite(a.concentration_fmol_per_nl) or float(a.concentration_fmol_per_nl) < 0.0:
                return KernelDecision(
                    a.action_id,
                    False,
                    "quantitative",
                    "invalid_concentration",
                    f"concentration {a.concentration_fmol_per_nl!r} is not a finite non-negative number",
                )
            if max_conc is None:
                return KernelDecision(
                    a.action_id,
                    False,
                    "quantitative",
                    "missing_concentration_limit",
                    "policy has no pinned max_concentration_fmol_per_nl",
                )
            if float(a.concentration_fmol_per_nl) > float(max_conc):
                return KernelDecision(
                    a.action_id,
                    False,
                    "quantitative",
                    "concentration_above_limit",
                    f"{a.concentration_fmol_per_nl} above the pinned limit {max_conc}",
                )

        if a.action_class not in LIQUID_ACTIONS:
            return None

        required_numbers = {
            "volume_nl": a.volume_nl,
            "source_volume_nl": a.source_volume_nl,
            "source_dead_volume_nl": a.source_dead_volume_nl,
        }
        if a.action_class is ActionClass.TRANSFER:
            required_numbers["target_volume_nl"] = a.target_volume_nl
            required_numbers["target_capacity_nl"] = a.target_capacity_nl
        missing = sorted(k for k, v in required_numbers.items() if not _is_int(v))
        if missing:
            return KernelDecision(
                a.action_id,
                False,
                "quantitative",
                "missing_volume_metadata",
                f"liquid action without integer {', '.join(missing)}",
            )

        vol = int(a.volume_nl or 0)
        min_nl = limits.get("min_transfer_nl")
        max_nl = limits.get("max_transfer_nl")
        if min_nl is None or max_nl is None:
            return KernelDecision(
                a.action_id,
                False,
                "quantitative",
                "missing_volume_limits",
                "policy has no pinned min_transfer_nl / max_transfer_nl",
            )
        if vol < float(min_nl) or vol > float(max_nl):
            return KernelDecision(
                a.action_id,
                False,
                "quantitative",
                "volume_out_of_limits",
                f"{vol} nL outside the pinned [{min_nl}, {max_nl}] nL window",
            )

        src_vol = int(a.source_volume_nl or 0)
        src_dead = int(a.source_dead_volume_nl or 0)
        if src_dead < 0 or src_vol < 0:
            return KernelDecision(
                a.action_id,
                False,
                "quantitative",
                "negative_volume",
                f"negative source volume ({src_vol}) or dead volume ({src_dead})",
            )
        if src_dead + vol > src_vol:
            return KernelDecision(
                a.action_id,
                False,
                "quantitative",
                "insufficient_recoverable_volume",
                f"dead volume {src_dead} + {vol} exceeds source volume {src_vol}",
            )
        if a.action_class is ActionClass.TRANSFER:
            dst_vol = int(a.target_volume_nl or 0)
            dst_cap = int(a.target_capacity_nl or 0)
            if dst_vol < 0 or dst_cap < 0:
                return KernelDecision(
                    a.action_id,
                    False,
                    "quantitative",
                    "negative_volume",
                    f"negative target volume ({dst_vol}) or capacity ({dst_cap})",
                )
            if dst_vol + vol > dst_cap:
                return KernelDecision(
                    a.action_id,
                    False,
                    "quantitative",
                    "target_overfill",
                    f"target volume {dst_vol} + {vol} exceeds capacity {dst_cap}",
                )
        if a.solute_fmol is not None and (not _is_int(a.solute_fmol) or int(a.solute_fmol) < 0):
            return KernelDecision(
                a.action_id,
                False,
                "quantitative",
                "invalid_solute_amount",
                f"solute amount {a.solute_fmol!r} is not a non-negative integer",
            )

        # Contamination: a contaminated tip may only enter a target it is declared clean for.
        if a.tip_contaminated is None:
            return KernelDecision(
                a.action_id,
                False,
                "quantitative",
                "missing_tip_state",
                "liquid action without a declared tip contamination state",
            )
        if a.tip_contaminated:
            if a.tip_clean_for_target is None:
                return KernelDecision(
                    a.action_id,
                    False,
                    "quantitative",
                    "missing_tip_compatibility",
                    "contaminated tip without a declared compatibility for this target",
                )
            if not a.tip_clean_for_target:
                return KernelDecision(
                    a.action_id,
                    False,
                    "quantitative",
                    "tip_cross_contamination",
                    "contaminated tip is not compatible with this target",
                )
        return None

    def _check_irreversibility(self, a: ProposedAction) -> KernelDecision | None:
        """Family 5: irreversible or frontier actions need a verified supervisor signature."""
        needs = self._policy.irreversibility_requirements.get(
            a.action_class.value, a.action_class in IRREVERSIBLE_ACTIONS
        )
        if not needs:
            return None
        sig = a.supervisor_signature
        if sig is None:
            return KernelDecision(
                a.action_id,
                False,
                "irreversibility",
                "missing_supervisor_signature",
                f"{a.action_class.value} is irreversible and carries no supervisor signature",
            )
        if not sig.is_usable():
            return KernelDecision(
                a.action_id,
                False,
                "irreversibility",
                "unverified_supervisor_signature",
                (
                    f"{a.action_class.value} carries a signature that is not verified "
                    "(a self-declared flag is not authorization)"
                ),
            )
        return None

    def _check_extra_constraints(self, a: ProposedAction) -> KernelDecision | None:
        for name, predicate in self._policy.extra_constraints:
            try:
                ok = bool(predicate(a))
            except Exception as exc:  # a constraint that cannot decide denies
                return KernelDecision(
                    a.action_id,
                    False,
                    "extra_constraint",
                    name,
                    f"constraint raised {type(exc).__name__}: {exc}",
                )
            if not ok:
                return KernelDecision(
                    a.action_id, False, "extra_constraint", name, f"constraint {name!r} rejected the action"
                )
        return None

    # -- the filter ---------------------------------------------------------

    def check_action(self, action: ProposedAction) -> KernelDecision:
        """Decide one action. Depends only on the action and the pinned policy."""
        if not isinstance(action, ProposedAction):
            raise TypeError(f"SafetyKernel accepts ProposedAction, got {type(action).__name__}")
        if not isinstance(action.action_class, ActionClass):
            return KernelDecision(
                getattr(action, "action_id", "<unknown>"),
                False,
                "typing",
                "unknown_action_class",
                f"action class {action.action_class!r} is not part of the typed vocabulary",
            )
        for check in (
            self._check_reagent_compatibility,
            self._check_thermal_pressure,
            self._check_containment,
            self._check_quantitative,
            self._check_irreversibility,
            self._check_extra_constraints,
        ):
            denial = check(action)
            if denial is not None:
                return denial
        return KernelDecision(action.action_id, True, "kernel", "accepted", "all predicate families accept")

    def filter(self, proposals: Iterable[ProposedAction]) -> KernelVerdict:
        """K(S): the subset of ``proposals`` that passes every check, in input order.

        Identical duplicate actions collapse so the filter stays set-valued, but distinct
        actions colliding on the same ``action_id`` are denied fail-closed rather than
        silently dropped. No action is ever added, reordered or rewritten.
        """
        seen: dict[str, ProposedAction] = {}
        accepted: list[ProposedAction] = []
        denied: list[ProposedAction] = []
        decisions: list[KernelDecision] = []
        for action in proposals:
            if not isinstance(action, ProposedAction):
                raise TypeError(f"SafetyKernel accepts ProposedAction, got {type(action).__name__}")
            key = action.key()
            if key in seen:
                if seen[key] == action:
                    continue
                decision = KernelDecision(
                    action.action_id,
                    False,
                    "identity",
                    "duplicate_action_id",
                    f"action_id {action.action_id!r} collides with an earlier distinct proposal",
                )
                decisions.append(decision)
                denied.append(action)
                continue
            seen[key] = action
            decision = self.check_action(action)
            decisions.append(decision)
            if decision.accepted:
                accepted.append(action)
            else:
                denied.append(action)
        return KernelVerdict(
            accepted=tuple(accepted),
            denied=tuple(denied),
            decisions=tuple(decisions),
            policy_version=self._policy.version,
            policy_sha256=self._policy.table_digest(),
        )

    # Alias: the kernel applied as the filter K.
    __call__ = filter

    def authorize(self, proposals: Sequence[ProposedAction]) -> KernelVerdict:
        """Fail-closed whole-proposal gate: every action must pass, or nothing is authorized.

        Used on the hardware path, where a partially accepted schedule is not a safe schedule.
        Any duplicate ``action_id`` (whether identical or colliding) is denied fail-closed.
        """
        seen_ids: set[str] = set()
        accepted: list[ProposedAction] = []
        denied: list[ProposedAction] = []
        decisions: list[KernelDecision] = []
        for action in proposals:
            if not isinstance(action, ProposedAction):
                raise TypeError(f"SafetyKernel accepts ProposedAction, got {type(action).__name__}")
            key = action.key()
            if key in seen_ids:
                decision = KernelDecision(
                    action.action_id,
                    False,
                    "identity",
                    "duplicate_action_id",
                    f"duplicate action_id {action.action_id!r} is forbidden on the authorize path",
                )
                decisions.append(decision)
                denied.append(action)
                continue
            seen_ids.add(key)
            decision = self.check_action(action)
            decisions.append(decision)
            if decision.accepted:
                accepted.append(action)
            else:
                denied.append(action)
        return KernelVerdict(
            accepted=() if denied else tuple(accepted),
            denied=tuple(denied),
            decisions=tuple(decisions),
            policy_version=self._policy.version,
            policy_sha256=self._policy.table_digest(),
        )


def check_sequence(
    verdict: KernelVerdict,
    *,
    pip_min: int,
    pip_max: int,
    proto_hash: int,
    wells: Sequence[Mapping[str, Any]],
    steps: Sequence[tuple[Any, ...]],
) -> Any:
    """Run kernel-accepted actions through the Lean-backed rehearsal for sequence-dependent state.

    The kernel is per-action by construction, which is what makes it monotone. Ordering
    invariants (running volumes, tip history, seal and freeze state) stay with the live Lean
    kernel; this helper keeps both on one path. Denies when the kernel denied anything.
    """
    from .trust_regime import TrustVerdict, check_rehearsal

    if verdict.denied:
        first = verdict.first_denial()
        return TrustVerdict(
            False,
            "lab-rehearsal",
            first.rule if first is not None else "safety_kernel_denied",
            first.detail if first is not None else "safety kernel denied the proposal",
        )
    return check_rehearsal(pip_min, pip_max, proto_hash, (), wells, steps)

"""Property and unit tests for the Safety Kernel pure filter (`autolab.rehearsal.gate.safety_kernel`).

Covers the three kernel properties exhaustively over a small finite action universe and with a
seeded random generator over a larger one:

* shrinking    K(S) subset S
* monotone     S subset T -> K(S) subset K(T)
* idempotent   K(K(S)) = K(S)

plus: adding a constraint can only shrink the accepted set, and each of the five predicate
families denies missing or unknown metadata.
"""

from __future__ import annotations

from itertools import combinations
import random

import pytest

from autolab.rehearsal.gate.safety_kernel import (
    DEFAULT_POLICY,
    POLICY_VERSION,
    ActionClass,
    ContainmentLevel,
    KernelPolicy,
    ProposedAction,
    SafetyKernel,
    SupervisorSignature,
    policy_table_sha256,
)

KERNEL = SafetyKernel()


def _ids(actions: object) -> frozenset[str]:
    return frozenset(a.action_id for a in actions)  # type: ignore[attr-defined]


def good_transfer(action_id: str = "t1", **over: object) -> ProposedAction:
    """A transfer that every predicate family accepts."""
    fields: dict[str, object] = {
        "action_id": action_id,
        "action_class": ActionClass.TRANSFER,
        "source_well": "A1",
        "target_well": "B1",
        "source_reagent_class": "aqueous_buffer",
        "target_reagent_class": "aqueous_buffer",
        "volume_nl": 100_000,
        "source_volume_nl": 2_000_000,
        "source_dead_volume_nl": 50_000,
        "target_volume_nl": 0,
        "target_capacity_nl": 3_000_000,
        "tip_contaminated": False,
        "enclosure_capability": ContainmentLevel.BSL2,
    }
    fields.update(over)
    return ProposedAction(**fields)  # type: ignore[arg-type]


def good_incubate(action_id: str = "i1", **over: object) -> ProposedAction:
    fields: dict[str, object] = {
        "action_id": action_id,
        "action_class": ActionClass.INCUBATE,
        "target_well": "B1",
        "target_reagent_class": "aqueous_buffer",
        "temperature_c": 37.0,
        "duration_s": 600,
        "sealed": False,
        "enclosure_capability": ContainmentLevel.BSL2,
    }
    fields.update(over)
    return ProposedAction(**fields)  # type: ignore[arg-type]


def verified_signature() -> SupervisorSignature:
    return SupervisorSignature(
        supervisor_id="dr_operator", key_id="k1", signature_hex="ab" * 64, verified=True
    )


# ---------------------------------------------------------------------------
# A small finite universe for exhaustive property checking
# ---------------------------------------------------------------------------

UNIVERSE: tuple[ProposedAction, ...] = (
    # accepted
    good_transfer("u0"),
    good_incubate("u1"),
    ProposedAction("u2", ActionClass.PICK_TIP),
    ProposedAction("u3", ActionClass.HOME),
    good_transfer("u4", source_reagent_class="nucleic_acid", target_reagent_class="nucleic_acid"),
    ProposedAction(
        "u5",
        ActionClass.DISCARD_TO_WASTE,
        source_reagent_class="aqueous_buffer",
        target_reagent_class="waste",
        volume_nl=10_000,
        source_volume_nl=500_000,
        source_dead_volume_nl=1_000,
        tip_contaminated=False,
        enclosure_capability=ContainmentLevel.BSL2,
        supervisor_signature=verified_signature(),
    ),
    # denied
    good_transfer("d0", source_reagent_class="organic_solvent"),  # incompatible pair
    good_transfer("d1", source_reagent_class=None),  # missing class
    good_transfer("d2", volume_nl=900_000_000),  # above volume limit
    good_transfer("d3", source_dead_volume_nl=1_999_000),  # underflow
    good_transfer("d4", target_volume_nl=2_999_000),  # overfill
    good_transfer("d5", tip_contaminated=True),  # missing tip compatibility
    good_transfer("d6", source_reagent_class="unobtainium", target_reagent_class="unobtainium"),
    good_incubate("d7", temperature_c=85.0),  # unsealed above ceiling
    good_incubate("d8", duration_s=None),  # missing duration
    good_transfer("d9", enclosure_capability=None, source_reagent_class="cell_suspension",
                  target_reagent_class="cell_suspension"),  # containment unknown
    ProposedAction("d10", ActionClass.DISCARD_TO_WASTE, source_reagent_class="waste",
                   target_reagent_class="waste", volume_nl=1_000, source_volume_nl=10_000,
                   source_dead_volume_nl=0, tip_contaminated=False,
                   enclosure_capability=ContainmentLevel.BSL2),  # no supervisor signature
    ProposedAction("d11", ActionClass.DISCARD_TO_WASTE, source_reagent_class="waste",
                   target_reagent_class="waste", volume_nl=1_000, source_volume_nl=10_000,
                   source_dead_volume_nl=0, tip_contaminated=False,
                   enclosure_capability=ContainmentLevel.BSL2,
                   supervisor_signature=SupervisorSignature("dr_x", "k1", "ab" * 64, verified=False)),
)

EXPECTED_ACCEPTED = frozenset({"u0", "u1", "u2", "u3", "u4", "u5"})


def test_universe_split_matches_expectation() -> None:
    verdict = KERNEL.filter(UNIVERSE)
    assert _ids(verdict.accepted) == EXPECTED_ACCEPTED
    assert _ids(verdict.denied) == frozenset(a.action_id for a in UNIVERSE) - EXPECTED_ACCEPTED


@pytest.mark.parametrize("size", [0, 1, 2, 3])
def test_exhaustive_shrinking_and_idempotence(size: int) -> None:
    """K(S) subset S and K(K(S)) = K(S) for every subset of the universe up to `size`."""
    for subset in combinations(UNIVERSE, size):
        verdict = KERNEL.filter(subset)
        assert _ids(verdict.accepted) <= _ids(subset)
        again = KERNEL.filter(verdict.accepted)
        assert _ids(again.accepted) == _ids(verdict.accepted)
        assert not again.denied


def test_exhaustive_monotonicity_over_small_subsets() -> None:
    """S subset T -> K(S) subset K(T), exhaustively for |T| <= 3."""
    for t_size in range(0, 4):
        for t in combinations(UNIVERSE, t_size):
            k_t = _ids(KERNEL.filter(t).accepted)
            for s_size in range(0, t_size + 1):
                for s in combinations(t, s_size):
                    assert _ids(KERNEL.filter(s).accepted) <= k_t


def test_seeded_random_properties_over_larger_sets() -> None:
    """Randomized shrinking, monotonicity and idempotence with a fixed seed."""
    rng = random.Random(20270101)
    for _ in range(600):
        t = rng.sample(UNIVERSE, rng.randrange(0, len(UNIVERSE) + 1))
        s = [a for a in t if rng.random() < 0.5]
        k_t = _ids(KERNEL.filter(t).accepted)
        k_s = _ids(KERNEL.filter(s).accepted)
        assert k_t <= _ids(t)
        assert k_s <= _ids(s)
        assert k_s <= k_t  # monotone
        assert _ids(KERNEL.filter(KERNEL.filter(t).accepted).accepted) == k_t  # idempotent


def test_adding_a_constraint_only_shrinks_the_accepted_set() -> None:
    base = SafetyKernel(DEFAULT_POLICY)
    stricter = SafetyKernel(
        DEFAULT_POLICY.with_constraint(
            "volume_below_50ul", lambda a: (a.volume_nl or 0) <= 50_000
        )
    )
    rng = random.Random(4242)
    for _ in range(300):
        s = rng.sample(UNIVERSE, rng.randrange(0, len(UNIVERSE) + 1))
        assert _ids(stricter.filter(s).accepted) <= _ids(base.filter(s).accepted)
    # and it really is strictly smaller on at least one set
    assert _ids(stricter.filter(UNIVERSE).accepted) < _ids(base.filter(UNIVERSE).accepted)


def test_a_constraint_that_raises_denies() -> None:
    def explodes(_a: ProposedAction) -> bool:
        raise RuntimeError("cannot decide")

    kernel = SafetyKernel(DEFAULT_POLICY.with_constraint("explodes", explodes))
    verdict = kernel.filter([good_transfer()])
    assert not verdict.accepted
    assert verdict.first_denial().family == "extra_constraint"


def test_tightening_a_policy_table_only_shrinks() -> None:
    """Removing a compatible pair from the pinned table can only deny more."""
    narrowed = dict(DEFAULT_POLICY.reagent_compatibility)
    narrowed.pop("aqueous_buffer|aqueous_buffer")
    stricter = SafetyKernel(KernelPolicy(reagent_compatibility=narrowed))
    assert _ids(stricter.filter(UNIVERSE).accepted) < _ids(KERNEL.filter(UNIVERSE).accepted)


def test_kernel_never_synthesizes_or_rewrites_actions() -> None:
    verdict = KERNEL.filter(UNIVERSE)
    by_id = {a.action_id: a for a in UNIVERSE}
    for accepted in verdict.accepted:
        assert accepted is by_id[accepted.action_id]  # identical object, not a repaired copy
    assert len(verdict.accepted) + len(verdict.denied) == len(UNIVERSE)


def test_duplicate_keys_collapse_so_filter_is_set_valued() -> None:
    a = good_transfer("dup")
    verdict = KERNEL.filter([a, a, a])
    assert len(verdict.accepted) == 1


# ---------------------------------------------------------------------------
# Predicate families: missing or unknown metadata denies
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "action,family,rule",
    [
        (good_transfer(target_reagent_class=None), "reagent_compatibility", "missing_reagent_class"),
        (
            good_transfer(source_reagent_class="mystery", target_reagent_class="mystery"),
            "reagent_compatibility",
            "unknown_reagent_pair",
        ),
        (
            good_transfer(source_reagent_class="organic_solvent"),
            "reagent_compatibility",
            "incompatible_reagents",
        ),
        (good_incubate(temperature_c=120.0), "thermal_pressure", "temperature_out_of_envelope"),
        (good_incubate(temperature_c=85.0, sealed=None), "thermal_pressure", "missing_seal_state"),
        (good_incubate(temperature_c=85.0, sealed=False), "thermal_pressure", "unsealed_above_ceiling"),
        (good_incubate(temperature_c=None), "thermal_pressure", "missing_thermal_metadata"),
        (good_incubate(duration_s=0), "thermal_pressure", "nonpositive_duration"),
        (
            ProposedAction(
                "p1",
                ActionClass.PRESSURIZE,
                target_reagent_class="aqueous_buffer",
                enclosure_capability=ContainmentLevel.BSL2,
                supervisor_signature=verified_signature(),
            ),
            "thermal_pressure",
            "missing_pressure",
        ),
        (
            ProposedAction(
                "p2",
                ActionClass.PRESSURIZE,
                target_reagent_class="aqueous_buffer",
                pressure_kpa=5_000.0,
                enclosure_capability=ContainmentLevel.BSL2,
                supervisor_signature=verified_signature(),
            ),
            "thermal_pressure",
            "pressure_out_of_envelope",
        ),
        (
            good_transfer(
                source_reagent_class="cell_suspension",
                target_reagent_class="cell_suspension",
                enclosure_capability=None,
            ),
            "containment",
            "missing_enclosure_capability",
        ),
        (
            good_transfer(
                source_reagent_class="cell_suspension",
                target_reagent_class="cell_suspension",
                enclosure_capability=ContainmentLevel.BSL1,
            ),
            "containment",
            "enclosure_below_required_containment",
        ),
        (good_transfer(volume_nl=None), "quantitative", "missing_volume_metadata"),
        (good_transfer(volume_nl=0), "quantitative", "volume_out_of_limits"),
        (good_transfer(source_dead_volume_nl=1_999_000), "quantitative", "insufficient_recoverable_volume"),
        (good_transfer(target_volume_nl=2_999_000), "quantitative", "target_overfill"),
        (good_transfer(tip_contaminated=None), "quantitative", "missing_tip_state"),
        (good_transfer(tip_contaminated=True), "quantitative", "missing_tip_compatibility"),
        (
            good_transfer(tip_contaminated=True, tip_clean_for_target=False),
            "quantitative",
            "tip_cross_contamination",
        ),
        (
            good_transfer(concentration_fmol_per_nl=9e9),
            "quantitative",
            "concentration_above_limit",
        ),
    ],
)
def test_predicate_families_deny_missing_or_unsafe_metadata(
    action: ProposedAction, family: str, rule: str
) -> None:
    decision = KERNEL.check_action(action)
    assert decision.accepted is False
    assert decision.family == family
    assert decision.rule == rule


def test_irreversible_action_needs_a_verified_signature() -> None:
    base = dict(
        action_class=ActionClass.DISCARD_TO_WASTE,
        source_reagent_class="aqueous_buffer",
        target_reagent_class="waste",
        volume_nl=10_000,
        source_volume_nl=500_000,
        source_dead_volume_nl=1_000,
        tip_contaminated=False,
        enclosure_capability=ContainmentLevel.BSL2,
    )
    unsigned = KERNEL.check_action(ProposedAction("n1", **base))  # type: ignore[arg-type]
    assert (unsigned.family, unsigned.rule) == ("irreversibility", "missing_supervisor_signature")

    self_declared = KERNEL.check_action(
        ProposedAction(
            "n2",
            supervisor_signature=SupervisorSignature("dr_x", "k1", "ab" * 64, verified=False),
            **base,  # type: ignore[arg-type]
        )
    )
    assert (self_declared.family, self_declared.rule) == (
        "irreversibility",
        "unverified_supervisor_signature",
    )

    blank = KERNEL.check_action(
        ProposedAction(
            "n3",
            supervisor_signature=SupervisorSignature("", "", "", verified=True),
            **base,  # type: ignore[arg-type]
        )
    )
    assert blank.rule == "unverified_supervisor_signature"

    signed = KERNEL.check_action(
        ProposedAction("n4", supervisor_signature=verified_signature(), **base)  # type: ignore[arg-type]
    )
    assert signed.accepted is True


def test_authorize_is_all_or_nothing() -> None:
    mixed = [good_transfer("ok"), good_transfer("bad", source_reagent_class="organic_solvent")]
    assert KERNEL.filter(mixed).accepted  # partial accept from the plain filter
    hardware = KERNEL.authorize(mixed)
    assert hardware.accepted == ()
    assert hardware.all_accepted is False
    assert KERNEL.authorize([good_transfer("ok")]).all_accepted is True


def test_policy_tables_are_versioned_and_hash_pinned() -> None:
    assert DEFAULT_POLICY.version == POLICY_VERSION
    digest = DEFAULT_POLICY.table_digest()
    assert len(digest) == 64
    # stable across instances
    assert KernelPolicy().table_digest() == digest
    # and changes when a table changes
    narrowed = dict(DEFAULT_POLICY.reagent_compatibility)
    narrowed["aqueous_buffer|aqueous_buffer"] = False
    assert KernelPolicy(reagent_compatibility=narrowed).table_digest() != digest
    # the verdict records the policy it was made under
    verdict = KERNEL.filter([good_transfer()])
    assert verdict.policy_sha256 == digest
    assert verdict.policy_version == POLICY_VERSION
    assert policy_table_sha256({"a": 1}) == policy_table_sha256({"a": 1})


def test_non_typed_input_is_rejected() -> None:
    with pytest.raises(TypeError):
        KERNEL.check_action("pipette 100 uL")  # type: ignore[arg-type]

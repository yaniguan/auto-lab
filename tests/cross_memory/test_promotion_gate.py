"""T3 only gate-passed, anonymized, validated invariants promote to Tier 3."""

from __future__ import annotations

from dataclasses import replace

import pytest

from autolab.cross_memory import CausalValidity, GLOBAL_SEMANTIC_PARTITION, PromotionState, Tier
from autolab.cross_memory.errors import AccessDenied, ReceiptError
from autolab.cross_memory.evidence import EvidenceFormatError
from autolab.cross_memory.gate import (
    CLAUSES,
    AttributionEvidence,
    CausalGraphEvidence,
    ConfounderEvidence,
    GateConfig,
    HygieneEvidence,
    OrthogonalEvidence,
    PromotionEvidence,
    ReplicationEvidence,
    ReplicationRun,
    SignerRole,
    StatisticalEvidence,
    sign_hmac,
    topological_ranks,
)
from autolab.cross_memory.store import SEMANTIC_PAYLOAD_FIELDS, GateReceipt, PartitionedMemoryStore


def _semantic_count(store: PartitionedMemoryStore) -> int:
    return len(store._chains[GLOBAL_SEMANTIC_PARTITION])


def test_t3_full_evidence_promotes_and_is_readable_everywhere(lab, helpers):
    ids = lab.seed()
    out = lab.promote(lab.a, ids["a_cand"])
    assert out.verdict == "PROMOTE" and out.promoted
    assert out.evaluation.first_violated_clause is None
    assert all(c.passed for c in out.evaluation.clauses)
    assert [c.clause for c in out.evaluation.clauses] == list(CLAUSES)
    assert len(out.evaluation.gate_hash) == 64
    for reader in (lab.a, lab.b, lab.store.open_partition(helpers.A_PROJ, "someone-else")):
        recs = reader.semantic()
        assert [r.record_id for r in recs] == [out.semantic_record_id]
        rec = recs[0]
        assert rec.tier is Tier.SEMANTIC and rec.partition == GLOBAL_SEMANTIC_PARTITION
        assert rec.promotion_state is PromotionState.PROMOTED
        assert rec.causal_validity is CausalValidity.MECHANISTIC_DERIVED
        assert set(rec.payload) == SEMANTIC_PAYLOAD_FIELDS
        assert reader.get(out.semantic_record_id).record_id == out.semantic_record_id
    # The evaluation itself is a Tier 2 audit artifact in the source partition only.
    assert lab.a.get(out.evaluation_record_id).kind == "gate_evaluation"
    with pytest.raises(AccessDenied):
        lab.b.get(out.evaluation_record_id)


def test_t3_invariant_is_a_function_not_a_fact_about_a_molecule(lab):
    ids = lab.seed()
    out = lab.promote(lab.a, ids["a_cand"])
    inv = lab.b.get(out.semantic_record_id).payload["invariant"]
    assert inv["parameter_scaling"] == {"log_visc_dead_vol_slope": 0.31}
    assert inv["validity_envelope"] == {"viscosity_cp": [1.0, 10000.0], "temp_c": [20.0, 40.0]}
    assert inv["reagent_classes"] == ["polyol_aqueous"]
    assert inv["governing_law"] and inv["causal_mechanism"]


def test_t3_cross_tenant_replication_path(lab, helpers):
    ids = lab.seed()
    no_derivation = lab.promote(lab.b, ids["b_cand"], evidence=helpers.full_evidence(derivation=None))
    assert no_derivation.verdict == "HOLD_IN_TIER2"
    assert no_derivation.evaluation.first_violated_clause == "G8"
    assert _semantic_count(lab.store) == 0
    replicated = lab.promote(lab.a, ids["a_cand"], evidence=helpers.full_evidence(derivation=None))
    assert replicated.verdict == "PROMOTE"
    assert replicated.evaluation.causal_validity == CausalValidity.MECHANISTIC_REPLICATED.value


def test_t3_same_tenant_campaigns_do_not_count_as_independent_replication(lab, helpers):
    ids = lab.seed()
    sib = lab.store.open_partition(helpers.A_SIB, "agent-sib")
    sib_cand = sib.stage_candidate(helpers.make_candidate(["sorbitol_70", "xylitol_40"]))
    assert lab.promote(sib, sib_cand, evidence=helpers.full_evidence(derivation=None)).evaluation \
        .first_violated_clause == "G8"
    out = lab.promote(lab.a, ids["a_cand"], evidence=helpers.full_evidence(derivation=None))
    assert out.verdict == "HOLD_IN_TIER2" and out.evaluation.first_violated_clause == "G8"


def _break(clause: str, lab, helpers, ids):
    """Return (handle, candidate_id, evidence, signatures) violating exactly ``clause``."""
    ev = helpers.full_evidence()
    cid = ids["a_cand"]
    sigs = None
    if clause == "G1":
        ev = replace(ev, attribution=AttributionEvidence("EXECUTION_ARTIFACT"))
    elif clause == "G2":
        ev = replace(ev, attribution=AttributionEvidence("AMBIGUOUS_CHARACTERIZATION", "CERTIFIED_POSITIVE"),
                     orthogonal=OrthogonalEvidence("fluorescence", ("fluorescence",)))
    elif clause == "G3":
        # Positive-control recovery is a G3 threshold that attribution does not consult,
        # so G3 fails alone.
        ev = replace(ev, hygiene=HygieneEvidence(20, 700, 650))
    elif clause == "G4":
        cid = lab.a.stage_candidate(helpers.make_candidate(helpers.A_IDENTITIES, causal_chain=""))
    elif clause == "G5":
        ev = replace(ev, replication=ReplicationEvidence((ReplicationRun("r1", 3, "op-a"),
                                                          ReplicationRun("r2", 4, "op-b"))))
    elif clause == "G6":
        ev = replace(ev, statistics=replace(ev.statistics, calibration_scores=(0.05,) * 5))
    elif clause == "G7":
        ev = replace(ev, confounders=ConfounderEvidence(0.8, 0.1, 0.79))
    elif clause == "G8":
        ev = replace(ev, derivation=None)
    elif clause == "G9":
        cid = lab.a.stage_candidate(helpers.make_candidate(
            helpers.A_IDENTITIES, statement="Observed on plate lot 7781A for polyol_aqueous."))
    elif clause == "G10":
        ev = replace(ev, causal_graph=CausalGraphEvidence((("viscosity", "wall_film"), ("wall_film", "dead_volume")),
                                                          cause="dead_volume", effect="viscosity"))
    elif clause == "G11":
        record_hash = lab.a.prepare_promotion(cid)["record_hash"]
        sigs = (sign_hmac("sci-1", SignerRole.DOMAIN_SCIENTIST, helpers.SCI_KEY, record_hash),)
    return cid, ev, sigs


@pytest.mark.parametrize("clause", CLAUSES)
def test_t3_any_single_failing_clause_blocks_promotion(lab, helpers, clause):
    ids = lab.seed()
    cid, ev, sigs = _break(clause, lab, helpers, ids)
    out = lab.promote(lab.a, cid, evidence=ev, signatures=sigs)
    assert out.verdict in ("HOLD_IN_TIER2", "REJECT")
    assert out.evaluation.first_violated_clause == ("G1" if clause == "G3" else clause)
    failed = [c.clause for c in out.evaluation.clauses if not c.passed]
    if clause == "G3":
        # Attribution is recomputed from the same telemetry, and every G3 threshold is part of
        # execution_clean, so a G3 failure is always also an execution artifact under G1.
        assert failed == ["G1", "G3"]
        assert out.evaluation.clause("G1").reason == "execution artifact"
    else:
        assert failed == [clause]
    assert not out.promoted
    assert _semantic_count(lab.store) == 0 and lab.b.semantic() == []


@pytest.mark.parametrize("clause, verdict", [("G1", "REJECT"), ("G3", "REJECT"), ("G10", "REJECT"), ("G5", "HOLD_IN_TIER2"),
                                              ("G11", "HOLD_IN_TIER2")])
def test_t3_reject_vs_hold(lab, helpers, clause, verdict):
    ids = lab.seed()
    cid, ev, sigs = _break(clause, lab, helpers, ids)
    assert lab.promote(lab.a, cid, evidence=ev, signatures=sigs).verdict == verdict


def test_t3_execution_artifact_is_rejected(lab, helpers):
    ids = lab.seed()
    out = lab.promote(lab.a, ids["a_cand"], evidence=helpers.full_evidence(
        attribution=AttributionEvidence("EXECUTION_ARTIFACT", "CERTIFIED_POSITIVE")))
    assert out.verdict == "REJECT" and out.evaluation.first_violated_clause == "G1"


def test_t3_unresolved_ambiguity_holds(lab, helpers):
    ids = lab.seed()
    out = lab.promote(lab.a, ids["a_cand"], evidence=helpers.full_evidence(
        attribution=AttributionEvidence("AMBIGUOUS_CHARACTERIZATION"),
        orthogonal=OrthogonalEvidence("fluorescence", ("fluorescence", "lc_ms"))))
    assert out.verdict == "HOLD_IN_TIER2" and out.evaluation.first_violated_clause == "G1"
    assert not out.evaluation.clause("G2").passed


def test_t3_ambiguity_resolved_orthogonally_promotes(lab, helpers):
    ids = lab.seed()
    out = lab.promote(lab.a, ids["a_cand"], evidence=helpers.full_evidence(
        attribution=AttributionEvidence("AMBIGUOUS_CHARACTERIZATION", "CERTIFIED_NEGATIVE"),
        orthogonal=OrthogonalEvidence("fluorescence", ("fluorescence", "lc_ms"))))
    assert out.verdict == "PROMOTE"


def test_t3_confounded_candidates_are_tagged_and_never_promoted(lab, helpers):
    ids = lab.seed()
    out = lab.promote(lab.a, ids["a_cand"], evidence=helpers.full_evidence(
        confounders=ConfounderEvidence(0.15, 0.1, 0.12)))
    assert out.evaluation.causal_validity == CausalValidity.CONFOUNDED_UNRESOLVED.value
    assert out.verdict == "HOLD_IN_TIER2" and _semantic_count(lab.store) == 0


def test_t3_missing_evidence_denies(lab, helpers):
    ids = lab.seed()
    # Nothing recorded: denied.
    out = lab.promote(lab.a, ids["a_cand"], evidence=False)
    assert out.verdict == "HOLD_IN_TIER2"
    assert out.evaluation.first_violated_clause == "G1"
    missing = {c.clause for c in out.evaluation.clauses if c.reason == "missing evidence"}
    assert {"G1", "G2", "G3", "G5", "G6", "G7", "G10"} <= missing
    # Malformed recordings are refused by the recorder, so the candidate still has no evidence.
    for evidence in (PromotionEvidence(), "not evidence", {"attribution": "CERTIFIED_POSITIVE"}):
        with pytest.raises(EvidenceFormatError):
            lab.record(lab.a, ids["a_cand"], evidence)
        out = lab.promote(lab.a, ids["a_cand"], evidence=False)
        assert out.verdict == "HOLD_IN_TIER2"
        assert out.evaluation.first_violated_clause == "G1"
        missing = {c.clause for c in out.evaluation.clauses if c.reason == "missing evidence"}
        assert {"G1", "G2", "G3", "G5", "G6", "G7", "G10"} <= missing
    out = lab.promote(lab.a, ids["a_cand"], signatures=())
    assert out.evaluation.first_violated_clause == "G11"
    assert _semantic_count(lab.store) == 0


def test_t3_undersized_conformal_calibration_abstains(lab, helpers):
    ids = lab.seed()
    # n = 8, alpha = 100 permille -> required rank ceil(9 * 0.9) = 9 > 8: abstain, even with a huge effect.
    stats = StatisticalEvidence("CONFORMAL", effect_estimate=100.0, calibration_scores=(0.01,) * 8,
                                alpha_permille=100)
    out = lab.promote(lab.a, ids["a_cand"], evidence=helpers.full_evidence(statistics=stats))
    g6 = out.evaluation.clause("G6")
    assert not g6.passed and "undersized" in g6.reason


@pytest.mark.parametrize("bf, n, ok", [(12.0, 3, True), (9.9, 3, False), (50.0, 2, False), (float("nan"), 5, False)])
def test_t3_bayes_factor_mode(lab, helpers, bf, n, ok):
    ids = lab.seed()
    stats = StatisticalEvidence("BAYES_FACTOR", effect_estimate=0.3, bayes_factor_10=bf, n_observations=n)
    if isinstance(bf, float) and bf != bf:
        with pytest.raises(EvidenceFormatError):  # NaN cannot be recorded at all
            lab.promote(lab.a, ids["a_cand"], evidence=helpers.full_evidence(statistics=stats))
        assert _semantic_count(lab.store) == 0
        return
    out = lab.promote(lab.a, ids["a_cand"], evidence=helpers.full_evidence(statistics=stats))
    assert out.evaluation.clause("G6").passed is ok


def test_t3_direct_tier3_write_without_receipt_is_rejected(lab):
    ids = lab.seed()
    prepared = lab.a.prepare_promotion(ids["a_cand"])
    payload = {"invariant": prepared["invariant"], "causal_validity": "MECHANISTIC_DERIVED",
               "gate_hash": "0" * 64, "evidence_summary": {}}
    for receipt in (None, "receipt", {"mac": "x"}):
        with pytest.raises(ReceiptError):
            lab.store.commit_semantic(receipt, payload)
    assert _semantic_count(lab.store) == 0
    assert lab.store.audit.events()[-1].outcome == "DENY"


def test_t3_forged_receipt_is_rejected(lab):
    ids = lab.seed()
    prepared = lab.a.prepare_promotion(ids["a_cand"])
    from autolab.cross_memory._canonical import digest

    payload = {"invariant": prepared["invariant"], "causal_validity": "MECHANISTIC_DERIVED",
               "gate_hash": "ab" * 32, "evidence_summary": {}}
    forged = GateReceipt("r" * 32, ids["a_cand"], digest(prepared["invariant"]), "ab" * 32,
                         "MECHANISTIC_DERIVED", "00" * 32)
    with pytest.raises(ReceiptError):
        lab.store.commit_semantic(forged, payload)
    # A receipt minted by a different store (different secret) does not verify either.
    other = PartitionedMemoryStore()
    foreign = other._mint_receipt(ids["a_cand"], prepared["invariant"], "ab" * 32, CausalValidity.MECHANISTIC_DERIVED)
    with pytest.raises(ReceiptError):
        lab.store.commit_semantic(foreign, payload)
    assert _semantic_count(lab.store) == 0


def test_t3_receipts_are_single_use_and_bound_to_the_invariant(lab):
    ids = lab.seed()
    prepared = lab.a.prepare_promotion(ids["a_cand"])
    inv = prepared["invariant"]
    receipt = lab.store._mint_receipt(ids["a_cand"], inv, "cd" * 32, CausalValidity.MECHANISTIC_DERIVED)
    swapped = dict(inv, statement="A different claim about polyol_aqueous.")
    with pytest.raises(ReceiptError):
        lab.store.commit_semantic(receipt, {"invariant": swapped, "causal_validity": "MECHANISTIC_DERIVED",
                                            "gate_hash": "cd" * 32, "evidence_summary": {}})
    with pytest.raises(ReceiptError):  # tag tampering
        lab.store.commit_semantic(replace(receipt, causal_validity="CONFOUNDED_UNRESOLVED"),
                                  {"invariant": inv, "causal_validity": "CONFOUNDED_UNRESOLVED",
                                   "gate_hash": "cd" * 32, "evidence_summary": {}})
    good = {"invariant": inv, "causal_validity": "MECHANISTIC_DERIVED", "gate_hash": "cd" * 32,
            "evidence_summary": {}}
    lab.store.commit_semantic(receipt, good)
    with pytest.raises(ReceiptError):
        lab.store.commit_semantic(receipt, good)
    assert _semantic_count(lab.store) == 1


def test_t3_confounded_tag_cannot_be_committed_even_with_a_receipt(lab):
    ids = lab.seed()
    inv = lab.a.prepare_promotion(ids["a_cand"])["invariant"]
    receipt = lab.store._mint_receipt(ids["a_cand"], inv, "ef" * 32, CausalValidity.CONFOUNDED_UNRESOLVED)
    with pytest.raises(ReceiptError):
        lab.store.commit_semantic(receipt, {"invariant": inv, "causal_validity": "CONFOUNDED_UNRESOLVED",
                                            "gate_hash": "ef" * 32, "evidence_summary": {}})


def test_t3_only_owner_can_promote_its_candidate(lab, helpers):
    ids = lab.seed()
    with pytest.raises(AccessDenied):
        lab.b.request_promotion(ids["a_cand"], ())
    with pytest.raises(AccessDenied):
        lab.b.prepare_promotion(ids["a_cand"])
    with pytest.raises(AccessDenied):  # an own Tier 1 record is not a staged candidate
        lab.a.request_promotion(lab.a.write(Tier.EPISODIC, "transcript", {"x": 1}), ())


def test_t3_signoff_requires_two_distinct_valid_roles(lab, helpers):
    ids = lab.seed()
    cid = ids["a_cand"]
    record_hash = lab.a.prepare_promotion(cid)["record_hash"]
    sci = sign_hmac("sci-1", SignerRole.DOMAIN_SCIENTIST, helpers.SCI_KEY, record_hash)
    gov = sign_hmac("gov-1", SignerRole.GOVERNANCE_OWNER, helpers.GOV_KEY, record_hash)
    wrong_hash = sign_hmac("gov-1", SignerRole.GOVERNANCE_OWNER, helpers.GOV_KEY, "0" * 64)
    role_claim = sign_hmac("sci-1", SignerRole.GOVERNANCE_OWNER, helpers.SCI_KEY, record_hash)
    unknown = sign_hmac("gov-9", SignerRole.GOVERNANCE_OWNER, helpers.GOV_KEY, record_hash)
    for sigs in [(sci,), (gov,), (sci, wrong_hash), (sci, role_claim), (sci, unknown), (sci, gov, wrong_hash)]:
        out = lab.promote(lab.a, cid, signatures=sigs)
        assert out.evaluation.first_violated_clause == "G11" and not out.promoted
    assert lab.promote(lab.a, cid, signatures=(sci, gov)).promoted


def test_t3_ed25519_signoff(helpers):
    pytest.importorskip("cryptography")
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from autolab.cross_memory.gate import PromotionGate, Signature, SignerRegistry, signoff_message

    sci_key, gov_key = Ed25519PrivateKey.generate(), Ed25519PrivateKey.generate()
    reg = SignerRegistry()
    reg.register_ed25519("sci-ed", SignerRole.DOMAIN_SCIENTIST, sci_key.public_key())
    reg.register_ed25519("gov-ed", SignerRole.GOVERNANCE_OWNER, gov_key.public_key())
    lab = helpers.Lab(PartitionedMemoryStore(gate=PromotionGate(signers=reg)))
    ids = lab.seed()
    h = lab.a.prepare_promotion(ids["a_cand"])["record_hash"]
    sigs = (Signature("sci-ed", "DOMAIN_SCIENTIST", "ed25519", sci_key.sign(signoff_message(h)).hex()),
            Signature("gov-ed", "GOVERNANCE_OWNER", "ed25519", gov_key.sign(signoff_message(h)).hex()))
    assert lab.promote(lab.a, ids["a_cand"], signatures=sigs).promoted
    bad = (sigs[0], Signature("gov-ed", "GOVERNANCE_OWNER", "ed25519", sci_key.sign(signoff_message(h)).hex()))
    ids2 = lab.a.stage_candidate(helpers.make_candidate(helpers.A_IDENTITIES))
    assert lab.promote(lab.a, ids2, signatures=bad).evaluation.first_violated_clause == "G11"


@pytest.mark.parametrize("field, value", [("k_anonymity", 4), ("min_replications", 2), ("min_bayes_factor_10", 3.0),
                                          ("max_dispense_error_permille", 80), ("min_replicating_tenants", 1),
                                          ("k_min_partitions", 1), ("max_alpha_permille", 300), ("sw2_margin", 0.0)])
def test_t3_gate_config_cannot_be_weakened_below_design_floors(field, value):
    with pytest.raises(ValueError):
        GateConfig(**{field: value})


def test_t3_gate_hash_is_deterministic_and_covers_the_evaluation(lab, helpers):
    ids = lab.seed()
    sigs = lab.signatures(lab.a, ids["a_cand"])
    ev = helpers.full_evidence(derivation=None)
    e1 = lab.promote(lab.a, ids["a_cand"], evidence=ev, signatures=sigs).evaluation
    e2 = lab.promote(lab.a, ids["a_cand"], evidence=ev, signatures=sigs).evaluation
    assert e1.gate_hash == e2.gate_hash
    e3 = lab.promote(lab.a, ids["a_cand"], evidence=helpers.full_evidence(derivation=None, hygiene=HygieneEvidence(
        30, 900, 650)), signatures=sigs).evaluation
    assert e3.gate_hash != e1.gate_hash


def test_t3_topological_ranks():
    assert topological_ranks([("a", "b"), ("b", "c")]) == {"a": 0, "b": 1, "c": 2}
    assert topological_ranks([("a", "b"), ("b", "a")]) is None


def test_t3_cyclic_causal_graph_is_rejected(lab, helpers):
    ids = lab.seed()
    graph = CausalGraphEvidence((("viscosity", "dead_volume"), ("dead_volume", "viscosity")), "viscosity",
                                "dead_volume")
    out = lab.promote(lab.a, ids["a_cand"], evidence=helpers.full_evidence(causal_graph=graph))
    assert out.verdict == "REJECT" and out.evaluation.first_violated_clause == "G10"


def test_t3_exception_inside_a_clause_fails_that_clause(lab, helpers, monkeypatch):
    ids = lab.seed()

    def boom(self, ev):
        raise ZeroDivisionError

    monkeypatch.setattr(type(lab.store.gate), "_g5", boom)
    out = lab.promote(lab.a, ids["a_cand"])
    assert out.evaluation.first_violated_clause == "G5" and not out.promoted
    assert "ZeroDivisionError" in out.evaluation.clause("G5").reason

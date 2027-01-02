"""T4 chemical identities and raw traces never cross the partition boundary."""

from __future__ import annotations

import json

import pytest

from autolab.cross_memory import Tier
from autolab.cross_memory.errors import AccessDenied
from autolab.cross_memory.gate import GateConfig
from autolab.cross_memory.scrub import (
    coarsen_range,
    looks_like_smiles,
    scan_residual_identifiers,
    scrub_candidate,
    validate_invariant_shape,
)
from autolab.cross_memory.store import PartitionedMemoryStore

RAW_MARKERS = ("aspirate(", "dispense(", "raw_events", "sample_id", "lot_number", "operator_id", "file_path",
               "instrument_serial", "internal_code", "S-0001", "LOT-7781", "op-17", "/data/", "SN-AB12345",
               "CPD-00123", "OCC(O)CO")


def test_t4_promoted_records_contain_no_identities_or_raw_traces(lab, helpers):
    ids = lab.seed()
    out = lab.promote(lab.a, ids["a_cand"])
    assert out.promoted
    for reader in (lab.a, lab.b):
        dumped = json.dumps([r.to_dict() for r in reader.semantic()])
        for marker in RAW_MARKERS + tuple(helpers.A_IDENTITIES) + tuple(helpers.B_IDENTITIES):
            assert marker.lower() not in dumped.lower(), marker
        assert scan_residual_identifiers(json.loads(dumped), helpers.A_IDENTITIES + helpers.A_SECRETS) == ()
        assert str(helpers.A) not in dumped and "t-alpha" not in dumped


def test_t4_raw_tier1_traces_are_never_reachable_from_other_partitions(lab):
    ids = lab.seed()
    lab.promote(lab.a, ids["a_cand"])
    for rid in (ids["a_t0"], ids["a_t1"], ids["a_reg"], ids["a_cand"]):
        with pytest.raises(AccessDenied):
            lab.b.get(rid)
    for rec in lab.b.semantic():
        assert rec.kind == "semantic_invariant"
        assert "raw_events" not in json.dumps(rec.payload)


@pytest.mark.parametrize(
    "leak",
    [
        "Seen with CC(=O)OC1=CC=CC=C1C(=O)O in buffer.",  # SMILES (aspirin), not registered anywhere
        "Seen with InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3 in buffer.",
        "Seen with LFQSCWFLJHTTHZ-UHFFFAOYSA-N in buffer.",
        "Seen with CAS 64-17-5 in buffer.",
        "Seen on plate lot 7781A.",
        "Seen in run 123e4567-e89b-12d3-a456-426614174000.",
        "Seen in /mnt/lab/exports/run3.",
        "Seen on instrument SN: QX-99812.",
        "Seen for compound AZD-12345.",
        "Seen at 2026-05-01T12:30 by operator 17.",
        "Seen by analyst@example.org.",
        "Dead volume was 12.3456 uL.",
        "Seen with glycerol_80.",  # registered identity of the source partition
        "Seen with Glycerol-80 stock.",  # normalized match of a registered identity
    ],
)
def test_t4_residual_identifiers_fail_g9(lab, helpers, leak):
    ids = lab.seed()
    cid = lab.a.stage_candidate(helpers.make_candidate(
        ["peg_400", "sucrose_60", "propylene_glycol_50", "OCC(O)CO", "mannitol_20"], statement=leak))
    out = lab.promote(lab.a, cid)
    assert not out.promoted
    assert out.evaluation.first_violated_clause == "G9"
    assert out.evaluation.clause("G9").details["residual_identifiers"] >= 1
    assert lab.b.semantic() == []
    # The evaluation reports kinds and locations only, never the leaked excerpt.
    assert "7781A" not in json.dumps(out.evaluation.to_dict()["scrub"])


def test_t4_classes_with_fewer_than_five_members_fail_k_anonymity(helpers):
    lab = helpers.Lab(PartitionedMemoryStore(gate=helpers.make_gate()))
    a_cand = lab.a.stage_candidate(helpers.make_candidate(["glycerol_80", "peg_400"]))
    b1 = lab.b.stage_candidate(helpers.make_candidate(["sorbitol_70", "glycerol_80"]))  # 3 distinct members total
    lab.record(lab.b, b1)
    out = lab.promote(lab.a, a_cand)
    assert out.evaluation.first_violated_clause == "G9" and "k-anonymity" in out.evaluation.clause("G9").reason
    assert out.evaluation.clause("G9").details["k_anonymity"] == "redacted_below_threshold"
    assert out.evaluation.clause("G9").details["k_anonymity_met"] is False
    assert 3 not in out.evaluation.clause("G9").details.values()
    # Adding evidence-backed members in a second tenant reaches k = 5 and the same candidate promotes.
    b2 = lab.b.stage_candidate(helpers.make_candidate(["xylitol_40", "mannitol_20"]))
    lab.record(lab.b, b2)
    assert lab.promote(lab.a, a_cand).promoted


def test_t4_k_anonymity_requires_two_partitions(helpers):
    lab = helpers.Lab(PartitionedMemoryStore(gate=helpers.make_gate()))
    cid = lab.a.stage_candidate(helpers.make_candidate(helpers.A_IDENTITIES + ["mannitol_20"]))
    out = lab.promote(lab.a, cid)  # six members, all from one partition
    assert out.evaluation.first_violated_clause == "G9"


def test_t4_reidentification_probe_hook(helpers):
    for probe in (lambda inv, ids: True, lambda inv, ids: 1 / 0, lambda inv, ids: None):
        lab = helpers.Lab(PartitionedMemoryStore(gate=helpers.make_gate(probe=probe)))
        ids = lab.seed()
        out = lab.promote(lab.a, ids["a_cand"])
        assert out.evaluation.first_violated_clause == "G9"
        assert out.evaluation.clause("G9").details["reidentification_probe"] == "FAIL"
    seen = {}

    def recording_probe(inv, identities):
        seen["identities"] = identities
        return False

    lab = helpers.Lab(PartitionedMemoryStore(gate=helpers.make_gate(probe=recording_probe)))
    ids = lab.seed()
    assert lab.promote(lab.a, ids["a_cand"]).promoted
    assert "LOT-7781" in seen["identities"]  # the probe sees the source partition's registered identities


def test_t4_differential_privacy_budget_is_exhaustible(helpers):
    config = GateConfig(dp_epsilon_budget=0.1, dp_epsilon_per_promotion=0.1)
    lab = helpers.Lab(PartitionedMemoryStore(gate=helpers.make_gate(config=config)))
    ids = lab.seed()
    assert lab.promote(lab.a, ids["a_cand"]).promoted
    again = lab.a.stage_candidate(helpers.make_candidate(helpers.A_IDENTITIES))
    out = lab.promote(lab.a, again)
    assert out.evaluation.first_violated_clause == "G9" and "budget" in out.evaluation.clause("G9").reason
    assert lab.promote(lab.b, ids["b_cand"]).promoted  # budgets are per (tenant, project)


def test_scrub_erases_identities_abstracts_classes_and_coarsens(helpers):
    result = scrub_candidate(helpers.make_candidate(helpers.A_IDENTITIES))
    inv = result.invariant
    assert result.clean
    assert "polyol_aqueous" in inv["statement"] and "glycerol_80" not in inv["statement"]
    assert inv["parameter_scaling"] == {"log_visc_dead_vol_slope": 0.31}
    assert inv["validity_envelope"]["temp_c"] == [20.0, 40.0]
    assert {"sample_ids", "lot_number", "operator_id", "raw_events", "file_path", "instrument_serial",
            "internal_code"} <= set(result.dropped_fields)
    assert result.identifiers_removed >= 7
    assert validate_invariant_shape(inv) == []


def test_scrub_rejects_reagent_classes_that_embed_identities(helpers):
    cand = helpers.make_candidate(["glycerol_80"])
    cand["reagents"] = [{"identity": "glycerol_80", "reagent_class": "glycerol_80_class"}]
    assert not scrub_candidate(cand).clean


def test_scrub_fails_closed_on_malformed_candidates():
    for bad in ({"concept_id": "Bad Concept"}, {"concept_id": "ok_concept", "parameter_scaling": {"x": "1"}},
                {"concept_id": "ok_concept", "envelope": {"temp_c": [float("nan"), 3]}}, {"x": float("inf")}):
        assert not scrub_candidate(bad).clean


def test_invariant_shape_rejects_facts_about_specific_molecules(helpers):
    inv = scrub_candidate(helpers.make_candidate(helpers.A_IDENTITIES)).invariant
    assert validate_invariant_shape(dict(inv, smiles="OCC(O)CO"))
    assert validate_invariant_shape(dict(inv, parameter_scaling={}, validity_envelope={}))
    assert validate_invariant_shape(dict(inv, parameter_scaling={"slope": 0.3137}))
    assert validate_invariant_shape(dict(inv, validity_envelope={"temp_c": [21.5, 37.2]}))
    assert validate_invariant_shape(dict(inv, statement="x" * 601))


@pytest.mark.parametrize("token, expected", [
    ("OCC(O)CO", True), ("c1ccccc1", True), ("CCCC", True), ("C=O", True), ("CC(=O)OC1=CC=CC=C1C(=O)O", True),
    ("H2O", False), ("CO2", False), ("(PBS)", False), ("NaCl", False), ("log10(mu)", False), ("ICON", False),
    ("Hagen-Poiseuille", False), ("pH", False),
])
def test_smiles_heuristic(token, expected):
    assert looks_like_smiles(token) is expected


def test_coarsening_bins():
    assert coarsen_range("temp_c", 21.5, 37.2) == [20.0, 40.0]
    assert coarsen_range("viscosity_cp", 1.2, 1450) == [1.0, 10000.0]
    with pytest.raises(ValueError):
        coarsen_range("viscosity_cp", 0, 10)


def test_own_partition_still_sees_its_raw_identities(lab):
    ids = lab.seed()
    assert lab.a.get(ids["a_t1"]).payload["smiles"] == "OCC(O)CO"
    assert lab.a.list(Tier.EPISODIC)

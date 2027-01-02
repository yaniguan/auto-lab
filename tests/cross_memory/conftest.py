"""Shared fixtures for the cross-experiment memory tests.

The ``lab`` fixture builds one machine shared by two tenants:

* ``A``       tenant ``t-alpha``, project ``p-viscous``, campaign ``c-001`` (experiment A)
* ``A_SIB``   same tenant and project, campaign ``c-002`` (a sibling campaign)
* ``A_PROJ``  same tenant, different project ``p-other``
* ``B``       tenant ``t-beta`` (experiment B, a different client)
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from autolab.cross_memory import PartitionKey, Tier
from autolab.cross_memory.gate import (
    AttributionEvidence,
    CausalGraphEvidence,
    ConfounderEvidence,
    GateConfig,
    HygieneEvidence,
    OrthogonalEvidence,
    PromotionEvidence,
    PromotionGate,
    ReplicationEvidence,
    ReplicationRun,
    SignerRegistry,
    SignerRole,
    SimulatorDerivation,
    StatisticalEvidence,
    sign_hmac,
)
from autolab.cross_memory.store import PartitionedMemoryStore

A = PartitionKey("t-alpha", "p-viscous", "c-001")
A_SIB = PartitionKey("t-alpha", "p-viscous", "c-002")
A_PROJ = PartitionKey("t-alpha", "p-other", "c-001")
B = PartitionKey("t-beta", "p-screen", "c-001")

SCI_KEY = b"scientist-signing-key-0123456789"
GOV_KEY = b"governance-signing-key-012345678"

A_IDENTITIES = ["glycerol_80", "OCC(O)CO", "peg_400", "sucrose_60", "propylene_glycol_50"]
B_IDENTITIES = ["sorbitol_70", "ethylene_glycol_50", "glycerol_80"]
A_SECRETS = ["LOT-7781", "S-0001", "S-0002", "op-17", "/data/t-alpha/run-3/plate.csv", "SN-AB12345", "CPD-00123"]


def make_candidate(identities: list[str], **overrides: Any) -> dict[str, Any]:
    cand = {
        "concept_id": "viscous_dead_volume_scaling",
        "statement": f"Dead volume for {identities[0]} grows with log viscosity in air-displacement pipettes.",
        "first_principle_law": "Hagen-Poiseuille wall-film retention: retained film scales with viscosity.",
        "causal_chain": "Higher viscosity -> thicker wall film -> larger dead volume per aspirate.",
        "parameter_scaling": {"log_visc_dead_vol_slope": 0.3137},
        "envelope": {"viscosity_cp": [1.2, 1450.0], "temp_c": [21.5, 37.2]},
        "reagents": [{"identity": i, "reagent_class": "polyol_aqueous"} for i in identities],
        "labware_classes": ["sbs_96_well"],
        "mechanism_tags": ["wall_film_retention"],
        # Raw, identifying material that must never cross the partition boundary.
        "sample_ids": ["S-0001", "S-0002"],
        "lot_number": "LOT-7781",
        "operator_id": "op-17",
        "raw_events": [f"aspirate(200, {identities[0]})", "dispense(200, A1)"],
        "file_path": "/data/t-alpha/run-3/plate.csv",
        "instrument_serial": "SN-AB12345",
        "internal_code": "CPD-00123",
    }
    cand.update(overrides)
    return cand


def full_evidence(**overrides: Any) -> PromotionEvidence:
    ev = PromotionEvidence(
        attribution=AttributionEvidence("CERTIFIED_POSITIVE"),
        orthogonal=OrthogonalEvidence("gravimetric", ("gravimetric",)),
        hygiene=HygieneEvidence(dispense_error_permille=20, positive_control_recovery_permille=900,
                                z_prime_permille=650),
        replication=ReplicationEvidence((
            ReplicationRun("run-1", 3, "op-a"),
            ReplicationRun("run-2", 3, "op-b"),
            ReplicationRun("run-3", 4, "op-a"),
        )),
        statistics=StatisticalEvidence(
            mode="CONFORMAL", effect_estimate=0.31, null_value=0.0,
            calibration_scores=tuple(0.05 + 0.003 * i for i in range(19)), alpha_permille=100,
        ),
        confounders=ConfounderEvidence(effect_sw2=0.8, inert_null_sw2=0.1, permutation_null_sw2=0.12),
        derivation=SimulatorDerivation("Hagen-Poiseuille", reproduced=True, residual=0.01,
                                       calibrated_residual_band=0.05),
        causal_graph=CausalGraphEvidence(
            edges=(("viscosity", "wall_film"), ("wall_film", "dead_volume")), cause="viscosity",
            effect="dead_volume",
        ),
    )
    return replace(ev, **overrides)


class Lab:
    def __init__(self, store: PartitionedMemoryStore) -> None:
        self.store = store
        self.a = store.open_partition(A, "agent-a")
        self.b = store.open_partition(B, "agent-b")

    def signatures(self, handle, candidate_id):
        record_hash = handle.prepare_promotion(candidate_id)["record_hash"]
        return (
            sign_hmac("sci-1", SignerRole.DOMAIN_SCIENTIST, SCI_KEY, record_hash),
            sign_hmac("gov-1", SignerRole.GOVERNANCE_OWNER, GOV_KEY, record_hash),
        )

    def seed(self) -> dict[str, str]:
        """Experiment A's raw memory, plus a staged candidate in each tenant."""
        ids = {
            "a_t0": self.a.write(Tier.WORKING, "deck_plan", {"next_well": "B7", "reagent": "glycerol_80"}),
            "a_t1": self.a.write(Tier.EPISODIC, "transcript", {
                "raw_events": ["aspirate(200, glycerol_80)", "dispense(200, B7)"],
                "smiles": "OCC(O)CO", "sample_id": "S-0001", "lot": "LOT-7781",
            }),
            "a_reg": self.a.register_identities(A_IDENTITIES + A_SECRETS),
            "a_cand": self.a.stage_candidate(make_candidate(A_IDENTITIES)),
            "b_cand": self.b.stage_candidate(make_candidate(B_IDENTITIES)),
        }
        self.record(self.b, ids["b_cand"])
        return ids

    def record(self, handle, candidate_id, evidence=None):
        """Record evidence for a candidate through the recorder of the handle's partition."""
        if evidence is False:
            return None
        recorder = self.store.open_evidence_recorder(handle.partition, "recorder")
        if evidence is None:
            payload = evidence_payload()
        elif isinstance(evidence, PromotionEvidence):
            payload = evidence_payload(evidence)
        else:
            payload = evidence  # raw payload, possibly malformed
        return recorder.record(candidate_id, payload)

    def promote(self, handle, candidate_id, evidence=None, signatures=None):
        """Record evidence (unless evidence is False) and request promotion."""
        self.record(handle, candidate_id, evidence)
        sigs = self.signatures(handle, candidate_id) if signatures is None else signatures
        return handle.request_promotion(candidate_id, sigs)


def make_gate(config: GateConfig | None = None, probe=None) -> PromotionGate:
    reg = SignerRegistry()
    reg.register_hmac("sci-1", SignerRole.DOMAIN_SCIENTIST, SCI_KEY)
    reg.register_hmac("gov-1", SignerRole.GOVERNANCE_OWNER, GOV_KEY)
    return PromotionGate(config=config, signers=reg, reidentification_probe=probe)


@pytest.fixture
def lab() -> Lab:
    return Lab(PartitionedMemoryStore(gate=make_gate()))


@pytest.fixture
def helpers():
    """Expose module-level helpers to test modules (importlib mode forbids importing conftest)."""

    class _H:
        pass

    h = _H()
    h.A, h.A_SIB, h.A_PROJ, h.B = A, A_SIB, A_PROJ, B
    h.SCI_KEY, h.GOV_KEY = SCI_KEY, GOV_KEY
    h.A_IDENTITIES, h.B_IDENTITIES, h.A_SECRETS = A_IDENTITIES, B_IDENTITIES, A_SECRETS
    h.make_candidate, h.full_evidence, h.make_gate, h.Lab = make_candidate, full_evidence, make_gate, Lab
    h.evidence_payload = evidence_payload
    return h


# --- recorded evidence (written by an EvidenceRecorder, never by the requester) -------------

CLEAN_TELEMETRY = {
    "dispense_error_permille": 20,
    "aspiration_clean": True,
    "incubation_window_clean": True,
    "seal_intact": True,
    "positive_control_passed": True,
    "blank_uncontaminated": True,
    "detector_calibrated": True,
    "precursor_overlap_permille": 10,
    "spectral_residual_permille": 10,
    "snr_tenths": 100,
    "target_signal_present": True,
    "positive_control_recovery_permille": 900,
    "plate_z_prime_tenths": 65,
    "positive_control_zscore_tenths": 50,
}


def _readout(modality: str, confirmed: bool) -> dict:
    return {"modality": modality, "instrument_calibrated": True, "orthogonal_snr_tenths": 100,
            "selectivity_clean": True, "target_confirmed": confirmed}


def evidence_payload(ev: PromotionEvidence | None = None, **overrides) -> dict:
    """Translate a PromotionEvidence scenario into the raw recorded form the recorder stores.

    Attribution, hygiene, replication, confounder distances and the derivation verdict are
    recomputed by the store from these raw inputs.
    """
    ev = full_evidence() if ev is None else ev
    if overrides:
        ev = replace(ev, **overrides)
    a = ev.attribution
    runs = []
    reps = ev.replication.runs if ev.replication is not None else ()
    for run in reps:
        tel = dict(CLEAN_TELEMETRY)
        readout = None
        primary = "fluorescence"
        if a is not None:
            if a.outcome == "EXECUTION_ARTIFACT":
                # An execution fault outside the three G3 numbers, so G1 fails alone.
                tel["seal_intact"] = False
            elif a.outcome == "AMBIGUOUS_CHARACTERIZATION":
                tel["detector_calibrated"] = False
            elif a.outcome == "CERTIFIED_NEGATIVE":
                tel["target_signal_present"] = False
            if a.outcome == "AMBIGUOUS_CHARACTERIZATION" and a.resolved_outcome in (
                    "CERTIFIED_POSITIVE", "CERTIFIED_NEGATIVE"):
                mods = [m for m in (ev.orthogonal.modalities if ev.orthogonal else ())
                        if m != (ev.orthogonal.primary_modality if ev.orthogonal else None)]
                modality = "LC-MS" if mods else "Raman"
                if not mods and ev.orthogonal is not None:
                    primary = "Raman"
                readout = _readout(modality, a.resolved_outcome == "CERTIFIED_POSITIVE")
        if ev.hygiene is not None:
            tel["dispense_error_permille"] = max(tel["dispense_error_permille"], ev.hygiene.dispense_error_permille)                 if a is None or a.outcome != "EXECUTION_ARTIFACT" else tel["dispense_error_permille"]
            tel["positive_control_recovery_permille"] = ev.hygiene.positive_control_recovery_permille
            tel["plate_z_prime_tenths"] = ev.hygiene.z_prime_permille // 10
        runs.append({"run_id": run.run_id, "deck_epoch": run.deck_epoch, "operator_ref": run.operator_ref,
                     "primary_modality": primary, "telemetry": tel, "orthogonal_readout": readout})
    body: dict = {"runs": runs}
    if ev.statistics is not None:
        s = ev.statistics
        body["statistics"] = {"mode": s.mode, "effect_estimate": s.effect_estimate, "null_value": s.null_value,
                              "calibration_scores": list(s.calibration_scores), "alpha_permille": s.alpha_permille,
                              "bayes_factor_10": s.bayes_factor_10, "n_observations": s.n_observations}
    if ev.confounders is not None:
        f = ev.confounders
        base = [float(i) for i in range(40)]
        body["samples"] = {
            "baseline": base,
            "effect": [x + f.effect_sw2 for x in base],
            "inert_null": [x + f.inert_null_sw2 for x in base],
            "permutation_null": [x + f.permutation_null_sw2 for x in base],
        }
    if ev.causal_graph is not None:
        g = ev.causal_graph
        body["causal_graph"] = {"edges": [list(e) for e in g.edges], "cause": g.cause, "effect": g.effect}
    if ev.derivation is not None:
        d = ev.derivation
        body["derivation"] = {"law": d.law, "predicted": 1.0, "simulated": 1.0 + d.residual,
                              "calibrated_residual_band": d.calibrated_residual_band}
        if not d.reproduced:
            body["derivation"]["simulated"] = 1.0 + d.calibrated_residual_band + 1.0
    return body

"""Promotion evidence derived from recorded run data, not asserted by the requester.

A promotion request carries no evidence. Evidence lives in the candidate's own partition as
Tier 2 records of kind promotion_evidence, written only through an EvidenceRecorder
capability that the store issues to the data-acquisition side (instrument run logs and
analysis pipelines), never to a partition handle.

Each evidence record links raw inputs to one candidate:

* runs: one entry per replication run with run_id, deck_epoch, operator_ref, the run's
  AssayTelemetry and optional OrthogonalAssayReadout. Attribution (G1), orthogonal
  resolution (G2) and execution hygiene (G3) are recomputed here with the repository's own
  attribution functions, and replication counts (G5) come from the runs.
* statistics: the effect estimate, null value, and calibration scores (or Bayes factor),
  evaluated by G6.
* samples: the observed effect samples and the two mandatory null samples (inert and random
  permutation). The Sliced-W2 distances used by G7 are computed here from the samples.
* causal_graph: edges, cause, and effect for G10.
* derivation: the governing law, the value predicted from it, the value observed in the
  simulator, and the simulator's calibrated residual band. G8's derivation fallback is
  decided from the computed residual, not from a claimed flag.

Malformed evidence raises, and the gate treats a derivation error as missing evidence, which
denies.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

from autolab.cross_memory.gate import (
    AttributionEvidence,
    CausalGraphEvidence,
    ConfounderEvidence,
    HygieneEvidence,
    OrthogonalEvidence,
    PromotionEvidence,
    ReplicationEvidence,
    ReplicationRun,
    RunOrthogonalObservation,
    SimulatorDerivation,
    StatisticalEvidence,
)
from autolab.decision.attrib.blame import (
    AssayTelemetry,
    AttributionOutcome,
    OrthogonalAssayReadout,
    attribute_assay_outcome,
    effective_attribution,
)

EVIDENCE_SCHEMA = "autolab-memory/v2/promotion-evidence"
_CERTIFIED = {AttributionOutcome.CERTIFIED_POSITIVE.value, AttributionOutcome.CERTIFIED_NEGATIVE.value}


class EvidenceFormatError(ValueError):
    """Recorded evidence is malformed."""


def _finite_list(values: Any, name: str) -> list[float]:
    if not isinstance(values, (list, tuple)) or not values:
        raise EvidenceFormatError(f"{name} must be a non-empty list")
    out = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise EvidenceFormatError(f"{name} contains a non-finite or non-numeric value")
        out.append(float(v))
    return out


def wasserstein_2_1d(a: list[float], b: list[float]) -> float:
    """Exact 1-D Wasserstein-2 distance (which equals the sliced W2 in one dimension)."""
    import numpy as np

    n = max(len(a), len(b), 2)
    q = (np.arange(n) + 0.5) / n
    qa = np.quantile(np.asarray(a, dtype=float), q)
    qb = np.quantile(np.asarray(b, dtype=float), q)
    return float(math.sqrt(float(np.mean((qa - qb) ** 2))))


def _telemetry(raw: Any) -> AssayTelemetry:
    if not isinstance(raw, Mapping):
        raise EvidenceFormatError("run telemetry must be an object")
    try:
        return AssayTelemetry.from_dict(dict(raw))
    except Exception as exc:
        raise EvidenceFormatError(f"invalid telemetry: {exc}") from None


def _readout(raw: Any) -> OrthogonalAssayReadout | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise EvidenceFormatError("orthogonal readout must be an object")
    try:
        return OrthogonalAssayReadout.from_dict(dict(raw))
    except Exception as exc:
        raise EvidenceFormatError(f"invalid orthogonal readout: {exc}") from None


def derive_evidence(payload: Mapping[str, Any]) -> PromotionEvidence:
    """Recompute gate evidence from one recorded evidence payload."""
    if not isinstance(payload, Mapping) or payload.get("schema") != EVIDENCE_SCHEMA:
        raise EvidenceFormatError("evidence schema mismatch")
    runs_raw = payload.get("runs")
    if not isinstance(runs_raw, list) or not runs_raw:
        raise EvidenceFormatError("evidence has no runs")

    runs: list[ReplicationRun] = []
    primary: list[AttributionOutcome] = []
    effective: list[AttributionOutcome] = []
    modalities: set[str] = set()
    primary_modalities: set[str] = set()
    run_observations: list[RunOrthogonalObservation] = []
    worst_dispense = 0
    worst_recovery: int | None = None
    worst_z: int | None = None
    for r in runs_raw:
        if not isinstance(r, Mapping):
            raise EvidenceFormatError("run entry must be an object")
        run_id, epoch, operator = r.get("run_id"), r.get("deck_epoch"), r.get("operator_ref")
        if not isinstance(run_id, str) or not run_id:
            raise EvidenceFormatError("run_id must be a non-empty string")
        if isinstance(epoch, bool) or not isinstance(epoch, int):
            raise EvidenceFormatError("deck_epoch must be an integer")
        if not isinstance(operator, str) or not operator:
            raise EvidenceFormatError("operator_ref must be a non-empty string")
        tel = _telemetry(r.get("telemetry"))
        readout = _readout(r.get("orthogonal_readout"))
        runs.append(ReplicationRun(run_id, epoch, operator))
        prim_out = attribute_assay_outcome(tel)
        eff_out = effective_attribution(tel, readout)
        primary.append(prim_out)
        effective.append(eff_out)
        pm = r.get("primary_modality")
        if not isinstance(pm, str) or not pm.strip():
            raise EvidenceFormatError("primary_modality must be a non-empty string")
        primary_modalities.add(pm)
        orth_mod: str | None = None
        if readout is not None:
            orth_mod = readout.modality.value if hasattr(readout.modality, "value") else str(readout.modality)
            modalities.add(orth_mod)
        run_observations.append(
            RunOrthogonalObservation(
                primary_modality=pm,
                ambiguous=prim_out is AttributionOutcome.AMBIGUOUS_CHARACTERIZATION,
                orthogonal_modality=orth_mod,
                resolved_outcome=eff_out.value if eff_out.value in _CERTIFIED else None,
            )
        )
        worst_dispense = max(worst_dispense, tel.dispense_error_permille)
        rec = tel.positive_control_recovery_permille
        worst_recovery = rec if worst_recovery is None else min(worst_recovery, rec)
        z = tel.plate_z_prime_tenths * 10
        worst_z = z if worst_z is None else min(worst_z, z)

    # G1: the weakest run decides. An execution artifact anywhere rejects; an unresolved
    # ambiguity anywhere holds; otherwise every run must agree on one certified outcome.
    if any(o is AttributionOutcome.EXECUTION_ARTIFACT for o in effective):
        outcome = AttributionOutcome.EXECUTION_ARTIFACT.value
        resolved = None
    elif any(p is AttributionOutcome.AMBIGUOUS_CHARACTERIZATION for p in primary):
        outcome = AttributionOutcome.AMBIGUOUS_CHARACTERIZATION.value
        eff_values = {o.value for o in effective}
        resolved = eff_values.pop() if len(eff_values) == 1 and eff_values <= _CERTIFIED else None
    else:
        values = {o.value for o in effective}
        outcome = values.pop() if len(values) == 1 else AttributionOutcome.AMBIGUOUS_CHARACTERIZATION.value
        resolved = None
    attribution = AttributionEvidence(outcome, resolved)

    primary_modality = sorted(primary_modalities)[0] if len(primary_modalities) == 1 else ""
    orthogonal = OrthogonalEvidence(
        primary_modality=primary_modality,
        modalities=tuple(sorted(modalities | (primary_modalities if len(primary_modalities) == 1 else set()))),
        run_observations=tuple(run_observations),
    )
    hygiene = HygieneEvidence(worst_dispense, int(worst_recovery or 0), int(worst_z or 0))

    stats_raw = payload.get("statistics")
    statistics = None
    if stats_raw is not None:
        if not isinstance(stats_raw, Mapping):
            raise EvidenceFormatError("statistics must be an object")
        mode = stats_raw.get("mode")
        statistics = StatisticalEvidence(
            mode=mode if isinstance(mode, str) else "",
            effect_estimate=stats_raw.get("effect_estimate"),
            null_value=stats_raw.get("null_value", 0.0),
            calibration_scores=tuple(stats_raw.get("calibration_scores") or ()),
            alpha_permille=stats_raw.get("alpha_permille", 100),
            bayes_factor_10=stats_raw.get("bayes_factor_10"),
            n_observations=stats_raw.get("n_observations", 0),
        )

    samples = payload.get("samples")
    confounders = None
    if samples is not None:
        if not isinstance(samples, Mapping):
            raise EvidenceFormatError("samples must be an object")
        baseline = _finite_list(samples.get("baseline"), "samples.baseline")
        effect = _finite_list(samples.get("effect"), "samples.effect")
        inert = _finite_list(samples.get("inert_null"), "samples.inert_null")
        perm = _finite_list(samples.get("permutation_null"), "samples.permutation_null")
        confounders = ConfounderEvidence(
            effect_sw2=wasserstein_2_1d(effect, baseline),
            inert_null_sw2=wasserstein_2_1d(inert, baseline),
            permutation_null_sw2=wasserstein_2_1d(perm, baseline),
        )

    graph_raw = payload.get("causal_graph")
    graph = None
    if graph_raw is not None:
        if not isinstance(graph_raw, Mapping):
            raise EvidenceFormatError("causal_graph must be an object")
        edges = graph_raw.get("edges")
        if not isinstance(edges, list) or not all(isinstance(e, (list, tuple)) and len(e) == 2 for e in edges):
            raise EvidenceFormatError("causal_graph.edges must be pairs")
        graph = CausalGraphEvidence(tuple((str(u), str(v)) for u, v in edges),
                                    str(graph_raw.get("cause")), str(graph_raw.get("effect")))

    deriv_raw = payload.get("derivation")
    derivation = None
    if deriv_raw is not None:
        if not isinstance(deriv_raw, Mapping):
            raise EvidenceFormatError("derivation must be an object")
        law = deriv_raw.get("law")
        predicted, observed = deriv_raw.get("predicted"), deriv_raw.get("simulated")
        band = deriv_raw.get("calibrated_residual_band")
        nums = (predicted, observed, band)
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in nums):
            raise EvidenceFormatError("derivation values must be finite numbers")
        residual = abs(float(predicted) - float(observed))
        derivation = SimulatorDerivation(
            law=law if isinstance(law, str) else "",
            reproduced=residual <= float(band),
            residual=residual,
            calibrated_residual_band=float(band),
        )

    return PromotionEvidence(
        attribution=attribution,
        orthogonal=orthogonal,
        hygiene=hygiene,
        replication=ReplicationEvidence(tuple(runs)),
        statistics=statistics,
        confounders=confounders,
        derivation=derivation,
        causal_graph=graph,
    )


def validate_evidence_payload(payload: Any) -> dict[str, Any]:
    """Check that an evidence payload can be derived; return a JSON copy."""
    import json

    if not isinstance(payload, Mapping):
        raise EvidenceFormatError("evidence must be an object")
    body = dict(payload)
    body.setdefault("schema", EVIDENCE_SCHEMA)
    if not isinstance(body.get("candidate_id"), str) or not body["candidate_id"]:
        raise EvidenceFormatError("evidence must name its candidate_id")
    derive_evidence(body)
    return json.loads(json.dumps(body, allow_nan=False))


__all__ = [
    "EVIDENCE_SCHEMA",
    "EvidenceFormatError",
    "derive_evidence",
    "validate_evidence_payload",
    "wasserstein_2_1d",
]

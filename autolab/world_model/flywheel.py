"""Offline post-training preference export, wet-lab residual calibration, and brain context.

Connects logged protocol rollouts (from interactive Studio edits or Critic loops)
to:
  1. labbench-posttrain JSONL preference pairs and verified trajectories,
  2. Empirical sim-to-real residual calibration fitted on backfilled wet-lab outcomes,
  3. Structured retrieval context for downstream planners (YLM / IntentToActionPlanner).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from typing import Any, Mapping, Sequence

import numpy as np

from autolab.world_model.ledger import RolloutLedger, RolloutRecord, compute_protocol_diff

_VERDICT_RANK: dict[str, int] = {
    "revise": 0,
    "BLOCKED": 0,
    "human_review_required": 1,
    "BLOCKED_REPAIRED": 1,
    "approve_for_wetlab": 2,
    "GO": 2,
}

_CALIBRATION_METRIC_MAP: tuple[tuple[str, str, tuple[float, float]], ...] = (
    ("assay_z_prime", "measured_z_prime", (-1.0, 1.0)),
    ("total_evap_loss_pct", "measured_evap_pct", (0.0, 100.0)),
    ("conversion_final", "measured_yield", (0.0, 1.0)),
)


def _float_metric(d: Mapping[str, Any], *keys: str, default: float = 0.0) -> float:
    for k in keys:
        if k in d and d[k] is not None:
            try:
                return float(d[k])
            except (TypeError, ValueError):
                continue
    return default


def _violation_count(rec: RolloutRecord) -> int:
    cv = rec.critic_verdict or {}
    if isinstance(cv.get("violations"), list):
        return len(cv["violations"])
    sm = rec.sim_metrics or {}
    if "violation_count" in sm:
        return int(sm["violation_count"])
    if isinstance(sm.get("violations"), list):
        return len(sm["violations"])
    return 0


def _verdict_score(rec: RolloutRecord) -> int:
    cv = rec.critic_verdict or {}
    dec = str(cv.get("gate_decision") or cv.get("verdict") or "")
    return _VERDICT_RANK.get(dec, 1 if _violation_count(rec) == 0 else 0)


def _composite_quality(rec: RolloutRecord) -> float:
    """Scalar ranking score used solely to orient (chosen, rejected) preference pairs."""
    v_cnt = _violation_count(rec)
    z_prime = _float_metric(rec.sim_metrics, "assay_z_prime", "zPrime", default=0.0)
    evap = _float_metric(rec.sim_metrics, "total_evap_loss_pct", "evapPct", default=0.0)
    unc = _float_metric(rec.world_model_metrics, "mean_conformal_radius", "wmMeanUnc", default=0.0)
    verdict_bonus = 2.0 * _verdict_score(rec)
    wetlab_bonus = 0.0
    if rec.real_outcome is not None and "passed_wetlab" in rec.real_outcome:
        wetlab_bonus = 1.5 if bool(rec.real_outcome["passed_wetlab"]) else -1.5
    return verdict_bonus + wetlab_bonus - 3.0 * v_cnt + 1.5 * z_prime - 0.05 * evap - 0.5 * unc


def _compute_sim_metrics_delta(
    base_metrics: Mapping[str, Any],
    cand_metrics: Mapping[str, Any],
) -> dict[str, float]:
    keys = (
        ("assay_z_prime", "zPrime"),
        ("total_evap_loss_pct", "evapPct"),
        ("replicate_cv_pct", "cvPct"),
        ("makespan_s", "makespan"),
    )
    out: dict[str, float] = {}
    for canonical, alt in keys:
        if canonical in base_metrics or alt in base_metrics or canonical in cand_metrics or alt in cand_metrics:
            b = _float_metric(base_metrics, canonical, alt, default=0.0)
            c = _float_metric(cand_metrics, canonical, alt, default=0.0)
            out[f"delta_{canonical}"] = round(c - b, 5)
    return out


def export_posttrain_preferences(records: Sequence[RolloutRecord]) -> list[dict[str, Any]]:
    """Export labbench-posttrain preference pairs and verified trajectories from rollout history."""
    by_id = {r.run_id: r for r in records}
    exported: list[dict[str, Any]] = []

    for rec in records:
        if rec.parent_run_id and rec.parent_run_id in by_id:
            parent = by_id[rec.parent_run_id]
            q_parent = _composite_quality(parent)
            q_child = _composite_quality(rec)
            if abs(q_child - q_parent) >= 1e-3:
                if q_child > q_parent:
                    chosen, rejected = rec, parent
                else:
                    chosen, rejected = parent, rec
                diff = compute_protocol_diff(rejected.protocol_json, chosen.protocol_json)
                exported.append(
                    {
                        "record_type": "preference_pair",
                        "protocol_id": rec.protocol_id,
                        "protocol_name": rec.protocol_name,
                        "parent_run_id": parent.run_id,
                        "child_run_id": rec.run_id,
                        "prompt": (
                            f"Optimize or repair lab protocol '{rec.protocol_name}' ({rec.protocol_id}) "
                            "to satisfy physical safety invariants, minimize evaporation loss, and maximize assay Z'."
                        ),
                        "chosen_protocol": chosen.protocol_json,
                        "rejected_protocol": rejected.protocol_json,
                        "diff": diff,
                        "sim_metrics_delta": _compute_sim_metrics_delta(rejected.sim_metrics, chosen.sim_metrics),
                        "critic_verdict": chosen.critic_verdict,
                        "chosen_run_id": chosen.run_id,
                        "rejected_run_id": rejected.run_id,
                        "quality_margin": round(abs(q_child - q_parent), 4),
                    }
                )

        # Also export clean/approved single-run trajectories for SFT / GRPO seeding
        if _violation_count(rec) == 0 and _verdict_score(rec) >= 1:
            exported.append(
                {
                    "record_type": "verified_trajectory",
                    "run_id": rec.run_id,
                    "protocol_id": rec.protocol_id,
                    "protocol_name": rec.protocol_name,
                    "source": rec.source,
                    "protocol": rec.protocol_json,
                    "sim_metrics": rec.sim_metrics,
                    "world_model_metrics": rec.world_model_metrics,
                    "critic_verdict": rec.critic_verdict,
                    "real_outcome": rec.real_outcome,
                }
            )

    return exported


def records_to_jsonl(items: Sequence[Mapping[str, Any]]) -> str:
    """Serialize a list of dictionary records to newline-delimited JSON."""
    return "\n".join(json.dumps(item, ensure_ascii=True) for item in items) + ("\n" if items else "")


@dataclass(frozen=True)
class MetricCalibrationParams:
    """Empirical affine calibration + conformal residual radius for one physical metric."""

    sim_key: str
    real_key: str
    n_pairs: int
    scale: float
    bias: float
    mae_before: float
    mae_after: float
    conformal_quantile: float
    bounds: tuple[float, float]


@dataclass(frozen=True)
class WetLabResidualCalibrator:
    """Empirical sim-to-real calibrator fitted on backfilled wet-lab assay readouts."""

    n_backfilled_runs: int
    alpha: float
    metrics: dict[str, MetricCalibrationParams]

    def calibrate_prediction(self, sim_metrics: Mapping[str, Any]) -> dict[str, Any]:
        """Apply fitted bias/scale correction and conformal intervals to simulated metrics."""
        calibrated: dict[str, Any] = {}
        for sim_key, params in self.metrics.items():
            if sim_key not in sim_metrics or sim_metrics[sim_key] is None:
                continue
            raw_val = float(sim_metrics[sim_key])
            lo_b, hi_b = params.bounds
            point = float(np.clip(params.scale * raw_val + params.bias, lo_b, hi_b))
            q = params.conformal_quantile
            calibrated[sim_key] = {
                "raw_sim": round(raw_val, 5),
                "calibrated_real_pred": round(point, 5),
                "conformal_lo": round(float(np.clip(point - q, lo_b, hi_b)), 5),
                "conformal_hi": round(float(np.clip(point + q, lo_b, hi_b)), 5),
                "n_pairs": params.n_pairs,
            }
        return calibrated

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_backfilled_runs": self.n_backfilled_runs,
            "alpha": self.alpha,
            "metrics": {k: asdict(v) for k, v in self.metrics.items()},
        }


def fit_wetlab_residual_calibrator(
    records: Sequence[RolloutRecord],
    *,
    alpha: float = 0.10,
) -> WetLabResidualCalibrator:
    """Fit per-metric empirical bias/scale + conformal residual quantiles from wet-lab outcomes."""
    backfilled = [r for r in records if r.real_outcome is not None]
    fitted: dict[str, MetricCalibrationParams] = {}

    for sim_key, real_key, bounds in _CALIBRATION_METRIC_MAP:
        xs: list[float] = []
        ys: list[float] = []
        for rec in backfilled:
            ro = rec.real_outcome or {}
            if real_key not in ro or ro[real_key] is None:
                continue
            # Allow common aliases from studio UI
            if sim_key == "assay_z_prime":
                s_val = rec.sim_metrics.get("assay_z_prime", rec.sim_metrics.get("zPrime"))
            elif sim_key == "total_evap_loss_pct":
                s_val = rec.sim_metrics.get("total_evap_loss_pct", rec.sim_metrics.get("evapPct"))
            else:
                s_val = rec.sim_metrics.get(sim_key)
            if s_val is None:
                continue
            try:
                xs.append(float(s_val))
                ys.append(float(ro[real_key]))
            except (TypeError, ValueError):
                continue

        if not xs:
            continue

        x_arr = np.asarray(xs, dtype=np.float64)
        y_arr = np.asarray(ys, dtype=np.float64)
        n = len(x_arr)
        mae_before = float(np.mean(np.abs(y_arr - x_arr)))

        if n >= 3 and float(np.var(x_arr)) > 1e-8:
            # Ridge-stabilized affine fit shrunk toward identity (scale=1)
            x_mean = float(np.mean(x_arr))
            y_mean = float(np.mean(y_arr))
            var_x = float(np.mean((x_arr - x_mean) ** 2))
            cov_xy = float(np.mean((x_arr - x_mean) * (y_arr - y_mean)))
            reg = 0.05
            scale = (cov_xy + reg) / (var_x + reg)
            scale = float(np.clip(scale, 0.25, 2.5))
            bias = float(y_mean - scale * x_mean)
        else:
            scale = 1.0
            bias = float(np.mean(y_arr - x_arr))

        preds = np.clip(scale * x_arr + bias, bounds[0], bounds[1])
        residuals = np.abs(y_arr - preds)
        mae_after = float(np.mean(residuals))
        # Finite-sample conformal quantile: ceil((n + 1)(1 - alpha)) / n
        q_level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / max(1, n)))
        q_val = float(np.quantile(residuals, q_level)) if n > 1 else float(max(residuals[0], 0.02))

        fitted[sim_key] = MetricCalibrationParams(
            sim_key=sim_key,
            real_key=real_key,
            n_pairs=n,
            scale=round(scale, 5),
            bias=round(bias, 5),
            mae_before=round(mae_before, 5),
            mae_after=round(mae_after, 5),
            conformal_quantile=round(q_val, 5),
            bounds=bounds,
        )

    return WetLabResidualCalibrator(
        n_backfilled_runs=len(backfilled),
        alpha=float(alpha),
        metrics=fitted,
    )


def build_brain_context(
    ledger: RolloutLedger,
    *,
    protocol_id: str | None = None,
    limit: int = 20,
) -> dict[str, Any]:
    """Build a concise structured context block for YLM / IntentToActionPlanner."""
    records = ledger.list_rollouts(protocol_id=protocol_id, limit=limit)
    all_records = ledger.list_rollouts(limit=max(limit, 200))

    failures: list[str] = []
    seen_fail: set[str] = set()
    approved: list[RolloutRecord] = []

    for rec in records:
        cv = rec.critic_verdict or {}
        for v in cv.get("violations") or []:
            msg = v.get("message", str(v)) if isinstance(v, Mapping) else str(v)
            if msg not in seen_fail:
                seen_fail.add(msg)
                failures.append(msg)
        if _violation_count(rec) == 0 and _verdict_score(rec) >= 1:
            approved.append(rec)

    approved.sort(key=_composite_quality, reverse=True)
    top_sets = [
        {
            "run_id": r.run_id,
            "protocol_id": r.protocol_id,
            "protocol_name": r.protocol_name,
            "timestamp": r.timestamp,
            "sim_metrics": {
                "assay_z_prime": _float_metric(r.sim_metrics, "assay_z_prime", "zPrime", default=0.0),
                "total_evap_loss_pct": _float_metric(r.sim_metrics, "total_evap_loss_pct", "evapPct", default=0.0),
                "replicate_cv_pct": _float_metric(r.sim_metrics, "replicate_cv_pct", "cvPct", default=0.0),
            },
            "diff_summary": r.diff_from_parent.get("summary", ""),
            "real_outcome": r.real_outcome,
        }
        for r in approved[:5]
    ]

    calibrator = fit_wetlab_residual_calibrator(all_records)
    cal_dict = calibrator.to_dict()

    lines = [
        f"Inspected {len(records)} recent rollouts ({len(approved)} verified clean, {calibrator.n_backfilled_runs} with wet-lab outcomes).",
    ]
    if failures:
        lines.append("Recent failures to avoid: " + "; ".join(failures[:5]))
    if top_sets:
        best = top_sets[0]
        lines.append(
            f"Top verified run: {best['run_id']} ({best['protocol_id']}) "
            f"Z'={best['sim_metrics']['assay_z_prime']:.3f}, evap={best['sim_metrics']['total_evap_loss_pct']:.2f}%."
        )
    if cal_dict["metrics"]:
        cal_parts = [
            f"{k}: bias={m['bias']:+.4f}, scale={m['scale']:.3f} (n={m['n_pairs']})"
            for k, m in cal_dict["metrics"].items()
        ]
        lines.append("Empirical wet-lab residuals: " + "; ".join(cal_parts))

    return {
        "protocol_id": protocol_id,
        "total_runs_inspected": len(records),
        "recent_failures_to_avoid": failures[:10],
        "top_verified_parameter_sets": top_sets,
        "wetlab_calibration": cal_dict,
        "summary_text": " ".join(lines),
    }

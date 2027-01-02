"""Phase-timing and concurrency analysis for LabAtlas trial evidence and telemetry.

Parses published Harbor/LabAtlas ``scoring_evidence.json`` files (specifically
``trial.simulator_usage`` and ``artifacts.trajectory``) alongside ``per_trial_results.jsonl``
and ``profile_summary.json`` from runs such as ``results/labatlas_a6000_a2/``. Runs on CPU
without Docker or a GPU.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import statistics
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class TrialPhaseBreakdown:
    """Measured wall-time split for one LabAtlas trial."""

    task: str
    task_dir: str
    reward: float | None
    wall_s: float | None
    sim_elapsed_s: float
    render_s: float
    measured_render_s: float
    sim_non_render_s: float
    setup_teardown_overhead_s: float | None
    physics_steps: int
    action_rows: int
    images: int
    nominal_physics_hz: float | None
    effective_physics_hz: float | None
    zero_step_anomaly: bool
    slot: int | None = None


def analyze_trial_evidence(
    evidence: Mapping[str, Any],
    *,
    task: str = "",
    task_dir: str = "",
    wall_s: float | None = None,
    reward: float | None = None,
    slot: int | None = None,
) -> TrialPhaseBreakdown:
    """Break one ``scoring_evidence.json`` document into setup/overhead, simulation, and render phases."""
    trial = evidence.get("trial") if isinstance(evidence.get("trial"), Mapping) else {}
    usage = trial.get("simulator_usage") if isinstance(trial.get("simulator_usage"), Mapping) else {}
    artifacts = evidence.get("artifacts") if isinstance(evidence.get("artifacts"), Mapping) else {}
    traj = artifacts.get("trajectory") if isinstance(artifacts.get("trajectory"), Mapping) else {}

    sim_elapsed_s = max(0.0, float(usage.get("elapsed_s", 0.0) or 0.0))
    render_s = max(0.0, float(usage.get("render_seconds", 0.0) or 0.0))
    measured_render_s = max(0.0, float(usage.get("measured_render_seconds", render_s) or 0.0))
    # Guard against render_s slightly exceeding elapsed_s due to clock rounding.
    sim_non_render_s = max(0.0, sim_elapsed_s - render_s)

    resolved_wall = float(wall_s) if wall_s is not None else None
    overhead_s: float | None = None
    if resolved_wall is not None:
        overhead_s = max(0.0, resolved_wall - sim_elapsed_s)

    physics_steps = int(usage.get("physics_steps", 0) or 0)
    action_rows = int(usage.get("action_rows", 0) or 0)
    images = int(usage.get("images", 0) or 0)

    raw_hz = traj.get("physics_hz")
    nominal_hz = float(raw_hz) if isinstance(raw_hz, (int, float)) and not isinstance(raw_hz, bool) and raw_hz > 0 else None
    effective_hz = (physics_steps / sim_non_render_s) if (physics_steps > 0 and sim_non_render_s > 0.0) else None

    resolved_reward = reward
    if resolved_reward is None:
        raw_reward = evidence.get("reward")
        if isinstance(raw_reward, (int, float)) and not isinstance(raw_reward, bool):
            resolved_reward = float(raw_reward)

    zero_step_anomaly = physics_steps == 0 and (resolved_reward is None or resolved_reward < 1.0)

    return TrialPhaseBreakdown(
        task=task or str(trial.get("task_id", "")),
        task_dir=task_dir or str(trial.get("trial_name", "")),
        reward=resolved_reward,
        wall_s=round(resolved_wall, 3) if resolved_wall is not None else None,
        sim_elapsed_s=round(sim_elapsed_s, 3),
        render_s=round(render_s, 3),
        measured_render_s=round(measured_render_s, 3),
        sim_non_render_s=round(sim_non_render_s, 3),
        setup_teardown_overhead_s=round(overhead_s, 3) if overhead_s is not None else None,
        physics_steps=physics_steps,
        action_rows=action_rows,
        images=images,
        nominal_physics_hz=nominal_hz,
        effective_physics_hz=round(effective_hz, 2) if effective_hz is not None else None,
        zero_step_anomaly=zero_step_anomaly,
        slot=slot,
    )


def summarize_phase_breakdowns(
    trials: Sequence[TrialPhaseBreakdown],
    *,
    profile_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate per-trial phase breakdowns, concurrency speedup, and sub-1.0 / zero-step anomalies."""
    n = len(trials)
    wall_vals = [t.wall_s for t in trials if t.wall_s is not None]
    overhead_vals = [t.setup_teardown_overhead_s for t in trials if t.setup_teardown_overhead_s is not None]

    summed_wall_s = sum(wall_vals)
    summed_sim_s = sum(t.sim_elapsed_s for t in trials)
    summed_render_s = sum(t.render_s for t in trials)
    summed_non_render_s = sum(t.sim_non_render_s for t in trials)
    summed_overhead_s = sum(overhead_vals)
    total_physics_steps = sum(t.physics_steps for t in trials)
    total_images = sum(t.images for t in trials)

    def _share(part: float, whole: float) -> float | None:
        return round(part / whole, 4) if whole > 0.0 else None

    sub_one = [t for t in trials if t.reward is not None and t.reward < 1.0]
    zero_step = [t for t in trials if t.zero_step_anomaly]
    render_tasks = [t.task for t in trials if t.render_s > 0.0]

    concurrency_info: dict[str, Any] = {}
    if profile_summary:
        conc = profile_summary.get("concurrency")
        elapsed_h = profile_summary.get("elapsed_h")
        elapsed_s = float(elapsed_h) * 3600.0 if isinstance(elapsed_h, (int, float)) and elapsed_h > 0 else None
        speedup = (summed_wall_s / elapsed_s) if (elapsed_s and summed_wall_s > 0.0) else None
        concurrency_info = {
            "concurrency": conc,
            "elapsed_h": elapsed_h,
            "summed_wall_h": round(summed_wall_s / 3600.0, 2) if summed_wall_s > 0.0 else None,
            "wall_speedup_vs_sequential": round(speedup, 2) if speedup is not None else None,
            "gpu_util_mean_pct": profile_summary.get("gpu_util_mean_pct"),
            "gpu_mem_peak_mib": profile_summary.get("gpu_mem_peak_mib"),
            "host_mem_available_min_mib": profile_summary.get("host_mem_available_min_mib"),
            "load1_max": profile_summary.get("load1_max"),
        }

    return {
        "tasks_analyzed": n,
        "tasks_with_wall_time": len(wall_vals),
        "totals": {
            "wall_s": round(summed_wall_s, 1),
            "sim_elapsed_s": round(summed_sim_s, 1),
            "sim_non_render_s": round(summed_non_render_s, 1),
            "render_s": round(summed_render_s, 1),
            "setup_teardown_overhead_s": round(summed_overhead_s, 1),
            "physics_steps": total_physics_steps,
            "images": total_images,
        },
        "wall_shares": {
            "setup_teardown_overhead_frac": _share(summed_overhead_s, summed_wall_s),
            "sim_non_render_frac": _share(summed_non_render_s, summed_wall_s),
            "render_frac": _share(summed_render_s, summed_wall_s),
        },
        "effective_physics_hz_aggregate": (
            round(total_physics_steps / summed_non_render_s, 2) if summed_non_render_s > 0.0 else None
        ),
        "overhead_s_stats": (
            {
                "min": round(min(overhead_vals), 1),
                "median": round(statistics.median(overhead_vals), 1),
                "max": round(max(overhead_vals), 1),
            }
            if overhead_vals
            else None
        ),
        "tasks_with_render_time": render_tasks,
        "sub_1_0_tasks": [
            {
                "task": t.task,
                "task_dir": t.task_dir,
                "reward": t.reward,
                "wall_s": t.wall_s,
                "sim_elapsed_s": t.sim_elapsed_s,
                "physics_steps": t.physics_steps,
                "zero_step_anomaly": t.zero_step_anomaly,
            }
            for t in sorted(sub_one, key=lambda x: (x.reward if x.reward is not None else -1.0, x.task))
        ],
        "zero_step_anomaly_tasks": [t.task for t in zero_step],
        "concurrency_profile": concurrency_info or None,
        "trials": [asdict(t) for t in trials],
    }


def analyze_results_dir(results_dir: Path) -> dict[str, Any]:
    """Load and analyze a LabAtlas results directory (e.g. ``results/labatlas_a6000_a2``)."""
    base = Path(results_dir)
    if not base.is_dir():
        raise FileNotFoundError(f"Results directory does not exist: {base}")

    profile_summary: dict[str, Any] | None = None
    for candidate in (base / "profile_summary.json", base / "summary.json"):
        if candidate.is_file():
            profile_summary = json.loads(candidate.read_text(encoding="utf-8"))
            break

    trial_meta: dict[str, dict[str, Any]] = {}
    jsonl_path = base / "per_trial_results.jsonl"
    if jsonl_path.is_file():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            tid = str(row.get("task", "")).strip()
            if tid:
                trial_meta[tid] = row

    evidence_dir = base / "evidence"
    evidence_files: list[tuple[str, Path]] = []
    if evidence_dir.is_dir():
        for ev_path in sorted(evidence_dir.glob("*/scoring_evidence.json")):
            evidence_files.append((ev_path.parent.name, ev_path))
    else:
        for ev_path in sorted(base.rglob("scoring_evidence.json")):
            evidence_files.append((ev_path.parent.name, ev_path))

    if not evidence_files:
        raise FileNotFoundError(f"No scoring_evidence.json files found under {base}")

    breakdowns: list[TrialPhaseBreakdown] = []
    for tid, ev_path in evidence_files:
        doc = json.loads(ev_path.read_text(encoding="utf-8"))
        meta = trial_meta.get(tid, {})
        breakdowns.append(
            analyze_trial_evidence(
                doc,
                task=tid,
                task_dir=str(meta.get("task_dir", "")),
                wall_s=meta.get("wall_s"),
                reward=meta.get("reward"),
                slot=meta.get("slot"),
            )
        )

    return summarize_phase_breakdowns(breakdowns, profile_summary=profile_summary)


def format_profile_summary(report: Mapping[str, Any]) -> str:
    """Render a compact human-readable timing breakdown table."""
    totals = report["totals"]
    shares = report["wall_shares"]
    lines = [
        f"LabAtlas timing breakdown ({report['tasks_analyzed']} task(s)):",
        f"  summed wall time:            {totals['wall_s']:.1f} s ({totals['wall_s'] / 3600.0:.2f} h)",
        f"  setup/teardown/verifier:     {totals['setup_teardown_overhead_s']:.1f} s "
        f"({100.0 * (shares['setup_teardown_overhead_frac'] or 0.0):.1f}%)",
        f"  sim non-render stepping:     {totals['sim_non_render_s']:.1f} s "
        f"({100.0 * (shares['sim_non_render_frac'] or 0.0):.1f}%)",
        f"  explicit rendering:          {totals['render_s']:.1f} s "
        f"({100.0 * (shares['render_frac'] or 0.0):.1f}%), images={totals['images']}, "
        f"tasks_with_render={len(report['tasks_with_render_time'])}",
        f"  physics steps:               {totals['physics_steps']} "
        f"(effective {report['effective_physics_hz_aggregate']} steps/s)",
    ]
    conc = report.get("concurrency_profile")
    if conc:
        lines.append(
            f"  concurrency={conc.get('concurrency')}: elapsed={conc.get('elapsed_h')} h, "
            f"speedup={conc.get('wall_speedup_vs_sequential')}x, "
            f"gpu_util_mean={conc.get('gpu_util_mean_pct')}%, "
            f"gpu_mem_peak={conc.get('gpu_mem_peak_mib')} MiB, load1_max={conc.get('load1_max')}"
        )
    if report["zero_step_anomaly_tasks"]:
        lines.append("  zero-step anomaly tasks:     " + ", ".join(report["zero_step_anomaly_tasks"]))
    if report["sub_1_0_tasks"]:
        lines.append(
            "  sub-1.0 tasks (rerun at concurrency=1): "
            + ", ".join(f"{t['task']}({t['reward']:.2f})" for t in report["sub_1_0_tasks"])
        )
    return "\n".join(lines)

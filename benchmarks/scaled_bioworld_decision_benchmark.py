"""CLI runner for the 339-protocol Scaled BioWorld Counterfactual Decision benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from autolab.world_model.scaled_bio_decision import (  # noqa: E402
    ScaledBioDecisionSpec,
    run_scaled_bio_decision_benchmark,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run 339-protocol scaled BioWorld decision benchmark.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "results" / "scaled_bioworld_decision_benchmark.json",
    )
    args = parser.parse_args(argv)

    spec = ScaledBioDecisionSpec()
    report = run_scaled_bio_decision_benchmark(seeds=tuple(args.seeds), spec=spec)
    report["runtime"] = {
        "python": platform.python_version(),
        "platform": platform.system(),
        "backend": "numpy_exact_gradients",
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    print(f"Wrote {args.out}")
    print(f"Transitions: {report['manifest']['n_transitions']} ({report['manifest']['n_protocols']} protocols)")
    print("Aggregated WM metrics:", json.dumps(report["aggregated_wm_metrics"], indent=2))
    print("Arm summary (top1_feasible_repair_rate | catastrophic_unsafe | regret):")
    for arm, vals in report["aggregated_arms"].items():
        print(
            f"  {arm:30s} "
            f"feas={vals['top1_feasible_repair_rate']['mean']:.4f}+/-{vals['top1_feasible_repair_rate']['std']:.4f}  "
            f"unsafe={vals['catastrophic_unsafe_exec_rate']['mean']:.4f}  "
            f"regret={vals['decision_regret_mean']['mean']:.4f}  "
            f"ndcg3={vals['ndcg_at_3']['mean']:.4f}"
        )
    print("Active repair campaign:", json.dumps(report["aggregated_active_repair_campaign"]))
    print("Noisy OOD stress:", json.dumps(report["aggregated_noisy_ood_stress"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

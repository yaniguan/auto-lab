"""Single dispatch point for every scheduling solver."""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

from autolab.schedule.fast_rollout import solve_batched_rollout
from autolab.schedule.greedy import solve_greedy, solve_greedy_repair
from autolab.schedule.lns import solve_lns
from autolab.schedule.models import Instance, Schedule

SOLVER_CHOICES: tuple[str, ...] = ("greedy", "greedy_repair", "batched_rollout", "lns", "cpsat")


def solve_instance(
    instance: Instance,
    solver: str,
    time_limit: float = 5.0,
    *,
    num_workers: int = 4,
    seed: int | None = None,
    tie_break_flow: bool = False,
    hard_deadlines: bool = True,
) -> Schedule:
    """Dispatch an instance to the selected solver."""
    if solver == "greedy":
        return solve_greedy(instance)
    if solver == "greedy_repair":
        return solve_greedy_repair(instance)
    if solver == "batched_rollout":
        return solve_batched_rollout(instance, seed=0 if seed is None else seed)
    if solver == "lns":
        return solve_lns(instance, time_limit=time_limit, seed=0 if seed is None else seed)
    if solver == "cpsat":
        try:
            from autolab.schedule.cpsat import solve_cpsat
        except ImportError as exc:
            raise ImportError("Install ortools>=9.8 to use the 'cpsat' solver.") from exc
        return solve_cpsat(
            instance,
            time_limit=time_limit,
            num_workers=num_workers,
            seed=seed,
            tie_break_flow=tie_break_flow,
            hard_deadlines=hard_deadlines,
        )
    raise ValueError(f"Unknown solver '{solver}'. Expected one of {SOLVER_CHOICES}.")


def _natural_sort_key(text: str) -> tuple[tuple[int, int | str], ...]:
    return tuple(
        (0, int(c)) if c.isdigit() else (1, c.lower()) for c in re.split(r"(\d+)", text) if c
    )


def _preset_rank(stem: str) -> int:
    order = ("small", "medium", "large", "hard")
    if stem.startswith("planted_"):
        key = stem.split("_")[1] if "_" in stem else ""
        return 4 + order.index(key) if key in order else 8
    head = stem.split("_")[0]
    return order.index(head) if head in order else 99


def _is_instance_json(path: Path) -> bool:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        warnings.warn(f"Skipping unreadable JSON file '{path}': {exc}", UserWarning, stacklevel=3)
        return False
    if isinstance(raw, dict) and "capacities" in raw and "jobs" in raw:
        return True
    warnings.warn(
        f"Skipping non-instance JSON file '{path}' (missing 'capacities'/'jobs').",
        UserWarning,
        stacklevel=3,
    )
    return False


def collect_instance_paths(target: str | Path) -> list[Path]:
    """Collect JSON instance file paths from a file or directory (non-recursive)."""
    path = Path(target)
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"Instance path not found: {target}")
    found = [p for p in path.glob("*.json") if p.is_file() and _is_instance_json(p)]
    return sorted(found, key=lambda p: (_preset_rank(p.stem), _natural_sort_key(p.name)))

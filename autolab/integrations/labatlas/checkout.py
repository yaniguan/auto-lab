"""Locate an external LabAtlas checkout, verify its pin, and load its 45 task definitions.

Auto-Lab never vendors LabAtlas. Point ``LABATLAS_ROOT`` (or ``--labatlas-root``) at a clone of
the pinned release; this module only reads ``simbench/config/atlas_tasks.json``,
``tasks/<task>/instruction.md`` and ``tasks/<task>/environment/sim/benchmark.json``.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import subprocess
from typing import Mapping

from autolab.integrations.labatlas.pin import (
    ENV_ROOT,
    EXPECTED_CRITERIA,
    EXPECTED_TASKS,
    LABATLAS_COMMIT,
    LABATLAS_TAG,
)

TASK_CONFIG = Path("simbench") / "config" / "atlas_tasks.json"


class LabAtlasCheckoutError(RuntimeError):
    """Raised when a LabAtlas checkout is missing, unpinned or malformed."""


@dataclass(frozen=True)
class Criterion:
    id: str
    description: str


@dataclass(frozen=True)
class LabAtlasTask:
    key: str  # task directory name, e.g. "003_lever_balance"
    id: str  # three-digit id, e.g. "003"
    name: str
    discipline: str
    instruction: str
    criteria: tuple[Criterion, ...]

    @property
    def criterion_ids(self) -> tuple[str, ...]:
        return tuple(c.id for c in self.criteria)


def locate_checkout(root: str | Path | None = None) -> Path:
    """Return the checkout root from ``root`` or ``$LABATLAS_ROOT``; raise if absent or malformed."""
    raw = root if root is not None else os.environ.get(ENV_ROOT, "").strip()
    if not raw:
        raise LabAtlasCheckoutError(
            f"No LabAtlas checkout given. Set {ENV_ROOT} or pass --labatlas-root "
            f"(clone the {LABATLAS_TAG} release at commit {LABATLAS_COMMIT})."
        )
    path = Path(raw).expanduser().resolve()
    if not (path / TASK_CONFIG).is_file() or not (path / "tasks").is_dir():
        raise LabAtlasCheckoutError(f"{path} is not a LabAtlas checkout (missing {TASK_CONFIG} or tasks/).")
    return path


def find_checkout(root: str | Path | None = None) -> Path | None:
    """Like `locate_checkout` but return None instead of raising."""
    try:
        return locate_checkout(root)
    except LabAtlasCheckoutError:
        return None


def checkout_commit(root: Path) -> str | None:
    """Return the HEAD commit of ``root`` via git, falling back to reading ``.git`` directly."""
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10
        )
        if out.returncode == 0 and re.fullmatch(r"[0-9a-f]{40}", out.stdout.strip()):
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    head = root / ".git" / "HEAD"
    if not head.is_file():
        return None
    ref = head.read_text(encoding="utf-8").strip()
    if re.fullmatch(r"[0-9a-f]{40}", ref):
        return ref
    if ref.startswith("ref: "):
        ref_path = root / ".git" / ref[5:]
        if ref_path.is_file():
            return ref_path.read_text(encoding="utf-8").strip()
        packed = root / ".git" / "packed-refs"
        if packed.is_file():
            for line in packed.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[1] == ref[5:]:
                    return parts[0]
    return None


def verify_pin(root: Path, *, allow_unpinned: bool = False) -> dict[str, object]:
    """Check that ``root`` is at the pinned commit. Raise unless ``allow_unpinned``."""
    commit = checkout_commit(root)
    pinned = commit == LABATLAS_COMMIT
    if not pinned and not allow_unpinned:
        raise LabAtlasCheckoutError(
            f"LabAtlas checkout {root} is at {commit or 'an unknown commit'}, expected {LABATLAS_COMMIT} "
            f"({LABATLAS_TAG}). Check out the pin or pass --allow-unpinned."
        )
    return {"root": str(root), "commit": commit, "expected_commit": LABATLAS_COMMIT, "pinned": pinned}


def _load_json(path: Path) -> Mapping[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise LabAtlasCheckoutError(f"{path} is not a JSON object.")
    return value


def load_tasks(root: Path, *, validate_counts: bool = True) -> list[LabAtlasTask]:
    """Load every task in ``atlas_tasks.json`` order with its instruction and ordered criteria."""
    config = _load_json(root / TASK_CONFIG)
    tasks: list[LabAtlasTask] = []
    for key, meta in config.items():
        if not isinstance(meta, dict):
            raise LabAtlasCheckoutError(f"Malformed task entry {key!r}.")
        task_dir = root / "tasks" / key
        bench = _load_json(task_dir / "environment" / "sim" / "benchmark.json")
        scoring = bench.get("scoring")
        raw = scoring.get("criteria") if isinstance(scoring, dict) else None
        if not isinstance(raw, list) or not raw:
            raise LabAtlasCheckoutError(f"{key}: benchmark.json has no scoring.criteria.")
        criteria = tuple(Criterion(str(c["id"]), str(c["description"])) for c in raw)
        if len({c.id for c in criteria}) != len(criteria):
            raise LabAtlasCheckoutError(f"{key}: duplicate criterion ids.")
        expected = meta.get("test_points")
        if expected is not None and int(expected) != len(criteria):
            raise LabAtlasCheckoutError(f"{key}: {len(criteria)} criteria but test_points={expected}.")
        tasks.append(
            LabAtlasTask(
                key=key,
                id=str(meta["id"]),
                name=str(meta["name"]),
                discipline=str(meta["discipline"]),
                instruction=(task_dir / "instruction.md").read_text(encoding="utf-8"),
                criteria=criteria,
            )
        )
    if validate_counts:
        n_criteria = sum(len(t.criteria) for t in tasks)
        if len(tasks) != EXPECTED_TASKS or n_criteria != EXPECTED_CRITERIA:
            raise LabAtlasCheckoutError(
                f"Expected {EXPECTED_TASKS} tasks and {EXPECTED_CRITERIA} criteria, "
                f"found {len(tasks)} and {n_criteria}."
            )
    return tasks


def resolve_task(tasks: list[LabAtlasTask], selector: str) -> LabAtlasTask:
    """Match a task by three-digit id (``3`` or ``003``), directory name, or display name."""
    sel = selector.strip()
    if sel.isdigit():
        sel = sel.zfill(3)
    for task in tasks:
        if sel in (task.id, task.key) or sel.lower() == task.name.lower():
            return task
    raise LabAtlasCheckoutError(f"No LabAtlas task matches {selector!r}.")

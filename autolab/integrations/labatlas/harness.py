"""Launch LabAtlas trials through the external ``labatlas`` CLI and collect the published evidence.

Running a trial needs a Linux x86-64 host with an NVIDIA RTX GPU that has RT cores (Isaac Sim
6.2 requirement), Docker with Compose v2, the NVIDIA Container Toolkit with CDI, the built
``labatlas-isaac:6.2.0`` and ``labatlas-agent`` images, the pinned Harbor 0.23.0 environment
inside the checkout, and staged scenes (and expert trajectories for Oracle replay).

`check_prerequisites` reports each of these without starting anything, `build_run_command`
returns the exact command, and `run_trial(..., dry_run=True)` combines both and never needs
Docker. `collect_evidence` and `score_evidence_file` work on CPU from an existing output tree.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import time
from typing import Any, Callable, Sequence

from autolab.integrations.labatlas.pin import AGENT_IMAGE_PREFIX, HARBOR_VERSION, ISAAC_IMAGE

Runner = Callable[[Sequence[str]], tuple[int, str]]
Which = Callable[[str], "str | None"]

HARBOR_VENV = Path(".tools") / f"harbor-{HARBOR_VERSION}" / "venv" / "bin"
PASSTHROUGH_ENV = (
    "LABATLAS_GPU_DEVICE",
    "LABATLAS_ACCEPT_ISAAC_EULA",
    "LABATLAS_AUTH",
    "LABATLAS_MODEL_GATEWAY",
    "LABATLAS_AUTH_JSON",
)
# Name patterns for NVIDIA GPUs with RT cores. A name that does not match is reported as a
# warning, not a failure, because this list cannot be exhaustive.
RT_CORE_GPU_RE = re.compile(r"RTX|\bL4\b|\bL40S?\b|\bA40\b|\bA10G?\b|\bA16\b|\bT4\b", re.IGNORECASE)


@dataclass(frozen=True)
class Check:
    name: str
    status: str  # ok | fail | warn | skip
    detail: str
    required: bool = True


def _default_runner(cmd: Sequence[str]) -> tuple[int, str]:
    try:
        out = subprocess.run(list(cmd), capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        return 127, str(exc)
    return out.returncode, (out.stdout + out.stderr).strip()


def labatlas_cli(root: Path, which: Which = shutil.which) -> str | None:
    """Return the ``labatlas`` entry point from the checkout's Harbor venv, else from PATH."""
    local = root / HARBOR_VENV / "labatlas"
    if local.is_file() and os.access(local, os.X_OK):
        return str(local)
    return which("labatlas")


def check_prerequisites(
    root: Path | None,
    *,
    task_key: str | None = None,
    agent: str = "oracle",
    runner: Runner = _default_runner,
    which: Which = shutil.which,
    env: dict[str, str] | None = None,
    machine: str | None = None,
    system: str | None = None,
) -> list[Check]:
    """Check every requirement for a GPU trial without starting containers or models."""
    env = dict(os.environ if env is None else env)
    checks: list[Check] = []
    sysname = system or platform.system()
    arch = machine or platform.machine()
    checks.append(
        Check("host", "ok" if (sysname == "Linux" and arch in ("x86_64", "AMD64")) else "fail",
              f"{sysname} {arch}; LabAtlas requires Linux x86-64")
    )

    if root is None:
        checks.append(Check("labatlas_checkout", "fail", "no checkout; set LABATLAS_ROOT"))
    else:
        checks.append(Check("labatlas_checkout", "ok", str(root)))
        cli = labatlas_cli(root, which)
        checks.append(Check("labatlas_cli", "ok" if cli else "fail",
                            cli or f"not found in {root / HARBOR_VENV} or on PATH (pip install -e . in the Harbor venv)"))
        harbor = root / HARBOR_VENV / "harbor"
        checks.append(Check("harbor", "ok" if harbor.is_file() else "fail",
                            str(harbor) if harbor.is_file() else f"Harbor {HARBOR_VERSION} venv missing at {harbor}"))
        if task_key:
            scene = root / "tasks" / task_key / "environment" / "sim" / "scene"
            checks.append(Check("staged_scene", "ok" if scene.exists() else "fail",
                                str(scene) if scene.exists() else f"{scene} missing; run scripts/prepare_assets.py"))
            if agent == "oracle":
                sol = root / "tasks" / task_key / "solution" / "actions.npz"
                checks.append(Check("staged_solution", "ok" if sol.exists() else "fail",
                                    str(sol) if sol.exists() else f"{sol} missing; run scripts/prepare_assets.py"))

    docker = which("docker")
    if not docker:
        checks.append(Check("docker", "fail", "docker not on PATH"))
        for name in ("docker_compose", "isaac_image", "agent_image"):
            checks.append(Check(name, "skip", "docker unavailable"))
    else:
        rc, out = runner([docker, "info", "--format", "{{.ServerVersion}}"])
        checks.append(Check("docker", "ok" if rc == 0 else "fail", out.splitlines()[0] if out else f"exit {rc}"))
        rc, out = runner([docker, "compose", "version"])
        checks.append(Check("docker_compose", "ok" if rc == 0 else "fail", out.splitlines()[0] if out else f"exit {rc}"))
        rc, out = runner([docker, "image", "inspect", "--format", "{{.Id}}", ISAAC_IMAGE])
        checks.append(Check("isaac_image", "ok" if rc == 0 else "fail",
                            ISAAC_IMAGE if rc == 0 else f"{ISAAC_IMAGE} not built (docker/build.sh)"))
        rc, out = runner([docker, "images", "--format", "{{.Repository}}:{{.Tag}}"])
        agents = [ln for ln in out.splitlines() if ln.startswith(AGENT_IMAGE_PREFIX)] if rc == 0 else []
        checks.append(Check("agent_image", "ok" if agents else "fail",
                            ", ".join(agents) if agents else f"no {AGENT_IMAGE_PREFIX}* image (docker/build.sh)",
                            required=agent != "oracle"))

    smi = which("nvidia-smi")
    if not smi:
        checks.append(Check("nvidia_gpu", "fail", "nvidia-smi not on PATH; an NVIDIA RTX GPU with RT cores is required"))
    else:
        rc, out = runner([smi, "--query-gpu=name", "--format=csv,noheader"])
        names = [ln.strip() for ln in out.splitlines() if ln.strip()] if rc == 0 else []
        if not names:
            checks.append(Check("nvidia_gpu", "fail", out or "no GPU reported"))
        elif any(RT_CORE_GPU_RE.search(n) for n in names):
            checks.append(Check("nvidia_gpu", "ok", "; ".join(names)))
        else:
            checks.append(Check("nvidia_gpu", "warn", f"{'; '.join(names)}: RT cores not confirmed (Isaac Sim needs RTX)"))

    ctk = which("nvidia-ctk")
    if not ctk:
        checks.append(Check("nvidia_cdi", "fail", "nvidia-ctk not on PATH (NVIDIA Container Toolkit with CDI)"))
    else:
        rc, out = runner([ctk, "cdi", "list"])
        devices = [ln.strip() for ln in out.splitlines() if ln.strip().startswith("nvidia.com/gpu=")] if rc == 0 else []
        checks.append(Check("nvidia_cdi", "ok" if devices else "fail",
                            ", ".join(devices) if devices else "no CDI GPU devices (nvidia-ctk cdi generate)"))

    gpu_dev = env.get("LABATLAS_GPU_DEVICE", "")
    checks.append(Check("LABATLAS_GPU_DEVICE", "ok" if gpu_dev else "fail", gpu_dev or "unset (e.g. nvidia.com/gpu=0)"))
    eula = env.get("LABATLAS_ACCEPT_ISAAC_EULA", "")
    checks.append(Check("LABATLAS_ACCEPT_ISAAC_EULA", "ok" if eula == "Y" else "fail",
                        "Y" if eula == "Y" else "must be Y after reviewing the Isaac Sim container terms"))
    if agent not in ("oracle",):
        auth = env.get("LABATLAS_AUTH_JSON", "")
        checks.append(Check("model_credentials", "ok" if auth else "warn",
                            auth or "LABATLAS_AUTH_JSON unset; required for the Codex agent", required=False))
    return checks


def ready(checks: Sequence[Check]) -> bool:
    return all(c.status in ("ok", "warn") for c in checks if c.required)


def build_run_command(
    task_id: str,
    *,
    cli: str = "labatlas",
    agent: str = "oracle",
    model: str | None = None,
    reasoning_effort: str | None = None,
    task_key: str | None = None,
) -> list[str]:
    """Return the ``labatlas run`` command for an Oracle replay, Codex, or another Harbor agent."""
    if agent == "oracle":
        return [cli, "run", "-t", task_id, "-a", "oracle"]
    if not model:
        raise ValueError(f"--model is required for agent {agent!r}.")
    if agent == "codex":
        if not reasoning_effort:
            raise ValueError("--reasoning-effort is required for the Codex agent.")
        return [cli, "run", "-t", task_id, "-m", model, "-r", reasoning_effort]
    if not task_key:
        raise ValueError("Harbor agents other than codex need the task directory name.")
    return [cli, "run", "-p", f"tasks/{task_key}", "-e", "docker", "-a", agent, "-m", model]


@dataclass(frozen=True)
class EvidenceLocation:
    """Where a trial's scoring evidence was found, and the official reward if one is stored."""

    path: Path
    source: str  # "published", "published_subdir" or "harbor_verifier"
    reward: float | None


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _as_reward(value: Any) -> float | None:
    if isinstance(value, dict):
        value = value.get("reward")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _mtime_desc_key(path: Path) -> tuple[float, str]:
    return (-path.stat().st_mtime, str(path))


def locate_trial_evidence(run_dir: Path) -> EvidenceLocation | None:
    """Find the scoring evidence of one LabAtlas run directory (``.../<task>/<agent>/<timestamp>``).

    LabAtlas writes the published evidence directly as ``published/scoring_evidence.json``.
    A ``published/<trial>/scoring_evidence.json`` layout is also accepted. If neither exists,
    fall back to the Harbor verifier copy ``harbor/<trial>/verifier/scoring_evidence.json``,
    whose reward is stored next to it in ``verifier/reward.json``. When multiple trial
    subdirectories match within a run directory, the newest file by modification time wins
    (tie-broken deterministically by path).
    """
    run_dir = Path(run_dir)
    pub = run_dir / "published"
    direct = pub / "scoring_evidence.json"
    if direct.is_file():
        return EvidenceLocation(direct, "published", _as_reward(_read_json(direct)))
    if pub.is_dir():
        subdir_candidates = [
            sub / "scoring_evidence.json"
            for sub in pub.iterdir()
            if sub.is_dir() and (sub / "scoring_evidence.json").is_file()
        ]
        if subdir_candidates:
            path = min(subdir_candidates, key=_mtime_desc_key)
            return EvidenceLocation(path, "published_subdir", _as_reward(_read_json(path)))
    harbor = run_dir / "harbor"
    if harbor.is_dir():
        verifier_candidates = [p for p in harbor.glob("*/verifier/scoring_evidence.json") if p.is_file()]
        if verifier_candidates:
            path = min(verifier_candidates, key=_mtime_desc_key)
            reward_file = path.parent / "reward.json"
            reward = _as_reward(_read_json(reward_file)) if reward_file.is_file() else None
            return EvidenceLocation(path, "harbor_verifier", reward)
    return None


def find_published_evidence(root: Path, task_key: str, *, newer_than: float | None = None) -> Path | None:
    """Return the newest published ``scoring_evidence.json`` for a task under ``output/harbor``.

    Looks for ``published/scoring_evidence.json`` and ``published/<trial>/scoring_evidence.json``.
    """
    found = find_trial_evidence(root, task_key, newer_than=newer_than, include_verifier=False)
    return found.path if found else None


def find_trial_evidence(
    root: Path,
    task_key: str,
    *,
    newer_than: float | None = None,
    include_verifier: bool = True,
) -> EvidenceLocation | None:
    """Return the evidence of the newest run of a task, with its source and official reward.

    Every ``<agent>/<timestamp>`` directory under ``output/harbor/<task_key>`` is inspected
    (whether or not it contains ``config.json``), and runs are ordered and filtered against
    ``newer_than`` using the newer of the run directory and evidence file modification times.
    """
    base = Path(root) / "output" / "harbor" / task_key
    if not base.is_dir():
        return None
    runs = {
        *(p.parent for p in base.glob("*/*/config.json") if p.parent.is_dir()),
        *(p for agent in base.iterdir() if agent.is_dir() for p in agent.iterdir() if p.is_dir()),
    }
    matches: list[tuple[float, str, str, EvidenceLocation]] = []
    for run in runs:
        found = locate_trial_evidence(run)
        if found is None or (not include_verifier and found.source == "harbor_verifier"):
            continue
        mtime = max(run.stat().st_mtime, found.path.stat().st_mtime)
        if newer_than is not None and mtime < newer_than:
            continue
        matches.append((mtime, run.name, str(found.path), found))
    if not matches:
        return None
    return max(matches, key=lambda item: (item[0], item[1], item[2]))[3]


def score_evidence_file(path: Path, task_key: str, *, model: str = "") -> dict[str, Any]:
    """Parse a published or verifier ``scoring_evidence.json`` and split it by evidence type."""
    from autolab.integrations.labatlas.classification import criterion_labels
    from autolab.integrations.labatlas.scoring import load_trial_file, score_trial

    labels = criterion_labels().get(task_key)
    if labels is None:
        raise ValueError(f"No classification for task {task_key!r}.")
    record = load_trial_file(path, task_key=task_key, model=model)
    score = score_trial(record, labels)
    return {
        "evidence_file": str(path),
        "outcomes": dict(record.outcomes),
        "score": {**asdict(score), "gap_handling_control": score.gap_handling_control,
                  "gap_execution": score.gap_execution},
    }


def run_trial(
    root: Path | None,
    task_key: str,
    task_id: str,
    *,
    agent: str = "oracle",
    model: str | None = None,
    reasoning_effort: str | None = None,
    dry_run: bool = True,
    runner: Runner = _default_runner,
    which: Which = shutil.which,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Plan (``dry_run``) or launch one LabAtlas trial, then collect and score its evidence."""
    checks = check_prerequisites(root, task_key=task_key, agent=agent, runner=runner, which=which, env=env)
    cli = (labatlas_cli(root, which) if root else None) or "labatlas"
    cmd = build_run_command(task_id, cli=cli, agent=agent, model=model,
                            reasoning_effort=reasoning_effort, task_key=task_key)
    source_env = dict(os.environ if env is None else env)
    plan: dict[str, Any] = {
        "command": cmd,
        "cwd": str(root) if root else None,
        "env": {k: source_env[k] for k in PASSTHROUGH_ENV if k in source_env},
        "prerequisites": [asdict(c) for c in checks],
        "ready": ready(checks),
        "dry_run": dry_run,
        "executed": False,
    }
    if dry_run:
        return plan
    if root is None or not plan["ready"]:
        failed = [c.name for c in checks if c.required and c.status not in ("ok", "warn")]
        raise RuntimeError(f"LabAtlas prerequisites not met: {', '.join(failed)}. Use --dry-run for details.")
    started = time.time()
    completed = subprocess.run(cmd, cwd=root, env={**os.environ, **plan["env"]})
    plan["executed"] = True
    plan["returncode"] = completed.returncode
    found = find_trial_evidence(root, task_key, newer_than=started)
    plan["evidence"] = score_evidence_file(found.path, task_key, model=model or agent) if found else None
    if plan["evidence"] is not None and found is not None:
        plan["evidence"]["evidence_source"] = found.source
        plan["evidence"]["official_reward"] = found.reward
    return plan

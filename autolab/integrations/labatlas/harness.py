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

from autolab.integrations.labatlas.pin import (
    AGENT_IMAGE_PREFIX,
    HARBOR_VERSION,
    ISAAC_IMAGE,
    ISAAC_SIM_TESTED_DRIVER,
    ISAAC_SIM_TESTED_DRIVER_TUPLE,
    ISAAC_SIM_VERSION,
)

Runner = Callable[[Sequence[str]], tuple[int, str]]
Which = Callable[[str], "str | None"]

HARBOR_VENV = Path(".tools") / f"harbor-{HARBOR_VERSION}" / "venv" / "bin"
PASSTHROUGH_ENV = (
    "LABATLAS_GPU_DEVICE",
    "LABATLAS_ACCEPT_ISAAC_EULA",
    "LABATLAS_AUTH",
    "LABATLAS_MODEL_GATEWAY",
    "LABATLAS_AUTH_JSON",
    "LABATLAS_RECORD_VIDEO",
)
# Name patterns for NVIDIA GPUs with RT cores. A name that does not match is reported as a
# warning, not a failure, because this list cannot be exhaustive.
RT_CORE_GPU_RE = re.compile(r"RTX|\bL4\b|\bL40S?\b|\bA40\b|\bA10G?\b|\bA16\b|\bT4\b", re.IGNORECASE)
DRIVER_VERSION_RE = re.compile(r"\b(\d{3,4}\.\d+(?:\.\d+)?)\b")
DEFAULT_CDI_SPEC_PATHS: tuple[Path, ...] = (
    Path("/etc/cdi/nvidia.yaml"),
    Path("/var/run/cdi/nvidia.yaml"),
)

# Minimal in-container Vulkan 1.1 vkCreateInstance probe (requires only libvulkan.so.1 + python3).
VULKAN_CONTAINER_PROBE_SCRIPT = """import ctypes, sys

class VkApplicationInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("pApplicationName", ctypes.c_char_p),
        ("applicationVersion", ctypes.c_uint32),
        ("pEngineName", ctypes.c_char_p),
        ("engineVersion", ctypes.c_uint32),
        ("apiVersion", ctypes.c_uint32),
    ]

class VkInstanceCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("flags", ctypes.c_uint32),
        ("pApplicationInfo", ctypes.POINTER(VkApplicationInfo)),
        ("enabledLayerCount", ctypes.c_uint32),
        ("ppEnabledLayerNames", ctypes.c_void_p),
        ("enabledExtensionCount", ctypes.c_uint32),
        ("ppEnabledExtensionNames", ctypes.c_void_p),
    ]

try:
    vk = ctypes.CDLL("libvulkan.so.1")
except OSError as exc:
    print(f"FAIL libvulkan.so.1 load error: {exc}")
    sys.exit(1)

app = VkApplicationInfo(0, None, b"labatlas_probe", 1, b"autolab", 1, (1 << 22) | (1 << 12))
info = VkInstanceCreateInfo(1, None, 0, ctypes.pointer(app), 0, None, 0, None)
inst = ctypes.c_void_p()
vk.vkCreateInstance.argtypes = [ctypes.POINTER(VkInstanceCreateInfo), ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
vk.vkCreateInstance.restype = ctypes.c_int32
res = int(vk.vkCreateInstance(ctypes.byref(info), None, ctypes.byref(inst)))
if res == 0:
    vk.vkDestroyInstance.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    vk.vkDestroyInstance(inst, None)
    print("OK Vulkan 1.1 vkCreateInstance succeeded")
    sys.exit(0)
names = {-9: "ERROR_INCOMPATIBLE_DRIVER", -7: "ERROR_EXTENSION_NOT_PRESENT", -3: "ERROR_INITIALIZATION_FAILED"}
print(f"FAIL vkCreateInstance VkResult={res} ({names.get(res, 'UNKNOWN')})")
sys.exit(1)
"""


def _parse_driver_version(text: str) -> tuple[str, tuple[int, ...]] | None:
    match = DRIVER_VERSION_RE.search(text or "")
    if not match:
        return None
    raw = match.group(1)
    parts = tuple(int(p) for p in raw.split("."))
    return raw, parts


def _vulkan_remediation(driver_tuple: tuple[int, ...] | None = None) -> str:
    pkg = f"libnvidia-gl-{driver_tuple[0]}-server" if driver_tuple else "libnvidia-gl-<driver-major>-server"
    return (
        f"install matching NVIDIA GL/Vulkan libraries (e.g. `{pkg}` or matching `libnvidia-gl-*`) "
        "and regenerate CDI with `sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`"
    )


def _inspect_cdi_vulkan_spec(cdi_paths: Sequence[Path]) -> tuple[Path | None, bool, bool]:
    """Inspect the first readable NVIDIA CDI spec for Vulkan ICD and GL library mounts."""
    for path in cdi_paths:
        try:
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        has_icd = ("nvidia_icd.json" in text) or ("vulkan/icd.d" in text)
        has_gl = any(tok in text for tok in ("libGLX_nvidia", "libnvidia-glcore", "libEGL_nvidia"))
        return path, has_icd, has_gl
    return None, False, False


def build_vulkan_probe_command(
    docker: str,
    gpu_device: str,
    *,
    image: str = ISAAC_IMAGE,
) -> list[str]:
    """Return the short container command that checks Vulkan 1.1 vkCreateInstance on the GPU."""
    return [
        docker,
        "run",
        "--rm",
        "--device",
        gpu_device,
        "--entrypoint",
        "python3",
        image,
        "-c",
        VULKAN_CONTAINER_PROBE_SCRIPT,
    ]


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
    probe_vulkan: bool = False,
    cdi_paths: Sequence[Path] | None = None,
) -> list[Check]:
    """Check every requirement for a GPU trial (only starts a short GPU probe container when ``probe_vulkan=True``)."""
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
    driver_tuple: tuple[int, ...] | None = None
    driver_str: str | None = None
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

        drv_rc, drv_out = runner([smi, "--query-gpu=driver_version", "--format=csv,noheader"])
        parsed_drv = _parse_driver_version(drv_out) if drv_rc == 0 else None
        if parsed_drv is None:
            checks.append(
                Check(
                    "nvidia_driver",
                    "warn",
                    f"could not parse NVIDIA driver version ({drv_out.splitlines()[0] if drv_out else f'exit {drv_rc}'}); "
                    f"Isaac Sim {ISAAC_SIM_VERSION} was tested on {ISAAC_SIM_TESTED_DRIVER}",
                    required=False,
                )
            )
        else:
            driver_str, driver_tuple = parsed_drv
            if driver_tuple >= ISAAC_SIM_TESTED_DRIVER_TUPLE:
                checks.append(
                    Check(
                        "nvidia_driver",
                        "ok",
                        f"driver {driver_str} (>= Isaac Sim {ISAAC_SIM_VERSION} tested {ISAAC_SIM_TESTED_DRIVER})",
                    )
                )
            else:
                checks.append(
                    Check(
                        "nvidia_driver",
                        "warn",
                        f"driver {driver_str} is older than Isaac Sim {ISAAC_SIM_VERSION} tested driver "
                        f"{ISAAC_SIM_TESTED_DRIVER}; {_vulkan_remediation(driver_tuple)} to avoid Vulkan "
                        "ERROR_INCOMPATIBLE_DRIVER inside the sim container",
                    )
                )

    ctk = which("nvidia-ctk")
    cdi_ok = False
    if not ctk:
        checks.append(Check("nvidia_cdi", "fail", "nvidia-ctk not on PATH (NVIDIA Container Toolkit with CDI)"))
    else:
        rc, out = runner([ctk, "cdi", "list"])
        devices = [ln.strip() for ln in out.splitlines() if ln.strip().startswith("nvidia.com/gpu=")] if rc == 0 else []
        cdi_ok = bool(devices)
        checks.append(Check("nvidia_cdi", "ok" if devices else "fail",
                            ", ".join(devices) if devices else "no CDI GPU devices (nvidia-ctk cdi generate)"))

    if cdi_ok:
        spec_paths = DEFAULT_CDI_SPEC_PATHS if cdi_paths is None else cdi_paths
        spec_path, has_icd, has_gl = _inspect_cdi_vulkan_spec(spec_paths)
        if spec_path is not None:
            if has_icd and has_gl:
                checks.append(
                    Check(
                        "nvidia_vulkan_cdi",
                        "ok",
                        f"CDI spec {spec_path} mounts Vulkan ICD and NVIDIA GL/Vulkan libraries",
                    )
                )
            else:
                missing = []
                if not has_icd:
                    missing.append("nvidia_icd.json")
                if not has_gl:
                    missing.append("libGLX_nvidia")
                checks.append(
                    Check(
                        "nvidia_vulkan_cdi",
                        "fail",
                        f"CDI spec {spec_path} is missing {', '.join(missing)}; {_vulkan_remediation(driver_tuple)}",
                    )
                )
        elif driver_tuple is not None and driver_tuple < ISAAC_SIM_TESTED_DRIVER_TUPLE:
            checks.append(
                Check(
                    "nvidia_vulkan_cdi",
                    "warn",
                    f"CDI spec not readable at default paths; run with --probe-vulkan or verify "
                    f"{_vulkan_remediation(driver_tuple)}",
                    required=False,
                )
            )
        else:
            checks.append(
                Check(
                    "nvidia_vulkan_cdi",
                    "skip",
                    "CDI spec file not present at default paths (/etc/cdi/nvidia.yaml)",
                    required=False,
                )
            )

    gpu_dev = env.get("LABATLAS_GPU_DEVICE", "")
    checks.append(Check("LABATLAS_GPU_DEVICE", "ok" if gpu_dev else "fail", gpu_dev or "unset (e.g. nvidia.com/gpu=0)"))
    eula = env.get("LABATLAS_ACCEPT_ISAAC_EULA", "")
    checks.append(Check("LABATLAS_ACCEPT_ISAAC_EULA", "ok" if eula == "Y" else "fail",
                        "Y" if eula == "Y" else "must be Y after reviewing the Isaac Sim container terms"))

    if probe_vulkan:
        by_name = {c.name: c for c in checks}
        can_probe = (
            bool(docker)
            and by_name.get("docker", Check("", "fail", "")).status == "ok"
            and by_name.get("isaac_image", Check("", "fail", "")).status == "ok"
            and cdi_ok
            and bool(gpu_dev)
        )
        if not can_probe:
            checks.append(
                Check(
                    "container_vulkan",
                    "skip",
                    "requires working docker, built isaac_image, nvidia_cdi, and LABATLAS_GPU_DEVICE",
                    required=False,
                )
            )
        else:
            probe_cmd = build_vulkan_probe_command(docker, gpu_dev, image=ISAAC_IMAGE)
            v_rc, v_out = runner(probe_cmd)
            first_line = v_out.splitlines()[0] if v_out else f"exit {v_rc}"
            if v_rc == 0:
                checks.append(
                    Check(
                        "container_vulkan",
                        "ok",
                        f"{first_line} inside {ISAAC_IMAGE}",
                    )
                )
            else:
                checks.append(
                    Check(
                        "container_vulkan",
                        "fail",
                        f"Vulkan 1.1 probe failed inside {ISAAC_IMAGE} ({first_line}); "
                        f"{_vulkan_remediation(driver_tuple)}",
                    )
                )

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


def build_concurrent_replay_plan(
    task_ids: Sequence[str],
    *,
    cli: str = "labatlas",
    concurrency: int = 1,
    record_video: bool = False,
    profile_nsys: bool = False,
    sitecustomize_dir: Path | None = None,
    nsys_output_prefix: str = "labatlas_nsys",
) -> dict[str, Any]:
    """Build a structured sequential/concurrent oracle replay or Nsight profiling plan (no execution)."""
    if concurrency < 1:
        raise ValueError(f"concurrency must be >= 1, got {concurrency}")
    normalized_ids = [str(t).strip().zfill(3) if str(t).strip().isdigit() else str(t).strip() for t in task_ids]
    if not normalized_ids:
        raise ValueError("task_ids must be non-empty")

    env_overrides: dict[str, str] = {"LABATLAS_RECORD_VIDEO": "1" if record_video else "0"}
    if profile_nsys and sitecustomize_dir is not None:
        env_overrides["PYTHONPATH"] = str(sitecustomize_dir)

    commands: list[list[str]] = []
    for tid in normalized_ids:
        base_cmd = build_run_command(tid, cli=cli, agent="oracle")
        if profile_nsys:
            commands.append(
                [
                    "nsys",
                    "profile",
                    "--trace=cuda,nvtx,osrt",
                    "-o",
                    f"{nsys_output_prefix}_{tid}",
                    *base_cmd,
                ]
            )
        else:
            commands.append(base_cmd)

    return {
        "task_ids": normalized_ids,
        "concurrency": concurrency,
        "record_video": record_video,
        "profile_nsys": profile_nsys,
        "env": env_overrides,
        "commands": commands,
    }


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
    probe_vulkan: bool | None = None,
    runner: Runner = _default_runner,
    which: Which = shutil.which,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Plan (``dry_run``) or launch one LabAtlas trial, then collect and score its evidence."""
    effective_probe = (not dry_run) if probe_vulkan is None else probe_vulkan
    checks = check_prerequisites(
        root,
        task_key=task_key,
        agent=agent,
        runner=runner,
        which=which,
        env=env,
        probe_vulkan=effective_probe,
    )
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

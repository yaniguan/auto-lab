"""LabAtlas policy adapter: an open model behind an OpenAI-compatible endpoint drives LabAtlas trials.

LabAtlas (Apache-2.0) documents a custom-agent path: implement Harbor's ``BaseAgent`` and
control the simulator through ``simbench.client.RobotClient`` inside the agent container
(docs/setup.md, "Custom Agents"). Other Harbor agents are launched with the native form
``labatlas run -p tasks/<task> -e docker -a <agent> -m <model>``, which LabAtlas forwards to
the pinned Harbor 0.23.0. Harbor loads ``-a module:Class`` as an import path.

``LabAtlasOpenAIPolicyAgent`` (policy_agent.py) is that Harbor agent. It runs on the Harbor
host, executes one small ``RobotClient`` call at a time inside the agent container with
``environment.exec``, and asks the model for the next call through
``POST {base_url}/chat/completions``. The model endpoint is reached from the host, so the
agent container needs no network access to it.

The loop is a fixed observe-then-act loop, not a coding agent: each turn the model sees the
task instruction, the robot spec, robot state without images, status, and optionally camera
images (``vision=true``), and replies with one JSON object naming one RobotClient call.
Nothing from LabAtlas is copied here; ``RobotClient`` is imported only inside the container.

Environment variables read by the agent:
  LABATLAS_POLICY_BASE_URL     OpenAI-compatible endpoint, e.g. http://172.17.0.1:8000/v1 (vLLM)
  LABATLAS_POLICY_MODEL        model name served at that endpoint
  LABATLAS_POLICY_API_KEY      optional bearer token (vLLM accepts any value)
  LABATLAS_POLICY_VISION       "1" to attach camera PNGs to each request
  LABATLAS_POLICY_MAX_CALLS    maximum RobotClient calls per trial (default 150)
  LABATLAS_POLICY_MAX_TOKENS   maximum completion tokens per request (default 1024)
"""
from __future__ import annotations

import base64
import json
import re
import shlex
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

AGENT_IMPORT_PATH = "autolab.integrations.labatlas.policy_agent:LabAtlasOpenAIPolicyAgent"

# Calls the model may request. Each maps to one public RobotClient method.
ALLOWED_CALLS = ("spec", "status", "observe", "inspect_camera", "fk", "ik", "submit", "reset", "finish")

SYSTEM_PROMPT = """You control a bimanual laboratory robot in the LabAtlas simulator through its public RobotClient.
Reply to every turn with exactly one JSON object and no other text. The object names one call:
  {"call": "observe", "cameras": ["<camera>", ...]}   snapshot; omit cameras for robot state only
  {"call": "observe", "cameras": [...], "seconds": <s>, "video_fps": <fps>}   advance time and watch
  {"call": "submit", "actions": [<action>, ...]}   action is {"type": "joint_position", "positions_rad": {<joint>: <rad>, ...}, "grippers_m": {<side>: <m>}, "steps": <n>} or {"type": "wait", "steps": <n>}
  {"call": "ik", "side": "left"|"right", "pose": {"position_m": [x, y, z], "quaternion_wxyz": [w, x, y, z]}}
  {"call": "fk", "side": "left"|"right", "q": [<rad>, ...]}
  {"call": "inspect_camera", "azimuth_deg": <deg>, "elevation_deg": <deg>, "distance_m": <m>}
  {"call": "status"}   {"call": "spec"}   {"call": "reset"}
  {"call": "finish", "report": "<observations or measurements the protocol asks for>"}
Use joint names, limits and cameras from the spec. Check status for the remaining budget. Call finish when the protocol is done."""

_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.S)
_THINK = re.compile(r"<think>.*?</think>", re.S)


class RobotIO(Protocol):
    def call(self, request: dict[str, Any]) -> dict[str, Any]:
        """Run one RobotClient call and return a JSON-serialisable result."""


class ModelClient(Protocol):
    def complete(self, messages: list[dict[str, Any]]) -> tuple[str, dict[str, int]]:
        """Return the assistant text and token usage."""


# ---------------------------------------------------------------- model endpoint


@dataclass
class OpenAIChatClient:
    base_url: str
    model: str
    api_key: str | None = None
    max_tokens: int = 1024
    temperature: float = 0.0
    timeout_s: float = 600.0

    def complete(self, messages: list[dict[str, Any]]) -> tuple[str, dict[str, int]]:
        body = json.dumps({"model": self.model, "messages": messages, "max_tokens": self.max_tokens,
                           "temperature": self.temperature}).encode()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.base_url.rstrip("/") + "/chat/completions", data=body, headers=headers)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read())
        text = data["choices"][0]["message"].get("content") or ""
        usage = {k: int(v) for k, v in (data.get("usage") or {}).items() if isinstance(v, int)}
        return text, usage


# ---------------------------------------------------------------- parsing


def parse_call(text: str) -> dict[str, Any] | None:
    """One JSON object with an allowed "call". Thinking blocks and a code fence are stripped."""
    t = _THINK.sub("", text or "").strip()
    fence = _FENCE.fullmatch(t)
    if fence:
        t = fence.group(1).strip()
    if not t.startswith("{"):
        start, end = t.find("{"), t.rfind("}")
        if start < 0 or end <= start:
            return None
        t = t[start:end + 1]
    try:
        value = json.loads(t)
    except ValueError:
        return None
    if not isinstance(value, dict) or value.get("call") not in ALLOWED_CALLS:
        return None
    return value


def validate_call(call: dict[str, Any]) -> str | None:
    """Return an error string when the call is malformed, else None."""
    kind = call["call"]
    if kind == "submit":
        actions = call.get("actions")
        if not isinstance(actions, list) or not actions or not all(isinstance(a, dict) for a in actions):
            return "submit needs a non-empty list of action objects"
        for a in actions:
            if a.get("type") not in ("joint_position", "wait"):
                return f"unsupported action type {a.get('type')!r}"
    if kind in ("fk", "ik") and call.get("side") not in ("left", "right"):
        return "fk and ik need side 'left' or 'right'"
    if kind == "fk" and not isinstance(call.get("q"), list):
        return "fk needs q as a list"
    if kind == "ik" and not isinstance(call.get("pose"), dict):
        return "ik needs pose as an object"
    if kind == "inspect_camera":
        for key in ("azimuth_deg", "elevation_deg", "distance_m"):
            if not isinstance(call.get(key), (int, float)) or isinstance(call.get(key), bool):
                return f"inspect_camera needs numeric {key}"
    return None


# ---------------------------------------------------------------- robot side

CONTAINER_CALL = r'''
import base64, json, sys
sys.path.insert(0, "/opt/labatlas")
from simbench.client import RobotClient

def encode(value):
    if isinstance(value, (bytes, bytearray)):
        return {"mime_type": "image/png", "base64": base64.b64encode(bytes(value)).decode()}
    if isinstance(value, dict):
        return {k: encode(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode(v) for v in value]
    return value

req = json.loads(sys.argv[1])
robot = RobotClient(use_proxy=False)
kind = req["call"]
try:
    if kind == "spec":
        out = robot.spec()
    elif kind == "status":
        out = robot.status()
    elif kind == "observe":
        kw = {k: req[k] for k in ("cameras", "seconds", "video_fps", "depth") if k in req}
        out = robot.observe(**kw)
    elif kind == "inspect_camera":
        out = robot.inspect_camera(azimuth_deg=req["azimuth_deg"], elevation_deg=req["elevation_deg"],
                                   distance_m=req["distance_m"])
    elif kind == "fk":
        out = robot.fk(req["side"], q=req["q"])
    elif kind == "ik":
        out = robot.ik(req["side"], req["pose"], **({"seed": req["seed"]} if "seed" in req else {}))
    elif kind == "submit":
        kw = {k: req[k] for k in ("cameras", "video_fps", "depth") if k in req}
        out = robot.submit(req["actions"], **kw)
    elif kind == "reset":
        out = robot.reset()
    else:
        out = {"error": "unknown call"}
    print(json.dumps({"ok": True, "result": encode(out)}))
except Exception as exc:
    print(json.dumps({"ok": False, "error": type(exc).__name__ + ": " + str(exc)[:500]}))
'''


def container_command(request: dict[str, Any]) -> str:
    """Shell command that runs one RobotClient call inside the LabAtlas agent container."""
    return "python -c " + shlex.quote(CONTAINER_CALL) + " " + shlex.quote(json.dumps(request))


def _encode_bytes(value: Any) -> Any:
    if isinstance(value, (bytes, bytearray)):
        return {"mime_type": "image/png", "base64": base64.b64encode(bytes(value)).decode()}
    if isinstance(value, dict):
        return {k: _encode_bytes(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode_bytes(v) for v in value]
    return value


class DirectRobotIO:
    """Calls a RobotClient-like object in this process. Used for CPU tests with a fake robot."""

    def __init__(self, robot: Any) -> None:
        self.robot = robot

    def call(self, request: dict[str, Any]) -> dict[str, Any]:
        r, kind = self.robot, request["call"]
        try:
            if kind == "spec":
                out = r.spec()
            elif kind == "status":
                out = r.status()
            elif kind == "observe":
                out = r.observe(**{k: request[k] for k in ("cameras", "seconds", "video_fps", "depth") if k in request})
            elif kind == "inspect_camera":
                out = r.inspect_camera(azimuth_deg=request["azimuth_deg"], elevation_deg=request["elevation_deg"],
                                       distance_m=request["distance_m"])
            elif kind == "fk":
                out = r.fk(request["side"], q=request["q"])
            elif kind == "ik":
                out = r.ik(request["side"], request["pose"])
            elif kind == "submit":
                out = r.submit(request["actions"], **{k: request[k] for k in ("cameras", "video_fps") if k in request})
            elif kind == "reset":
                out = r.reset()
            else:
                return {"ok": False, "error": f"unknown call {kind!r}"}
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:500]}"}
        return {"ok": True, "result": _encode_bytes(out)}


# ---------------------------------------------------------------- message content


def _split_images(value: Any, images: list[str]) -> Any:
    if isinstance(value, dict):
        if "base64" in value and value.get("mime_type") == "image/png":
            images.append(value["base64"])
            return "<image>"
        return {k: _split_images(v, images) for k, v in value.items()}
    if isinstance(value, list):
        return [_split_images(v, images) for v in value]
    return value


def result_message(call: dict[str, Any], result: dict[str, Any], *, vision: bool, max_chars: int = 12000) -> dict:
    images: list[str] = []
    stripped = _split_images(result, images)
    text = json.dumps({"call": call, "result": stripped}, sort_keys=True)
    if len(text) > max_chars:
        text = text[:max_chars] + " ...[truncated]"
    if not vision or not images:
        return {"role": "user", "content": text}
    content: list[dict[str, Any]] = [{"type": "text", "text": text}]
    for img in images[:4]:
        content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + img}})
    return {"role": "user", "content": content}


# ---------------------------------------------------------------- loop


@dataclass
class LoopStats:
    model_requests: int = 0
    robot_calls: int = 0
    parse_failures: int = 0
    invalid_calls: int = 0
    robot_errors: int = 0
    model_errors: int = 0
    finished_by_model: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    calls_by_type: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def run_policy_loop(
    instruction: str,
    robot: RobotIO,
    model: ModelClient,
    *,
    vision: bool = False,
    max_calls: int = 150,
    history_turns: int = 12,
    log: Callable[[dict[str, Any]], None] | None = None,
) -> LoopStats:
    """Observe-then-act loop until the model calls finish or max_calls robot calls were made."""
    stats = LoopStats()
    spec = robot.call({"call": "spec"})
    state = robot.call({"call": "observe"})
    status = robot.call({"call": "status"})
    stats.robot_calls += 3
    first = {"instruction": instruction, "spec": spec, "state": state, "status": status}
    history: list[dict[str, Any]] = []
    turns = 0
    while turns < max_calls:
        turns += 1
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    result_message({"call": "start"}, first, vision=vision)]
        messages += history[-2 * history_turns:]
        stats.model_requests += 1
        try:
            text, usage = model.complete(messages)
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError, OSError) as exc:
            stats.model_errors += 1
            if log:
                log({"event": "model_error", "error": f"{type(exc).__name__}: {exc}"[:300]})
            break
        stats.input_tokens += usage.get("prompt_tokens", 0)
        stats.output_tokens += usage.get("completion_tokens", 0)
        history.append({"role": "assistant", "content": text})
        call = parse_call(text)
        if call is None:
            stats.parse_failures += 1
            history.append({"role": "user", "content": json.dumps(
                {"error": "reply was not one JSON object with an allowed call", "allowed": list(ALLOWED_CALLS)})})
            if log:
                log({"event": "parse_failure", "reply": text[:500]})
            continue
        if call["call"] == "finish":
            stats.finished_by_model = True
            if log:
                log({"event": "finish", "report": str(call.get("report", ""))[:2000]})
            break
        problem = validate_call(call)
        if problem:
            stats.invalid_calls += 1
            history.append({"role": "user", "content": json.dumps({"call": call, "error": problem})})
            continue
        result = robot.call(call)
        stats.robot_calls += 1
        stats.calls_by_type[call["call"]] = stats.calls_by_type.get(call["call"], 0) + 1
        stats.robot_errors += int(not result.get("ok", False))
        history.append(result_message(call, result, vision=vision))
        if log:
            log({"event": "call", "call": call, "ok": result.get("ok", False)})
    return stats


def build_policy_command(
    task_key: str,
    *,
    model: str,
    base_url: str,
    cli: str = "labatlas",
    vision: bool = False,
    max_calls: int | None = None,
) -> dict[str, Any]:
    """Native Harbor form that loads this agent by import path, plus the environment it reads."""
    env = {"LABATLAS_POLICY_BASE_URL": base_url, "LABATLAS_POLICY_MODEL": model}
    if vision:
        env["LABATLAS_POLICY_VISION"] = "1"
    if max_calls is not None:
        env["LABATLAS_POLICY_MAX_CALLS"] = str(max_calls)
    cmd = [cli, "run", "-p", f"tasks/{task_key}", "-e", "docker", "-a", AGENT_IMPORT_PATH, "-m", model]
    return {"command": cmd, "env": env,
            "pythonpath": "the Auto-Lab repository root, so Harbor can import " + AGENT_IMPORT_PATH}

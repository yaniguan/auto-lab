"""LabAtlas policy adapter for OpenAI-compatible endpoints (CPU only).

A fake robot stands in for RobotClient and a local HTTP server stands in for the
OpenAI-compatible endpoint, so the loop, parsing, the container command and the
Harbor agent wrapper are exercised without Isaac Sim, Docker or a GPU.
"""
from __future__ import annotations

import asyncio
import json
import shlex
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from autolab.integrations.labatlas import policy as pol
from autolab.integrations.labatlas import policy_agent as pa

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16


class FakeRobot:
    def __init__(self):
        self.submitted = []
        self.resets = 0

    def spec(self):
        return {"default_cameras": ["first_person"], "joint_limits_rad": {}}

    def status(self):
        return {"remaining_time_s": 100.0}

    def observe(self, cameras=None, **kw):
        out = {"proprio": {"joint_pos": {"left_joint1": 0.0}}}
        if cameras:
            out["camera"] = {c: {"mime_type": "image/png", "data": PNG} for c in cameras}
        return out

    def submit(self, actions, **kw):
        self.submitted.append(actions)
        return {"ok": True, "steps": len(actions)}

    def reset(self):
        self.resets += 1
        return {"ok": True}

    def fk(self, side, q):
        return {"ok": True, "pose": {}}

    def ik(self, side, pose, seed=None):
        return {"ok": True, "q": [0.0] * 7}

    def inspect_camera(self, *, azimuth_deg, elevation_deg, distance_m):
        return {"camera": {"free_camera": {"mime_type": "image/png", "data": PNG}}}


class ScriptedModel:
    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def complete(self, messages):
        self.seen.append(messages)
        reply = self.replies.pop(0) if self.replies else '{"call": "finish"}'
        return reply, {"prompt_tokens": 10, "completion_tokens": 5}


def test_parse_call_accepts_json_fence_and_thinking():
    assert pol.parse_call('{"call": "status"}') == {"call": "status"}
    assert pol.parse_call('```json\n{"call": "finish", "report": "level"}\n```')["call"] == "finish"
    assert pol.parse_call('<think>hmm</think>{"call": "reset"}') == {"call": "reset"}
    assert pol.parse_call("I will wait") is None
    assert pol.parse_call('{"call": "fly"}') is None


def test_validate_call_rejects_bad_actions():
    assert pol.validate_call({"call": "submit", "actions": []}) is not None
    assert pol.validate_call({"call": "submit", "actions": [{"type": "teleport"}]}) is not None
    assert pol.validate_call({"call": "submit", "actions": [{"type": "wait", "steps": 1}]}) is None
    assert pol.validate_call({"call": "ik", "side": "middle", "pose": {}}) is not None


def test_loop_runs_calls_counts_failures_and_stops_on_finish():
    robot = FakeRobot()
    model = ScriptedModel([
        '{"call": "observe", "cameras": ["first_person"]}',
        "not json",
        '{"call": "submit", "actions": [{"type": "teleport"}]}',
        '{"call": "submit", "actions": [{"type": "wait", "steps": 2}]}',
        '{"call": "finish", "report": "done"}',
    ])
    stats = pol.run_policy_loop("do it", pol.DirectRobotIO(robot), model, vision=True)
    assert stats.finished_by_model
    assert stats.model_requests == 5
    assert stats.parse_failures == 1
    assert stats.invalid_calls == 1
    assert stats.calls_by_type == {"observe": 1, "submit": 1}
    assert robot.submitted == [[{"type": "wait", "steps": 2}]]
    assert stats.input_tokens == 50 and stats.output_tokens == 25
    # The vision request carries the camera PNG as an image_url part.
    last = model.seen[-1]
    image_parts = [p for m in last if isinstance(m["content"], list) for p in m["content"] if p["type"] == "image_url"]
    assert image_parts and image_parts[0]["image_url"]["url"].startswith("data:image/png;base64,")


def test_loop_stops_at_max_calls():
    model = ScriptedModel(['{"call": "status"}'] * 50)
    stats = pol.run_policy_loop("x", pol.DirectRobotIO(FakeRobot()), model, max_calls=4)
    assert stats.model_requests == 4 and not stats.finished_by_model


def test_text_mode_drops_images_from_messages():
    model = ScriptedModel(['{"call": "observe", "cameras": ["first_person"]}', '{"call": "finish"}'])
    pol.run_policy_loop("x", pol.DirectRobotIO(FakeRobot()), model, vision=False)
    assert all(isinstance(m["content"], str) for m in model.seen[-1])
    assert "base64" not in json.dumps(model.seen[-1])


class _Handler(BaseHTTPRequestHandler):
    requests: list = []

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).requests.append({"path": self.path, "body": body, "auth": self.headers.get("Authorization")})
        n = len(type(self).requests)
        reply = '{"call": "submit", "actions": [{"type": "wait", "steps": 1}]}' if n == 1 else '{"call": "finish"}'
        out = json.dumps({"choices": [{"message": {"role": "assistant", "content": reply}}],
                          "usage": {"prompt_tokens": 7, "completion_tokens": 3}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):
        pass


def test_openai_compatible_endpoint_over_http():
    _Handler.requests = []
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = pol.OpenAIChatClient(f"http://127.0.0.1:{server.server_port}/v1", "open-model", api_key="k")
        robot = FakeRobot()
        stats = pol.run_policy_loop("x", pol.DirectRobotIO(robot), client)
    finally:
        server.shutdown()
    assert stats.finished_by_model and len(robot.submitted) == 1
    assert _Handler.requests[0]["path"] == "/v1/chat/completions"
    assert _Handler.requests[0]["body"]["model"] == "open-model"
    assert _Handler.requests[0]["auth"] == "Bearer k"


def test_container_command_runs_robot_client_calls(tmp_path):
    """Run the container snippet against a stub simbench.client on this machine."""
    pkg = tmp_path / "opt" / "simbench"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "client.py").write_text(
        "class RobotClient:\n"
        "    def __init__(self, use_proxy=True): pass\n"
        "    def status(self): return {'remaining_time_s': 5}\n"
        "    def observe(self, **kw): return {'camera': {'c': {'mime_type': 'image/png', 'data': b'\\x89PNG'}}, 'kw': kw}\n"
        "    def submit(self, actions, **kw): return {'n': len(actions)}\n"
    )
    for request, check in (
        ({"call": "status"}, lambda r: r["result"] == {"remaining_time_s": 5}),
        ({"call": "observe", "cameras": ["c"]}, lambda r: r["result"]["camera"]["c"]["data"]["base64"] == "iVBORw=="
            and r["result"]["kw"] == {"cameras": ["c"]}),
        ({"call": "submit", "actions": [{"type": "wait", "steps": 1}]}, lambda r: r["result"] == {"n": 1}),
        ({"call": "reset"}, lambda r: r["ok"] is False and "AttributeError" in r["error"]),
    ):
        cmd = pol.container_command(request).replace("/opt/labatlas", str(tmp_path / "opt"))
        argv = shlex.split(cmd)
        argv[0] = sys.executable
        out = subprocess.run(argv, capture_output=True, text=True, timeout=60)
        assert out.returncode == 0, out.stderr
        assert check(json.loads(out.stdout.strip().splitlines()[-1])), out.stdout


def test_harbor_agent_wrapper_drives_container_exec(monkeypatch, tmp_path):
    robot = FakeRobot()
    direct = pol.DirectRobotIO(robot)

    class ExecResult:
        def __init__(self, stdout, return_code=0, stderr=""):
            self.stdout, self.return_code, self.stderr = stdout, return_code, stderr

    class FakeEnv:
        async def exec(self, command, timeout_sec=None):
            argv = shlex.split(command)
            request = json.loads(argv[-1])
            return ExecResult(json.dumps(direct.call(request)) + "\n")

    replies = iter(['{"call": "submit", "actions": [{"type": "wait", "steps": 3}]}', '{"call": "finish"}'])

    def fake_complete(self, messages):
        return next(replies), {"prompt_tokens": 1, "completion_tokens": 1}

    monkeypatch.setattr(pol.OpenAIChatClient, "complete", fake_complete)
    monkeypatch.setattr(pa.OpenAIChatClient, "complete", fake_complete)
    monkeypatch.setenv("LABATLAS_POLICY_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.setenv("LABATLAS_POLICY_MODEL", "open-model")

    class Ctx:
        n_input_tokens = 0
        n_output_tokens = 0
        metadata = None

    agent = pa.LabAtlasOpenAIPolicyAgent(logs_dir=tmp_path)
    ctx = Ctx()
    asyncio.run(agent.run("instruction", FakeEnv(), ctx))
    stats = json.loads((tmp_path / "policy_stats.json").read_text())
    assert stats["finished_by_model"] is True
    assert robot.submitted == [[{"type": "wait", "steps": 3}]]
    assert ctx.n_input_tokens == 2
    assert (tmp_path / "policy_loop.jsonl").is_file()


def test_policy_command_cli_uses_three_digit_task_dirs():
    from autolab.integrations.labatlas.cli import main

    import io
    from contextlib import redirect_stdout

    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = main(["policy-command", "all", "--model", "open-model", "--json"])
    assert rc == 0
    out = json.loads(buf.getvalue())
    ids = [p["task_id"] for p in out["plans"]]
    assert len(ids) == 45 and ids[0] == "001" and ids[-1] == "045"
    cmd = out["plans"][2]["command"]
    assert cmd[:4] == ["labatlas", "run", "-p", "tasks/003_lever_balance"]
    assert cmd[cmd.index("-a") + 1] == pol.AGENT_IMPORT_PATH


def test_agent_module_imports_without_harbor():
    assert hasattr(pa, "LabAtlasOpenAIPolicyAgent")
    assert pa.LabAtlasOpenAIPolicyAgent.name() == "autolab-openai-policy"
    if not pa.HARBOR_AVAILABLE:
        pytest.skip("Harbor not installed; import-path loading is checked on the LabAtlas host")

"""Harbor agent that lets an OpenAI-compatible model drive a LabAtlas trial.

Loaded by Harbor through the import path
``autolab.integrations.labatlas.policy_agent:LabAtlasOpenAIPolicyAgent`` (see policy.py).
Harbor is imported only when it is installed, so this module also imports on hosts
without Harbor, where the loop can still be tested against a fake robot.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from autolab.integrations.labatlas.policy import (
    OpenAIChatClient,
    container_command,
    run_policy_loop,
)

try:  # Harbor is installed in the LabAtlas checkout environment, not in Auto-Lab.
    from harbor.agents.base import BaseAgent as _BaseAgent

    HARBOR_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on the host
    HARBOR_AVAILABLE = False

    class _BaseAgent:  # minimal stand-in so the class can be constructed in tests
        def __init__(self, logs_dir: Path | str = ".", model_name: str | None = None, **kwargs: Any) -> None:
            self.logs_dir = Path(logs_dir)
            self.model_name = model_name
            self.extra_kwargs = kwargs


class ContainerRobotIO:
    """Runs one RobotClient call per request inside the agent container."""

    def __init__(self, environment: Any, timeout_sec: int = 900) -> None:
        self.environment = environment
        self.timeout_sec = timeout_sec

    async def call_async(self, request: dict[str, Any]) -> dict[str, Any]:
        result = await self.environment.exec(container_command(request), timeout_sec=self.timeout_sec)
        stdout = (result.stdout or "").strip().splitlines()
        if result.return_code != 0 or not stdout:
            return {"ok": False, "error": f"container exec failed (code {result.return_code}): "
                                         f"{(result.stderr or '')[:500]}"}
        try:
            return json.loads(stdout[-1])
        except ValueError:
            return {"ok": False, "error": "container reply was not JSON: " + stdout[-1][:300]}


class LabAtlasOpenAIPolicyAgent(_BaseAgent):
    """Observe-then-act policy backed by an OpenAI-compatible chat endpoint."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.base_url = kwargs.pop("base_url", None) or os.environ.get("LABATLAS_POLICY_BASE_URL")
        self.policy_model = kwargs.pop("policy_model", None) or os.environ.get("LABATLAS_POLICY_MODEL")
        self.api_key = kwargs.pop("api_key", None) or os.environ.get("LABATLAS_POLICY_API_KEY")
        vision = kwargs.pop("vision", None)
        self.vision = (os.environ.get("LABATLAS_POLICY_VISION") == "1") if vision is None else str(vision) == "1"
        self.max_calls = int(kwargs.pop("max_calls", None) or os.environ.get("LABATLAS_POLICY_MAX_CALLS", "150"))
        self.max_tokens = int(kwargs.pop("max_tokens", None) or os.environ.get("LABATLAS_POLICY_MAX_TOKENS", "1024"))
        super().__init__(*args, **kwargs)

    @staticmethod
    def name() -> str:
        return "autolab-openai-policy"

    def version(self) -> str | None:
        return "0.1.0"

    async def setup(self, environment: Any) -> None:
        return None

    async def run(self, instruction: str, environment: Any, context: Any) -> None:
        import asyncio

        if not self.base_url:
            raise ValueError("set LABATLAS_POLICY_BASE_URL to the OpenAI-compatible endpoint")
        model_name = self.policy_model or self.model_name
        if not model_name:
            raise ValueError("set LABATLAS_POLICY_MODEL or pass -m <model>")
        client = OpenAIChatClient(self.base_url, model_name, api_key=self.api_key, max_tokens=self.max_tokens)
        io = ContainerRobotIO(environment)
        logs = Path(self.logs_dir)
        logs.mkdir(parents=True, exist_ok=True)
        log_file = open(logs / "policy_loop.jsonl", "w", encoding="utf-8")

        def log(row: dict[str, Any]) -> None:
            log_file.write(json.dumps(row, sort_keys=True) + "\n")
            log_file.flush()

        # The loop is synchronous; run each container call on the event loop from a worker thread.
        loop = asyncio.get_running_loop()

        class _SyncIO:
            def call(self, request: dict[str, Any]) -> dict[str, Any]:
                return asyncio.run_coroutine_threadsafe(io.call_async(request), loop).result()

        try:
            stats = await asyncio.to_thread(run_policy_loop, instruction, _SyncIO(), client,
                                            vision=self.vision, max_calls=self.max_calls, log=log)
        finally:
            log_file.close()
        (logs / "policy_stats.json").write_text(json.dumps(stats.to_dict(), indent=1, sort_keys=True) + "\n",
                                               encoding="utf-8")
        for attr, value in (("n_input_tokens", stats.input_tokens), ("n_output_tokens", stats.output_tokens)):
            if hasattr(context, attr):
                setattr(context, attr, value)
        if hasattr(context, "metadata"):
            context.metadata = {**(context.metadata or {}), "policy": stats.to_dict()}

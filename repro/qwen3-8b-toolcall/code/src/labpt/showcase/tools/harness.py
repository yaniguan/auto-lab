"""Tool-calling harness for the design and recovery showcase skills.

The policy sees the usual task prompt plus a tool description. It answers with
one tool call. The harness executes the call on the public part of the current
item and returns the tool result, which is the answer that the verifier scores.
The policy may also answer with the task JSON directly; that JSON is then
scored as before.

Tools
-----
``solve_design``
    Observable design solver (``tools.design_solver.solve_design``). Returns the
    design answer object: ``analysis``, ``next_batch``, ``rationale``.
``solve_recovery``
    Extended likelihood recovery solver (``tools.recovery_solver.solve_recovery``).
    Returns the recovery answer object: ``diagnosis``, ``affected_wells``,
    ``recovery``.

Both tools take no arguments. The harness binds the current item, so the policy
never has to copy the task input into the call, and a call cannot point at a
different item or at hidden fields.

Call format (Qwen-style tool call)::

    <tool_call>
    {"name": "solve_design", "arguments": {}}
    </tool_call>

A bare JSON object ``{"name": "solve_design", "arguments": {}}`` is accepted too.

Tool result format::

    <tool_response>
    {...answer JSON...}
    </tool_response>

Two inference modes:

* ``tool_result`` (default): the answer is the tool result itself. The episode
  ends after the tool call.
* ``copy``: the tool result is appended to the conversation and the policy
  writes the final answer, which is scored.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping
from typing import Any

from ..prompts import SYSTEM_PROMPT
from .design_solver import solve_design
from .recovery_solver import solve_recovery

TOOL_FOR_SKILL = {"design": "solve_design", "recovery": "solve_recovery"}
TOOLS: dict[str, Callable[[Mapping[str, Any]], dict[str, Any]]] = {
    "solve_design": solve_design,
    "solve_recovery": solve_recovery,
}

TOOL_DESCRIPTIONS = {
    "solve_design": {
        "type": "function",
        "function": {
            "name": "solve_design",
            "description": (
                "Fit the physical model to the measurements in the current task and return the next batch "
                "of experiments as the design answer object. Takes no arguments."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    "solve_recovery": {
        "type": "function",
        "function": {
            "name": "solve_recovery",
            "description": (
                "Diagnose the faults in the current run from its trace and return the diagnosis and recovery "
                "plan as the recovery answer object. Takes no arguments."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
}

TOOL_INSTRUCTIONS = (
    "You have one tool for this task:\n{tool_block}\n"
    "Call it by writing exactly:\n<tool_call>\n{{\"name\": \"{tool}\", \"arguments\": {{}}}}\n</tool_call>\n"
    "The tool returns the answer object for this task. Do not write the answer yourself."
)

_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def tool_system_prompt(skill: str) -> str:
    tool = TOOL_FOR_SKILL[skill]
    block = json.dumps(TOOL_DESCRIPTIONS[tool], separators=(",", ":"))
    return TOOL_INSTRUCTIONS.format(tool_block=block, tool=tool)


def tool_messages(row: Mapping[str, Any]) -> list[dict[str, str]]:
    """Task messages with the tool description appended to the system message."""
    skill = row["skill"]
    msgs = [dict(m) for m in row["messages"]]
    if msgs and msgs[0]["role"] == "system":
        msgs[0]["content"] = msgs[0]["content"] + "\n\n" + tool_system_prompt(skill)
    else:
        msgs.insert(0, {"role": "system", "content": SYSTEM_PROMPT + "\n\n" + tool_system_prompt(skill)})
    return msgs


def tool_call_text(skill: str) -> str:
    tool = TOOL_FOR_SKILL[skill]
    return "<tool_call>\n" + json.dumps({"name": tool, "arguments": {}}, separators=(",", ":")) + "\n</tool_call>"


def parse_tool_call(text: str) -> dict[str, Any] | None:
    """Return ``{"name": ..., "arguments": ...}`` if ``text`` contains a tool call, else None."""
    if not isinstance(text, str):
        return None
    m = _CALL_RE.search(text)
    payload = m.group(1) if m else None
    if payload is None:
        s = text.strip()
        if s.startswith("{") and '"name"' in s and "next_batch" not in s and "diagnosis" not in s:
            payload = s
    if payload is None:
        return None
    try:
        obj = json.loads(payload)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
        return None
    return {"name": obj["name"], "arguments": obj.get("arguments", {})}


_TOOL_CACHE: dict[tuple[str, str, str, bool, str], dict[str, Any]] = {}


def _tool_cache_key(row: Mapping[str, Any]) -> tuple[str, str, str, bool, str]:
    inp = row.get("input")
    has_v2 = isinstance(inp, Mapping) and "v2_observables" in inp
    inp_digest = hashlib.sha256(
        json.dumps(inp, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()
    return (str(row["skill"]), str(row.get("split", "")), str(row["id"]), has_v2, inp_digest)


def execute_tool(row: Mapping[str, Any], call: Mapping[str, Any]) -> dict[str, Any]:
    """Run a parsed call on the public part of ``row``. Raises ValueError for a wrong tool.

    Both tools are deterministic and take no arguments, so the result for an item
    is cached by (skill, split, id, has_v2_observables, sha256(input)). GRPO scores
    several rollouts of the same prompt, and one solver call takes several seconds.
    """
    name = call["name"]
    expected = TOOL_FOR_SKILL.get(row["skill"])
    if name != expected:
        raise ValueError(f"tool {name!r} is not available for skill {row['skill']!r}")
    key = _tool_cache_key(row)
    if key not in _TOOL_CACHE:
        _TOOL_CACHE[key] = TOOLS[name](row)
    return json.loads(json.dumps(_TOOL_CACHE[key]))


def tool_response_text(result: Mapping[str, Any]) -> str:
    return "<tool_response>\n" + json.dumps(result, separators=(",", ":")) + "\n</tool_response>"


def resolve_answer(
    row: Mapping[str, Any],
    completion: str,
    *,
    mode: str = "tool_result",
    continue_fn: Callable[[list[dict[str, str]]], str] | None = None,
) -> dict[str, Any]:
    """Turn a policy completion into the answer that the verifier scores.

    Returns ``{"answer": str | dict, "used_tool": bool, "tool": str | None, "error": str | None}``.
    """
    call = parse_tool_call(completion)
    if call is None:
        return {"answer": completion, "used_tool": False, "tool": None, "error": None}
    try:
        result = execute_tool(row, call)
    except Exception as exc:  # wrong tool or solver failure: fall back to the raw text
        return {"answer": completion, "used_tool": False, "tool": call["name"], "error": repr(exc)}
    if mode == "copy":
        if continue_fn is None:
            raise ValueError("copy mode needs continue_fn")
        msgs = tool_messages(row) + [
            {"role": "assistant", "content": completion},
            {"role": "user", "content": tool_response_text(result)},
        ]
        return {"answer": continue_fn(msgs), "used_tool": True, "tool": call["name"], "error": None}
    return {"answer": result, "used_tool": True, "tool": call["name"], "error": None}

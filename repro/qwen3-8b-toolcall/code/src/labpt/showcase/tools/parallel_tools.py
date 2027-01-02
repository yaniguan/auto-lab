"""Parallel precomputation of deterministic tool results for GRPO scoring."""
from __future__ import annotations

import multiprocessing as mp
from typing import Any

from .harness import TOOL_FOR_SKILL, _TOOL_CACHE, parse_tool_call

_POOL = None


def _solve(item: dict) -> dict:
    from .harness import TOOLS

    try:
        return {"result": TOOLS[TOOL_FOR_SKILL[item["skill"]]](item)}
    except Exception:
        return {}


def _key(row: dict) -> tuple[str, str, str]:
    return (str(row["skill"]), str(row.get("split", "")), str(row["id"]))


def precompute(rollouts: list[Any]) -> None:
    if _POOL is None:
        return
    pending = {}
    for r in rollouts:
        call = parse_tool_call(r.completion)
        if call is None:
            continue
        row = r.meta["row"]
        if call.get("name") != TOOL_FOR_SKILL.get(row["skill"]):
            continue
        k = _key(row)
        if k not in _TOOL_CACHE and k not in pending:
            pending[k] = row
    if not pending:
        return
    keys = list(pending)
    for k, out in zip(keys, _POOL.map(_solve, [pending[k] for k in keys], chunksize=1)):
        if "result" in out:
            _TOOL_CACHE[k] = out["result"]


def install(workers: int) -> None:
    global _POOL
    import posttrain.grpo as g

    _POOL = mp.get_context("fork").Pool(workers)
    original = g.score_rollouts

    def score_rollouts(rows, *args, **kwargs):
        precompute(rows)
        return original(rows, *args, **kwargs)

    g.score_rollouts = score_rollouts


def close() -> None:
    global _POOL
    if _POOL is not None:
        _POOL.terminate()
        _POOL.join()
        _POOL = None

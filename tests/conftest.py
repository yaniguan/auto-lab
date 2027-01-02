"""Shared pytest fixtures."""

import os

import pytest


@pytest.fixture
def ot_simulate():
    """Return the `opentrons.simulate` module for differential tests against the real simulator.

    Mirrors the `AUTOLAB_REQUIRE_LEAN` switch: with `AUTOLAB_REQUIRE_OPENTRONS=1` (set in the
    Opentrons CI job) a missing simulator fails instead of silently skipping, so these tests
    cannot rot unnoticed.
    """
    try:
        import opentrons.simulate as ot_sim
    except Exception as exc:  # pragma: no cover - exercised only without the extra installed
        reason = f"opentrons>=8.8,<8.9 extra not installed (pip install -e '.[dev,opentrons]'): {exc}"
        if os.environ.get("AUTOLAB_REQUIRE_OPENTRONS") == "1":
            pytest.fail(f"{reason} (AUTOLAB_REQUIRE_OPENTRONS=1)", pytrace=False)
        pytest.skip(reason)
    return ot_sim


@pytest.fixture(autouse=True)
def _llm_model_env(monkeypatch):
    """LLM backends need an explicit model; tests use a neutral placeholder name."""
    monkeypatch.setenv("LLM_MODEL", "test-model")


@pytest.fixture(autouse=True)
def _isolated_mcp_state(monkeypatch, tmp_path):
    """The MCP gate persists consumed nonces by default; give every test its own state file."""
    monkeypatch.setenv("AUTOLAB_MCP_STATE_PATH", str(tmp_path / "lean_mcp_state.json"))

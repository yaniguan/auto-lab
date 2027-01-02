"""Shared helper: issue real Lean kernel receipts for MCP envelope tests."""

from __future__ import annotations

import os
from typing import Any

import pytest

from autolab.rehearsal.gate.mcp_gate import LeanKernelReceipt, issue_lean_kernel_receipt
from autolab.rehearsal.gate.trust_regime import find_autolab_lean_binary

RECEIPT_PIP_MIN = 10
RECEIPT_PIP_MAX = 3000
RECEIPT_WELLS: tuple[dict[str, Any], ...] = (
    {"wellId": 1, "vol": 2000, "cap": 3000, "deadVol": 50, "soluteAmt": 0,
     "hasBuffer": True, "hasSample": False, "frozen": False, "sealed": False},
    {"wellId": 2, "vol": 0, "cap": 3000, "deadVol": 50, "soluteAmt": 0,
     "hasBuffer": False, "hasSample": False, "frozen": False, "sealed": False},
)
RECEIPT_STEPS: tuple[tuple[Any, ...], ...] = (("pick",), ("xfer", 1, 2, 1000), ("drop",))


def require_lean_binary() -> None:
    if find_autolab_lean_binary() is None:
        reason = "autolab-lean binary not built (run `lake build` in lean/)"
        if os.environ.get("AUTOLAB_REQUIRE_LEAN") == "1":
            pytest.fail(f"{reason} (AUTOLAB_REQUIRE_LEAN=1)", pytrace=False)
        pytest.skip(reason)


def kernel_receipt(protocol: Any = None, *, protocol_sha256: str | None = None) -> LeanKernelReceipt:
    """Rehearse a minimal valid transfer in the compiled Lean kernel, bound to `protocol`."""
    require_lean_binary()
    receipt = issue_lean_kernel_receipt(
        protocol,
        protocol_sha256=protocol_sha256,
        pip_min=RECEIPT_PIP_MIN,
        pip_max=RECEIPT_PIP_MAX,
        wells=RECEIPT_WELLS,
        steps=RECEIPT_STEPS,
    )
    assert receipt.kernel_verified, receipt
    return receipt


def receipt_factory(protocol_sha256: str) -> LeanKernelReceipt:
    """`lean_kernel_receipt_factory` for `compile_with_mcp_envelope`."""
    return kernel_receipt(protocol_sha256=protocol_sha256)

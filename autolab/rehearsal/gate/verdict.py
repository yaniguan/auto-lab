"""Common verification verdict dataclass across SQL, Lean 4, and protocol checkers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class VerifyVerdict:
    """Unified mechanical gate decision across all `lab-verify` domains."""

    passed: bool
    layer: str | None
    reason: str
    diagnostics: list[str] = field(default_factory=list)
    # True only when the Lean kernel actually type-checked the artifact (never for static-only runs).
    kernel_verified: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "layer": self.layer,
            "reason": self.reason,
            "diagnostics": list(self.diagnostics),
            "kernel_verified": self.kernel_verified,
        }


Verdict = VerifyVerdict

"""Backwards-compatible re-export of ``autolab.rehearsal.gate.trust_regime``."""

from __future__ import annotations

from autolab.rehearsal.gate import trust_regime as _impl

globals().update({k: v for k, v in vars(_impl).items() if not k.startswith("__")})
__all__ = [k for k in vars(_impl) if not k.startswith("_")]

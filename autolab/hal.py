"""Backwards-compatible re-export of ``autolab.hardware.hal``."""

from __future__ import annotations

from autolab.hardware import hal as _impl

globals().update({k: v for k, v in vars(_impl).items() if not k.startswith("__")})
__all__ = [k for k in vars(_impl) if not k.startswith("_")]

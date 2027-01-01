"""Canonical JSON and hashing helpers shared by every cross-experiment memory module.

All hashes in this package are SHA-256 over strict RFC-8259 canonical JSON: sorted keys,
compact separators, UTF-8, and ``allow_nan=False`` so that ``NaN``/``Infinity`` can never
enter a hashed record (the same convention as ``autolab.decision.attrib.ledger``).
"""

from __future__ import annotations

import copy
import hashlib
import hmac
import json
from typing import Any

SCHEMA_VERSION = "autolab-memory/v2"
ZERO_HASH = "0" * 64


def canonical_json(obj: Any) -> str:
    """Serialize ``obj`` as canonical JSON; raises ``ValueError`` on non-finite floats."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def canonical_bytes(obj: Any) -> bytes:
    return canonical_json(obj).encode("utf-8")


def sha256_hex(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def digest(obj: Any) -> str:
    """SHA-256 hex digest of the canonical JSON encoding of ``obj``."""
    return sha256_hex(canonical_bytes(obj))


def hmac_hex(key: bytes, message: bytes) -> str:
    return hmac.new(key, message, hashlib.sha256).hexdigest()


def constant_time_equal(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


def json_copy(obj: Any) -> Any:
    """Deep copy restricted to JSON values; rejects anything that is not canonical JSON."""
    return json.loads(canonical_json(obj))


def deep_copy(obj: Any) -> Any:
    return copy.deepcopy(obj)


def is_hex64(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)

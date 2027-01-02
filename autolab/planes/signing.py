"""Ed25519 envelope signing for the Governance Plane and verification for the Actuation Plane.

Reuses the Ed25519 helpers of ``autolab.rehearsal.gate.mcp_gate`` (``cryptography``
when installed, otherwise the pure-Python RFC 8032 fallback). The asymmetric split is
the point: the Actuation Plane only ever holds a public key, so it can verify
envelopes but cannot mint them. The Proposal Plane never imports this module.
"""

from __future__ import annotations

import hashlib
import re

from autolab.rehearsal.gate.mcp_gate import (
    ed25519_public_key_from_private,
    ed25519_sign,
    ed25519_verify,
    generate_ed25519_keypair,
)

_PUB_HEX_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_SIG_HEX_RE = re.compile(r"\A[0-9a-f]{128}\Z")


def key_id_for_public_key(public_key_hex: str) -> str:
    """Short, stable identifier of a verifying key (first 16 hex chars of its SHA-256)."""
    if type(public_key_hex) is not str or not _PUB_HEX_RE.fullmatch(public_key_hex):
        raise ValueError("public key must be 64 lowercase hex characters")
    return hashlib.sha256(bytes.fromhex(public_key_hex)).hexdigest()[:16]


class EnvelopeSigningKey:
    """Private Ed25519 signing key. Held only by the Governance Plane."""

    __slots__ = ("__seed", "__public_key_hex")

    def __init__(self, seed: bytes | None = None) -> None:
        if seed is None:
            seed, _pub = generate_ed25519_keypair(as_hex=False)
        if type(seed) is not bytes or len(seed) != 32:
            raise ValueError("Ed25519 seed must be 32 bytes")
        self.__seed = seed
        self.__public_key_hex = str(ed25519_public_key_from_private(seed, as_hex=True))

    @property
    def public_key_hex(self) -> str:
        return self.__public_key_hex

    @property
    def key_id(self) -> str:
        return key_id_for_public_key(self.__public_key_hex)

    def verify_key(self) -> "EnvelopeVerifyKey":
        return EnvelopeVerifyKey(self.__public_key_hex)

    def sign(self, message: bytes) -> str:
        return ed25519_sign(self.__seed, message)

    def __repr__(self) -> str:
        return f"EnvelopeSigningKey(key_id={self.key_id!r}, seed=<redacted>)"

    def __reduce__(self):  # pragma: no cover - defensive
        raise TypeError("EnvelopeSigningKey cannot be pickled")


class EnvelopeVerifyKey:
    """Public Ed25519 verifying key. Held by the Actuation Plane."""

    __slots__ = ("__public_key_hex",)

    def __init__(self, public_key_hex: str) -> None:
        if type(public_key_hex) is not str or not _PUB_HEX_RE.fullmatch(public_key_hex):
            raise ValueError("public key must be 64 lowercase hex characters")
        self.__public_key_hex = public_key_hex

    @property
    def public_key_hex(self) -> str:
        return self.__public_key_hex

    @property
    def key_id(self) -> str:
        return key_id_for_public_key(self.__public_key_hex)

    def verify(self, message: bytes, signature_hex: str) -> bool:
        if type(signature_hex) is not str or not _SIG_HEX_RE.fullmatch(signature_hex):
            return False
        try:
            return bool(ed25519_verify(self.__public_key_hex, message, signature_hex))
        except Exception:
            return False

    def __repr__(self) -> str:
        return f"EnvelopeVerifyKey(key_id={self.key_id!r})"


__all__ = ["EnvelopeSigningKey", "EnvelopeVerifyKey", "key_id_for_public_key"]

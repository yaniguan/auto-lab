"""Per-partition encryption at rest using only the standard library.

Construction: HMAC-SHA256 as a PRF in counter mode for the keystream, then encrypt-then-MAC
with a separate HMAC-SHA256 key over ``nonce || aad || ciphertext``. Keys are derived per
``(tenant_id, project_id)`` from a store master key, so each project directory has its own key.

This is deliberately small and dependency-free. It provides confidentiality and integrity for
files at rest under the usual PRF assumption on HMAC-SHA256; a production deployment should
swap in a vetted AEAD (for example AES-GCM from ``cryptography``) behind the same interface.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
from typing import Mapping

from autolab.cross_memory.errors import IntegrityError

NONCE_BYTES = 16
_BLOCK = 32


def derive_key(master_key: bytes, *labels: str) -> bytes:
    if not isinstance(master_key, (bytes, bytearray)) or len(master_key) < 16:
        raise ValueError("master_key must be at least 16 bytes")
    info = "autolab-memory/v2|kdf|" + "|".join(labels)
    return hmac.new(bytes(master_key), info.encode("utf-8"), hashlib.sha256).digest()


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text.encode("ascii"))


class PayloadCipher:
    def __init__(self, key: bytes) -> None:
        self._enc = hmac.new(key, b"enc", hashlib.sha256).digest()
        self._mac = hmac.new(key, b"mac", hashlib.sha256).digest()

    def __reduce__(self):
        raise TypeError("PayloadCipher cannot be serialized")

    def _keystream(self, nonce: bytes, length: int) -> bytes:
        out = bytearray()
        counter = 0
        while len(out) < length:
            out += hmac.new(self._enc, nonce + counter.to_bytes(8, "big"), hashlib.sha256).digest()
            counter += 1
        return bytes(out[:length])

    def _tag(self, nonce: bytes, aad: bytes, ct: bytes) -> bytes:
        msg = nonce + len(aad).to_bytes(8, "big") + aad + ct
        return hmac.new(self._mac, msg, hashlib.sha256).digest()

    def seal(self, plaintext: bytes, aad: bytes) -> dict[str, str]:
        nonce = os.urandom(NONCE_BYTES)
        ct = bytes(a ^ b for a, b in zip(plaintext, self._keystream(nonce, len(plaintext))))
        return {"nonce": _b64(nonce), "ct": _b64(ct), "tag": _b64(self._tag(nonce, aad, ct))}

    def open(self, box: Mapping[str, str], aad: bytes) -> bytes:
        try:
            nonce, ct, tag = _unb64(box["nonce"]), _unb64(box["ct"]), _unb64(box["tag"])
        except Exception:
            raise IntegrityError("malformed ciphertext box") from None
        if len(nonce) != NONCE_BYTES or not hmac.compare_digest(tag, self._tag(nonce, aad, ct)):
            raise IntegrityError("ciphertext authentication failed")
        return bytes(a ^ b for a, b in zip(ct, self._keystream(nonce, len(ct))))

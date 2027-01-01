"""Exceptions raised by the cross-experiment memory layer."""

from __future__ import annotations


class AccessDenied(PermissionError):
    """A read or write was refused. Unknown and forbidden records produce the same denial."""


class IntegrityError(Exception):
    """A hash chain, record hash, partition label, or ciphertext failed verification."""


class ReceiptError(PermissionError):
    """A Tier 3 write was attempted without a valid, unspent promotion-gate receipt."""

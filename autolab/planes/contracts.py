"""Typed wire contracts shared by the Proposal, Governance, and Actuation planes.

This module is deliberately standard-library only. It is loaded inside the
sandboxed proposer process, so it must never import ``autolab.hardware``, a HAL
transport, or any signing helper. Signing and signature verification live in
``autolab.planes.signing`` (Governance and Actuation only).

Contracts:

- ``ProposalPacket``: the only thing the Proposal Plane may emit. The protocol is
  carried as canonical JSON text and pinned by ``protocol_sha256``.
- ``SafetyVerdict``: the only feedback returned to the Proposal Plane.
- ``ExecutionBounds`` / ``CapabilityEnvelope``: the only thing that may cross from
  Governance to Actuation. An envelope is bound to one proposal id and one
  protocol hash, carries a single-use nonce and an expiry, and is signed by the
  Governance Plane key.

Every contract validates itself on construction, and ``from_dict`` rejects
unknown fields, missing fields, and wrong types. A ``ProposalPacket`` whose
declared ``protocol_sha256`` does not match its payload cannot be constructed.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
import hashlib
import json
import math
import re
from typing import Any, Mapping

PROPOSAL_SCHEMA_VERSION = "autolab.proposal/v1"
VERDICT_SCHEMA_VERSION = "autolab.safety_verdict/v1"
ENVELOPE_SCHEMA_VERSION = "autolab.capability_envelope/v1"
PROTOCOL_FORMAT_OPLIST_V1 = "autolab.oplist/v1"
SUPPORTED_PROTOCOL_FORMATS = frozenset({PROTOCOL_FORMAT_OPLIST_V1})

REVERSIBILITY_TAGS = frozenset({"reversible", "partially_reversible", "irreversible"})
VERDICT_DECISIONS = frozenset({"allow", "deny"})

MAX_PROTOCOL_JSON_BYTES = 1_000_000
MAX_MECHANISM_CHARS = 8192
MAX_SOLVER_RECEIPTS = 64
MAX_RECEIPT_JSON_BYTES = 65_536
MAX_WITNESS_CHARS = 4096

ENVELOPE_SIGNING_DOMAIN = b"autolab.capability_envelope/v1\n"

_ID_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._:\-]{0,127}\Z")
_CODE_RE = re.compile(r"\A[a-z0-9][a-z0-9_.:\-]{0,127}\Z")
_SHA256_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_NONCE_RE = re.compile(r"\A[0-9a-f]{32}\Z")
_KEY_ID_RE = re.compile(r"\A[0-9a-f]{16}\Z")
_SIG_RE = re.compile(r"\A[0-9a-f]{128}\Z")


class ContractViolation(ValueError):
    """A wire object does not satisfy its contract. ``code`` is a stable machine-readable tag."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


# ---------------------------------------------------------------------------
# Canonical JSON and hashing
# ---------------------------------------------------------------------------


def _check_utf8_str(value: str, path: str) -> None:
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise ContractViolation("invalid_unicode", f"{path} contains lone UTF-16 surrogate") from None


def _check_json_value(value: Any, path: str) -> None:
    """Accept only plain JSON values: dict with str keys, list, str, int, finite float, bool, None."""
    t = type(value)
    if value is None or t is bool or t is int:
        return
    if t is str:
        _check_utf8_str(value, path)
        return
    if t is float:
        if not math.isfinite(value):
            raise ContractViolation("non_finite_number", f"{path} is {value!r}")
        return
    if t is list:
        for i, item in enumerate(value):
            _check_json_value(item, f"{path}[{i}]")
        return
    if t is dict:
        for k, v in value.items():
            if type(k) is not str:
                raise ContractViolation("non_string_key", f"{path} has key {k!r}")
            _check_utf8_str(k, f"{path}.<key>")
            _check_json_value(v, f"{path}.{k}")
        return
    raise ContractViolation("non_json_value", f"{path} has type {t.__name__}")


def canonical_json(value: Any) -> str:
    """Serialize a plain JSON value to its canonical text form (sorted keys, no whitespace)."""
    _check_json_value(value, "$")
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_hex(data: str | bytes) -> str:
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()


def parse_canonical_json(text: str, *, what: str = "payload") -> Any:
    """Parse JSON text and require that it is already in canonical form."""
    if type(text) is not str:
        raise ContractViolation("wrong_type", f"{what} must be str, got {type(text).__name__}")
    try:
        value = json.loads(text, parse_constant=_reject_constant)
    except (ValueError, RecursionError) as exc:
        raise ContractViolation("invalid_json", f"{what}: {exc}") from None
    if canonical_json(value) != text:
        raise ContractViolation("non_canonical_json", f"{what} is not in canonical JSON form")
    return value


def _reject_constant(name: str) -> Any:
    raise ValueError(f"JSON constant {name} is not allowed")


def protocol_sha256(protocol: Any) -> str:
    """SHA-256 over the canonical JSON text of a protocol value."""
    return sha256_hex(canonical_json(protocol))


def protocol_sha256_of_text(protocol_json: str) -> str:
    """Re-derive the protocol hash from presented text (parsed, re-canonicalized, then hashed)."""
    return protocol_sha256(parse_canonical_json(protocol_json, what="protocol_json"))


# ---------------------------------------------------------------------------
# Field validators
# ---------------------------------------------------------------------------


def _require_type(name: str, value: Any, *types: type) -> None:
    # Exact type match: bool is not accepted where int or float is expected.
    if type(value) not in types:
        expected = "|".join(t.__name__ for t in types)
        raise ContractViolation("wrong_type", f"{name} must be {expected}, got {type(value).__name__}")


def _require_id(name: str, value: Any) -> None:
    _require_type(name, value, str)
    if not _ID_RE.fullmatch(value):
        raise ContractViolation("invalid_identifier", f"{name}={value!r}")


def _require_re(name: str, value: Any, pattern: re.Pattern[str], code: str) -> None:
    _require_type(name, value, str)
    if not pattern.fullmatch(value):
        raise ContractViolation(code, f"{name}={value!r}")


def _require_timestamp(name: str, value: Any) -> None:
    _require_type(name, value, int, float)
    if not math.isfinite(float(value)) or value < 0:
        raise ContractViolation("invalid_timestamp", f"{name}={value!r}")


def _require_exact_keys(cls_name: str, data: Any, expected: frozenset[str]) -> None:
    if type(data) is not dict:
        raise ContractViolation("wrong_type", f"{cls_name} must be a dict, got {type(data).__name__}")
    keys = set(data)
    unknown = sorted(keys - expected)
    missing = sorted(expected - keys)
    if unknown:
        raise ContractViolation("unknown_fields", f"{cls_name} has unknown fields {unknown}")
    if missing:
        raise ContractViolation("missing_fields", f"{cls_name} is missing fields {missing}")


def _field_names(cls: type) -> frozenset[str]:
    return frozenset(f.name for f in fields(cls))


# ---------------------------------------------------------------------------
# ProposalPacket
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ProposalPacket:
    """A typed, hash-pinned protocol proposal. The only output of the Proposal Plane.

    ``protocol_json`` is canonical JSON text; ``protocol_sha256`` must equal its
    SHA-256. ``solver_receipts`` is a tuple of canonical JSON object strings (for
    example solver or planner certificates); Governance treats them as claims, not
    as evidence. Use ``ProposalPacket.build`` to construct one from a Python value.
    """

    schema_version: str
    proposal_id: str
    partition_key: str
    protocol_format: str
    protocol_json: str
    protocol_sha256: str
    stated_mechanism: str
    solver_receipts: tuple[str, ...]
    reversibility: str
    proposer_id: str
    created_at: float

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.schema_version != PROPOSAL_SCHEMA_VERSION:
            raise ContractViolation("unsupported_schema_version", f"schema_version={self.schema_version!r}")
        _require_id("proposal_id", self.proposal_id)
        _require_id("partition_key", self.partition_key)
        _require_id("proposer_id", self.proposer_id)
        _require_type("protocol_format", self.protocol_format, str)
        if self.protocol_format not in SUPPORTED_PROTOCOL_FORMATS:
            raise ContractViolation("unsupported_protocol_format", f"protocol_format={self.protocol_format!r}")
        _require_type("protocol_json", self.protocol_json, str)
        _check_utf8_str(self.protocol_json, "protocol_json")
        if len(self.protocol_json.encode("utf-8")) > MAX_PROTOCOL_JSON_BYTES:
            raise ContractViolation("payload_too_large", "protocol_json exceeds size limit")
        parse_canonical_json(self.protocol_json, what="protocol_json")
        _require_re("protocol_sha256", self.protocol_sha256, _SHA256_RE, "invalid_sha256")
        actual = sha256_hex(self.protocol_json)
        if actual != self.protocol_sha256:
            raise ContractViolation(
                "protocol_hash_mismatch",
                f"declared {self.protocol_sha256} but payload hashes to {actual}",
            )
        _require_type("stated_mechanism", self.stated_mechanism, str)
        _check_utf8_str(self.stated_mechanism, "stated_mechanism")
        if len(self.stated_mechanism) > MAX_MECHANISM_CHARS:
            raise ContractViolation("mechanism_too_long", "stated_mechanism exceeds size limit")
        _require_type("solver_receipts", self.solver_receipts, tuple)
        if len(self.solver_receipts) > MAX_SOLVER_RECEIPTS:
            raise ContractViolation("too_many_receipts", f"{len(self.solver_receipts)} solver receipts")
        for i, receipt in enumerate(self.solver_receipts):
            _require_type(f"solver_receipts[{i}]", receipt, str)
            _check_utf8_str(receipt, f"solver_receipts[{i}]")
            if len(receipt.encode("utf-8")) > MAX_RECEIPT_JSON_BYTES:
                raise ContractViolation("receipt_too_large", f"solver_receipts[{i}] exceeds size limit")
            if type(parse_canonical_json(receipt, what=f"solver_receipts[{i}]")) is not dict:
                raise ContractViolation("wrong_type", f"solver_receipts[{i}] must encode a JSON object")
        _require_type("reversibility", self.reversibility, str)
        if self.reversibility not in REVERSIBILITY_TAGS:
            raise ContractViolation("invalid_reversibility", f"reversibility={self.reversibility!r}")
        _require_timestamp("created_at", self.created_at)

    @classmethod
    def build(
        cls,
        *,
        proposal_id: str,
        partition_key: str,
        protocol: Any,
        stated_mechanism: str,
        proposer_id: str,
        created_at: float,
        reversibility: str = "irreversible",
        solver_receipts: tuple[Mapping[str, Any], ...] | list[Mapping[str, Any]] = (),
        protocol_format: str = PROTOCOL_FORMAT_OPLIST_V1,
    ) -> "ProposalPacket":
        """Canonicalize ``protocol`` and the receipts, pin the hash, and validate."""
        text = canonical_json(protocol)
        receipts = tuple(canonical_json(dict(r)) if isinstance(r, Mapping) else canonical_json(r) for r in solver_receipts)
        return cls(
            schema_version=PROPOSAL_SCHEMA_VERSION,
            proposal_id=proposal_id,
            partition_key=partition_key,
            protocol_format=protocol_format,
            protocol_json=text,
            protocol_sha256=sha256_hex(text),
            stated_mechanism=stated_mechanism,
            solver_receipts=receipts,
            reversibility=reversibility,
            proposer_id=proposer_id,
            created_at=created_at,
        )

    def protocol(self) -> Any:
        """Return a fresh parsed copy of the protocol payload."""
        return json.loads(self.protocol_json)

    def to_dict(self) -> dict[str, Any]:
        out = {f.name: getattr(self, f.name) for f in fields(self)}
        out["solver_receipts"] = list(self.solver_receipts)
        return out

    def to_wire(self) -> bytes:
        return canonical_json(self.to_dict()).encode("utf-8")

    @classmethod
    def from_dict(cls, data: Any) -> "ProposalPacket":
        _require_exact_keys("ProposalPacket", data, _field_names(cls))
        receipts = data["solver_receipts"]
        _require_type("solver_receipts", receipts, list, tuple)
        return cls(**{**data, "solver_receipts": tuple(receipts)})

    @classmethod
    def from_wire(cls, raw: bytes | str) -> "ProposalPacket":
        text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw
        try:
            data = json.loads(text, parse_constant=_reject_constant)
        except (ValueError, RecursionError) as exc:
            raise ContractViolation("invalid_json", f"ProposalPacket wire: {exc}") from None
        return cls.from_dict(data)


# ---------------------------------------------------------------------------
# SafetyVerdict
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SafetyVerdict:
    """The only feedback returned to the Proposal Plane.

    It names the decision, the first layer that failed, stable violation codes, and
    a counterexample witness. It never carries an envelope, a key, or a handle.
    """

    schema_version: str
    proposal_id: str
    protocol_sha256: str
    decision: str
    failed_layer: str | None
    violation_codes: tuple[str, ...]
    counterexample_witness: str | None
    checks_passed: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.schema_version != VERDICT_SCHEMA_VERSION:
            raise ContractViolation("unsupported_schema_version", f"schema_version={self.schema_version!r}")
        _require_type("proposal_id", self.proposal_id, str)
        _require_type("protocol_sha256", self.protocol_sha256, str)
        _require_type("decision", self.decision, str)
        if self.decision not in VERDICT_DECISIONS:
            raise ContractViolation("invalid_decision", f"decision={self.decision!r}")
        _require_type("violation_codes", self.violation_codes, tuple)
        for c in self.violation_codes:
            _require_re("violation_code", c, _CODE_RE, "invalid_violation_code")
        _require_type("checks_passed", self.checks_passed, tuple)
        for c in self.checks_passed:
            _require_type("checks_passed[]", c, str)
        if self.decision == "allow":
            if self.failed_layer is not None or self.violation_codes or self.counterexample_witness is not None:
                raise ContractViolation("inconsistent_verdict", "an allow verdict cannot carry a failure")
        else:
            _require_type("failed_layer", self.failed_layer, str)
            if not self.failed_layer.strip() or "\n" in self.failed_layer or "\r" in self.failed_layer:
                raise ContractViolation("inconsistent_verdict", "a deny verdict needs a non-empty failed_layer")
            if not self.violation_codes:
                raise ContractViolation("inconsistent_verdict", "a deny verdict needs at least one violation code")
            if self.counterexample_witness is not None:
                _require_type("counterexample_witness", self.counterexample_witness, str)
                _check_utf8_str(self.counterexample_witness, "counterexample_witness")

    @property
    def allowed(self) -> bool:
        return self.decision == "allow"

    @classmethod
    def allow(cls, proposal_id: str, protocol_sha256: str, checks_passed: tuple[str, ...]) -> "SafetyVerdict":
        return cls(VERDICT_SCHEMA_VERSION, proposal_id, protocol_sha256, "allow", None, (), None, checks_passed)

    @classmethod
    def deny(
        cls,
        proposal_id: str,
        protocol_sha256: str,
        failed_layer: str,
        violation_codes: tuple[str, ...] | list[str],
        witness: str | None,
        checks_passed: tuple[str, ...] = (),
    ) -> "SafetyVerdict":
        _require_type("failed_layer", failed_layer, str)
        if not failed_layer.strip() or "\n" in failed_layer or "\r" in failed_layer:
            raise ContractViolation("inconsistent_verdict", "a deny verdict needs a non-empty failed_layer")
        if isinstance(violation_codes, (str, bytes)):
            raise ContractViolation(
                "wrong_type",
                "violation_codes must be a sequence of codes, not a bare string",
            )
        codes = tuple(_sanitize_code(c) for c in violation_codes) or ("denied",)
        if witness is not None:
            _require_type("counterexample_witness", witness, str)
            if len(witness) > MAX_WITNESS_CHARS:
                witness = witness[: MAX_WITNESS_CHARS - 3] + "..."
            try:
                witness.encode("utf-8")
            except UnicodeEncodeError:
                witness = witness.encode("utf-8", errors="replace").decode("utf-8")
        return cls(
            VERDICT_SCHEMA_VERSION,
            proposal_id if type(proposal_id) is str else "",
            protocol_sha256 if type(protocol_sha256) is str else "",
            "deny",
            failed_layer,
            codes,
            witness,
            tuple(checks_passed),
        )

    def to_dict(self) -> dict[str, Any]:
        out = {f.name: getattr(self, f.name) for f in fields(self)}
        out["violation_codes"] = list(self.violation_codes)
        out["checks_passed"] = list(self.checks_passed)
        return out

    @classmethod
    def from_dict(cls, data: Any) -> "SafetyVerdict":
        _require_exact_keys("SafetyVerdict", data, _field_names(cls))
        _require_type("violation_codes", data["violation_codes"], list, tuple)
        _require_type("checks_passed", data["checks_passed"], list, tuple)
        return cls(
            **{
                **data,
                "violation_codes": tuple(data["violation_codes"]),
                "checks_passed": tuple(data["checks_passed"]),
            }
        )


def _sanitize_code(code: Any) -> str:
    text = str(code).strip().lower()
    text = re.sub(r"[^a-z0-9_.:\-]+", "_", text).strip("_.:-") or "denied"
    return text[:128]


# ---------------------------------------------------------------------------
# ExecutionBounds and CapabilityEnvelope
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ExecutionBounds:
    """Capability limits the Actuation Plane enforces on the compiled command stream."""

    max_commands: int
    allowed_ops: tuple[str, ...]
    max_total_aspirate_ul: float
    min_volume_ul: float
    max_volume_ul: float

    def __post_init__(self) -> None:
        _require_type("max_commands", self.max_commands, int)
        if self.max_commands < 0:
            raise ContractViolation("invalid_bounds", "max_commands < 0")
        _require_type("allowed_ops", self.allowed_ops, tuple)
        for op in self.allowed_ops:
            _require_re("allowed_ops[]", op, _CODE_RE, "invalid_bounds")
        if list(self.allowed_ops) != sorted(set(self.allowed_ops)):
            raise ContractViolation("invalid_bounds", "allowed_ops must be sorted and unique")
        for name in ("max_total_aspirate_ul", "min_volume_ul", "max_volume_ul"):
            v = getattr(self, name)
            _require_type(name, v, int, float)
            if not math.isfinite(float(v)) or v < 0:
                raise ContractViolation("invalid_bounds", f"{name}={v!r}")
        if self.min_volume_ul > self.max_volume_ul:
            raise ContractViolation("invalid_bounds", "min_volume_ul > max_volume_ul")

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_commands": self.max_commands,
            "allowed_ops": list(self.allowed_ops),
            "max_total_aspirate_ul": self.max_total_aspirate_ul,
            "min_volume_ul": self.min_volume_ul,
            "max_volume_ul": self.max_volume_ul,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "ExecutionBounds":
        _require_exact_keys("ExecutionBounds", data, _field_names(cls))
        _require_type("allowed_ops", data["allowed_ops"], list, tuple)
        return cls(**{**data, "allowed_ops": tuple(data["allowed_ops"])})


@dataclass(frozen=True, slots=True)
class CapabilityEnvelope:
    """A signed, single-use, expiring permission to run exactly one protocol.

    The signature covers ``signing_message()``: every field except ``signature``,
    in canonical JSON, prefixed with a domain separator. Construction validates
    shape only; signature, binding, nonce, and expiry are checked by the Actuation
    Plane at the moment of use.
    """

    schema_version: str
    envelope_id: str
    proposal_id: str
    partition_key: str
    protocol_sha256: str
    bounds: ExecutionBounds
    nonce: str
    issued_at: float
    expires_at: float
    issuer_key_id: str
    signature: str

    def __post_init__(self) -> None:
        if self.schema_version != ENVELOPE_SCHEMA_VERSION:
            raise ContractViolation("unsupported_schema_version", f"schema_version={self.schema_version!r}")
        _require_id("envelope_id", self.envelope_id)
        _require_id("proposal_id", self.proposal_id)
        _require_id("partition_key", self.partition_key)
        _require_re("protocol_sha256", self.protocol_sha256, _SHA256_RE, "invalid_sha256")
        if type(self.bounds) is not ExecutionBounds:
            raise ContractViolation("wrong_type", "bounds must be ExecutionBounds")
        _require_re("nonce", self.nonce, _NONCE_RE, "invalid_nonce")
        _require_timestamp("issued_at", self.issued_at)
        _require_timestamp("expires_at", self.expires_at)
        if self.expires_at <= self.issued_at:
            raise ContractViolation("invalid_validity_window", "expires_at <= issued_at")
        _require_re("issuer_key_id", self.issuer_key_id, _KEY_ID_RE, "invalid_key_id")
        _require_re("signature", self.signature, _SIG_RE, "invalid_signature_encoding")

    def unsigned_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "envelope_id": self.envelope_id,
            "proposal_id": self.proposal_id,
            "partition_key": self.partition_key,
            "protocol_sha256": self.protocol_sha256,
            "bounds": self.bounds.to_dict(),
            "nonce": self.nonce,
            "issued_at": self.issued_at,
            "expires_at": self.expires_at,
            "issuer_key_id": self.issuer_key_id,
        }

    def signing_message(self) -> bytes:
        return envelope_signing_message(self.unsigned_dict())

    def to_dict(self) -> dict[str, Any]:
        return {**self.unsigned_dict(), "signature": self.signature}

    @classmethod
    def from_dict(cls, data: Any) -> "CapabilityEnvelope":
        _require_exact_keys("CapabilityEnvelope", data, _field_names(cls))
        return cls(**{**data, "bounds": ExecutionBounds.from_dict(data["bounds"])})


def envelope_signing_message(unsigned: Mapping[str, Any]) -> bytes:
    """Domain-separated canonical bytes that the Governance key signs."""
    return ENVELOPE_SIGNING_DOMAIN + canonical_json(dict(unsigned)).encode("utf-8")


__all__ = [
    "ENVELOPE_SCHEMA_VERSION",
    "PROPOSAL_SCHEMA_VERSION",
    "PROTOCOL_FORMAT_OPLIST_V1",
    "REVERSIBILITY_TAGS",
    "SUPPORTED_PROTOCOL_FORMATS",
    "VERDICT_SCHEMA_VERSION",
    "CapabilityEnvelope",
    "ContractViolation",
    "ExecutionBounds",
    "ProposalPacket",
    "SafetyVerdict",
    "canonical_json",
    "envelope_signing_message",
    "parse_canonical_json",
    "protocol_sha256",
    "protocol_sha256_of_text",
    "sha256_hex",
]

"""Actuation Plane: the only plane that holds a HAL controller.

``ActuationPlane.execute(envelope, protocol_json)`` dispatches commands only if,
in this order:

1. ``envelope`` is an exact ``CapabilityEnvelope`` (a ``ProposalPacket``, a dict, or
   any other object is rejected) and re-validates against its contract;
2. its ``issuer_key_id`` names the configured Governance verifying key and its
   Ed25519 signature verifies over the canonical envelope body;
3. the current time lies inside ``[issued_at - skew, expires_at)``;
4. its nonce has never been used (the nonce is consumed here, before execution,
   so a signed envelope is single-use even if a later step fails);
5. the SHA-256 of the presented ``protocol_json`` (re-canonicalized) equals the
   envelope's ``protocol_sha256``;
6. the compiled HAL command stream stays within the envelope ``bounds``.

Every rejection returns an ``ActuationReceipt`` with ``commands_executed == 0``
and zero transport calls. The HAL controller and transport are held in
name-mangled private attributes and are never returned. Without an explicit
transport, a ``SimHalTransport`` is used so nothing touches real hardware.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import time
from typing import Any, Callable

from autolab.hardware.hal import (
    HalTransport,
    HalTransportError,
    HardwareSafetyError,
    HardwareState,
    RobotHalController,
    SimHalTransport,
)

from .contracts import CapabilityEnvelope, ContractViolation, protocol_sha256_of_text
from .hal_binding import ProtocolCompileError, bounds_violation, build_planes_deck, compile_oplist, default_pipette
from .signing import EnvelopeVerifyKey

DEFAULT_CLOCK_SKEW_S = 2.0


@dataclass(frozen=True, slots=True)
class ActuationReceipt:
    """Outcome of one ``ActuationPlane.execute`` call."""

    status: str  # "executed" | "rejected" | "hal_interlock"
    reason_code: str
    detail: str
    envelope_id: str | None
    proposal_id: str | None
    protocol_sha256: str | None
    commands_executed: int

    @property
    def executed(self) -> bool:
        return self.status == "executed"


class ActuationPlane:
    """Verifies capability envelopes and dispatches bound protocols to a private HAL controller."""

    __slots__ = ("__hal", "__verify_key", "__used_nonces", "__clock", "__skew_s", "__receipts", "__reset_deck")

    def __init__(
        self,
        verify_key: EnvelopeVerifyKey,
        *,
        transport: HalTransport | None = None,
        clock: Callable[[], float] = time.time,
        clock_skew_s: float = DEFAULT_CLOCK_SKEW_S,
        reset_deck_before_run: bool = True,
    ) -> None:
        if type(verify_key) is not EnvelopeVerifyKey:
            raise TypeError("ActuationPlane requires an EnvelopeVerifyKey (public key only)")
        if not (0.0 <= float(clock_skew_s) <= 30.0):
            raise ValueError("clock_skew_s must be within [0, 30] seconds")
        self.__verify_key = verify_key
        self.__hal = RobotHalController(
            transport if transport is not None else SimHalTransport(),
            build_planes_deck(),
            pipette=default_pipette(),
        )
        self.__used_nonces: set[str] = set()
        self.__clock = clock
        self.__skew_s = float(clock_skew_s)
        self.__receipts: list[ActuationReceipt] = []
        self.__reset_deck = bool(reset_deck_before_run)

    # -- read-only observability (plain values only, never handles) --------

    @property
    def executed_count(self) -> int:
        """Total HAL commands dispatched to the transport over this plane's lifetime."""
        return int(self.__hal.executed_count)

    @property
    def hal_state(self) -> str:
        return str(self.__hal.state.value)

    @property
    def receipts(self) -> tuple[ActuationReceipt, ...]:
        return tuple(self.__receipts)

    @property
    def verify_key_id(self) -> str:
        return self.__verify_key.key_id

    # -- execution ----------------------------------------------------------

    def execute(self, envelope: Any, protocol_json: Any) -> ActuationReceipt:
        try:
            receipt = self._execute(envelope, protocol_json)
        except Exception as exc:  # fail closed; never leak a partially armed controller
            try:
                self.__hal.trigger_safe_hold(f"actuation_internal_error:{type(exc).__name__}")
            except Exception:
                pass
            receipt = self._reject(envelope, "actuation.internal_error", f"{type(exc).__name__}: {exc}")
        self.__receipts.append(receipt)
        return receipt

    def _reject(self, envelope: Any, code: str, detail: str, executed: int = 0) -> ActuationReceipt:
        is_env = type(envelope) is CapabilityEnvelope
        return ActuationReceipt(
            status="rejected",
            reason_code=code,
            detail=detail,
            envelope_id=envelope.envelope_id if is_env else None,
            proposal_id=envelope.proposal_id if is_env else None,
            protocol_sha256=envelope.protocol_sha256 if is_env else None,
            commands_executed=executed,
        )

    def _execute(self, envelope: Any, protocol_json: Any) -> ActuationReceipt:
        if type(envelope) is not CapabilityEnvelope:
            return self._reject(
                envelope, "actuation.not_a_capability_envelope", f"got {type(envelope).__name__}"
            )
        try:
            env = CapabilityEnvelope.from_dict(envelope.to_dict())
        except (ContractViolation, TypeError, ValueError) as exc:
            return self._reject(envelope, "actuation.invalid_envelope", str(exc))

        if env.issuer_key_id != self.__verify_key.key_id:
            return self._reject(env, "actuation.unknown_issuer", f"issuer_key_id={env.issuer_key_id}")
        if not self.__verify_key.verify(env.signing_message(), env.signature):
            return self._reject(env, "actuation.bad_signature", "Ed25519 signature does not verify")

        now = float(self.__clock())
        if not math.isfinite(now):
            return self._reject(env, "actuation.clock_unavailable", f"clock returned {now!r}")
        if now >= env.expires_at:
            return self._reject(env, "actuation.envelope_expired", f"now={now} >= expires_at={env.expires_at}")
        if now + self.__skew_s < env.issued_at:
            return self._reject(env, "actuation.envelope_not_yet_valid", f"now={now} < issued_at={env.issued_at}")

        if env.nonce in self.__used_nonces:
            return self._reject(env, "actuation.nonce_replay", f"nonce {env.nonce} already used")
        self.__used_nonces.add(env.nonce)

        if type(protocol_json) is not str:
            return self._reject(env, "actuation.protocol_not_text", f"got {type(protocol_json).__name__}")
        try:
            presented_sha = protocol_sha256_of_text(protocol_json)
        except ContractViolation as exc:
            return self._reject(env, "actuation.protocol_not_canonical", str(exc))
        if presented_sha != env.protocol_sha256:
            return self._reject(
                env, "actuation.protocol_hash_mismatch",
                f"presented protocol hashes to {presented_sha}, envelope binds {env.protocol_sha256}",
            )

        try:
            cmds = compile_oplist(json.loads(protocol_json))
        except ProtocolCompileError as exc:
            return self._reject(env, "actuation.compile_error", str(exc))
        over = bounds_violation(cmds, env.bounds)
        if over is not None:
            return self._reject(env, "actuation.bounds_exceeded", over)

        return self._dispatch(env, cmds)

    def _dispatch(self, env: CapabilityEnvelope, cmds: tuple[Any, ...]) -> ActuationReceipt:
        hal = self.__hal
        start = hal.executed_count
        try:
            if self.__reset_deck:
                hal.gate.reset_deck_state()
            hal.watchdog.beat_all()
            if hal.state in (HardwareState.UNINITIALIZED, HardwareState.SAFE_HOLD):
                hal.run_preflight()
            if hal.state is HardwareState.PREFLIGHT_OK:
                hal.arm()
            hal.begin_execution()
            for idx, cmd in enumerate(cmds):
                if (idx & 31) == 0:
                    hal.watchdog.beat_all()
                hal.execute(cmd)
            hal.finish_execution()
        except (HardwareSafetyError, HalTransportError) as exc:
            hal.trigger_safe_hold(f"hal_interlock:{exc}")
            return ActuationReceipt(
                status="hal_interlock",
                reason_code="actuation.hal_interlock",
                detail=str(exc),
                envelope_id=env.envelope_id,
                proposal_id=env.proposal_id,
                protocol_sha256=env.protocol_sha256,
                commands_executed=hal.executed_count - start,
            )
        return ActuationReceipt(
            status="executed",
            reason_code="actuation.executed",
            detail=f"dispatched {hal.executed_count - start} commands",
            envelope_id=env.envelope_id,
            proposal_id=env.proposal_id,
            protocol_sha256=env.protocol_sha256,
            commands_executed=hal.executed_count - start,
        )

    def __repr__(self) -> str:
        return f"ActuationPlane(verify_key_id={self.verify_key_id!r}, hal_state={self.hal_state!r})"


__all__ = ["ActuationPlane", "ActuationReceipt", "DEFAULT_CLOCK_SKEW_S"]

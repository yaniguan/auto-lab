"""Trusted wiring of the Proposal, Governance, and Actuation planes.

``ThreePlaneRuntime`` owns one ``GovernancePlane`` (signing key) and one
``ActuationPlane`` (HAL controller, verifying key). It hands the Proposal Plane a
``ProposalChannel`` whose only capability is ``bytes -> bytes``: a serialized
``ProposalPacket`` in, a serialized ``SafetyVerdict`` out. Envelopes never leave
this module toward the proposer.

If Governance allows a packet but Actuation then refuses or trips a HAL
interlock, the proposer receives a deny verdict with ``failed_layer="actuation"``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autolab.hardware.hal import HalTransport

from .actuation import ActuationPlane, ActuationReceipt
from .contracts import ContractViolation, ProposalPacket, SafetyVerdict, canonical_json
from .governance import GovernancePlane
from .proposal import ProposalChannel


class ThreePlaneRuntime:
    """Route packets through Governance and, only with a minted envelope, to Actuation."""

    __slots__ = ("__governance", "__actuation", "__last_receipt")

    def __init__(
        self,
        *,
        governance: GovernancePlane | None = None,
        transport: HalTransport | None = None,
        actuation: ActuationPlane | None = None,
        nonce_store_path: str | Path | None = None,
    ) -> None:
        gov = governance if governance is not None else GovernancePlane(nonce_store_path=nonce_store_path)
        if actuation is None:
            actuation = ActuationPlane(gov.verify_key, transport=transport, nonce_store_path=nonce_store_path)
        elif transport is not None:
            raise ValueError("pass either transport or actuation, not both")
        self.__governance = gov
        self.__actuation = actuation
        self.__last_receipt: ActuationReceipt | None = None

    @property
    def executed_count(self) -> int:
        return self.__actuation.executed_count

    @property
    def last_receipt(self) -> ActuationReceipt | None:
        return self.__last_receipt

    @property
    def actuation_receipts(self) -> tuple[ActuationReceipt, ...]:
        return self.__actuation.receipts

    @property
    def governance_audit_log(self) -> tuple[dict[str, Any], ...]:
        return self.__governance.audit_log

    def proposal_channel(self) -> ProposalChannel:
        """A channel for the Proposal Plane. It exposes no handle to this runtime."""
        return ProposalChannel(self._handle_wire)

    def handle_packet(self, packet: ProposalPacket) -> SafetyVerdict:
        verdict, envelope = self.__governance.evaluate(packet)
        self.__last_receipt = None
        if envelope is None:
            return verdict
        receipt = self.__actuation.execute(envelope, packet.protocol_json)
        self.__last_receipt = receipt
        if receipt.executed:
            return verdict
        return SafetyVerdict.deny(
            verdict.proposal_id, verdict.protocol_sha256, "actuation", (receipt.reason_code,),
            receipt.detail, verdict.checks_passed,
        )

    def _handle_wire(self, raw: bytes) -> bytes:
        try:
            packet = ProposalPacket.from_wire(raw)
        except ContractViolation as exc:
            verdict = SafetyVerdict.deny("", "", "contract", (f"contract.{exc.code}",), exc.detail)
        except Exception as exc:
            verdict = SafetyVerdict.deny("", "", "contract", ("contract.invalid_packet",), f"{type(exc).__name__}: {exc}")
        else:
            verdict = self.handle_packet(packet)
        return canonical_json(verdict.to_dict()).encode("utf-8")

    def __repr__(self) -> str:
        return "ThreePlaneRuntime(<governance>, <actuation>)"


def verdict_from_wire(raw: bytes) -> SafetyVerdict:
    return SafetyVerdict.from_dict(json.loads(raw.decode("utf-8")))


__all__ = ["ThreePlaneRuntime", "verdict_from_wire"]

"""Strict schema validation of the Three-Plane wire contracts."""

from __future__ import annotations

import dataclasses
import json

import pytest

from autolab.planes.contracts import (
    CapabilityEnvelope,
    ContractViolation,
    ExecutionBounds,
    ProposalPacket,
    SafetyVerdict,
    canonical_json,
    protocol_sha256,
    protocol_sha256_of_text,
)
from autolab.planes.hal_binding import ProtocolCompileError, bounds_violation, compile_oplist, derive_bounds
from autolab.planes.signing import EnvelopeSigningKey, EnvelopeVerifyKey, key_id_for_public_key

PROTOCOL = [
    {"op": "pick_up_tip"},
    {"op": "aspirate", "loc": "res:1", "vol": 100},
    {"op": "dispense", "loc": "plate:A1", "vol": 100},
    {"op": "drop_tip"},
]


def packet(**overrides):
    base = dict(
        proposal_id="p-1",
        partition_key="campaign-a",
        protocol=PROTOCOL,
        stated_mechanism="buffer fill",
        proposer_id="ylm",
        created_at=1.0,
    )
    base.update(overrides)
    return ProposalPacket.build(**base)


def test_packet_round_trips_through_wire() -> None:
    pkt = packet(solver_receipts=[{"b": 2, "a": 1}])
    assert ProposalPacket.from_wire(pkt.to_wire()) == pkt
    assert pkt.solver_receipts == ('{"a":1,"b":2}',)
    assert pkt.protocol_sha256 == protocol_sha256(PROTOCOL) == protocol_sha256_of_text(pkt.protocol_json)


def test_canonical_hash_is_key_order_independent() -> None:
    a = [{"op": "aspirate", "loc": "res:1", "vol": 100}]
    b = [{"vol": 100, "loc": "res:1", "op": "aspirate"}]
    assert protocol_sha256(a) == protocol_sha256(b)


@pytest.mark.parametrize(
    "mutate, code",
    [
        (lambda d: d.update(extra_field=1), "unknown_fields"),
        (lambda d: d.pop("stated_mechanism"), "missing_fields"),
        (lambda d: d.update(protocol_sha256="0" * 64), "protocol_hash_mismatch"),
        (lambda d: d.update(protocol_sha256="XYZ"), "invalid_sha256"),
        (lambda d: d.update(protocol_json=json.dumps(PROTOCOL)), "non_canonical_json"),
        (lambda d: d.update(protocol_json="[NaN]"), "invalid_json"),
        (lambda d: d.update(created_at=True), "wrong_type"),
        (lambda d: d.update(created_at="1.0"), "wrong_type"),
        (lambda d: d.update(created_at=-1.0), "invalid_timestamp"),
        (lambda d: d.update(reversibility="maybe"), "invalid_reversibility"),
        (lambda d: d.update(proposal_id="has space"), "invalid_identifier"),
        (lambda d: d.update(proposal_id=7), "wrong_type"),
        (lambda d: d.update(protocol_format="opentrons/python"), "unsupported_protocol_format"),
        (lambda d: d.update(schema_version="autolab.proposal/v0"), "unsupported_schema_version"),
        (lambda d: d.update(solver_receipts=["[1]"]), "wrong_type"),
        (lambda d: d.update(solver_receipts="{}"), "wrong_type"),
        (lambda d: d.update(solver_receipts=[{"a": 1}]), "wrong_type"),
    ],
)
def test_packet_from_dict_rejects(mutate, code: str) -> None:
    d = packet().to_dict()
    mutate(d)
    with pytest.raises(ContractViolation) as err:
        ProposalPacket.from_dict(d)
    assert err.value.code == code


def test_packet_rejects_non_json_protocol_values() -> None:
    with pytest.raises(ContractViolation) as err:
        packet(protocol=[{"op": "aspirate", "vol": float("nan")}])
    assert err.value.code == "non_finite_number"
    with pytest.raises(ContractViolation):
        packet(protocol=[{"op": "aspirate", "vol": object()}])


def test_packet_is_frozen() -> None:
    pkt = packet()
    with pytest.raises(dataclasses.FrozenInstanceError):
        pkt.protocol_json = "[]"  # type: ignore[misc]


def test_verdict_consistency_rules() -> None:
    allow = SafetyVerdict.allow("p-1", "a" * 64, ("protocol_gate",))
    assert SafetyVerdict.from_dict(allow.to_dict()) == allow
    with pytest.raises(ContractViolation):
        SafetyVerdict.from_dict({**allow.to_dict(), "violation_codes": ["x"]})
    with pytest.raises(ContractViolation):
        SafetyVerdict.from_dict({**allow.to_dict(), "decision": "maybe"})
    with pytest.raises(ContractViolation):
        SafetyVerdict.from_dict({**allow.to_dict(), "decision": "deny"})  # deny without codes
    deny = SafetyVerdict.deny("p-1", "a" * 64, "layer", ["Some Code!"], "w" * 10_000)
    assert deny.violation_codes == ("some_code",)
    assert len(deny.counterexample_witness or "") <= 4096


def test_envelope_contract_shape() -> None:
    bounds = ExecutionBounds(5, ("aspirate", "home"), 100.0, 20.0, 300.0)
    env = CapabilityEnvelope(
        schema_version="autolab.capability_envelope/v1",
        envelope_id="env-1",
        proposal_id="p-1",
        partition_key="campaign-a",
        protocol_sha256="a" * 64,
        bounds=bounds,
        nonce="b" * 32,
        issued_at=10.0,
        expires_at=20.0,
        issuer_key_id="c" * 16,
        signature="d" * 128,
    )
    assert CapabilityEnvelope.from_dict(env.to_dict()) == env
    assert env.signing_message().startswith(b"autolab.capability_envelope/v1\n")
    assert b'"signature"' not in env.signing_message()
    with pytest.raises(ContractViolation):
        dataclasses.replace(env, expires_at=5.0)
    with pytest.raises(ContractViolation):
        dataclasses.replace(env, nonce="short")
    with pytest.raises(ContractViolation):
        CapabilityEnvelope.from_dict({**env.to_dict(), "extra": 1})
    with pytest.raises(ContractViolation):
        ExecutionBounds(5, ("home", "aspirate"), 1.0, 0.0, 1.0)  # unsorted ops


def test_compile_oplist_is_strict() -> None:
    cmds = compile_oplist(PROTOCOL)
    assert len(cmds) == 5
    b = derive_bounds(cmds)
    assert b.max_commands == 5 and b.max_total_aspirate_ul == 100.0
    assert bounds_violation(cmds, b) is None
    for bad, code in [
        ([], "invalid_protocol_root"),
        ([{"op": "aspirate", "loc": "res:1", "vol": 100, "speed": 9}], "invalid_step_keys"),
        ([{"op": "aspirate", "loc": "plate:Z1", "vol": 100}], "unknown_location"),
        ([{"op": "aspirate", "loc": "plate:A01", "vol": 100}], "unknown_location"),
        ([{"op": "aspirate", "loc": "res:1", "vol": True}], "invalid_volume"),
        ([{"op": "mix", "loc": "res:1", "vol": 50, "reps": 0}], "invalid_mix_reps"),
        ([{"op": "incubate"}], "unknown_op"),
    ]:
        with pytest.raises(ProtocolCompileError) as err:
            compile_oplist(bad)
        assert err.value.code == code


def test_canonical_json_rejects_tuples_and_non_string_keys() -> None:
    with pytest.raises(ContractViolation):
        canonical_json({"a": (1, 2)})
    with pytest.raises(ContractViolation):
        canonical_json({1: "a"})


def test_bug3_regex_rejects_trailing_newlines_everywhere() -> None:
    """Regexes must use \\Z/fullmatch so trailing newlines are never accepted."""
    pkt_dict = packet().to_dict()
    for field, code in [
        ("proposal_id", "invalid_identifier"),
        ("partition_key", "invalid_identifier"),
        ("proposer_id", "invalid_identifier"),
        ("protocol_sha256", "invalid_sha256"),
    ]:
        bad = {**pkt_dict, field: pkt_dict[field] + "\n"}
        with pytest.raises(ContractViolation) as err:
            ProposalPacket.from_dict(bad)
        assert err.value.code == code, field

    bounds = ExecutionBounds(5, ("aspirate", "home"), 100.0, 20.0, 300.0)
    with pytest.raises(ContractViolation):
        ExecutionBounds(5, ("aspirate\n",), 100.0, 20.0, 300.0)

    env_dict = CapabilityEnvelope(
        schema_version="autolab.capability_envelope/v1",
        envelope_id="env-1",
        proposal_id="p-1",
        partition_key="campaign-a",
        protocol_sha256="a" * 64,
        bounds=bounds,
        nonce="b" * 32,
        issued_at=10.0,
        expires_at=20.0,
        issuer_key_id="c" * 16,
        signature="d" * 128,
    ).to_dict()
    for field in ("envelope_id", "proposal_id", "partition_key", "protocol_sha256", "nonce", "issuer_key_id", "signature"):
        with pytest.raises(ContractViolation):
            CapabilityEnvelope.from_dict({**env_dict, field: env_dict[field] + "\n"})

    key = EnvelopeSigningKey()
    with pytest.raises(ValueError):
        EnvelopeVerifyKey(key.public_key_hex + "\n")
    with pytest.raises(ValueError):
        key_id_for_public_key(key.public_key_hex + "\n")
    msg = b"hello"
    sig = key.sign(msg)
    vk = key.verify_key()
    assert vk.verify(msg, sig) is True
    assert vk.verify(msg, sig + "\n") is False
    assert vk.verify(msg, " " + sig) is False


def test_canonical_json_and_packet_reject_lone_utf16_surrogates() -> None:
    with pytest.raises(ContractViolation) as err1:
        canonical_json({"k": "\ud800"})
    assert err1.value.code == "invalid_unicode"
    with pytest.raises(ContractViolation) as err2:
        canonical_json({"\ud800": "v"})
    assert err2.value.code == "invalid_unicode"
    with pytest.raises(ContractViolation) as err3:
        packet(stated_mechanism="bad\ud800")
    assert err3.value.code == "invalid_unicode"
    d = packet().to_dict()
    with pytest.raises(ContractViolation) as err4:
        ProposalPacket.from_dict({**d, "protocol_json": '"\ud800"'})
    assert err4.value.code == "invalid_unicode"


def test_safety_verdict_deny_guards_failed_layer_and_bare_string_codes() -> None:
    with pytest.raises(ContractViolation) as err1:
        SafetyVerdict.deny("p-1", "a" * 64, "", ["code"], "w")
    assert err1.value.code == "inconsistent_verdict"
    with pytest.raises(ContractViolation) as err2:
        SafetyVerdict.deny("p-1", "a" * 64, "   ", ["code"], "w")
    assert err2.value.code == "inconsistent_verdict"
    with pytest.raises(ContractViolation) as err3:
        SafetyVerdict.deny("p-1", "a" * 64, "layer\n", ["code"], "w")
    assert err3.value.code == "inconsistent_verdict"
    with pytest.raises(ContractViolation) as err4:
        SafetyVerdict.deny("p-1", "a" * 64, "layer", "bare_code", "w")  # type: ignore[arg-type]
    assert err4.value.code == "wrong_type"
    with pytest.raises(ContractViolation) as err5:
        SafetyVerdict.deny("p-1", "a" * 64, "layer", b"bytes", "w")  # type: ignore[arg-type]
    assert err5.value.code == "wrong_type"
    with pytest.raises(ContractViolation):
        SafetyVerdict.from_dict({
            **SafetyVerdict.deny("p-1", "a" * 64, "layer", ["code"], "w").to_dict(),
            "violation_codes": ["code\n"],
        })

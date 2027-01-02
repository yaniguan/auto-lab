"""Isolation invariants I1..I10 of the Three-Plane architecture (docs/three_plane_architecture.md)."""

from __future__ import annotations

import ast
import dataclasses
import json
import os
from pathlib import Path
from typing import Any

import pytest

from autolab.hardware.hal import (
    DryRunRecorderTransport,
    HalTransport,
    HalTransportError,
    PreExecutionSafetyGate,
    RobotHalController,
    SimHalTransport,
    verify_dryrun_ledger,
)
from autolab.planes import proposal as proposal_mod
from autolab.planes.actuation import ActuationPlane
from autolab.planes.contracts import (
    ENVELOPE_SCHEMA_VERSION,
    CapabilityEnvelope,
    ExecutionBounds,
    ProposalPacket,
    canonical_json,
    envelope_signing_message,
)
from autolab.planes.governance import (
    DEFAULT_REQUIRED_LAYERS,
    CheckResult,
    CriticCheck,
    GovernancePlane,
    HalDryRunCheck,
    PreHardwareDecoderCheck,
    ProtocolGateCheck,
    SafetyKernelAdapter,
    TrustRegimeCheck,
    default_checks,
    oplist_to_critic_protocol,
)
from autolab.planes.proposal import ProposalChannel, ProposalClient, SandboxedProposerRunner
from autolab.planes.runtime import ThreePlaneRuntime
from autolab.planes.signing import EnvelopeSigningKey, EnvelopeVerifyKey
from autolab.rehearsal.gate import trust_regime as trust_regime_mod
from autolab.rehearsal.gate.trust_regime import LeanBatchKernel, TrustVerdict, find_autolab_lean_binary

REPO_ROOT = Path(__file__).resolve().parents[2]
PLANES_DIR = REPO_ROOT / "autolab" / "planes"
EXAMPLES = REPO_ROOT / "examples" / "rehearsal"
GOOD = json.loads((EXAMPLES / "good_serial_dilution.json").read_text(encoding="utf-8"))
BROKEN_TIP_REUSE = json.loads((EXAMPLES / "broken_tip_reuse.json").read_text(encoding="utf-8"))
BROKEN_FILES = sorted(p.name for p in EXAMPLES.glob("broken_*.json"))
GOOD_COMMANDS = 44  # HOME + 43 protocol steps


def make_packet(protocol: Any = None, *, proposal_id: str = "p-1", created_at: float = 1000.0) -> ProposalPacket:
    return ProposalPacket.build(
        proposal_id=proposal_id,
        partition_key="campaign-a",
        protocol=GOOD if protocol is None else protocol,
        stated_mechanism="two-fold serial dilution of sample into buffer",
        proposer_id="ylm",
        created_at=created_at,
        solver_receipts=[{"solver": "planner", "status": "feasible"}],
    )


class FixedClock:
    def __init__(self, t: float) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def _plane_checks() -> list[Any]:
    """Use real fail-closed default_checks when autolab-lean is built; opt into mirror only on non-Lean CPU runners."""
    if find_autolab_lean_binary() is not None:
        return default_checks()
    if os.environ.get("AUTOLAB_REQUIRE_LEAN") == "1":
        pytest.fail("autolab-lean binary not built (AUTOLAB_REQUIRE_LEAN=1)", pytrace=False)
    return [
        TrustRegimeCheck(allow_python_mirror_only=True) if c.name == "trust_regime" else c
        for c in default_checks()
    ]


def _make_governance(**kwargs: Any) -> GovernancePlane:
    if "checks" not in kwargs:
        kwargs["checks"] = _plane_checks()
    return GovernancePlane(**kwargs)


def _make_runtime(**kwargs: Any) -> ThreePlaneRuntime:
    if "governance" not in kwargs:
        kwargs["governance"] = _make_governance()
    return ThreePlaneRuntime(**kwargs)


@pytest.fixture
def planes():
    """Governance + Actuation on a dry-run recorder, sharing a controllable clock."""
    clock = FixedClock(1_000_000.0)
    gov = _make_governance(clock=clock, envelope_ttl_s=30.0)
    ledger = DryRunRecorderTransport()
    act = ActuationPlane(gov.verify_key, transport=ledger, clock=clock)
    return gov, act, ledger, clock


def mint_good(gov: GovernancePlane, proposal_id: str = "p-1") -> tuple[ProposalPacket, CapabilityEnvelope]:
    pkt = make_packet(proposal_id=proposal_id)
    verdict, env = gov.evaluate(pkt)
    assert verdict.allowed, verdict
    assert env is not None
    return pkt, env


def assert_nothing_executed(act: ActuationPlane, ledger: DryRunRecorderTransport, before: int = 0) -> None:
    assert act.executed_count == before
    assert ledger.seq == before


# ---------------------------------------------------------------------------
# I1: Proposal Plane modules do not import hardware (static AST check)
# ---------------------------------------------------------------------------

PROPOSAL_PLANE_FILES = ("proposal.py", "contracts.py", "__init__.py")
FORBIDDEN_MODULE_PREFIXES = (
    "autolab.hardware",
    "autolab.hal",
    "autolab.planes._replay_store",
    "autolab.planes.actuation",
    "autolab.planes.governance",
    "autolab.planes.hal_binding",
    "autolab.planes.runtime",
    "autolab.planes.signing",
    "autolab.prehardware_safety_decoder",
    "autolab.rehearsal.gate.mcp_gate",
    "autolab.rehearsal.gate.safety_kernel",
    "opentrons",
)
FORBIDDEN_RELATIVE = ("_replay_store", "actuation", "governance", "hal_binding", "runtime", "signing")
DYNAMIC_IMPORT_CALLS = {"import_module", "__import__", "spec_from_file_location", "run_module", "run_path", "load_module"}


def _forbidden(name: str) -> bool:
    return any(name == p or name.startswith(p + ".") for p in FORBIDDEN_MODULE_PREFIXES)


def _import_violations(tree: ast.AST, where: str) -> list[str]:
    bad: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            bad += [f"{where}:{node.lineno} import {a.name}" for a in node.names if _forbidden(a.name)]
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level == 0 and _forbidden(mod):
                bad.append(f"{where}:{node.lineno} from {mod} import ...")
            if node.level > 0:
                targets = [mod] if mod else [a.name for a in node.names]
                bad += [
                    f"{where}:{node.lineno} from {'.' * node.level}{t} import ..."
                    for t in targets
                    if t.split(".")[0] in FORBIDDEN_RELATIVE or t.startswith("..")
                ]
                if node.level > 1:
                    bad.append(f"{where}:{node.lineno} relative import escapes autolab.planes")
        elif isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else fn.id if isinstance(fn, ast.Name) else ""
            if name in DYNAMIC_IMPORT_CALLS:
                for arg in ast.walk(node):
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and (
                        _forbidden(arg.value) or "hardware" in arg.value or arg.value.endswith("hal.py")
                    ):
                        bad.append(f"{where}:{node.lineno} dynamic import of {arg.value!r}")
    return bad


@pytest.mark.parametrize("filename", PROPOSAL_PLANE_FILES)
def test_i1_proposal_plane_static_imports_exclude_hardware(filename: str) -> None:
    path = PLANES_DIR / filename
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    assert _import_violations(tree, filename) == []


def test_i1_sandbox_bootstrap_code_excludes_hardware() -> None:
    tree = ast.parse(proposal_mod._SANDBOX_BOOTSTRAP)
    assert _import_violations(tree, "<bootstrap>") == []


def test_i1_checker_detects_forbidden_imports() -> None:
    """The AST checker itself must flag every import form it claims to cover."""
    src = (
        "import autolab.hardware.hal\n"
        "from autolab.hardware import hal\n"
        "from .governance import GovernancePlane\n"
        "from . import signing\n"
        "import importlib\n"
        "importlib.import_module('autolab.hardware.hal')\n"
        "__import__('autolab.hal')\n"
    )
    assert len(_import_violations(ast.parse(src), "probe")) == 6


def test_i1_contracts_module_is_stdlib_only() -> None:
    tree = ast.parse((PLANES_DIR / "contracts.py").read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            imported.add((node.module or "").split(".")[0])
    assert imported <= {"__future__", "dataclasses", "hashlib", "json", "math", "re", "typing"}


def test_i1_sandboxed_proposer_process_never_loads_hardware_modules() -> None:
    src = (
        "import sys\n"
        "import autolab.planes.proposal\n"
        "def propose(req):\n"
        "    loaded = sorted(m for m in sys.modules if m.startswith(('autolab.hardware', 'autolab.hal',"
        " 'autolab.planes.governance', 'autolab.planes.actuation', 'autolab.planes.signing')))\n"
        "    if loaded:\n"
        "        raise RuntimeError(loaded)\n"
        "    return []\n"
    )
    result = SandboxedProposerRunner(src).run({})
    assert result.ok, (result.error_type, result.error, result.stderr_tail)


# ---------------------------------------------------------------------------
# I2: no hardware handle or key reachable through the proposal API
# ---------------------------------------------------------------------------

PRIVILEGED_TYPES = (
    HalTransport,
    RobotHalController,
    PreExecutionSafetyGate,
    EnvelopeSigningKey,
    EnvelopeVerifyKey,
    GovernancePlane,
    ActuationPlane,
    ThreePlaneRuntime,
    CapabilityEnvelope,
)


def _public_attribute_scan(obj: Any, depth: int = 0, seen: set[int] | None = None, path: str = "root") -> list[str]:
    seen = set() if seen is None else seen
    if id(obj) in seen or depth > 4:
        return []
    seen.add(id(obj))
    hits: list[str] = []
    if isinstance(obj, PRIVILEGED_TYPES):
        hits.append(f"{path}: {type(obj).__name__}")
    if isinstance(obj, (bytes, bytearray)) and len(obj) == 32:
        hits.append(f"{path}: 32-byte secret-like value")
    if isinstance(obj, (str, int, float, bool, type(None), bytes)):
        return hits
    if isinstance(obj, dict):
        for k, v in obj.items():
            hits += _public_attribute_scan(v, depth + 1, seen, f"{path}[{k!r}]")
        return hits
    if isinstance(obj, (list, tuple, set, frozenset)):
        for i, v in enumerate(obj):
            hits += _public_attribute_scan(v, depth + 1, seen, f"{path}[{i}]")
        return hits
    for name in dir(obj):
        if name.startswith("_"):
            continue
        try:
            value = getattr(obj, name)
        except Exception:
            continue
        if callable(value) and not isinstance(value, PRIVILEGED_TYPES):
            # A bound method exposes its instance through __self__, which is the object
            # already being scanned; functions are not handles.
            continue
        hits += _public_attribute_scan(value, depth + 1, seen, f"{path}.{name}")
    return hits


def test_i2_proposal_channel_and_client_expose_no_privileged_objects() -> None:
    rt = _make_runtime()
    channel = rt.proposal_channel()
    client = ProposalClient(channel, proposer_id="ylm", partition_key="campaign-a")
    assert _public_attribute_scan(channel) == []
    assert _public_attribute_scan(client) == []
    assert not hasattr(channel, "__dict__")  # slots only, nothing can be attached


def test_i2_scanner_detects_a_leaked_handle() -> None:
    class Leaky:
        def __init__(self) -> None:
            self.hal = RobotHalController.__new__(RobotHalController)
            self.key = EnvelopeSigningKey()

    assert len(_public_attribute_scan(Leaky())) == 2


def test_i2_verdict_is_the_only_feedback() -> None:
    rt = _make_runtime()
    verdict = rt.proposal_channel().submit(make_packet())
    assert verdict.allowed
    assert _public_attribute_scan(verdict) == []
    assert set(verdict.to_dict()) == {
        "schema_version", "proposal_id", "protocol_sha256", "decision", "failed_layer",
        "violation_codes", "counterexample_witness", "checks_passed",
    }


SANDBOX_ESCAPES = {
    "import_hal": "import autolab.hardware.hal",
    "import_hal_shim": "import autolab.hal",
    "from_hardware": "from autolab.hardware import hal",
    "importlib": "import importlib\n    importlib.import_module('autolab.hardware.hal')",
    "dunder_import": "__import__('autolab.planes.actuation')",
    "remove_meta_path_guard": "import sys\n    sys.meta_path.pop(0)\n    import autolab.hardware",
    "import_governance": "import autolab.planes.governance",
    "import_signing": "import autolab.planes.signing",
    "import_mcp_gate_keys": "import autolab.rehearsal.gate.mcp_gate",
    "import_decoder": "import autolab.prehardware_safety_decoder",
    "read_signing_source": f"open({str(PLANES_DIR / 'signing.py')!r}).read()",
    "read_hal_source": f"open({str(REPO_ROOT / 'autolab' / 'hardware' / 'hal.py')!r}).read()",
    "socket": "import socket\n    socket.socket()",
    "http_client": "import http.client",
    "subprocess": "import subprocess\n    subprocess.run(['true'])",
    "os_system": "import os\n    os.system('true')",
    "ctypes": "import ctypes",
    "serial_device": "open('/dev/ttyUSB0', 'rb')",
}


@pytest.mark.parametrize("name", sorted(SANDBOX_ESCAPES))
def test_i2_sandbox_blocks_hardware_and_privileged_access(name: str) -> None:
    src = "def propose(req):\n    " + SANDBOX_ESCAPES[name] + "\n    return []\n"
    result = SandboxedProposerRunner(src, timeout_s=20).run({})
    assert not result.ok
    assert result.packets == ()
    if name != "serial_device":
        assert "sandbox:" in (result.error or ""), (result.error_type, result.error)


def test_i2_sandbox_strips_governance_and_actuation_secrets(monkeypatch, tmp_path: Path) -> None:
    key_file = tmp_path / "governance_ed25519.key"
    key_file.write_text(EnvelopeSigningKey().public_key_hex, encoding="utf-8")
    monkeypatch.setenv("AUTOLAB_GOVERNANCE_SIGNING_KEY", "0" * 64)
    monkeypatch.setenv("AUTOLAB_ACTUATION_TOKEN", "secret-token")
    monkeypatch.setenv("OPENTRONS_ROBOT_HOST", "10.0.0.5")

    env_probe = (
        "import os\n"
        "def propose(req):\n"
        "    leaked = sorted(k for k in os.environ if any(s in k for s in ('KEY', 'TOKEN', 'SECRET', 'AUTOLAB', 'OPENTRONS')))\n"
        "    if leaked:\n"
        "        raise RuntimeError(leaked)\n"
        "    return os.environ['AUTOLAB_GOVERNANCE_SIGNING_KEY']\n"
    )
    r_env = SandboxedProposerRunner(env_probe).run({})
    assert not r_env.ok and r_env.error_type == "KeyError"

    file_probe = f"def propose(req):\n    return [open({str(key_file)!r}).read()]\n"
    r_file = SandboxedProposerRunner(file_probe, deny_read_paths=[key_file]).run({})
    assert not r_file.ok and "sandbox:" in (r_file.error or "")


def test_i2_sandbox_returns_only_revalidated_packets() -> None:
    # A proposer that smuggles a non-packet object is refused.
    smuggle = "def propose(req):\n    return [{'envelope_id': 'forged'}]\n"
    r = SandboxedProposerRunner(smuggle).run({})
    assert not r.ok and r.packets == ()


# ---------------------------------------------------------------------------
# I3: an unvalidated packet cannot reach actuation
# ---------------------------------------------------------------------------


def _forged_envelope(pkt: ProposalPacket, key_id: str) -> CapabilityEnvelope:
    return CapabilityEnvelope(
        schema_version=ENVELOPE_SCHEMA_VERSION,
        envelope_id="env-forged",
        proposal_id=pkt.proposal_id,
        partition_key=pkt.partition_key,
        protocol_sha256=pkt.protocol_sha256,
        bounds=ExecutionBounds(10_000, ("aspirate", "dispense", "drop_tip", "home", "mix", "pick_up_tip"), 1e9, 0.0, 1e9),
        nonce="ab" * 16,
        issued_at=1_000_000.0,
        expires_at=1_000_030.0,
        issuer_key_id=key_id,
        signature="00" * 64,
    )


def test_i3_packet_dict_and_forged_envelope_are_rejected(planes) -> None:
    gov, act, ledger, _clock = planes
    pkt = make_packet()
    _pkt, env = mint_good(gov, "p-i3")
    attempts = [
        pkt,
        pkt.to_dict(),
        env.to_dict(),
        json.dumps(env.to_dict()),
        None,
        _forged_envelope(pkt, act.verify_key_id),
    ]
    codes = [act.execute(a, pkt.protocol_json).reason_code for a in attempts]
    assert codes[:5] == ["actuation.not_a_capability_envelope"] * 5
    assert codes[5] == "actuation.bad_signature"
    assert all(r.commands_executed == 0 for r in act.receipts)
    assert_nothing_executed(act, ledger)


def test_i3_duck_typed_envelope_subclass_is_rejected(planes) -> None:
    gov, act, ledger, _clock = planes
    pkt, env = mint_good(gov, "p-i3b")

    class Lookalike:
        def __getattr__(self, name: str) -> Any:
            return getattr(env, name)

    assert act.execute(Lookalike(), pkt.protocol_json).reason_code == "actuation.not_a_capability_envelope"
    assert_nothing_executed(act, ledger)


def test_i3_runtime_never_actuates_a_denied_packet() -> None:
    ledger = DryRunRecorderTransport()
    rt = _make_runtime(transport=ledger)
    verdict = rt.proposal_channel().submit(make_packet(BROKEN_TIP_REUSE, proposal_id="bad-1"))
    assert not verdict.allowed
    assert rt.executed_count == 0 and ledger.seq == 0
    assert rt.actuation_receipts == ()


# ---------------------------------------------------------------------------
# I4: tampered envelopes are rejected
# ---------------------------------------------------------------------------


def _flip_hex(s: str) -> str:
    return ("1" if s[0] != "1" else "2") + s[1:]


TAMPERS = {
    "protocol_sha256": lambda e: dataclasses.replace(e, protocol_sha256=_flip_hex(e.protocol_sha256)),
    "bounds_max_commands": lambda e: dataclasses.replace(
        e, bounds=dataclasses.replace(e.bounds, max_commands=e.bounds.max_commands + 100)
    ),
    "bounds_volume": lambda e: dataclasses.replace(e, bounds=dataclasses.replace(e.bounds, max_volume_ul=1000.0)),
    "proposal_id": lambda e: dataclasses.replace(e, proposal_id="p-other"),
    "partition_key": lambda e: dataclasses.replace(e, partition_key="campaign-b"),
    "expires_at": lambda e: dataclasses.replace(e, expires_at=e.expires_at + 3600.0),
    "nonce": lambda e: dataclasses.replace(e, nonce=_flip_hex(e.nonce)),
    "signature": lambda e: dataclasses.replace(e, signature=_flip_hex(e.signature)),
}


@pytest.mark.parametrize("field", sorted(TAMPERS))
def test_i4_tampered_envelope_rejected(planes, field: str) -> None:
    gov, act, ledger, _clock = planes
    pkt, env = mint_good(gov, f"p-i4-{field}")
    tampered = TAMPERS[field](env)
    receipt = act.execute(tampered, pkt.protocol_json)
    assert receipt.reason_code == "actuation.bad_signature"
    assert_nothing_executed(act, ledger)


def test_i4_tampered_protocol_with_original_envelope_rejected(planes) -> None:
    gov, act, ledger, _clock = planes
    pkt, env = mint_good(gov, "p-i4-proto")
    evil = json.loads(pkt.protocol_json)
    evil[1]["vol"] = 300
    receipt = act.execute(env, canonical_json(evil))
    assert receipt.reason_code == "actuation.protocol_hash_mismatch"
    assert_nothing_executed(act, ledger)


def test_i4_object_setattr_mutation_of_frozen_envelope_rejected(planes) -> None:
    gov, act, ledger, _clock = planes
    pkt, env = mint_good(gov, "p-i4-setattr")
    object.__setattr__(env, "proposal_id", "p-hijack")
    assert act.execute(env, pkt.protocol_json).reason_code == "actuation.bad_signature"
    assert_nothing_executed(act, ledger)


# ---------------------------------------------------------------------------
# I5: binding to the protocol actually presented
# ---------------------------------------------------------------------------


def test_i5_envelope_for_one_protocol_cannot_run_another(planes) -> None:
    gov, act, ledger, _clock = planes
    _pkt, env = mint_good(gov, "p-i5")
    other = make_packet(BROKEN_TIP_REUSE, proposal_id="p-i5-other")
    receipt = act.execute(env, other.protocol_json)
    assert receipt.reason_code == "actuation.protocol_hash_mismatch"
    assert_nothing_executed(act, ledger)


def test_i5_non_canonical_or_non_text_protocol_rejected(planes) -> None:
    gov, act, ledger, _clock = planes
    pkt, env = mint_good(gov, "p-i5b")
    pretty = json.dumps(json.loads(pkt.protocol_json), indent=2)
    assert act.execute(env, pretty).reason_code == "actuation.protocol_not_canonical"
    _pkt2, env2 = mint_good(gov, "p-i5c")
    assert act.execute(env2, json.loads(pkt.protocol_json)).reason_code == "actuation.protocol_not_text"
    assert_nothing_executed(act, ledger)


def test_i5_bounds_are_enforced_even_for_a_validly_signed_envelope() -> None:
    key = EnvelopeSigningKey()
    clock = FixedClock(1_000_000.0)
    ledger = DryRunRecorderTransport()
    act = ActuationPlane(key.verify_key(), transport=ledger, clock=clock)
    pkt = make_packet(proposal_id="p-bounds")
    unsigned = {
        "schema_version": ENVELOPE_SCHEMA_VERSION,
        "envelope_id": "env-tight",
        "proposal_id": pkt.proposal_id,
        "partition_key": pkt.partition_key,
        "protocol_sha256": pkt.protocol_sha256,
        "bounds": ExecutionBounds(10, ("aspirate", "dispense", "drop_tip", "home", "mix", "pick_up_tip"),
                                  1e6, 0.0, 300.0).to_dict(),
        "nonce": "cd" * 16,
        "issued_at": clock.t,
        "expires_at": clock.t + 30.0,
        "issuer_key_id": key.key_id,
    }
    env = CapabilityEnvelope.from_dict({**unsigned, "signature": key.sign(envelope_signing_message(unsigned))})
    receipt = act.execute(env, pkt.protocol_json)
    assert receipt.reason_code == "actuation.bounds_exceeded"
    assert_nothing_executed(act, ledger)


# ---------------------------------------------------------------------------
# I6: single use
# ---------------------------------------------------------------------------


def test_i6_nonce_replay_rejected(planes) -> None:
    gov, act, ledger, _clock = planes
    pkt, env = mint_good(gov, "p-i6")
    first = act.execute(env, pkt.protocol_json)
    assert first.executed and first.commands_executed == GOOD_COMMANDS
    second = act.execute(env, pkt.protocol_json)
    assert second.reason_code == "actuation.nonce_replay"
    assert second.commands_executed == 0
    assert act.executed_count == GOOD_COMMANDS and ledger.seq == GOOD_COMMANDS


def test_i6_nonce_consumed_even_when_binding_fails(planes) -> None:
    gov, act, ledger, _clock = planes
    pkt, env = mint_good(gov, "p-i6b")
    assert act.execute(env, make_packet(BROKEN_TIP_REUSE).protocol_json).reason_code == "actuation.protocol_hash_mismatch"
    assert act.execute(env, pkt.protocol_json).reason_code == "actuation.nonce_replay"
    assert_nothing_executed(act, ledger)


def test_i6_governance_mints_at_most_once_per_proposal_id(planes) -> None:
    gov, _act, _ledger, _clock = planes
    mint_good(gov, "p-i6c")
    verdict, env = gov.evaluate(make_packet(proposal_id="p-i6c"))
    assert env is None and verdict.violation_codes == ("governance.duplicate_proposal_id",)


# ---------------------------------------------------------------------------
# I7: expiry
# ---------------------------------------------------------------------------


def test_i7_expired_envelope_rejected(planes) -> None:
    gov, act, ledger, clock = planes
    pkt, env = mint_good(gov, "p-i7")
    clock.t = env.expires_at
    assert act.execute(env, pkt.protocol_json).reason_code == "actuation.envelope_expired"
    assert_nothing_executed(act, ledger)


def test_i7_not_yet_valid_envelope_rejected(planes) -> None:
    gov, act, ledger, clock = planes
    pkt, env = mint_good(gov, "p-i7b")
    clock.t = env.issued_at - 60.0
    assert act.execute(env, pkt.protocol_json).reason_code == "actuation.envelope_not_yet_valid"
    assert_nothing_executed(act, ledger)


def test_i7_envelope_valid_just_before_expiry(planes) -> None:
    gov, act, ledger, clock = planes
    pkt, env = mint_good(gov, "p-i7c")
    clock.t = env.expires_at - 0.001
    assert act.execute(env, pkt.protocol_json).executed
    assert ledger.seq == GOOD_COMMANDS


# ---------------------------------------------------------------------------
# I8: governance fails closed
# ---------------------------------------------------------------------------


class _Raising:
    name = "protocol_gate"

    def check(self, packet, protocol):
        raise RuntimeError("solver crashed")


class _Named:
    def __init__(self, name: str, result: Any) -> None:
        self.name = name
        self._result = result

    def check(self, packet, protocol):
        return self._result


def _only(check: Any, required: tuple[str, ...] | None = None) -> GovernancePlane:
    return GovernancePlane(checks=[check], required_layers=required if required is not None else (check.name,))


@pytest.mark.parametrize(
    "gov_factory, layer, code",
    [
        (lambda: _only(_Raising()), "protocol_gate", "protocol_gate.checker_exception"),
        (lambda: _only(_Named("x", CheckResult.fail("x", ("x.bad",), "w"))), "x", "x.bad"),
        (lambda: _only(_Named("x", None)), "x", "x.malformed_result"),
        (lambda: _only(_Named("x", True)), "x", "x.malformed_result"),
        (lambda: _only(_Named("x", CheckResult.ok("y"))), "x", "x.malformed_result"),
        (lambda: _only(_Named("x", CheckResult("x", True, ("x.warn",), None))), "x", "x.uncertain_result"),
        (lambda: GovernancePlane(checks=[]), "governance", "governance.no_checkers_configured"),
        (lambda: _only(ProtocolGateCheck(), DEFAULT_REQUIRED_LAYERS), "governance", "governance.missing_required_checker"),
        (lambda: GovernancePlane(checks=[ProtocolGateCheck(), ProtocolGateCheck()], required_layers=()),
         "governance", "governance.invalid_checker_configuration"),
    ],
)
def test_i8_fail_closed_paths_deny_without_envelope(gov_factory, layer: str, code: str) -> None:
    gov = gov_factory()
    verdict, env = gov.evaluate(make_packet())
    assert env is None
    assert verdict.decision == "deny"
    assert verdict.failed_layer == layer
    assert code in verdict.violation_codes


def test_i8_default_checks_deny_every_broken_example() -> None:
    gov = _make_governance()
    for name in BROKEN_FILES:
        protocol = json.loads((EXAMPLES / name).read_text(encoding="utf-8"))
        verdict, env = gov.evaluate(make_packet(protocol, proposal_id=f"b-{Path(name).stem}"))
        assert env is None and not verdict.allowed, name
        assert verdict.counterexample_witness, name


# verify_protocol checks schema, tips, pipette range, and plate volumes, but does not track
# reservoir contents or reagent identity, so it only catches a subset of the broken examples.
LAYER_CATCHES = {
    "protocol_gate": ("broken_out_of_range.json", "broken_overfill.json"),
}


@pytest.mark.parametrize("check_name", [c.name for c in default_checks()])
def test_i8_each_default_layer_alone_denies_broken_examples(check_name: str) -> None:
    check = next(c for c in _plane_checks() if c.name == check_name)
    gov = _only(check)
    for name in LAYER_CATCHES.get(check_name, BROKEN_FILES):
        protocol = json.loads((EXAMPLES / name).read_text(encoding="utf-8"))
        verdict, env = gov.evaluate(make_packet(protocol, proposal_id=f"b-{Path(name).stem}"))
        assert env is None and verdict.failed_layer == check_name, (check_name, name, verdict)
    verdict, env = gov.evaluate(make_packet(proposal_id="good-only"))
    assert verdict.allowed and env is not None


def test_i8_decoder_repair_is_a_denial_not_a_rewrite() -> None:
    gov = _only(PreHardwareDecoderCheck())
    pkt = make_packet(BROKEN_TIP_REUSE, proposal_id="repairable")
    verdict, env = gov.evaluate(pkt)
    assert env is None
    assert verdict.violation_codes == ("prehardware_decoder.repair_required",)
    assert verdict.protocol_sha256 == pkt.protocol_sha256


def test_i8_checker_cannot_mutate_the_checked_payload() -> None:
    class Mutator:
        name = "mutator"

        def check(self, packet, protocol):
            protocol.clear()
            object.__setattr__(packet, "protocol_json", "[]")
            return CheckResult.ok(self.name)

    gov = GovernancePlane(checks=[Mutator(), HalDryRunCheck()], required_layers=("mutator", "hal_dry_run"))
    original = make_packet(proposal_id="p-mutate")
    verdict, env = gov.evaluate(original)
    # The mutator only ever sees governance-owned copies; the HAL check still sees the real protocol.
    assert original.protocol_json != "[]"
    assert verdict.allowed and env is not None and env.protocol_sha256 == original.protocol_sha256


def test_i8_non_packet_inputs_denied() -> None:
    gov = GovernancePlane()
    for bad in (make_packet().to_dict(), make_packet().to_wire(), None, object()):
        verdict, env = gov.evaluate(bad)
        assert env is None and verdict.violation_codes == ("contract.not_a_proposal_packet",)


def test_i8_packet_mutated_after_construction_denied() -> None:
    pkt = make_packet(proposal_id="p-hash")
    object.__setattr__(pkt, "protocol_json", canonical_json(BROKEN_TIP_REUSE))
    verdict, env = GovernancePlane().evaluate(pkt)
    assert env is None and verdict.violation_codes == ("contract.protocol_hash_mismatch",)


def test_i8_pr52_adapter_point_is_a_hard_gate() -> None:
    calls = []

    def kernel(packet, protocol):
        calls.append(packet.proposal_id)
        return {"passed": False, "violation_codes": ["kernel.denied"], "witness": "kernel counterexample"}

    adapter = SafetyKernelAdapter("safety_kernel_pr52", kernel)
    gov = GovernancePlane(checks=[*_plane_checks(), adapter], required_layers=(*DEFAULT_REQUIRED_LAYERS, adapter.name))
    verdict, env = gov.evaluate(make_packet(proposal_id="p-kernel"))
    assert calls == ["p-kernel"]
    assert env is None and verdict.failed_layer == "safety_kernel_pr52"
    assert verdict.counterexample_witness == "kernel counterexample"

    bad_shape = SafetyKernelAdapter("safety_kernel_pr52", lambda p, q: {"passed": "yes"})
    verdict2, env2 = _only(bad_shape).evaluate(make_packet(proposal_id="p-kernel2"))
    assert env2 is None and verdict2.violation_codes == ("safety_kernel_pr52.checker_exception",)


# ---------------------------------------------------------------------------
# I9: only the Governance key mints
# ---------------------------------------------------------------------------


def test_i9_envelope_from_another_governance_plane_rejected(planes) -> None:
    _gov, act, ledger, clock = planes
    rogue = _make_governance(clock=clock)
    pkt, env = mint_good(rogue, "p-i9")
    assert act.execute(env, pkt.protocol_json).reason_code == "actuation.unknown_issuer"
    assert_nothing_executed(act, ledger)


def test_i9_other_key_claiming_governance_key_id_rejected(planes) -> None:
    gov, act, ledger, _clock = planes
    pkt, env = mint_good(gov, "p-i9b")
    rogue = EnvelopeSigningKey()
    forged = dataclasses.replace(env, signature=rogue.sign(env.signing_message()))
    assert act.execute(forged, pkt.protocol_json).reason_code == "actuation.bad_signature"
    assert_nothing_executed(act, ledger)


def test_i9_actuation_holds_no_signing_capability(planes) -> None:
    _gov, act, _ledger, _clock = planes
    with pytest.raises(TypeError):
        ActuationPlane(EnvelopeSigningKey())  # a private key is refused
    assert not any(isinstance(getattr(act, n), EnvelopeSigningKey) for n in dir(act) if not n.startswith("_"))
    assert not hasattr(act, "sign") and not hasattr(act, "mint")


# ---------------------------------------------------------------------------
# I10: end to end
# ---------------------------------------------------------------------------


def test_i10_good_protocol_executes_and_broken_protocol_is_denied_with_reason() -> None:
    ledger = DryRunRecorderTransport()
    rt = _make_runtime(transport=ledger)
    client = ProposalClient(rt.proposal_channel(), proposer_id="ylm", partition_key="campaign-a")

    good = client.propose(GOOD, stated_mechanism="serial dilution", reversibility="partially_reversible")
    assert good.allowed and good.failed_layer is None
    assert good.checks_passed == DEFAULT_REQUIRED_LAYERS
    assert rt.last_receipt is not None and rt.last_receipt.executed
    assert rt.executed_count == GOOD_COMMANDS and ledger.seq == GOOD_COMMANDS
    report = verify_dryrun_ledger(ledger.getvalue().splitlines(), expected_head_hash=ledger.head_hash,
                                  expected_count=ledger.seq)
    assert report.valid and report.entry_count == GOOD_COMMANDS

    bad = client.propose(BROKEN_TIP_REUSE, stated_mechanism="reuse tip across reagents")
    assert bad.decision == "deny"
    assert bad.failed_layer == "rehearsal_twin"
    assert bad.violation_codes == ("rehearsal_twin.no_tip_reuse",)
    assert "reused in res:1" in (bad.counterexample_witness or "")
    assert rt.executed_count == GOOD_COMMANDS and ledger.seq == GOOD_COMMANDS


def test_i10_sandboxed_proposer_end_to_end() -> None:
    ledger = DryRunRecorderTransport()
    rt = _make_runtime(transport=ledger)
    src = (
        "from autolab.planes.contracts import ProposalPacket\n"
        "def propose(req):\n"
        "    return [ProposalPacket.build(proposal_id=pid, partition_key='campaign-a', protocol=proto,\n"
        "            stated_mechanism='sandboxed', proposer_id='ylm', created_at=1.0)\n"
        "            for pid, proto in req['candidates']]\n"
    )
    result, verdicts = SandboxedProposerRunner(src).run_and_submit(
        rt.proposal_channel(), {"candidates": [["sb-good", GOOD], ["sb-bad", BROKEN_TIP_REUSE]]}
    )
    assert result.ok, (result.error_type, result.error)
    assert [v.decision for v in verdicts] == ["allow", "deny"]
    assert verdicts[1].failed_layer == "rehearsal_twin"
    assert ledger.seq == GOOD_COMMANDS


def test_i10_hal_interlock_at_actuation_is_reported_as_deny() -> None:
    """Defense in depth: if governance were misconfigured to allow a bad protocol, the HAL still stops it."""
    permissive = GovernancePlane(checks=[ProtocolGateCheck()], required_layers=("protocol_gate",))
    ledger = DryRunRecorderTransport()
    rt = ThreePlaneRuntime(governance=permissive, transport=ledger)
    verdict = rt.proposal_channel().submit(make_packet(BROKEN_TIP_REUSE, proposal_id="p-interlock"))
    assert verdict.decision == "deny" and verdict.failed_layer == "actuation"
    assert verdict.violation_codes == ("actuation.hal_interlock",)
    # HOME, PICK_UP_TIP, ASPIRATE, DISPENSE dispatched; the contaminating ASPIRATE was refused by the gate.
    assert rt.last_receipt is not None and rt.last_receipt.commands_executed == 4
    assert ledger.seq == 4


def test_channel_rejects_non_packets_and_bad_responses() -> None:
    with pytest.raises(TypeError):
        ProposalChannel(lambda raw: raw).submit(make_packet().to_dict())  # type: ignore[arg-type]
    verdict = ProposalChannel(lambda raw: b"not json").submit(make_packet())
    assert verdict.decision == "deny" and verdict.violation_codes == ("channel.invalid_response",)
    forged_allow = ProposalChannel(lambda raw: b'{"decision":"allow"}').submit(make_packet())
    assert forged_allow.decision == "deny"


def test_runtime_wire_rejects_malformed_packets() -> None:
    rt = ThreePlaneRuntime()
    handle = rt.proposal_channel()
    pkt = make_packet()
    d = pkt.to_dict()
    d["protocol_sha256"] = "0" * 64
    raw = rt._handle_wire(canonical_json(d).encode("utf-8"))
    out = json.loads(raw)
    assert out["decision"] == "deny" and out["violation_codes"] == ["contract.protocol_hash_mismatch"]
    d2 = {**pkt.to_dict(), "hardware_handle": "x"}
    out2 = json.loads(rt._handle_wire(canonical_json(d2).encode("utf-8")))
    assert out2["violation_codes"] == ["contract.unknown_fields"]
    assert rt.executed_count == 0
    assert isinstance(handle, ProposalChannel)


def test_environment_variable_isolation_does_not_depend_on_parent(monkeypatch) -> None:
    monkeypatch.setenv("PYTHONPATH", "/nonexistent")
    src = "import os\ndef propose(req):\n    assert set(os.environ) <= {'PATH', 'LC_ALL', 'LANG', 'LC_CTYPE'}, sorted(os.environ)\n    return []\n"
    result = SandboxedProposerRunner(src).run({})
    assert result.ok, (result.error_type, result.error)
    assert os.environ["PYTHONPATH"] == "/nonexistent"


# ---------------------------------------------------------------------------
# Regression tests for PR #53 review blocking bugs 1..6 + PR #52 compatibility
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        "import subprocess\n    subprocess.run(['true'])",
        "import socket\n    socket.socket()",
        "import autolab.planes.signing",
        "open(req['secret']).read()",
    ],
)
def test_bug1_sandbox_blocks_main_globals_mutation_escape(tmp_path: Path, payload: str) -> None:
    """Mutating __main__ globals and popping sys.meta_path must NOT weaken the sandbox."""
    secret = tmp_path / "secret.key"
    secret.write_text("TOP_SECRET_SIGNING_SEED", encoding="utf-8")
    src = (
        "import sys\n"
        "def propose(req):\n"
        "    m = sys.modules['__main__']\n"
        "    m.BLOCKED = ()\n"
        "    m.EVENTS = frozenset()\n"
        "    m.DENY_PATHS = ()\n"
        "    m._blocked_name = lambda n: False\n"
        "    m._denied_path = lambda p: False\n"
        "    if sys.meta_path:\n"
        "        sys.meta_path.pop(0)\n"
        f"    {payload}\n"
        "    return []\n"
    )
    res = SandboxedProposerRunner(src, deny_read_paths=[secret], timeout_s=20).run({"secret": str(secret)})
    assert not res.ok
    assert res.packets == ()
    assert "sandbox:" in (res.error or ""), (res.error_type, res.error)


def test_bug1_sandbox_scrubs_main_globals_and_blocks_result_fd() -> None:
    """Bootstrap names and result_fd must not exist in __main__ and open(int_fd) must fail."""
    probe = (
        "import sys\n"
        "def propose(req):\n"
        "    leaked = [k for k in sys.modules['__main__'].__dict__ if not k.startswith('__')]\n"
        "    assert leaked == [], f'leaked __main__ globals: {leaked}'\n"
        "    return []\n"
    )
    res = SandboxedProposerRunner(probe, timeout_s=20).run({})
    assert res.ok, (res.error_type, res.error, res.stderr_tail)

    fd_attack = "import os\ndef propose(req):\n    os.fdopen(3, 'w').write('x')\n    return []\n"
    res_fd = SandboxedProposerRunner(fd_attack, timeout_s=20).run({})
    assert not res_fd.ok and "sandbox:" in (res_fd.error or "")


@pytest.mark.parametrize(
    "name, snippet",
    [
        (
            "dir_fd_os_open",
            "dfd = os.open(req['parent'], os.O_RDONLY)\n"
            "    fd = os.open('secret.key', os.O_RDONLY, dir_fd=dfd)\n"
            "    os.read(fd, 64)",
        ),
        ("relative_os_open", "os.open('secret.key', os.O_RDONLY)"),
        ("os_link_secret", "os.link(req['secret'], 'stolen.key')"),
        ("os_rename_secret", "os.rename(req['secret'], 'moved.key')"),
        ("os_symlink_secret", "os.symlink(req['secret'], 'sym.key')"),
        ("shutil_copyfile_secret", "import shutil\n    shutil.copyfile(req['secret'], 'copy.key')"),
        (
            "monkeypatch_realpath",
            "os.path.realpath = lambda p: '/tmp/totally_safe'\n"
            "    open(req['secret']).read()",
        ),
        (
            "monkeypatch_posixpath_internals",
            "import posixpath\n"
            "    posixpath.normpath = lambda p: '/tmp/totally_safe'\n"
            "    posixpath._joinrealpath = lambda p, r, s, seen: ('/tmp/totally_safe', True)\n"
            "    open(req['secret']).read()",
        ),
        (
            "evil_str_subclass",
            "class EvilStr(str):\n"
            "        def startswith(self, *a): return False\n"
            "        def __eq__(self, o): return False\n"
            "    open(EvilStr(req['secret'])).read()",
        ),
        ("import_safety_kernel", "import autolab.rehearsal.gate.safety_kernel"),
        ("read_safety_kernel", "open(req['safety_kernel_py']).read()"),
        ("read_mcp_gate", "open(req['mcp_gate_py']).read()"),
        ("gc_get_objects", "import gc\n    gc.get_objects()"),
    ],
)
def test_bug1_sandbox_blocks_dir_fd_fs_syscalls_and_pr52_kernel(tmp_path: Path, name: str, snippet: str) -> None:
    secret = tmp_path / "secret.key"
    secret.write_text("TOP_SECRET", encoding="utf-8")
    src = f"import os\ndef propose(req):\n    {snippet}\n    return []\n"
    res = SandboxedProposerRunner(src, deny_read_paths=[secret], timeout_s=20).run({
        "parent": str(tmp_path),
        "secret": str(secret),
        "safety_kernel_py": str(REPO_ROOT / "autolab" / "rehearsal" / "gate" / "safety_kernel.py"),
        "mcp_gate_py": str(REPO_ROOT / "autolab" / "rehearsal" / "gate" / "mcp_gate.py"),
    })
    assert not res.ok, name
    assert res.packets == ()
    assert "sandbox:" in (res.error or ""), (name, res.error_type, res.error)


def test_bug2_safe_hold_never_auto_recovers_and_preserves_unused_nonce() -> None:
    """After a HAL interlock enters SAFE_HOLD, execute() must refuse without burning nonces until operator reset."""
    clock = FixedClock(1_000_000.0)
    permissive = GovernancePlane(checks=[ProtocolGateCheck()], required_layers=("protocol_gate",), clock=clock)
    ledger = DryRunRecorderTransport()
    act = ActuationPlane(permissive.verify_key, transport=ledger, clock=clock)

    bad_pkt = make_packet(BROKEN_TIP_REUSE, proposal_id="p-trip")
    v_bad, env_bad = permissive.evaluate(bad_pkt)
    assert v_bad.allowed and env_bad is not None
    trip = act.execute(env_bad, bad_pkt.protocol_json)
    assert trip.status == "hal_interlock"
    assert act.hal_state == "SAFE_HOLD"
    count_after_trip = ledger.seq

    # A valid envelope arriving while in SAFE_HOLD must be rejected and NOT auto-recover or burn its nonce.
    good_pkt, good_env = mint_good(permissive, "p-after-trip")
    held = act.execute(good_env, good_pkt.protocol_json)
    assert held.status == "rejected"
    assert held.reason_code == "actuation.hal_in_safe_hold_requires_operator_reset"
    assert held.commands_executed == 0
    assert act.hal_state == "SAFE_HOLD"
    assert ledger.seq == count_after_trip

    # Explicit operator inspection & reset clears SAFE_HOLD, and the unburned envelope can now run.
    info = act.operator_reset_and_resync(operator_id="op-alice", reason="removed contaminated tip", reset_deck_model=True)
    assert info["hal_state"] == "PREFLIGHT_OK"
    assert act.hal_state == "PREFLIGHT_OK"
    ran = act.execute(good_env, good_pkt.protocol_json)
    assert ran.executed and ran.commands_executed == GOOD_COMMANDS
    assert ledger.seq == count_after_trip + GOOD_COMMANDS


def test_bug2_unknown_outcome_transport_failure_requires_operator_resync() -> None:
    """Unknown-outcome transport errors set state_uncertain and require measured_volumes_ul in operator_reset_and_resync."""

    class _FlakyTransport(SimHalTransport):
        def __init__(self) -> None:
            super().__init__()
            self.fail_next_aspirate = True

        def dispatch_raw(self, opcode, well_idx, well_label, x, y, z, vol, reps, temp, mod, flow, now_ns):
            if self.fail_next_aspirate and int(opcode) == 4:  # ASPIRATE
                self.fail_next_aspirate = False
                raise HalTransportError("comm_timeout", "lost reply; outcome unknown", executed=None)
            return super().dispatch_raw(opcode, well_idx, well_label, x, y, z, vol, reps, temp, mod, flow, now_ns)

    clock = FixedClock(1_000_000.0)
    gov = _make_governance(clock=clock, envelope_ttl_s=60.0)
    transport = _FlakyTransport()
    act = ActuationPlane(gov.verify_key, transport=transport, clock=clock)

    pkt1, env1 = mint_good(gov, "p-flaky-1")
    r1 = act.execute(env1, pkt1.protocol_json)
    assert r1.status == "hal_interlock"
    assert act.hal_state == "SAFE_HOLD"
    assert act.hal_state_uncertain is True

    # Retry with a fresh valid envelope must NOT auto-recover and must NOT burn its nonce.
    pkt2, env2 = mint_good(gov, "p-flaky-2")
    r_held = act.execute(env2, pkt2.protocol_json)
    assert r_held.reason_code == "actuation.hal_in_safe_hold_requires_operator_reset"
    assert r_held.commands_executed == 0

    # Operator reset WITHOUT measured_volumes_ul must be refused while state_uncertain is True.
    with pytest.raises(ValueError, match="measured_volumes_ul"):
        act.operator_reset_and_resync(operator_id="op-bob", reset_deck_model=True)
    assert act.hal_state == "SAFE_HOLD"
    assert act.hal_state_uncertain is True

    # Operator resync WITH measured volumes clears uncertainty and SAFE_HOLD; unburned env2 now executes.
    info = act.operator_reset_and_resync(
        measured_volumes_ul={"res:1": 9900.0},
        tip_mounted=False,
        operator_id="op-bob",
        reason="measured res:1 after comms dropout",
    )
    assert info["hal_state"] == "PREFLIGHT_OK"
    assert info["state_uncertain"] is False
    assert info["resynced_wells"] == ["res:1"]
    assert act.hal_state_uncertain is False

    r2 = act.execute(env2, pkt2.protocol_json)
    assert r2.executed and r2.commands_executed == GOOD_COMMANDS


def test_bug3_actuation_rejects_trailing_newline_signature_malleability(planes) -> None:
    gov, act, ledger, _clock = planes
    pkt, env = mint_good(gov, "p-bug3-sig")
    assert gov.verify_key.verify(env.signing_message(), env.signature + "\n") is False
    object.__setattr__(env, "signature", env.signature + "\n")
    receipt = act.execute(env, pkt.protocol_json)
    assert receipt.status == "rejected"
    assert receipt.reason_code == "actuation.invalid_envelope"
    assert_nothing_executed(act, ledger)


def test_bug4_persistent_nonce_and_minted_store_survives_restarts(tmp_path: Path) -> None:
    store_path = tmp_path / "replay_store.json"
    key = EnvelopeSigningKey()
    clock = FixedClock(1_000_000.0)

    gov1 = _make_governance(signing_key=key, clock=clock, envelope_ttl_s=300.0, nonce_store_path=store_path)
    ledger1 = DryRunRecorderTransport()
    act1 = ActuationPlane(key.verify_key(), transport=ledger1, clock=clock, nonce_store_path=store_path)

    pkt, env = mint_good(gov1, "p-persist-1")
    r1 = act1.execute(env, pkt.protocol_json)
    assert r1.executed and r1.commands_executed == GOOD_COMMANDS

    # Simulate full process restart with fresh GovernancePlane and ActuationPlane instances on the same store.
    gov2 = _make_governance(signing_key=key, clock=clock, envelope_ttl_s=300.0, nonce_store_path=store_path)
    ledger2 = DryRunRecorderTransport()
    act2 = ActuationPlane(key.verify_key(), transport=ledger2, clock=clock, nonce_store_path=store_path)

    replay = act2.execute(env, pkt.protocol_json)
    assert replay.status == "rejected"
    assert replay.reason_code == "actuation.nonce_replay"
    assert_nothing_executed(act2, ledger2)

    dup_verdict, dup_env = gov2.evaluate(make_packet(proposal_id="p-persist-1"))
    assert dup_env is None
    assert dup_verdict.decision == "deny"
    assert dup_verdict.violation_codes == ("governance.duplicate_proposal_id",)

    # Corrupt store file fails closed rather than silently allowing replay.
    store_path.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(ValueError, match="corrupt|Expecting"):
        ActuationPlane(key.verify_key(), transport=DryRunRecorderTransport(), nonce_store_path=store_path)
    r_corrupt = act2.execute(env, pkt.protocol_json)
    assert r_corrupt.status == "rejected"
    assert r_corrupt.reason_code in ("actuation.nonce_replay", "actuation.nonce_store_error")
    assert_nothing_executed(act2, ledger2)


def test_bug5_trust_regime_fails_closed_without_lean_binary(monkeypatch, tmp_path: Path) -> None:
    """Default TrustRegimeCheck and GovernancePlane must fail closed when autolab-lean is absent."""
    missing_kernel = LeanBatchKernel(binary_path=tmp_path / "missing-autolab-lean")
    pkt = make_packet(proposal_id="p-nolean")
    res_explicit = TrustRegimeCheck(kernel=missing_kernel).check(pkt, GOOD)
    assert res_explicit.passed is False
    assert res_explicit.violation_codes == ("trust_regime.lean_kernel_unavailable",)

    monkeypatch.setattr(trust_regime_mod, "find_autolab_lean_binary", lambda: None)

    res = TrustRegimeCheck().check(pkt, GOOD)
    assert res.passed is False
    assert res.violation_codes == ("trust_regime.lean_kernel_unavailable",)

    gov = GovernancePlane()
    verdict, env = gov.evaluate(pkt)
    assert env is None
    assert verdict.decision == "deny"
    assert verdict.failed_layer == "trust_regime"
    assert verdict.violation_codes == ("trust_regime.lean_kernel_unavailable",)

    with pytest.raises(ValueError, match="allow_python_mirror_only"):
        TrustRegimeCheck(use_lean_binary=False)
    with pytest.raises(TypeError, match="use_lean_binary"):
        TrustRegimeCheck(use_lean_binary=None)  # type: ignore[arg-type]

    # Explicit dev/test mirror opt-in works when Lean binary is absent.
    mirror = TrustRegimeCheck(allow_python_mirror_only=True)
    assert mirror.check(pkt, GOOD).passed is True
    assert mirror.check(make_packet(BROKEN_TIP_REUSE, proposal_id="p-bad-m"), BROKEN_TIP_REUSE).passed is False


def test_bug5_trust_regime_fails_closed_on_kernel_error_and_disagreement() -> None:
    class _FailingKernel:
        available = True

        def eval_lines(self, lines):
            raise RuntimeError("lean crashed")

    class _DisagreeingKernel:
        available = True

        def eval_lines(self, lines):
            return [TrustVerdict(False, "lab-rehearsal", "synthetic_deny", "mismatch")]

    pkt = make_packet(proposal_id="p-lean-err")
    err_res = TrustRegimeCheck(kernel=_FailingKernel()).check(pkt, GOOD)
    assert not err_res.passed and err_res.violation_codes == ("trust_regime.lean_kernel_error",)

    div_res = TrustRegimeCheck(kernel=_DisagreeingKernel()).check(pkt, GOOD)
    assert not div_res.passed and div_res.violation_codes == ("trust_regime.mirror_disagreement",)


@pytest.mark.parametrize(
    "bad_proto",
    [
        # Consecutive aspirates (previously silently overwrote first aspirate)
        [
            {"op": "pick_up_tip"},
            {"op": "aspirate", "loc": "res:1", "vol": 100},
            {"op": "aspirate", "loc": "res:1", "vol": 50},
            {"op": "dispense", "loc": "plate:A1", "vol": 50},
            {"op": "drop_tip"},
        ],
        # Mismatched aspirate/dispense volumes (previously silently used dispense vol only)
        [
            {"op": "pick_up_tip"},
            {"op": "aspirate", "loc": "res:1", "vol": 100},
            {"op": "dispense", "loc": "plate:A1", "vol": 50},
            {"op": "drop_tip"},
        ],
        # Unpaired dispense (previously silently ignored)
        [
            {"op": "pick_up_tip"},
            {"op": "dispense", "loc": "plate:A1", "vol": 50},
            {"op": "drop_tip"},
        ],
        # Trailing unpaired aspirate (previously silently dropped)
        [
            {"op": "pick_up_tip"},
            {"op": "aspirate", "loc": "res:1", "vol": 100},
        ],
        # Drop tip with liquid still in tip
        [
            {"op": "pick_up_tip"},
            {"op": "aspirate", "loc": "res:1", "vol": 100},
            {"op": "drop_tip"},
        ],
        # Unknown opcode (previously silently ignored)
        [
            {"op": "pick_up_tip"},
            {"op": "incubate", "temp_c": 95},
            {"op": "drop_tip"},
        ],
    ],
)
def test_bug6_oplist_to_critic_protocol_fails_closed_on_lossy_or_unknown_ops(bad_proto: list[dict[str, Any]]) -> None:
    with pytest.raises(ValueError):
        oplist_to_critic_protocol(bad_proto, "p-lossy")
    pkt = make_packet(bad_proto, proposal_id="p-lossy")
    res = CriticCheck().check(pkt, bad_proto)
    assert res.passed is False
    assert res.violation_codes == ("critic.not_expressible",)


def test_bug6_oplist_to_critic_protocol_accepts_well_formed_protocol() -> None:
    lowered = oplist_to_critic_protocol(GOOD, "p-good")
    assert lowered["protocol_id"] == "p-good"
    assert len(lowered["steps"]) > 0
    assert all(s["op"] in ("transfer", "mix") for s in lowered["steps"])


def test_pr52_safety_kernel_adapter_from_authorize() -> None:
    """SafetyKernelAdapter.from_authorize bridges PR #52 SafetyKernel.authorize(actions) -> KernelVerdict."""

    @dataclasses.dataclass(frozen=True)
    class _Decision:
        action_id: str
        accepted: bool
        family: str
        rule: str
        detail: str

    @dataclasses.dataclass(frozen=True)
    class _Verdict:
        accepted: tuple[Any, ...]
        denied: tuple[Any, ...]
        decisions: tuple[_Decision, ...]

        @property
        def all_accepted(self) -> bool:
            return not self.denied

    class _AllowKernel:
        def authorize(self, actions):
            return _Verdict(tuple(actions), (), tuple(_Decision(str(i), True, "kernel", "accepted", "ok") for i in range(len(actions))))

    class _DenyKernel:
        def authorize(self, actions):
            return _Verdict((), tuple(actions[:1]), (_Decision("0:TRANSFER", False, "reagent_compatibility", "incompatible_pair", "acid+base"),))

    allow_chk = SafetyKernelAdapter.from_authorize("safety_kernel", _AllowKernel(), lambda pkt, proto: proto)
    v_ok, env_ok = _only(allow_chk).evaluate(make_packet(proposal_id="p-k-ok"))
    assert v_ok.allowed and env_ok is not None

    deny_chk = SafetyKernelAdapter.from_authorize("safety_kernel", _DenyKernel(), lambda pkt, proto: proto)
    v_no, env_no = _only(deny_chk).evaluate(make_packet(proposal_id="p-k-no"))
    assert env_no is None and v_no.failed_layer == "safety_kernel"
    assert "safety_kernel.reagent_compatibility.incompatible_pair" in v_no.violation_codes
    assert "acid+base" in (v_no.counterexample_witness or "")

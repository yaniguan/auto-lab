"""Governance Plane: deterministic, fail-closed evaluation of ProposalPackets.

``GovernancePlane.evaluate(packet)`` returns ``(SafetyVerdict, CapabilityEnvelope | None)``.
An envelope is minted only when every configured check passes and every required
layer is present. Anything else is a denial:

- the input is not an exact ``ProposalPacket`` or fails contract re-validation;
- a required checker is missing, or no checker is configured;
- a checker raises, returns a malformed result, or reports failure;
- a checker would repair the protocol (the pre-hardware decoder's Try-Again stage).
  Governance never rewrites a proposal; a repair suggestion is returned as a
  denial with a witness so the Proposal Plane can resubmit a new packet.

Checks wrap the existing gates on ``main``:

==================== ======================================================
layer                existing gate
==================== ======================================================
protocol_gate        ``autolab.rehearsal.gate.protocol_gate.verify_protocol``
rehearsal_twin       ``autolab.rehearsal.core.rehearse`` + ``verify``
trust_regime         ``autolab.rehearsal.gate.trust_regime.py_check_rehearsal``
                     (plus the compiled Lean checker when it is built)
hal_dry_run          ``autolab.hardware.hal.PreExecutionSafetyGate`` on a fresh deck
prehardware_decoder  ``autolab.prehardware_safety_decoder.PreHardwareSafetyDecoder``
critic (opt-in)      ``autolab.world_model.critic.evaluate_protocol_critic``
==================== ======================================================

PR #52 adapter point: the Safety Kernel from PR #52 is not on ``main``. Any object
that satisfies ``SafetyKernelProtocol`` (a ``name`` and a ``check(packet, protocol)``
returning ``CheckResult``) can be passed in ``checks=`` and listed in
``required_layers=``. ``SafetyKernelAdapter`` wraps a plain callable for that purpose.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import secrets
import time
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence, runtime_checkable

from ._replay_store import PersistentTokenStore
from .contracts import (
    ENVELOPE_SCHEMA_VERSION,
    CapabilityEnvelope,
    ContractViolation,
    ProposalPacket,
    SafetyVerdict,
    envelope_signing_message,
    sha256_hex,
)
from .signing import EnvelopeSigningKey, EnvelopeVerifyKey

DEFAULT_ENVELOPE_TTL_S = 60.0
MAX_ENVELOPE_TTL_S = 3600.0


# ---------------------------------------------------------------------------
# Check interface
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CheckResult:
    """Outcome of one deterministic check."""

    layer: str
    passed: bool
    violation_codes: tuple[str, ...] = ()
    witness: str | None = None

    @classmethod
    def ok(cls, layer: str) -> "CheckResult":
        return cls(layer, True)

    @classmethod
    def fail(cls, layer: str, codes: Iterable[str], witness: str | None) -> "CheckResult":
        if isinstance(codes, (str, bytes)):
            raise TypeError("CheckResult.fail codes must be an iterable of strings, not a bare str/bytes")
        return cls(layer, False, tuple(codes) or (f"{layer}.failed",), witness)


@runtime_checkable
class SafetyKernelProtocol(Protocol):
    """Interface every Governance check implements.

    ``check`` receives a validated, governance-owned packet and a fresh parsed copy
    of its protocol. It must not mutate either; the result must name the same
    ``layer`` as ``name``. To adapt PR #52's ``SafetyKernel.authorize(actions) -> KernelVerdict``,
    use ``SafetyKernelAdapter.from_authorize(...)``.
    """

    name: str

    def check(self, packet: ProposalPacket, protocol: Any) -> CheckResult: ...


class SafetyKernelAdapter:
    """Wrap a callable ``(packet, protocol) -> CheckResult | Mapping`` as a Governance check.

    A Mapping result must be exactly ``{"passed": bool, "violation_codes": [...], "witness": str|None}``.
    Use ``SafetyKernelAdapter.from_authorize(...)`` to wrap PR #52's
    ``SafetyKernel.authorize(actions) -> KernelVerdict`` directly.
    """

    def __init__(self, name: str, evaluate: Callable[[ProposalPacket, Any], Any]) -> None:
        self.name = name
        self._evaluate = evaluate

    @classmethod
    def from_authorize(
        cls,
        name: str,
        kernel: Any,
        build_actions: Callable[[ProposalPacket, Any], Sequence[Any]],
    ) -> "SafetyKernelAdapter":
        """Adapt a PR #52 ``SafetyKernel`` (``authorize(actions) -> KernelVerdict``) as a Governance check."""
        if not callable(getattr(kernel, "authorize", None)):
            raise TypeError("kernel must expose an authorize(actions) method")
        if not callable(build_actions):
            raise TypeError("build_actions must be callable")

        def _evaluate(packet: ProposalPacket, protocol: Any) -> CheckResult:
            actions = tuple(build_actions(packet, protocol))
            verdict = kernel.authorize(actions)
            all_accepted = getattr(verdict, "all_accepted", None)
            denied = getattr(verdict, "denied", None)
            decisions = getattr(verdict, "decisions", None)
            if (
                type(all_accepted) is not bool
                or not isinstance(denied, (tuple, list))
                or not isinstance(decisions, (tuple, list))
            ):
                raise TypeError(f"kernel.authorize returned malformed verdict {type(verdict).__name__}")
            if all_accepted and not denied:
                if any(not getattr(d, "accepted", False) for d in decisions):
                    raise TypeError("kernel verdict reports all_accepted=True with a denied decision")
                return CheckResult.ok(name)
            codes: list[str] = []
            witness_parts: list[str] = []
            for d in decisions:
                if not getattr(d, "accepted", True):
                    fam = str(getattr(d, "family", "kernel"))
                    rule = str(getattr(d, "rule", "denied"))
                    code = f"{name}.{fam}.{rule}"
                    if code not in codes:
                        codes.append(code)
                    aid = str(getattr(d, "action_id", ""))
                    detail = str(getattr(d, "detail", ""))
                    witness_parts.append(f"{aid} [{fam}/{rule}]: {detail}" if aid else f"[{fam}/{rule}]: {detail}")
            return CheckResult.fail(
                name,
                codes or (f"{name}.denied",),
                "; ".join(witness_parts[:8]) or "safety kernel denied proposal",
            )

        return cls(name, _evaluate)

    def check(self, packet: ProposalPacket, protocol: Any) -> CheckResult:
        out = self._evaluate(packet, protocol)
        if type(out) is CheckResult:
            return out
        if isinstance(out, Mapping) and set(out) == {"passed", "violation_codes", "witness"}:
            if type(out["passed"]) is not bool:
                raise TypeError("adapter result 'passed' must be bool")
            if out["passed"]:
                return CheckResult.ok(self.name)
            if isinstance(out["violation_codes"], (str, bytes)):
                raise TypeError("adapter result 'violation_codes' must be a sequence, not a bare string")
            return CheckResult.fail(self.name, tuple(str(c) for c in out["violation_codes"]), out["witness"])
        raise TypeError(f"adapter {self.name!r} returned unsupported result {type(out).__name__}")


# ---------------------------------------------------------------------------
# Built-in checks over existing gates
# ---------------------------------------------------------------------------


class ProtocolGateCheck:
    """``verify_protocol`` schema, tip, and volume rules."""

    name = "protocol_gate"

    def __init__(self, *, pip_min: float = 20.0, pip_max: float = 300.0, well_max: float = 300.0) -> None:
        self._kw = {"pip_min": pip_min, "pip_max": pip_max, "well_max": well_max}

    def check(self, packet: ProposalPacket, protocol: Any) -> CheckResult:
        from autolab.rehearsal.gate.protocol_gate import verify_protocol

        if type(protocol) is not list:
            return CheckResult.fail(self.name, ("protocol_gate.schema",), "oplist/v1 protocol must be a JSON list")
        v = verify_protocol(protocol, **self._kw)
        if v.passed:
            return CheckResult.ok(self.name)
        witness = "; ".join(v.diagnostics) if v.diagnostics else v.reason
        return CheckResult.fail(self.name, (f"protocol_gate.{v.layer or 'rejected'}",), witness)


class RehearsalTwinCheck:
    """Symbolic lab-rehearsal digital twin (``rehearse`` + default-deny ``verify``)."""

    name = "rehearsal_twin"

    def check(self, packet: ProposalPacket, protocol: Any) -> CheckResult:
        from autolab.rehearsal.core import rehearse, verify

        trace, end = rehearse(protocol)
        ok, violations = verify(trace, end)
        if ok and not violations:
            return CheckResult.ok(self.name)
        codes = []
        for v in violations:
            c = f"rehearsal_twin.{v.get('rule', 'violation')}"
            if c not in codes:
                codes.append(c)
        witness = "; ".join(f"step {v.get('step')}: {v.get('message')}" for v in violations[:8])
        return CheckResult.fail(self.name, codes or ("rehearsal_twin.denied",), witness or "rehearsal denied")


_TR_PLATE_IDS = {f"plate:{r}{c}": i * 12 + (c - 1) for i, r in enumerate("ABCDEFGH") for c in range(1, 13)}
_TR_RES_IDS = {f"res:{c}": 100 + c for c in range(1, 13)}


class _NotExpressible(ValueError):
    pass


def _tenths(value: Any) -> int:
    if type(value) not in (int, float):
        raise _NotExpressible(f"volume {value!r} is not numeric")
    t = round(float(value) * 10.0)
    if abs(t - float(value) * 10.0) > 1e-6 or t <= 0:
        raise _NotExpressible(f"volume {value!r} is not a positive multiple of 0.1 uL")
    return int(t)


def oplist_to_trust_regime(protocol: Any) -> tuple[list[dict[str, Any]], list[tuple[Any, ...]]]:
    """Lower an oplist/v1 protocol to ``py_check_rehearsal`` wells and steps (volumes in 0.1 uL).

    Only aspirate-then-dispense pairs with equal volume are expressible as ``xfer``;
    anything else raises ``_NotExpressible`` (and Governance denies).
    """
    from autolab.rehearsal.core import PLATE_DEAD_VOL, RES_DEAD_VOL, RES_MAX, START, WELL_MAX

    wells: list[dict[str, Any]] = []
    flags = {"hasBuffer": False, "hasSample": False, "frozen": False, "sealed": False}
    for loc, wid in _TR_PLATE_IDS.items():
        wells.append({"wellId": wid, "vol": 0, "cap": _tenths(WELL_MAX), "deadVol": _tenths(PLATE_DEAD_VOL),
                      "soluteAmt": 0, **flags})
    for loc, wid in _TR_RES_IDS.items():
        init = START.get(loc)
        vol = _tenths(init[0]) if init else 0
        tag = str(init[1]) if init else ""
        wells.append({
            "wellId": wid, "vol": vol, "cap": _tenths(RES_MAX),
            "deadVol": _tenths(RES_DEAD_VOL) if vol else 0,
            "soluteAmt": vol if tag == "sample" else 0,
            **flags, "hasBuffer": tag == "buffer", "hasSample": tag == "sample",
        })
    ids = {**_TR_PLATE_IDS, **_TR_RES_IDS}

    def wid(loc: Any) -> int:
        if type(loc) is not str or loc not in ids:
            raise _NotExpressible(f"unknown location {loc!r}")
        return ids[loc]

    if type(protocol) is not list or not protocol:
        raise _NotExpressible("protocol must be a non-empty list")
    steps: list[tuple[Any, ...]] = []
    pending: tuple[int, int] | None = None
    for i, st in enumerate(protocol, 1):
        if type(st) is not dict:
            raise _NotExpressible(f"step {i} is not an object")
        op = st.get("op")
        if op == "pick_up_tip":
            if pending:
                raise _NotExpressible(f"step {i}: pick_up_tip with liquid in tip")
            steps.append(("pick",))
        elif op == "drop_tip":
            if pending:
                raise _NotExpressible(f"step {i}: drop_tip with liquid in tip")
            steps.append(("drop",))
        elif op == "aspirate":
            if pending:
                raise _NotExpressible(f"step {i}: multi-aspirate is not expressible as xfer")
            pending = (wid(st.get("loc")), _tenths(st.get("vol")))
        elif op == "dispense":
            if not pending:
                raise _NotExpressible(f"step {i}: dispense without preceding aspirate")
            dst, v = wid(st.get("loc")), _tenths(st.get("vol"))
            if v != pending[1]:
                raise _NotExpressible(f"step {i}: partial dispense is not expressible as xfer")
            steps.append(("xfer", pending[0], dst, v))
            pending = None
        elif op == "mix":
            if pending:
                raise _NotExpressible(f"step {i}: mix with liquid in tip")
            reps = st.get("reps", 1)
            if type(reps) is not int:
                raise _NotExpressible(f"step {i}: reps {reps!r}")
            steps.append(("mix", wid(st.get("loc")), _tenths(st.get("vol")), reps))
        else:
            raise _NotExpressible(f"step {i}: unknown op {op!r}")
    if pending:
        raise _NotExpressible("protocol ends with liquid in tip")
    return wells, steps


class TrustRegimeCheck:
    """``trust_regime`` rehearsal rule set (compiled Lean binary required by default; Python mirror cross-checks)."""

    name = "trust_regime"

    def __init__(
        self,
        *,
        use_lean_binary: bool = True,
        allow_python_mirror_only: bool = False,
        pip_min_ul: float = 20.0,
        pip_max_ul: float = 300.0,
        kernel: Any | None = None,
    ) -> None:
        if type(use_lean_binary) is not bool:
            raise TypeError("use_lean_binary must be a bool")
        if type(allow_python_mirror_only) is not bool:
            raise TypeError("allow_python_mirror_only must be a bool")
        if not use_lean_binary and not allow_python_mirror_only:
            raise ValueError(
                "TrustRegimeCheck cannot disable the compiled Lean binary without explicit "
                "allow_python_mirror_only=True (dev/test mode only)"
            )
        self._use_lean = use_lean_binary
        self._allow_python_mirror_only = allow_python_mirror_only
        self._pip = (_tenths(pip_min_ul), _tenths(pip_max_ul))
        self._kernel = kernel

    def check(self, packet: ProposalPacket, protocol: Any) -> CheckResult:
        import subprocess

        from autolab.rehearsal.gate.trust_regime import LeanBatchKernel, format_rehearsal_tsv, py_check_rehearsal

        try:
            wells, steps = oplist_to_trust_regime(protocol)
        except _NotExpressible as exc:
            return CheckResult.fail(self.name, ("trust_regime.not_expressible",), str(exc))
        proto_hash = int(packet.protocol_sha256[:15], 16)
        py = py_check_rehearsal(self._pip[0], self._pip[1], proto_hash, [], wells, steps)
        kernel = self._kernel if self._kernel is not None else LeanBatchKernel()
        if self._use_lean:
            if not kernel.available:
                if not self._allow_python_mirror_only:
                    return CheckResult.fail(
                        self.name,
                        ("trust_regime.lean_kernel_unavailable",),
                        "compiled autolab-lean binary not found; failing closed",
                    )
            else:
                line = format_rehearsal_tsv(self._pip[0], self._pip[1], proto_hash, [], wells, steps)
                try:
                    (lean,) = kernel.eval_lines([line])
                except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                    return CheckResult.fail(self.name, ("trust_regime.lean_kernel_error",), str(exc))
                if (lean.allowed, lean.rule) != (py.allowed, py.rule):
                    return CheckResult.fail(
                        self.name,
                        ("trust_regime.mirror_disagreement",),
                        f"python={py.allowed}/{py.rule} lean={lean.allowed}/{lean.rule}",
                    )
                if lean.allowed:
                    return CheckResult.ok(self.name)
                return CheckResult.fail(self.name, (f"trust_regime.{lean.rule}",), lean.detail)
        if py.allowed:
            return CheckResult.ok(self.name)
        return CheckResult.fail(self.name, (f"trust_regime.{py.rule}",), py.detail)


class HalDryRunCheck:
    """Compile to HAL commands and replay them through ``PreExecutionSafetyGate`` on a fresh deck."""

    name = "hal_dry_run"

    def check(self, packet: ProposalPacket, protocol: Any) -> CheckResult:
        from autolab.hardware.hal import HardwareSafetyError, PreExecutionSafetyGate

        from .hal_binding import ProtocolCompileError, build_planes_deck, compile_oplist, default_pipette

        try:
            cmds = compile_oplist(protocol)
        except ProtocolCompileError as exc:
            return CheckResult.fail(self.name, (f"hal_binding.{exc.code}",), str(exc))
        gate = PreExecutionSafetyGate(build_planes_deck(), pipette=default_pipette())
        for i, c in enumerate(cmds):
            c = gate.compile_command(c)
            try:
                gate.validate_and_commit_raw(
                    int(c.opcode), c.well_idx, c.well_id, c.x_mm, c.y_mm, c.z_mm, c.volume_ul, c.repetitions, c.temp_c
                )
            except HardwareSafetyError as exc:
                return CheckResult.fail(self.name, (f"hal_dry_run.{exc.rule}",), f"command {i}: {exc.detail}")
        if gate.tip_mounted:
            return CheckResult.fail(self.name, ("hal_dry_run.tip_mounted_at_end",), "tip still mounted at end")
        return CheckResult.ok(self.name)


_UNSET_POLICY = object()
_DEFAULT_PLANES_REAGENT_CLASSES: dict[str, str] = {
    "res:1": "aqueous_buffer",
    "res:2": "aqueous_buffer",
}


class PreHardwareDecoderCheck:
    """``PreHardwareSafetyDecoder.decode_and_verify`` with repair treated as denial."""

    name = "prehardware_decoder"

    def __init__(
        self,
        decoder: Any | None = None,
        *,
        verify_with_lean_kernel: bool | None = None,
        reagent_class_by_well: Any = _UNSET_POLICY,
        enclosure_capability: Any = _UNSET_POLICY,
    ) -> None:
        if verify_with_lean_kernel is not None and type(verify_with_lean_kernel) is not bool:
            raise TypeError("verify_with_lean_kernel must be a bool or None")
        self._decoder = decoder
        self._verify_with_lean_kernel = verify_with_lean_kernel
        self._reagent_class_by_well = reagent_class_by_well
        self._enclosure_capability = enclosure_capability

    def check(self, packet: ProposalPacket, protocol: Any) -> CheckResult:
        from autolab.prehardware_safety_decoder import PreHardwareProtocolSpec, PreHardwareSafetyDecoder
        from autolab.rehearsal.gate.safety_kernel import ContainmentLevel

        from .hal_binding import ProtocolCompileError, build_planes_deck, compile_oplist, default_pipette

        try:
            cmds = compile_oplist(protocol)
        except ProtocolCompileError as exc:
            return CheckResult.fail(self.name, (f"hal_binding.{exc.code}",), str(exc))
        # `build_planes_deck()` tags res:1="buffer" and res:2="sample" so ExactRationalLean4SafetyGate
        # enforces distinct-stock wet-tip bitmask isolation (catching tip reuse and stock mix
        # contamination). For SafetyKernel policy classification, the oplist/v1 serial-dilution deck
        # holds aqueous assay reagents unless the caller explicitly supplies stricter classes/containment.
        reagent_classes = (
            dict(_DEFAULT_PLANES_REAGENT_CLASSES)
            if self._reagent_class_by_well is _UNSET_POLICY
            else dict(self._reagent_class_by_well)
        )
        enclosure = (
            ContainmentLevel.OPEN_BENCH
            if self._enclosure_capability is _UNSET_POLICY
            else self._enclosure_capability
        )
        spec = PreHardwareProtocolSpec(
            protocol_id=packet.proposal_id,
            description=packet.stated_mechanism[:512],
            commands=cmds,
            reagent_class_by_well=reagent_classes,
            enclosure_capability=enclosure,
        )
        decoder = self._decoder if self._decoder is not None else PreHardwareSafetyDecoder()
        decode_kwargs: dict[str, Any] = {"pipette": default_pipette()}
        if self._verify_with_lean_kernel is not None:
            decode_kwargs["verify_with_lean_kernel"] = self._verify_with_lean_kernel
        decision = decoder.decode_and_verify(spec, build_planes_deck(), **decode_kwargs)
        if not decision.authorized:
            reason = decision.safe_hold_reason.value if decision.safe_hold_reason is not None else "safe_hold"
            return CheckResult.fail(self.name, (f"prehardware_decoder.{reason}",), decision.detail)
        repaired = decision.try_again is not None or tuple(decision.verified_protocol.commands) != cmds
        if repaired:
            tags = ()
            if decision.try_again is not None and decision.try_again.winning_attempt is not None:
                tags = tuple(getattr(decision.try_again.winning_attempt, "patch_tags", ()) or ())
            return CheckResult.fail(
                self.name,
                ("prehardware_decoder.repair_required",),
                "decoder authorized only a repaired protocol; governance does not apply repairs"
                + (f" (suggested patches: {', '.join(map(str, tags))})" if tags else ""),
            )
        return CheckResult.ok(self.name)


def _strict_positive_volume(value: Any, *, step: int) -> float:
    if type(value) not in (int, float) or not math.isfinite(float(value)) or float(value) <= 0.0:
        raise _NotExpressible(f"step {step}: invalid volume {value!r}")
    return float(value)


def oplist_to_critic_protocol(protocol: Any, proposal_id: str) -> dict[str, Any]:
    """Strictly lower aspirate/dispense pairs and mixes to the critic's canonical step form.

    Fails closed (raises ``ValueError``) on consecutive unpaired aspirates, unpaired
    dispenses, mismatched aspirate/dispense volumes, liquid remaining in tip on tip or
    mix ops or at end of protocol, unknown opcodes, unexpected keys, or invalid operands.
    """
    if type(protocol) is not list or not protocol:
        raise _NotExpressible("protocol must be a non-empty list")
    if type(proposal_id) is not str or not proposal_id:
        raise _NotExpressible("proposal_id must be a non-empty string")
    steps: list[dict[str, Any]] = []
    pending: tuple[str, float] | None = None
    new_tip = False
    for idx, st in enumerate(protocol, 1):
        if type(st) is not dict:
            raise _NotExpressible(f"step {idx}: step must be an object")
        op = st.get("op")
        if op == "pick_up_tip":
            if set(st) != {"op"}:
                raise _NotExpressible(f"step {idx}: pick_up_tip has unexpected keys {sorted(st)}")
            if pending is not None:
                raise _NotExpressible(f"step {idx}: pick_up_tip with unpaired aspirate still in tip")
            new_tip = True
        elif op == "drop_tip":
            if set(st) != {"op"}:
                raise _NotExpressible(f"step {idx}: drop_tip has unexpected keys {sorted(st)}")
            if pending is not None:
                raise _NotExpressible(f"step {idx}: drop_tip with unpaired aspirate still in tip")
            new_tip = False
        elif op == "aspirate":
            if set(st) != {"op", "loc", "vol"}:
                raise _NotExpressible(f"step {idx}: aspirate has unexpected keys {sorted(st)}")
            if pending is not None:
                raise _NotExpressible(f"step {idx}: consecutive aspirate without intervening dispense")
            loc = st["loc"]
            if type(loc) is not str or not loc:
                raise _NotExpressible(f"step {idx}: invalid aspirate loc {loc!r}")
            vol = _strict_positive_volume(st["vol"], step=idx)
            pending = (loc, vol)
        elif op == "dispense":
            if set(st) != {"op", "loc", "vol"}:
                raise _NotExpressible(f"step {idx}: dispense has unexpected keys {sorted(st)}")
            if pending is None:
                raise _NotExpressible(f"step {idx}: unpaired dispense without preceding aspirate")
            loc = st["loc"]
            if type(loc) is not str or not loc:
                raise _NotExpressible(f"step {idx}: invalid dispense loc {loc!r}")
            vol = _strict_positive_volume(st["vol"], step=idx)
            src_loc, asp_vol = pending
            if abs(vol - asp_vol) > 1e-9:
                raise _NotExpressible(
                    f"step {idx}: mismatched aspirate ({asp_vol:g} uL) and dispense ({vol:g} uL) volumes"
                )
            steps.append({
                "op": "transfer",
                "source": src_loc,
                "dest": loc,
                "volume_ul": vol,
                "new_tip": new_tip,
            })
            new_tip, pending = False, None
        elif op == "mix":
            keys = set(st)
            if not {"op", "loc", "vol"} <= keys or not keys <= {"op", "loc", "vol", "reps"}:
                raise _NotExpressible(f"step {idx}: mix has unexpected keys {sorted(st)}")
            if pending is not None:
                raise _NotExpressible(f"step {idx}: mix with unpaired aspirate still in tip")
            loc = st["loc"]
            if type(loc) is not str or not loc:
                raise _NotExpressible(f"step {idx}: invalid mix loc {loc!r}")
            vol = _strict_positive_volume(st["vol"], step=idx)
            reps = st.get("reps", 1)
            if type(reps) is not int or reps < 1:
                raise _NotExpressible(f"step {idx}: invalid mix reps {reps!r}")
            steps.append({
                "op": "mix",
                "source": loc,
                "dest": loc,
                "volume_ul": vol,
                "mix_cycles": reps,
                "new_tip": new_tip,
            })
            new_tip = False
        else:
            raise _NotExpressible(f"step {idx}: unknown op {op!r}")
    if pending is not None:
        raise _NotExpressible("protocol ends with unpaired aspirate still in tip")
    if not steps:
        raise _NotExpressible("protocol contains no transfer or mix steps")
    return {"protocol_id": proposal_id, "steps": steps,
            "initial_reservoirs_ul": {"res:1": 10000.0, "res:2": 2000.0}}


class CriticCheck:
    """Opt-in ``evaluate_protocol_critic`` gate.

    Not in the default set: the critic flags any tip reuse across transfers as
    ``TIP_REUSE_UNSAFE``, including same-reagent serial dilutions that the rehearsal
    twin, trust regime, and HAL all accept. When enabled it is a hard gate.
    """

    name = "critic"

    def __init__(self, **critic_kwargs: Any) -> None:
        self._kw = critic_kwargs

    def check(self, packet: ProposalPacket, protocol: Any) -> CheckResult:
        from autolab.world_model.critic import evaluate_protocol_critic

        try:
            critic_proto = oplist_to_critic_protocol(protocol, packet.proposal_id)
        except _NotExpressible as exc:
            return CheckResult.fail(self.name, ("critic.not_expressible",), str(exc))
        report = evaluate_protocol_critic(critic_proto, **self._kw)
        if report.passed:
            return CheckResult.ok(self.name)
        codes = []
        for v in report.violations:
            c = f"critic.{v.get('code', 'violation')}"
            if c not in codes:
                codes.append(c)
        return CheckResult.fail(self.name, codes or (f"critic.{report.gate_decision}",),
                                report.feedback_for_brain or None)


DEFAULT_REQUIRED_LAYERS: tuple[str, ...] = (
    "protocol_gate",
    "rehearsal_twin",
    "trust_regime",
    "hal_dry_run",
    "prehardware_decoder",
)


def default_checks() -> list[SafetyKernelProtocol]:
    """Default ordered check list (cheap and purely symbolic first)."""
    return [ProtocolGateCheck(), RehearsalTwinCheck(), TrustRegimeCheck(), HalDryRunCheck(), PreHardwareDecoderCheck()]


# ---------------------------------------------------------------------------
# Governance Plane
# ---------------------------------------------------------------------------


class GovernancePlane:
    """Holds the envelope signing key; evaluates packets; mints envelopes on unanimous pass."""

    __slots__ = (
        "__signing_key",
        "__checks",
        "__required",
        "__ttl_s",
        "__clock",
        "__minted",
        "__minted_store",
        "__audit",
    )

    def __init__(
        self,
        *,
        checks: Sequence[Any] | None = None,
        required_layers: Sequence[str] | None = None,
        signing_key: EnvelopeSigningKey | None = None,
        envelope_ttl_s: float = DEFAULT_ENVELOPE_TTL_S,
        clock: Callable[[], float] = time.time,
        nonce_store_path: str | Path | None = None,
        minted_store_path: str | Path | None = None,
    ) -> None:
        if not (0.0 < float(envelope_ttl_s) <= MAX_ENVELOPE_TTL_S):
            raise ValueError(f"envelope_ttl_s must be in (0, {MAX_ENVELOPE_TTL_S}]")
        if nonce_store_path is not None and minted_store_path is not None:
            raise ValueError("pass either nonce_store_path or minted_store_path, not both")
        store_path = nonce_store_path if nonce_store_path is not None else minted_store_path
        self.__signing_key = signing_key if signing_key is not None else EnvelopeSigningKey()
        self.__checks = tuple(default_checks() if checks is None else checks)
        self.__required = tuple(DEFAULT_REQUIRED_LAYERS if required_layers is None else required_layers)
        self.__ttl_s = float(envelope_ttl_s)
        self.__clock = clock
        self.__minted: set[str] = set()
        self.__minted_store: PersistentTokenStore | None = (
            PersistentTokenStore(store_path, namespace="governance_minted")
            if store_path is not None
            else None
        )
        self.__audit: list[dict[str, Any]] = []

    @property
    def verify_key(self) -> EnvelopeVerifyKey:
        """Public verifying key to hand to the Actuation Plane."""
        return self.__signing_key.verify_key()

    @property
    def layers(self) -> tuple[str, ...]:
        return tuple(str(getattr(c, "name", "?")) for c in self.__checks)

    @property
    def required_layers(self) -> tuple[str, ...]:
        return self.__required

    @property
    def audit_log(self) -> tuple[dict[str, Any], ...]:
        return tuple(dict(e) for e in self.__audit)

    def evaluate(self, packet: Any) -> tuple[SafetyVerdict, CapabilityEnvelope | None]:
        """Evaluate one packet. Never raises; every failure path is a denial without an envelope."""
        try:
            verdict, envelope = self._evaluate(packet)
        except Exception as exc:  # fail closed on any internal error
            pid = getattr(packet, "proposal_id", "")
            sha = getattr(packet, "protocol_sha256", "")
            verdict, envelope = (
                SafetyVerdict.deny(pid, sha, "governance", ("governance.internal_error",),
                                   f"{type(exc).__name__}: {exc}"),
                None,
            )
        self.__audit.append({
            "proposal_id": verdict.proposal_id,
            "protocol_sha256": verdict.protocol_sha256,
            "decision": verdict.decision,
            "failed_layer": verdict.failed_layer,
            "violation_codes": list(verdict.violation_codes),
            "envelope_id": envelope.envelope_id if envelope is not None else None,
        })
        return verdict, envelope

    def _evaluate(self, packet: Any) -> tuple[SafetyVerdict, CapabilityEnvelope | None]:
        if type(packet) is not ProposalPacket:
            return SafetyVerdict.deny(
                getattr(packet, "proposal_id", "") if not isinstance(packet, Mapping) else str(packet.get("proposal_id", "")),
                "", "contract", ("contract.not_a_proposal_packet",),
                f"expected ProposalPacket, got {type(packet).__name__}",
            ), None
        # Re-validate into a governance-owned copy so later mutation of the caller's
        # object (for example via object.__setattr__) cannot change what is checked.
        try:
            pkt = ProposalPacket.from_dict(packet.to_dict())
        except ContractViolation as exc:
            return SafetyVerdict.deny(
                str(packet.proposal_id), str(packet.protocol_sha256), "contract", (f"contract.{exc.code}",), exc.detail
            ), None
        except Exception as exc:
            return SafetyVerdict.deny(
                "", "", "contract", ("contract.invalid_packet",), f"{type(exc).__name__}: {exc}"
            ), None
        pid, sha = pkt.proposal_id, pkt.protocol_sha256

        try:
            already_minted = pid in self.__minted or (
                self.__minted_store is not None and self.__minted_store.contains(pid)
            )
        except (OSError, TimeoutError, ValueError) as exc:
            return SafetyVerdict.deny(pid, sha, "governance", ("governance.minted_store_error",), str(exc)), None
        if already_minted:
            return SafetyVerdict.deny(pid, sha, "governance", ("governance.duplicate_proposal_id",),
                                      "an envelope was already minted for this proposal_id"), None
        if not self.__checks:
            return SafetyVerdict.deny(pid, sha, "governance", ("governance.no_checkers_configured",), None), None
        names = [getattr(c, "name", None) for c in self.__checks]
        if any(type(n) is not str or not n for n in names) or len(set(names)) != len(names):
            return SafetyVerdict.deny(pid, sha, "governance", ("governance.invalid_checker_configuration",),
                                      f"checker names {names!r}"), None
        missing = [layer for layer in self.__required if layer not in names]
        if missing:
            return SafetyVerdict.deny(pid, sha, "governance", ("governance.missing_required_checker",),
                                      f"missing required layers: {', '.join(missing)}"), None

        passed: list[str] = []
        for chk in self.__checks:
            layer = chk.name
            try:
                # Each checker gets its own packet and protocol copies, so a checker that
                # mutates its inputs cannot influence later checkers or the minted envelope.
                result = chk.check(ProposalPacket.from_dict(pkt.to_dict()), pkt.protocol())
            except Exception as exc:
                return SafetyVerdict.deny(pid, sha, layer, (f"{layer}.checker_exception",),
                                          f"{type(exc).__name__}: {exc}", tuple(passed)), None
            if type(result) is not CheckResult or result.layer != layer or type(result.passed) is not bool:
                return SafetyVerdict.deny(pid, sha, layer, (f"{layer}.malformed_result",),
                                          f"checker returned {result!r}"[:512], tuple(passed)), None
            if not result.passed:
                return SafetyVerdict.deny(pid, sha, layer, result.violation_codes, result.witness, tuple(passed)), None
            if result.violation_codes or result.witness:
                # A pass that also reports violations is uncertain, and uncertainty is a denial.
                return SafetyVerdict.deny(pid, sha, layer, (f"{layer}.uncertain_result",),
                                          result.witness, tuple(passed)), None
            passed.append(layer)

        # No silent repair: the payload that was checked is byte-identical to the one submitted.
        if sha256_hex(pkt.protocol_json) != packet.protocol_sha256 or pkt.protocol_json != packet.protocol_json:
            return SafetyVerdict.deny(pid, sha, "governance", ("governance.payload_changed_during_evaluation",),
                                      None, tuple(passed)), None

        envelope = self._mint(pkt)
        if self.__minted_store is not None:
            try:
                claimed = self.__minted_store.claim(pid)
            except (OSError, TimeoutError, ValueError) as exc:
                return SafetyVerdict.deny(pid, sha, "governance", ("governance.minted_store_error",),
                                          str(exc), tuple(passed)), None
            if not claimed:
                self.__minted.add(pid)
                return SafetyVerdict.deny(pid, sha, "governance", ("governance.duplicate_proposal_id",),
                                          "an envelope was already minted for this proposal_id", tuple(passed)), None
        self.__minted.add(pid)
        return SafetyVerdict.allow(pid, sha, tuple(passed)), envelope

    def _mint(self, pkt: ProposalPacket) -> CapabilityEnvelope:
        from .hal_binding import compile_oplist, derive_bounds

        bounds = derive_bounds(compile_oplist(pkt.protocol()))
        issued = float(self.__clock())
        unsigned = {
            "schema_version": ENVELOPE_SCHEMA_VERSION,
            "envelope_id": f"env-{secrets.token_hex(12)}",
            "proposal_id": pkt.proposal_id,
            "partition_key": pkt.partition_key,
            "protocol_sha256": pkt.protocol_sha256,
            "bounds": bounds.to_dict(),
            "nonce": secrets.token_hex(16),
            "issued_at": issued,
            "expires_at": issued + self.__ttl_s,
            "issuer_key_id": self.__signing_key.key_id,
        }
        signature = self.__signing_key.sign(envelope_signing_message(unsigned))
        return CapabilityEnvelope.from_dict({**unsigned, "signature": signature})

    def __repr__(self) -> str:
        return f"GovernancePlane(layers={self.layers!r}, key_id={self.__signing_key.key_id!r})"


__all__ = [
    "DEFAULT_REQUIRED_LAYERS",
    "CheckResult",
    "CriticCheck",
    "GovernancePlane",
    "HalDryRunCheck",
    "PreHardwareDecoderCheck",
    "ProtocolGateCheck",
    "RehearsalTwinCheck",
    "SafetyKernelAdapter",
    "SafetyKernelProtocol",
    "TrustRegimeCheck",
    "default_checks",
    "oplist_to_critic_protocol",
    "oplist_to_trust_regime",
]

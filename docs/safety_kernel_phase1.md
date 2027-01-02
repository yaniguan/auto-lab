# Phase 1: Fail-Closed Safety Foundation and the Safety Kernel

This page records what Phase 1 changed, what is proved in Lean, what is only tested, and what
remains an explicit assumption with a code guard that fails closed. Line numbers refer to the
tip of `feat/safety-kernel-failclosed`.

Principle: an unverified, unknown or uncertain state is a denial. A check that cannot run
denies; it never defaults to passing.

## 1. Gaps and fixes

| Gap | Failure mode before Phase 1 | Fix | Fail-closed behavior now (file) | Test |
|-----|-----------------------------|-----|--------------------------------|------|
| G1 | `verify_lean(static_only=True)` returned `passed=True` without the Lean kernel | F1 | static-only returns `passed=False`, reason `static_only_not_kernel_verified`; only the kernel path sets `kernel_verified=True` (`autolab/rehearsal/gate/lean_gate.py:398`, `:600`) | `test_g1_f1_static_only_lean_check_never_passes` |
| G2 | `mint_mcp_envelope` derived `lean_proof_valid` from AST inference; missing Lean source and unknown rehearsal counted as passing; kernel cross-check off by default | F2 | `lean_proof_valid=True` requires an authentic, kernel-verified `LeanKernelReceipt` bound to the protocol hash (`mcp_gate.py:1298`); `check_lean_kernel=True` by default (`mcp_gate.py:1531`) | `test_g2_f2_*` |
| G3 | `verify_schedule`, `decode_and_verify`, `decode_verify_and_execute` defaulted to `verify_with_lean_kernel=False` and could still authorize | F3 | default `True` on all three (`prehardware_safety_decoder.py:2390`, `:3284`, `:3688`); opting out always ends in `SAFE_HOLD` (`leanKernelNotVerified`) | `test_g3_f3_*`, `test_g3_g4_baseline_*` |
| G4 | missing `lake`, OS error or timeout returned "kernel not invoked", which was not a failure | F4 | the exact gate fails with `lean_kernel_unavailable` (`prehardware_safety_decoder.py:2998`) and authorization requires `lean_receipt.kernel_verified` (`:3424`) | `test_g4_f4_missing_lake_is_a_safe_hold` |
| G5 | critic fell back to the Python FuzzyLabIR mirror as a "formal backend" and could approve; `except Exception` hid crashes | F5 | `approve_for_wetlab` requires `formal_backend == "lean"` (`autolab/world_model/critic.py:785`); transpile and kernel errors become violations (`:433`) | `test_g5_f5_*` |
| G6 | `audit_and_repair_protocol` silently rewrote violating protocols | F6 | verdict-only `audit_protocol` (`autolab/virtual_world/protocol_multiphysics_sim.py:1128`); repair is opt-in and re-audited from scratch (`repair_reverified`, `:1202`) | `test_g6_f6_*` |
| G7 | empty `C_alpha` fell back to the argmax singleton, which could drop stratum-1/3 obligations | F7 | empty set becomes all strata (`prehardware_safety_decoder.py:785`) and the decoder holds with `emptyConformalPredictionSet` | `test_g7_f7_*`; Lean P9 |
| G8 | frontier exceptions skipped the pipette ceiling | F8 | ceiling and payload bounds are unconditional (`mcp_gate.py:1765`, `:1786`) | `test_g8_f8_*` |
| G9 | payload binding could be disabled; `consumed_nonces=None` disabled replay protection | F9 | binding mandatory (`require_payload_binding=False` can only deny, `mcp_gate.py:1709`); persistent `McpStateStore` nonces by default (`:1549`) | `test_g9_f9_*` |
| G10 | no proof that checks only shrink the accepted set; `blowoutTransfer` relaxes `pipMin := 1`; base-step embedding was an `example` | Kernel, P1-P3 | Safety Kernel is a pure filter (section 2); Lean theorems for P1, P2, P3 (section 3); blowout boundary proved | `test_g10_*`, `tests/gate/test_safety_kernel.py` |
| G11 | Python mirror hand-reimplements `checkDeckStep`; mix reps `> 0` vs Lean `3 <=`; `LeanBatchKernel` off the default path | F11 | the rehearsal mirror and the Lean rehearsal kernel share the same mix guard (`reps >= 1`; the stricter `>= 3` rule stays on the exact HAL twin and the pre-hardware decoder, because reference protocols use 1-2 stroke mixes); `check_rehearsal` (`:523`) lets the compiled Lean kernel decide and denies on `lean_kernel_unavailable`, `lean_kernel_error`, `lean_python_mirror_divergence` | `test_g11_f11_*`, `test_p4_*` |
| G12 | `zero_sorry_verified` came from a regex scan | F12 | `kernel_axiom_audit` (`trust_regime.py:143`) asks the kernel; the regex can deny but never certify (`:201`) | `test_g12_f12_*` |
| G13 | exact twin treated `incubate` as a no-op | P5, P6 | sound evaporation bound; unsealed heating above 30 C needs `heater_hold_s` (`evaporation_bound_unknown`, `prehardware_safety_decoder.py:2571`) and a bound that could cross the dead volume is denied (`:2592`) | `test_g13_*` |
| G14 | `reset_deck_state()` cleared `state_uncertain` without a physical resync | F10 | reset keeps the uncertainty (`autolab/hardware/hal.py:466`); `arm()` refuses with `deck_state_uncertain` (`:1724`) until `resync` with measured volumes | `test_g14_f10_*` |

Opentrons executor: the path (`autolab/hardware/opentrons/mcp_runtime.py`) follows
the same rules: `lean_proof_valid` needs a live kernel receipt, and a self-declared
`human_supervisor_signed` flag is denied (`mcp_supervisor_signature_unverified`, `:721`).

## 2. Safety Kernel

`autolab/rehearsal/gate/safety_kernel.py` is the single choke point for typed proposals on the
hardware path. It is a pure filter

```
K(S) = { a in S | every predicate family accepts a }
```

with five versioned, SHA-256 pinned policy tables (`POLICY_VERSION = "safety-kernel-policy/v1"`):
reagent compatibility (unknown pair denies), thermal and pressure envelope, containment level
vs enclosure capability, quantitative volume/dead-volume/concentration/contamination limits, and
irreversibility (discard, pressurize and frontier actions need a verified supervisor signature,
never a self-declared flag). Missing metadata denies. The kernel never synthesizes, repairs,
relaxes or reorders actions. `KernelPolicy.with_constraint` appends a predicate.
`SafetyKernel.authorize` is all-or-nothing: one denial authorizes nothing. It runs inside
`ExactRationalLean4SafetyGate.verify_schedule` (`prehardware_safety_decoder.py:3016`), so a
proposal must pass it before `AUTHORIZED_FOR_HARDWARE`; it can only add denials.

Proven properties (Lean, `lean_safety_decoder/SafetyDecoderGate.lean`, section "Phase 1 proof
obligations", line 1682):

| Property | Theorem |
|----------|---------|
| Contraction `K S ⊆ S` | `kernelFilter_contraction`, `kernelFilter_mem_iff` |
| Order-preserving (no rewrite, no reorder) | `kernelFilter_sublist` |
| Monotone `S ⊆ T → K S ⊆ K T` | `kernelFilter_monotone` |
| Idempotent `K (K S) = K S` | `kernelFilter_idempotent` |
| Adding a constraint shrinks | `kernelAccepts_withConstraint`, `kernelFilter_withConstraint_subset` |
| Tightening any policy shrinks | `kernelFilter_tighten` |
| All-or-nothing gate is inside `K S` | `kernelAuthorize_sound` |

The same properties are tested on the Python kernel exhaustively over small action universes
and with seeded random sets (`tests/gate/test_safety_kernel.py`). The Lean model is generic in
the action type; it states the kernel's shape (per-action predicates, conjunction, filter), not
the contents of the policy tables.

## 3. Proof obligations P1-P9

All theorems below build with zero `sorry` and depend only on `propext`, `Classical.choice`
and `Quot.sound`. The `SafetyDecoderGate` theorems are listed in
`REQUIRED_SAFETY_DECODER_THEOREMS` and audited by `#print axioms` in
`compile_and_audit_safety_decoder_lean`; the hub theorems are audited by `kernel_axiom_audit`.

| Obligation | Status | Lean (file: theorems) | Open part and fail-closed guard |
|-----------|--------|-----------------------|--------------------------------|
| P1 monotone shrinking | proved | `SafetyDecoderGate.lean`: see section 2 | none for the filter shape; policy contents are conservative defaults, not validated chemistry |
| P2 conservative extension | proved | `lean/AutoLabLean/L4_TwinAndGate.lean`: `runCapSteps_base_embedding`, `checkCapRehearsal_base_agrees`, `checkCapStep_base_eq`, `checkCapStep_airTransfer_eq`, `checkCapStep_blowout_eq_transfer_of_metered`, `blowout_only_relaxes_pipMin` | the blowout residual is unmetered: the twin proves conservation and capacity for the declared `v`, but cannot prove the physical residual equals `v`. The declared `v` must upper-bound the residual (external calibration assumption). Every other transfer predicate still applies to a blowout |
| P3 trash conservation | proved | `L4_TwinAndGate.lean`: `capStep_conserves_total_with_waste`, `runCapSteps_conserves_total_with_waste`, `capStep_preserves_capacity`, `runCapSteps_preserves_capacity` | none |
| P4 mirror equivalence | tested, not proved | none (the mirror is Python) | differential evidence: 6000 seeded schedules reaching every rehearsal rule agree on verdict, rule and final volume (`test_p4_mirror_and_lean_kernel_agree_on_diverse_schedules`), plus 10000 random cases in `tests/hub/test_autolab.py`. Guard: `check_rehearsal` lets the compiled Lean kernel decide and denies on divergence or a missing binary, so a mirror bug can only deny |
| P5 evaporation | proved | `SafetyDecoderGate.lean`: `evapBoundNl_sound`, `run_exact_hal_schedule_volume_nonincreasing_with_evaporation`, `incubate_respects_dead_volume_floor`, `sealed_incubation_records_no_evaporation` | the rate ceiling table is an assumption; at or below `EVAP_AMBIENT_MAX_C = 30` C ambient evaporation is assumed negligible. Guard: heated unsealed wells without `heater_hold_s` are denied |
| P6 tip film | proved (model) | `SafetyDecoderGate.lean`: `stepFilm_sound`, `runFilm_residual_bounded`, `dispense_delivery_within_film_tolerance` | film bound `epsNl` is an input; the Python twin keeps a `TIP_FILM_EPS_NL = 500` nL capacity margin on dispense |
| P7 certificate authenticity | stated as external assumption | `SafetyDecoderGate.lean` P7 block: `unauthenticated_readout_invalid`, `unauthenticated_readout_never_closes_loop` | `hmacAuthentic` and "kernel verified" are bits Lean cannot establish. Discharged in Python: readouts need an HMAC-SHA256 tag recomputed with `PreHardwareSafetyDecoder(readout_hmac_key=...)` (`verify_empirical_readout_hmac`, `prehardware_safety_decoder.py:315`, used at `:3448`); no key, no tag, a tampered readout or a self-declared `hmac_authentic=True` holds. Kernel receipts come from running the Lean toolchain; a missing receipt holds (G3, G4) or denies the MCP envelope (G2) |
| P8 envelope to dispatch | model-level proof plus runtime check | `SafetyDecoderGate.lean` P8 block: `dispatchWithBinding_within_live_envelope`, `verified_envelope_dispatch_sound`, `binding_mismatch_never_dispatches` | collision resistance of SHA-256 is the explicit hypothesis `hInj`. The model covers the state-independent part of the HAL gate (opcode range, heater setpoint, metered volume range, explicit coordinates); the refinement from `validate_and_commit_raw` to this model is not proved. Runtime guard: authorized decisions carry `protocol_sha256` and `envelope_sha256` (`:3503`); `SafeRobotExecutionSession.dispatch_authorized` (`:3742`) recomputes both from the live HAL via `check_dispatch_binding` (`:3616`), checks every command with `command_within_envelope` (`:3574`), and re-hashes each command right before `hal.execute` (`:3785`). Any mismatch is `SAFE_HOLD` with `DISPATCH_BINDING_MISMATCH`. State-dependent checks stay in the HAL gate at execution time and trip `HAL_RUNTIME_SAFETY_INTERLOCK` |
| P9 router conditioning | proved (conditional parts stated as hypotheses) | `SafetyDecoderGate.lean` P9 block: `ConformalCoverage` (assumption, empirical-frequency form), `routed_coverage_of_coverage`, `empty_fallback_contains_true_stratum`, `empty_conformal_set_fallback_forces_safeHold`, `empty_conformal_set_never_dispatches` | coverage `P(s* in C_alpha) >= 1 - alpha` is never assumed as an axiom. The empty-set fallback needs no coverage: it contains the true stratum and holds. Open: when coverage fails and a non-empty `C_alpha` misses the true stratum, routing can under-escalate. The deck schedule is still verified by the Lean kernel and the Safety Kernel regardless of the stratum, so physical deck invariants do not depend on routing |

Other open items recorded honestly:

* A Lean kernel receipt certifies the declared rehearsal, not that the rehearsal matches the
  compiled Opentrons script; there is no ProtocolSpec to rehearsal-step adapter yet.
* The Opentrons CLI `--supervisor-signed` flag has no signing key option, so such envelopes are
  denied at dispatch. Signed frontier exceptions are available through the Python API.

## 4. Behavior changes callers will notice

* `verify_lean(static_only=True)` never passes.
* MCP envelopes need a live kernel receipt to carry `lean_proof_valid=True`; nonces persist by
  default (`AUTOLAB_MCP_STATE_PATH`).
* Hardware authorization needs a live `lake`; without it every protocol holds.
* `EmpiricalReadoutCertificate.hmac_authentic` defaults to `False`, and stratum-3 loop closure
  needs `sign_empirical_readout(...)` and a decoder built with `readout_hmac_key`.
* `PreHardwareDecodeDecision` has `protocol_sha256` and `envelope_sha256`; dispatching a modified
  decision, on a HAL with a different pipette, workspace or deck, holds with
  `DISPATCH_BINDING_MISMATCH`.
* `reset_deck_state()` does not clear `state_uncertain`; call `resync` with measured volumes.
* Mix steps need at least 3 repetitions on the exact HAL twin and the pre-hardware decoder; the rehearsal checker keeps its previous rule of at least 1 repetition, matching the reference protocols.

## 5. Verification

```
(cd lean && lake build)
(cd lean_safety_decoder && lake build)
/var/tmp/ae50-brain-design/venv/bin/python -m pytest -q -p no:cacheprovider -n 8 -r "" -W ignore
```

Results on this branch:

* `(cd lean && lake build)`: build completed successfully (57 jobs).
* `(cd lean_safety_decoder && lake build)`: build completed successfully (4 jobs).
* `compile_and_audit_safety_decoder_lean()`: `zero_custom_axioms = True` over all 34
  `REQUIRED_SAFETY_DECODER_THEOREMS`.
* `audit_lean_sources()` (hub): `zero_sorry_verified = True`; the kernel axiom audit checked
  1426 declarations with no custom or disallowed axioms (93 source-level `theorem` lines; the
  reflection audit counts 95 including two `@[simp] theorem` helpers).
* pytest: 1119 collected, 1110 passed, 9 skipped, 0 failed (baseline before Phase 1:
  1039 passed, 9 skipped).

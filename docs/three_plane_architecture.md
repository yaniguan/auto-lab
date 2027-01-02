# Three-Plane Architecture: Proposal, Governance, Actuation

The reasoning model (YLM) proposes protocols but never touches hardware. Proposals
pass through deterministic, fail-closed gates. Only a signed, single-use capability
envelope, bound to one proposal and one protocol hash, lets the HAL move.

Code: `autolab/planes/`. Tests: `tests/planes/`.

```mermaid
flowchart LR
    subgraph P["Proposal Plane (no handles, no keys)"]
        YLM["YLM / proposer code"]
        SB["SandboxedProposerRunner<br/>python -I -S subprocess<br/>import guard + audit hook<br/>allowlisted env"]
        CH["ProposalChannel / ProposalClient<br/>bytes in, bytes out"]
        YLM --> SB --> CH
        YLM -. in-process .-> CH
    end

    subgraph G["Governance Plane (holds Ed25519 private key)"]
        RV["re-validate ProposalPacket<br/>(governance-owned copy)"]
        C1["protocol_gate<br/>verify_protocol"]
        C2["rehearsal_twin<br/>rehearse + verify"]
        C3["trust_regime<br/>py_check_rehearsal (+ Lean binary)"]
        C4["hal_dry_run<br/>PreExecutionSafetyGate"]
        C5["prehardware_decoder<br/>decode_and_verify (repair = deny)"]
        C6["optional: critic, PR #52 kernel<br/>(SafetyKernelProtocol)"]
        MINT["mint CapabilityEnvelope<br/>sign(bounds, hash, nonce, expiry)"]
        RV --> C1 --> C2 --> C3 --> C4 --> C5 --> C6 --> MINT
    end

    subgraph A["Actuation Plane (holds HAL, public key only)"]
        VER["type check, signature, issuer,<br/>expiry, nonce, hash binding, bounds"]
        HAL["RobotHalController (private)<br/>SimHalTransport / DryRunRecorderTransport"]
        VER --> HAL
    end

    CH -- "ProposalPacket (canonical JSON bytes)" --> RV
    C1 & C2 & C3 & C4 & C5 & C6 -- "any failure / exception" --> V["SafetyVerdict (deny)"]
    MINT -- "CapabilityEnvelope + protocol_json" --> VER
    MINT -- "SafetyVerdict (allow)" --> CH
    V --> CH
```

## Planes

### Proposal Plane (`autolab/planes/proposal.py`, `autolab/planes/contracts.py`)

- Emits only `ProposalPacket` and receives only `SafetyVerdict`.
- `ProposalChannel` wraps one `bytes -> bytes` callable provided by the trusted
  runtime. Packets travel as canonical JSON bytes; the verdict comes back as JSON
  and is re-validated. Public attributes contain no HAL, transport, key,
  Governance, Actuation, or envelope object.
- `ProposalClient` builds packets (ids, timestamps, canonicalization) for a
  model-facing wrapper.
- `SandboxedProposerRunner` is the enforced boundary. Proposer source runs in a
  `python -I -S` subprocess with:
  - an allowlisted environment (`PATH`, locale), so parent secrets are invisible;
  - a fresh temporary working directory;
  - bare package shells for `autolab` and `autolab.planes`, so
    `autolab/__init__.py` (which imports the HAL) never runs and only the
    standard-library contract modules load;
  - a `sys.meta_path` guard and an irremovable `sys.addaudithook` hook whose
    policy tables and helper references are captured in an immediately-invoked
    closure (with `__main__` globals and `result_fd` scrubbed before running
    proposer code), denying imports of `autolab.hardware`, `autolab.hal`,
    Governance, Actuation, signing, HAL binding, runtime, `_replay_store`, the
    pre-hardware decoder, `mcp_gate`, `safety_kernel`, Opentrons,
    `cryptography`, `ctypes`, network and process modules; denying
    `socket.__new__`/`connect`/`bind`/`getaddrinfo`, `subprocess.Popen`,
    `os.system`, `os.exec*`, `os.spawn*`, `os.posix_spawn`, `os.fork`, `ctypes`,
    `gc.get_objects`, `sys._current_frames`; and denying `open` (including
    integer fds and relative/directory `os.open`) and `dir_fd`/filesystem ops
    (`os.link`, `os.rename`, `os.symlink`, `os.remove`, `os.chmod`, `os.chown`,
    `os.chdir`, `os.listdir`, `shutil.*`) targeting privileged sources,
    configured key files, or `/dev` devices other than `null`/`random`/`urandom`;
  - a CPU time limit and a wall-clock timeout.

  The only output is one JSON document on the original stdout holding serialized
  packets, which the parent re-validates with `ProposalPacket.from_dict`.

### Governance Plane (`autolab/planes/governance.py`)

`GovernancePlane.evaluate(packet) -> (SafetyVerdict, CapabilityEnvelope | None)`.

- Holds the Ed25519 signing key (`EnvelopeSigningKey`, name-mangled, redacted repr).
- Re-validates the packet into a governance-owned copy; each checker receives its
  own fresh copy of the packet and of the parsed protocol.
- Runs checks in order and stops at the first failure:

  | layer | existing gate |
  |---|---|
  | `protocol_gate` | `autolab.rehearsal.gate.protocol_gate.verify_protocol` |
  | `rehearsal_twin` | `autolab.rehearsal.core.rehearse` + `verify` |
  | `trust_regime` | `autolab.rehearsal.gate.trust_regime`: requires the compiled `lean/.lake/build/bin/autolab-lean` binary by default (fails closed with `trust_regime.lean_kernel_unavailable` when absent) and cross-checks `py_check_rehearsal` parity; Python-mirror-only mode requires explicit `allow_python_mirror_only=True` |
  | `hal_dry_run` | `autolab.hardware.hal.PreExecutionSafetyGate` replay on a fresh deck |
  | `prehardware_decoder` | `PreHardwareSafetyDecoder.decode_and_verify` |
  | `critic` (opt-in) | `autolab.world_model.critic.evaluate_protocol_critic` |

- Fails closed. Each of these is a denial with no envelope: input is not an exact
  `ProposalPacket`; contract re-validation fails; no checkers; a required layer is
  missing; duplicate or empty checker names; a checker raises; a checker returns a
  non-`CheckResult` or names another layer; a passing result that also carries
  violation codes or a witness ("uncertain"); a failing check; an envelope was
  already minted for the same `proposal_id`; any internal error.
- Never repairs. If the pre-hardware decoder authorizes only after its Try-Again
  stage patched the protocol (it does so for `broken_tip_reuse.json` and
  `broken_mix_contamination.json`), Governance returns
  `prehardware_decoder.repair_required`. The proposer must submit a new packet.
- Mints an envelope only after every check passes. Bounds are derived from the
  compiled HAL command stream of exactly the checked protocol.

### Actuation Plane (`autolab/planes/actuation.py`)

`ActuationPlane.execute(envelope, protocol_json) -> ActuationReceipt`.

- Holds the `RobotHalController` in a name-mangled private slot; only plain values
  (`executed_count`, `hal_state`, receipts, key id) are exposed.
- Holds only `EnvelopeVerifyKey` (public key). Passing a private key is a `TypeError`.
- Default transport: `SimHalTransport`. Tests use `DryRunRecorderTransport` and
  verify its hash-chained ledger.
- Verification order: exact `CapabilityEnvelope` type; contract re-validation;
  `issuer_key_id`; Ed25519 signature; validity window (`expires_at` exclusive,
  2 s skew for `issued_at`); nonce replay check (in-memory plus optional
  persistent `nonce_store_path`); HAL readiness check (`SAFE_HOLD`,
  `ESTOP_LATCHED`, and `state_uncertain` fail closed without burning the
  envelope's nonce); atomic nonce consumption; SHA-256 of the presented
  canonical `protocol_json` equals the envelope hash; compiled commands within
  `bounds`. Then preflight (from `UNINITIALIZED` only), arm, and dispatch. A HAL
  interlock moves the controller to `SAFE_HOLD`, which never auto-recovers and
  requires an explicit operator call to `operator_reset_and_resync(...)` (with
  `measured_volumes_ul` whenever `state_uncertain` is set).

### Runtime (`autolab/planes/runtime.py`)

`ThreePlaneRuntime` wires one Governance and one Actuation plane and hands out a
`ProposalChannel`. Envelopes never travel toward the proposer. If Actuation refuses
an allowed packet or the HAL trips, the proposer receives a deny verdict with
`failed_layer="actuation"`.

## ProposalPacket contract (`autolab.proposal/v1`)

| field | type | rule |
|---|---|---|
| `schema_version` | str | `"autolab.proposal/v1"` |
| `proposal_id` | str | `^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$` |
| `partition_key` | str | same pattern (campaign or experiment partition) |
| `protocol_format` | str | `"autolab.oplist/v1"` |
| `protocol_json` | str | canonical JSON (sorted keys, no whitespace, no NaN/Infinity), at most 1 MB |
| `protocol_sha256` | str | 64 lowercase hex; must equal SHA-256 of `protocol_json` |
| `stated_mechanism` | str | at most 8192 chars; a claim, not evidence |
| `solver_receipts` | tuple[str] | at most 64 canonical JSON objects; claims, not evidence |
| `reversibility` | str | `reversible`, `partially_reversible`, or `irreversible` |
| `proposer_id` | str | identifier pattern |
| `created_at` | int or float | finite, non-negative Unix seconds; `bool` rejected |

`from_dict` rejects unknown fields, missing fields, and wrong types (exact type
match: `bool` is not an `int`). The dataclass is frozen and validates in
`__post_init__`, so an invalid packet cannot be constructed.

`autolab.oplist/v1` is a JSON list of steps: `pick_up_tip`, `drop_tip`,
`aspirate`/`dispense` (`loc`, `vol`), `mix` (`loc`, `vol`, optional `reps`), with
wells `plate:A1`..`plate:H12` and `res:1`..`res:12`. The compiler
(`autolab/planes/hal_binding.py`) rejects unknown ops, keys, and wells instead of
defaulting.

## SafetyVerdict contract (`autolab.safety_verdict/v1`)

`proposal_id`, `protocol_sha256`, `decision` (`allow`/`deny`), `failed_layer`,
`violation_codes` (stable `layer.rule` tags), `counterexample_witness` (at most
4096 chars), `checks_passed`. An allow verdict carries no failure fields; a deny
verdict needs a layer and at least one code. It is the only feedback returned to
the Proposal Plane.

## CapabilityEnvelope contract (`autolab.capability_envelope/v1`)

`envelope_id`, `proposal_id`, `partition_key`, `protocol_sha256`, `bounds`
(`max_commands`, sorted `allowed_ops`, `max_total_aspirate_ul`, `min_volume_ul`,
`max_volume_ul`), `nonce` (128-bit hex), `issued_at`, `expires_at` (default TTL
60 s, at most 1 h), `issuer_key_id` (first 16 hex chars of SHA-256 of the public
key), `signature` (Ed25519, 128 hex). The signature covers
`b"autolab.capability_envelope/v1\n" + canonical_json(all fields except signature)`.

## Isolation invariants and tests

All in `tests/planes/test_three_plane_isolation.py` unless noted.

| id | invariant | tests |
|---|---|---|
| I1 | Proposal Plane modules do not import hardware | `test_i1_proposal_plane_static_imports_exclude_hardware` (AST over `proposal.py`, `contracts.py`, `__init__.py`, including `import_module`/`__import__`/`spec_from_file_location` string arguments), `test_i1_sandbox_bootstrap_code_excludes_hardware`, `test_i1_checker_detects_forbidden_imports`, `test_i1_contracts_module_is_stdlib_only`, `test_i1_sandboxed_proposer_process_never_loads_hardware_modules` |
| I2 | No hardware handle or key via the proposal API | `test_i2_proposal_channel_and_client_expose_no_privileged_objects` (recursive public-attribute scan), `test_i2_scanner_detects_a_leaked_handle`, `test_i2_verdict_is_the_only_feedback`, `test_i2_sandbox_blocks_hardware_and_privileged_access` (18 escape attempts), `test_i2_sandbox_strips_governance_and_actuation_secrets`, `test_i2_sandbox_returns_only_revalidated_packets` |
| I3 | Unvalidated packets cannot reach actuation | `test_i3_packet_dict_and_forged_envelope_are_rejected`, `test_i3_duck_typed_envelope_subclass_is_rejected`, `test_i3_runtime_never_actuates_a_denied_packet` |
| I4 | Tampered envelopes rejected | `test_i4_tampered_envelope_rejected` (8 fields), `test_i4_tampered_protocol_with_original_envelope_rejected`, `test_i4_object_setattr_mutation_of_frozen_envelope_rejected` |
| I5 | Hash binding to the presented protocol | `test_i5_envelope_for_one_protocol_cannot_run_another`, `test_i5_non_canonical_or_non_text_protocol_rejected`, `test_i5_bounds_are_enforced_even_for_a_validly_signed_envelope` |
| I6 | Nonce replay rejected | `test_i6_nonce_replay_rejected`, `test_i6_nonce_consumed_even_when_binding_fails`, `test_i6_governance_mints_at_most_once_per_proposal_id` |
| I7 | Expired envelopes rejected | `test_i7_expired_envelope_rejected`, `test_i7_not_yet_valid_envelope_rejected`, `test_i7_envelope_valid_just_before_expiry` |
| I8 | Governance fails closed | `test_i8_fail_closed_paths_deny_without_envelope` (9 cases), `test_i8_default_checks_deny_every_broken_example`, `test_i8_each_default_layer_alone_denies_broken_examples`, `test_i8_decoder_repair_is_a_denial_not_a_rewrite`, `test_i8_checker_cannot_mutate_the_checked_payload`, `test_i8_non_packet_inputs_denied`, `test_i8_packet_mutated_after_construction_denied`, `test_i8_pr52_adapter_point_is_a_hard_gate` |
| I9 | Only Governance can mint | `test_i9_envelope_from_another_governance_plane_rejected`, `test_i9_other_key_claiming_governance_key_id_rejected`, `test_i9_actuation_holds_no_signing_capability` |
| I10 | End to end | `test_i10_good_protocol_executes_and_broken_protocol_is_denied_with_reason`, `test_i10_sandboxed_proposer_end_to_end`, `test_i10_hal_interlock_at_actuation_is_reported_as_deny` |

Schema tests: `tests/planes/test_contracts.py`.

Every actuation rejection test asserts both `ActuationPlane.executed_count == 0`
and `DryRunRecorderTransport.seq == 0` (no ledger entry, so no transport call).

## Dependency on PR #52 (Safety Kernel)

The fail-closed Safety Kernel from PR #52 is not on `main`, so no code from it is
vendored here. Governance defines `SafetyKernelProtocol`:

```python
class SafetyKernelProtocol(Protocol):
    name: str
    def check(self, packet: ProposalPacket, protocol: Any) -> CheckResult: ...
```

After PR #52 merges, plug its `SafetyKernel` (`kernel.authorize(actions) -> KernelVerdict`)
in directly using `SafetyKernelAdapter.from_authorize`:

```python
kernel_check = SafetyKernelAdapter.from_authorize("safety_kernel", safety_kernel, build_actions)
gov = GovernancePlane(
    checks=[*default_checks(), kernel_check],
    required_layers=(*DEFAULT_REQUIRED_LAYERS, "safety_kernel"),
)
```

`SafetyKernelAdapter` also accepts a `(packet, protocol)` callable returning a
`CheckResult` or exactly `{"passed": bool, "violation_codes": [...], "witness": str | None}`;
any other shape is a checker exception and therefore a denial
(`test_i8_pr52_adapter_point_is_a_hard_gate`). Listing the layer in
`required_layers` makes Governance deny if the kernel is ever removed.

## Limitations

- In-process isolation is an API boundary, not a security boundary. Python allows
  introspection (closure cells, `gc`, frames), and `import autolab` loads the HAL
  because `autolab/__init__.py` re-exports it. Untrusted proposer code must run in
  `SandboxedProposerRunner`. The static I1 check covers the Proposal Plane
  modules, not the whole interpreter.
- The sandbox is a same-user subprocess with Python-level guards (audit hook,
  import guard, environment allowlist, CPU limit). It is not an OS sandbox: no
  seccomp, namespaces, or memory limit. Native code loaded without an audit event
  and kernel-level attacks are out of scope. For production, wrap it in a
  container or seccomp profile with no network and a read-only filesystem.
- The critic is opt-in. On `main`, `evaluate_protocol_critic` flags any tip reuse
  across transfers as `TIP_REUSE_UNSAFE`, including the accepted
  `good_serial_dilution.json`, so making it a default hard gate would deny the
  reference protocol.
- `verify_protocol` alone does not track reservoir contents or reagent identity;
  it catches `broken_out_of_range` and `broken_overfill` but not
  `broken_aspirate_empty`, `broken_tip_reuse`, or `broken_mix_contamination`.
  The other default layers each catch all five.
- The `trust_regime` adapter expresses only aspirate-then-dispense pairs of equal
  volume as `xfer`, with volumes in 0.1 uL units; other patterns are denied as
  `trust_regime.not_expressible` (fail closed, possibly over-conservative).
- Only `autolab.oplist/v1` is executable. Deck layout is the standard 96-well deck
  plus `res:1`..`res:12` mirroring the rehearsal defaults; custom decks are not
  yet part of the contract.
- Replay protection (consumed nonces on `ActuationPlane` and minted proposal IDs
  on `GovernancePlane`) is in-memory by default and becomes crash-safe and
  restart-persistent when `nonce_store_path` is configured (backed by an
  exclusive lockfile + `fsync` + atomic `os.replace`). Production multi-process
  or restart-safe deployments should always configure `nonce_store_path`.
- Actuation trusts its local clock for expiry.
- Key management is in-memory: a fresh Ed25519 key per `GovernancePlane` unless a
  seed is supplied. Rotation, persistence, and HSM storage are not implemented.

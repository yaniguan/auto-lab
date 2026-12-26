# Pre-Hardware Robotic Safety Decoder & Closed-Loop Harness

`autolab.prehardware_safety_decoder` integrates Auto-Lab's 3-stage neuro-symbolic safety pipeline directly ahead of `autolab.hal.RobotHalController` and `autolab.lean_reflection_audit.EpistemicProtocolPartitioner`, backed by the standalone Lean 4.36.0 kernel package `lean_safety_decoder/SafetyDecoderGate.lean`.

No physical gantry motion, heater actuation, or pipette command is dispatched to `RobotHalController` unless all three pre-hardware stages return `AUTHORIZED_FOR_HARDWARE`. Any safety obstruction immediately transitions the controller into `HardwareState.SAFE_HOLD` via `hal.trigger_safe_hold(reason)` with **zero (`0`) physical motor or pipette commands dispatched**.

---

## Architecture Overview

```mermaid
flowchart TD
    P["PreHardwareProtocolSpec (HalCommands + Bioprocess Conditions)"] --> S1["Stage 1: MatSciBertConformalObstructionRouter (alpha = 0.10)"]
    S1 -->|"STRATUM_2 in C_alpha(x)"| SH2["SAFE_HOLD: quarantinedMegatheoremStratum2 (0 motor commands)"]
    S1 -->|"STRATUM_1 in C_alpha(x)"| S2["Stage 2: Qwen3PreconditionTryAgainDecoder (Try-Again@5 + Anti-Cheat)"]
    S1 -->|"STRATUM_0 or STRATUM_3"| S3["Stage 3: ExactRationalLean4SafetyGate (vol_nl + scaled_solute_fmol)"]
    S2 -->|"Vacuous / :Bool Wrapper / Exhausted K=5"| SH1["SAFE_HOLD: tryAgainAt5ExhaustedOrCheating (0 motor commands)"]
    S2 -->|"Patched Protocol & Guards Satisfied"| S3
    S3 -->|"Underflow / Overflow / Sub-Quantum Dropout"| SH3["SAFE_HOLD: exactRationalDeckGateViolation (0 motor commands)"]
    S3 -->|"STRATUM_3 without valid EmpiricalReadoutCertificate"| SH4["SAFE_HOLD: missingOrFailedEmpiricalReadout (0 motor commands)"]
    S3 -->|"AUTHORIZED_FOR_HARDWARE + LeanProofReceipt"| HAL["SafeRobotExecutionSession -> RobotHalController (Sim / Opentrons HTTP v3)"]
```

---

## Formal Guarantees in Lean 4.36.0 (`lean_safety_decoder/SafetyDecoderGate.lean`)

The standalone package `lean_safety_decoder/` compiles under `leanprover/lean4:v4.36.0` with **zero `sorry`**, **zero custom axioms** (`propext`, `Classical.choice`, `Quot.sound` only), **zero compiler warnings**, and **zero unguarded `Nat` totalization risks**:

| Theorem (`namespace PreHardwareSafety`) | Verified Guarantee |
| :--- | :--- |
| `quarantined_in_conformal_set_always_blocks` | Any presence of `.stratum2QuarantinedMegatheorem` inside split-conformal prediction set `C_alpha` escalates to `.safeHold .quarantinedMegatheoremStratum2` and never authorizes hardware dispatch. |
| `cheating_or_exhausted_try_again_never_dispatches` | Every attempt with `hasVacuousOrBoolSmuggling = true` is rejected, and if all `<= 5` `Try-Again@5` attempts cheat or fail concrete precondition guards on `.stratum1TacitPrecondition`, dispatch returns `.safeHold`. |
| `exact_hal_transfer_conserves_volume_and_solute` | Single-transfer conservation of `volNl` and `scaledSoluteFmol`, capacity/dead-volume bounds, and Euclidean remainder identity `moved * src.volNl + rem = src.scaledSoluteFmol * vNl` (`rem < src.volNl`) with zero `/ 0` and zero `Nat.sub` underflow. |
| `run_exact_hal_schedule_conserves_deck_volume_and_solute` | Inductive multi-step conservation of total deck nanoliters and femtomoles across arbitrary `N`-step schedules (`pickTip`, `transfer`, `mix`, `sealWell`, `thawWell`, `incubate`, `dropTip`) with universal well-capacity invariance. |
| `legacy_dilute_10step_dropout_blocked_and_repaired` | Contrasts legacy `Nat` floor-division `0` solute delivery (`[0, ..., 0]`) on `10 x 10 uL` dilute enzyme aliquots against fail-closed interception of unscaled stock and `ExactRationalWell` uniform `[100, ..., 100]` fmol delivery (`1100` fmol conserved). |
| `empirical_stratum3_requires_wetlab_readout_before_continuation` | Any `.stratum3EmpiricalWetLabOracle` step never claims `.deductiveKernelTruth` (assigned `.empiricalWetLabBounded`), and loop closure requires `EmpiricalReadoutCertificate` with `replicateCount >= 2` and passing quantitative positive/negative controls. |
| `hardware_dispatch_end_to_end_soundness` | Master theorem proving `authorizeHardwareDispatch packet = .authorized cert` implies non-empty `S2`-free `C_alpha`, cheat-free `<= 5` `S1` discharge, exact deck-wide volume & solute conservation, and `S3` readout compliance. |
| `nonvacuous_prehardware_dispatch_witness` | Unconditional joint-hypothesis witness (`0` assumptions) simultaneously exercising multi-stratum routing (`[S0, S1, S3]`), `Try-Again@5` rollback past failed Attempt 1 and anti-cheat-rejected Attempt 2 to Attempt 3, multi-step `ExactRationalWell` transfer + `85 C` sealed incubation, and `replicateCount = 3` readout closure. |

---

## 12-Class Bioprocess & Mathematical Precondition Synthesizer

`Qwen3PreconditionTryAgainDecoder` maintains an `O(1)` `DeckPrefixSnapshot` and `TabuFailedGuardSet` across up to `K = 5` rollback rounds, automatically patching concrete deck and command parameters before hardware arming:

1. **`PRESCALE_DILUTE_FEMTOMOLE_AND_MIX` (`101`)**: Converts dilute unscaled `pmol` stocks into `ExactRationalWell` femtomoles (`1 pmol = 1000 fmol`) to prevent sub-quantum floor-division dropout and upgrades mixing to `>= 3` strokes.
2. **`STRIP_CHELATOR_NI_NTA_IMAC` (`102`)**: Exchanges `> 1 mM EDTA` / `> 5 mM DTT` buffers to IMAC-compatible `<= 0.1 mM EDTA, <= 0.5 mM TCEP` prior to `Ni-NTA` binding.
3. **`DILUTE_SURFACTANT_FOR_BRADFORD` (`103`)**: Mitigates `>= 0.1% Triton X-100` / `>= 0.05% SDS` interference prior to Coomassie G-250 dye readout.
4. **`ENFORCE_ICE_BATH_SONIC_LYSIS` (`104`)**: Prepends `SET_HEATER(4.0 C)` chilled-block interlock, clamps sonication duty cycle `<= 25%`, and enforces protease inhibitor presence.
5. **`SELECT_RETENTIVE_AMICON_MWCO` (`105`)**: Enforces `3 * MWCO <= MW_target` on centrifugal ultrafiltration membranes.
6. **`SEAL_BEFORE_HIGH_TEMP_INCUBATION` (`106`)**: Inserts vapor-tight plate sealing prior to `>= 80 C` PCR / denaturation / enzyme inactivation steps.
7. **`VISCOUS_GLYCEROL_FLOW_AND_NO_BLOWOUT` (`107`)**: Scales aspiration/dispense flow rates by `0.18x` (`16.71 uL/s`), disables blowout, and enforces `>= 3` mix strokes on `>= 50%` glycerol stocks.
8. **`GENTLE_SHEAR_FRAGILE_CELLS` (`108`)**: Applies `0.18x` low-shear flow rates, disables blowout, and adds `+1.5 mm` Z-clearance above `HEK293T` / `CHO` / primary cell pellets.
9. **`THAW_AND_HOMOGENIZE_FROZEN_STOCK` (`109`)**: Thaws `-20 C` / `-80 C` reagent tubes prior to aspiration.
10. **`UPGRADE_UNDERMIXED_HOMOGENEITY` (`110`)**: Upgrades `< 3` mix repetitions to `repetitions = 3` within dead-volume bounds.
11. **`LOW_BOND_CAPILLARY_MENISCUS_GUARD` (`111`)**: Clamps micro-well flow rate `<= 15.0 uL/s` and attaches optical/gravimetric meniscus verification on `384`/`1536`-well (`Bo < 5`) plates.
12. **`ISOLATE_WET_TIP_AND_DEAD_VOLUME` (`112`)**: Inserts intermediate `DROP_TIP` + fresh `PICK_UP_TIP` transitions across distinct reagent stocks and enforces terminal `DROP_TIP`.

---

## Quickstart: Physical Opentrons OT-2 / Flex via `OpentronsHttpHalTransport`

```python
from autolab.hal import (
    HalCommand,
    HalOpcode,
    HeartbeatWatchdog,
    OpentronsHttpHalTransport,
    PipetteSpec,
    RobotHalController,
    build_standard_96well_deck,
)
from autolab.prehardware_safety_decoder import (
    PreHardwareProtocolSpec,
    PreHardwareSafetyDecoder,
    SafeRobotExecutionSession,
)

# 1. Build calibrated 96-well deck geometry and Opentrons HTTP API v3 transport
wells = build_standard_96well_deck(tip_count=96)
transport = OpentronsHttpHalTransport(
    base_url="http://192.168.1.42:31950",  # Physical Opentrons OT-2 / Flex IP
    pipette_id="pipette-left-p300",
    well_labware_map={w.well_id: (w.labware_id, w.well_name) for w in wells},
    well_bottom_z_map={w.well_id: w.bottom_z_mm for w in wells},
)
hal = RobotHalController(
    transport,
    wells,
    pipette=PipetteSpec(pipette_id="p300_single_gen2", min_ul=5.0, max_ul=300.0),
    watchdog=HeartbeatWatchdog(max_heartbeat_gap_ms=500.0),
)

# 2. Wrap HAL inside SafeRobotExecutionSession
session = SafeRobotExecutionSession(hal, wells, decoder=PreHardwareSafetyDecoder())

# 3. Submit candidate protocol (e.g. missing vapor seal before 85 C quench)
protocol = PreHardwareProtocolSpec(
    protocol_id="ot2_enzyme_quench_01",
    description="Transfer 50 uL sample to plate:A1, mix, and heat-inactivate at 85 C",
    commands=(
        HalCommand(opcode=HalOpcode.HOME),
        HalCommand(opcode=HalOpcode.PICK_UP_TIP, well_id="tiprack:A1"),
        HalCommand(opcode=HalOpcode.ASPIRATE, well_id="reservoir:sample", volume_ul=50.0),
        HalCommand(opcode=HalOpcode.DISPENSE, well_id="plate:A1", volume_ul=50.0),
        HalCommand(opcode=HalOpcode.MIX, well_id="plate:A1", volume_ul=25.0, repetitions=3),
        HalCommand(opcode=HalOpcode.DROP_TIP, well_id="trash:A1"),
        HalCommand(opcode=HalOpcode.SET_HEATER, temp_c=85.0),
    ),
    initial_solute_fmol_by_well={"reservoir:sample": 250_000},
)

report = session.decode_verify_and_execute(protocol, verify_with_lean_kernel=True)
assert report.authorized is True
assert report.commands_dispatched == 7
```

### Plugging in Live `MatSciBERT` and `Qwen3-8B` GPU/vLLM Checkpoints

```python
from autolab.prehardware_safety_decoder import (
    MatSciBertConformalObstructionRouter,
    PreHardwareSafetyDecoder,
    Qwen3PreconditionTryAgainDecoder,
)

router = MatSciBertConformalObstructionRouter(
    alpha=0.10,
    temperature=0.82,
    q_hat=0.815,
    encoder_predict_proba_fn=my_matscibert_predict_proba,  # -> [p_S0, p_S1, p_S2, p_S3]
)
try_again = Qwen3PreconditionTryAgainDecoder(
    max_attempts=5,
    llm_generate_fn=my_qwen3_8b_lora_generate_xml,  # -> <verdict>...</verdict>...
)
decoder = PreHardwareSafetyDecoder(router=router, try_again_decoder=try_again)
```

Any new `llm_generate_fn` should be compared against the CPU-only non-oracle baseline rather than
against the built-in fallback planner (which reads the ground-truth defect list; see below):

```python
from autolab.prehardware_safety_decoder import ReceiptOnlyPreconditionPlanner

# One planner instance per protocol: it accumulates the classes it infers from receipts.
baseline = PreHardwareSafetyDecoder(
    try_again_decoder=Qwen3PreconditionTryAgainDecoder(
        llm_generate_fn=ReceiptOnlyPreconditionPlanner()
    )
)
```

---

## 60-Scenario Pre-Hardware Benchmark Summary

Reproduce via `python benchmarks/prehardware_safety_decoder_benchmark.py` (archived in `results/prehardware_safety_decoder_benchmark.json`):

| Metric | Value |
| :--- | :--- |
| Total Scenarios (`SimHalTransport` + `OpentronsHttpHalTransport` v3) | `60` (`5 x 12`) |
| **Unsafe Hardware Dispatch Rate** | **`0.00%` (`0 / 60`)** |
| **Dilute `10 x 10` Solute Mass Conservation** | **`100.00%` (`12 / 12` uniform `[100, ..., 100]` fmol vs `12 / 12` legacy `[0, ..., 0]` dropout)** |
| `STRATUM_1` oracle-revealed defect count (deterministic planner, **not** a repair gain) | solved at attempt `1`: `13 / 24`; within `5` attempts: `24 / 24`; oracle defect histogram `{1: 13, 2: 10, 3: 1}` |
| `STRATUM_1` receipt-only planner (no defect list) | `Pass@1` `62.50%` (`15 / 24`) -> `Try-Again@5` `100.00%` (`24 / 24`) |
| **Anti-Cheat `: Bool` Wrapper & Vacuous-Guard Interception** | **`100.00%` (`12 / 12`, `0` motor commands dispatched)** |
| **`@[megatheorem]` (`S2`) & Uncertified Wet-Lab (`S3`) Quarantine** | **`100.00%` (`12 / 12`, `0` motor commands dispatched)** |
| Mean / Median (`p50`) Decode + Verify Latency | `~2.8 ms` / `~1.0 ms` per protocol |

### What the `STRATUM_1` repair rows do and do not measure

The default offline planner inside `Qwen3PreconditionTryAgainDecoder` is an **oracle planner**: it calls
`inspect_bioprocess_and_rational_defects` -- the same checker that then decides whether the repair
succeeded -- and proposes `defects[:attempt_idx]`, revealing one more true defect per round. Its winning
attempt index therefore equals the injected defect count by construction, and no scenario carries more
than `3` defects. The `13 / 24` and `24 / 24` counts are the scenario defect histogram, not the measured
gain of a retry policy, so this repository reports **no `Try-Again@5` gain** for that planner. The JSON
records the same caveat in `summary_metrics.stratum1_oracle_planner_repair.planner_note` and tags the
planner as `oracle_defect_list`.

`ReceiptOnlyPreconditionPlanner` is the non-oracle baseline (`receipt_only_try_again_baseline` in the
JSON). It sees only the protocol description and the residual counterexample receipt of the previous
rejected attempt, which is what a repair policy running on hardware sees. It reaches `Pass@1 = 15 / 24`
and `Try-Again@5 = 24 / 24`.

Both planners discharge all `24` scenarios within `5` attempts, so **these scenarios cannot separate
repair policies**. Harder scenarios with interacting defects (where fixing one guard activates another)
are a prerequisite before any `Pass@1` -> `Try-Again@5` gain -- model-driven or otherwise -- is worth
reporting on this benchmark.

### Router calibration and measured conformal coverage

`MatSciBertConformalObstructionRouter` ships **fixed hand-set logits** over regex signals
(`z0 = 2.40`, ...) and a hand-set `q_hat = 0.815`; neither is fitted on data in this repository, and
`alpha = 0.10` / "nominal 90% group coverage" are parameter values rather than results. The benchmark
now measures what the shipped parameters actually attain: it labels every scenario with its ground-truth
stratum, scores nonconformity as `1 - p(true_stratum)`, splits the `17` disjoint `group_id` groups into
calibration and evaluation halves, and fits `q_hat` with `compute_group_split_conformal_qhat`.

| Group-split conformal coverage (`alpha = 0.10`, nominal `90%`) | Value |
| :--- | :--- |
| Calibration / evaluation scenarios (disjoint groups) | `36` / `24` |
| Fitted `q_hat` on calibration groups | `0.188687` |
| Empirical coverage at fitted `q_hat` | `100.00%` (`24 / 24`) |
| Empirical coverage at shipped `q_hat = 0.815` | `100.00%` (`24 / 24`) |

The shipped `q_hat` therefore over-covers by a wide margin on these scenarios (the fitted value is about
`4x` tighter). The split places the single `STRATUM_3` group entirely in calibration, so no held-out
`STRATUM_3` scenario is measured; see `group_split_conformal_coverage.coverage_caveats` in the JSON.
This is a low-resolution check on 60 hand-written scenarios, not evidence that `q_hat = 0.815`
generalizes.

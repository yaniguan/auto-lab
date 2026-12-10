# Dexterous Hand and Compliant Joint Layer — Design Proposal

**Status:** design proposal (v2), Dec 6, 2026. No code changes in this document; implementation follows in milestone PRs (§12).

**Code surveyed:**
- `auto-lab` main `5690f40`, plus open PR #13 (`consolidate-subrepos`) and PR #14 (`fix/hal-rollback-on-dispatch-failure`);
- [`lab-hands`](https://github.com/yaniguan/lab-hands) `f78a228`;
- [`lab-feet`](https://github.com/yaniguan/lab-feet), [`lab-ears`](https://github.com/yaniguan/lab-ears), [`lab-rehearsal`](https://github.com/yaniguan/lab-rehearsal), [`stepbot`](https://github.com/yaniguan/stepbot), [`twinstep`](https://github.com/yaniguan/twinstep), [`labshift`](https://github.com/yaniguan/labshift).

**Scope:** robotics and software engineering only.

**Notation:** *(to measure)* marks a quantity that must be measured on hardware or labware before it enters a contract. Every other number links to a public source in §6.1 or the references, comes from the protocol corpus analysis described in §2, or is labelled as a design choice.

---

## 0. TL;DR — ten design decisions

1. **L1 stays object-centric. L2 owns manipulation.** The LLM emits task ops such as `open(tube:A3)`, `mix(tube:A3, method=INVERT, n=10)` and `move_labware(plate, to=reader)`. L2 expands each into a *skill* (a primitive sequence). L2 also **inserts implicit primitives** from unmet preconditions, e.g. `unscrew_cap` + `park_cap` before an `aspirate` that needs `cap=OPEN@CONFIRMED`. Protocols omit these steps (capping appears in only 1.19% of protocols for the same reason geometry is omitted 98%), so the LLM cannot be relied on to emit them.
2. **Split the contract into a template and a bound program.**
   - A `PrimitiveTemplate` is symbolic, e.g. `f_hard = crush_force / SF`.
   - L4 compiles it against the catalog and hardware specs into a numeric `SkillProgram`, a phase state machine. Each phase carries a mode, a task frame, a stiffness schedule, soft and hard bands, **guards** (termination conditions), the hard-limit **reflex**, and a pre-loaded **safe_hold**.
   - The program is SHA-256 hashed into the DryRun ledger.
3. **Guards and reflexes run inside the uploaded program, at controller rate.** A new L4.5 real-time `SkillExecutor` runs the program at 1 kHz on FR3 FCI, or at the arm's own rate elsewhere. This covers phase transitions such as "stop rotating at seat torque", hard-limit reflexes, the slip loop and safe_hold. Python supervises at 10–100 Hz. It never closes a force loop and never streams references into a contact phase faster than 30 Hz (design choice); the RT side clamps them.
4. **safe_hold is set per phase and loaded before the phase runs.** Five modes:
   - `FREEZE_MEASURED`: hold the *measured* pose with commanded force → 0;
   - `RETRACT_AXIS`;
   - `COMPLY_FLOAT`;
   - `UPRIGHT`;
   - `GRIP_LOCK`.

   A generic "hold commanded pose" in contact keeps pressing for as long as it holds. Heartbeat loss runs the phase's pre-loaded safe_hold.
5. **Writes to world_state use four statuses.**
   - `PENDING` at dispatch.
   - `CONFIRMED` when the predicate on the declared sensor passes.
   - `ASSUMED` when no observable exists (e.g. `mixed` after invert).
   - `UNCONFIRMED` when sensors disagree *or a contact phase failed*.

   Each downstream precondition declares the minimum status it needs. A contact failure does **not** roll back as in PR #14, because the world physically changed; it goes to UNCONFIRMED and forces re-observation. PR #14's rollback stays correct for *dispatch* failures.
6. **Verification has three tiers for throughput.**
   - (a) In-band proprioceptive predicates, evaluated RT-side at phase end with about zero added latency, write CONFIRMED.
   - (b) Vision checks run asynchronously while the next move proceeds. Downstream ops that need CONFIRMED block on them; ops that accept PENDING continue.
   - (c) A long clean record only lowers how often (b) is sampled. It never skips (a).
7. **The PAUSE cost rule is for semantic faults only.** Force and torque breaches are hard RT reflexes. `p_fault·C_miss > (1−p_fault)·C_false_pause` decides PAUSE for cross-threading, a tube not seated, partial peel, or sensor disagreement.
8. **Hard caps come from physics; data only tightens soft bands.**
   - `f_hard = min(crush/SF, effector limit, arm limit)`.
   - Soft bands use split conformal per labware × effector, reusing the conformal pattern in `lab-hands/calibration.py`.
   - A binding is rejected if `soft ≥ 0.8·hard` (the 0.8 margin is a design choice, to tune). This catches the 2F-85's 20 N minimum grip on thin-walled tubes.
9. **Hardware: Stage A first, with an explicit gate on later purchases.**
   - **Stage A:** FR3, 2F-85 (self-locking), ATI Axia80-M20, ATI QC-11 tool changer, form-fit cap tips, a suction tool, a scraper, a roller, and fixtures (counter-torque clamp, regrasp nest, snap-lid wedge).
   - **Gate:** buy a hand only if the corpus compile-and-rehearse failure analysis is dominated by grasp diversity or in-hand needs.
   - **Stage C:** LEAP + DIGIT is a research track.
   - Caps use form-fit tips plus counter-torque, not friction grips from a 6-DoF hand.
10. **labshift uses joint modes, custody and zones. No repos are merged.**
    - An `Operation` gets `modes`, where each mode is a *joint* alternative over arm, tool setup, fixture and zone. It also gets `custody_until`, which keeps the arm reserved from pick to place, and `zone:*` resources for the deck the Flex shares with the arm.
    - Tool changes are sequence-dependent setup via `AddCircuit` over arm intervals, keyed by `setup_tag`.
    - The contract schema lives in auto-lab, which enforces it, and is **vendored** into lab-hands the same way `autolab_wire.py` already is. auto-lab never imports a simulation repo.
    - All 15 sub-repos stay intact. PR #13 stays unmerged.

---

## 1. What exists today (inventory)

| Capability | Where | Status |
|---|---|---|
| 6/7-DoF arm kinematics (PoE, Jacobians, DLS IK) | `lab-hands/lab_hands/kinematics_se3.py` (`UR5eArm`, `PandaArm`, `OpentronsFlexGantry`) | Solid |
| Swept capsule collision, RRT-Connect / Informed RRT*, TOPP-RA | `collision.py`, `planner.py`, `toppra.py`, `gpu_batch_planner.py` | Solid |
| Slosh + ZV/ZVD/EI shaping | `slosh_dynamics.py` | Solid (liquid transport) |
| Contact | `tactile.py`: peg-in-hole only (Coulomb cone, Whitney jamming, passive RCC, shear admittance, active spiral + Bayesian hole filter) | Analytic sim; no sensor driver |
| Calibration | `calibration.py`: Kabsch–Umeyama, **LOO conformal residual gate**, bent-tip runout, `DeckCalibrationGuard` | Reused for band calibration (§7.4) |
| Data | `datasets.py`, `trajectory.py`: LeRobot frames, state = 6 joints + **1 gripper scalar** | Schema must change before demos |
| HAL | `auto-lab/autolab/hal.py`: states {UNINITIALIZED, PREFLIGHT_OK, ARMED, EXECUTING, SAFE_HOLD, ESTOP_LATCHED}; opcodes {HOME, MOVE_TO, PICK_UP_TIP, DROP_TIP, ASPIRATE, DISPENSE, MIX, SET_HEATER}; `PreExecutionSafetyGate`; watchdog; latching E-STOP; Sim/DryRun/Opentrons transports | Pipetting only |
| Scheduler | `labshift/src/labshift/models.py` `Operation(name, instrument, duration, min_wait, max_wait, transfer_time, setup_tag)` | One instrument per op |
| Importer | `auto-lab/autolab/importers/opentrons_runlog.py` raises `UnsupportedProtocolStepError("gripper_or_stacker_labware_move")` | Explicit gap |
| Twin | `lab-rehearsal` (pipette deck twin), `twinstep` | No manipulation states |

## 2. What the protocol data says, and what it does not

Corpus analysis of n = 2,949 real biology protocols (BioProBench-derived records, CC-BY-NC, used via [`labbench-posttrain`](https://github.com/yaniguan/labbench-posttrain); keyword-rule tagging, so shares are approximate; the analysis script and outputs will be committed with M3):
- any non-standard contact: 49.68%;
- container agitation (vortex/invert): 9.73%;
- slide/coverslip: 9.46%, the largest soft-matter bucket;
- scraping/homogenization: 5.66%;
- weighing: 6.17%;
- film sealing: 2.03%;
- capping/crimping: 1.19%;
- living-organism contact (17.43%): out of scope.

How to read these numbers:
- **Frequency is not the same as dexterity need.** Most of the contact load maps to an *instrument or fixture plus a parallel gripper*: vortexer, solids-dosing instrument, plate sealer, decapper or counter-torque clamp.
- **Implicit operations are undercounted.** Every aspirate from a capped tube needs a decap that the author did not write down. The same goes for delid, recap and labware moves; the importer already throws on gripper moves. L2 has to insert these (decision 1).
- **The bottleneck is grounding.** Geometry is omitted in 98.37% of protocols, Z height in 99.9% and contamination path in 98.0%. Grasp poses, cap pitch, turns and closing torque, crush force, and seat height must come from **catalog affordances** (§6.4), never from protocol text.

## 3. Where the layer sits

```mermaid
flowchart TB
  L0["L0 NL protocol"] --> L1["L1 typed IR (object-centric)<br/>open(v), mix(v, INVERT, n), move_labware(p, to)"]
  L1 --> L2["L2 expand()<br/>task op -> skill (primitive sequence)<br/>insert implicit primitives from unmet preconditions<br/>emit all feasible Modes (arm+tool+fixture+zone)"]
  L2 --> L3["L3 CP-SAT (labshift)<br/>skill blocks, multi-mode, custody spans,<br/>zones, AddCircuit tool-change setup"]
  L3 --> L4["L4 compile()<br/>template x catalog x specs -> SkillProgram (numeric, hashed)<br/>stepbot for liquids"]
  L4 --> GATE["HAL gate: spec limits, payload+CoG,<br/>soft below 0.8x hard, timeout guards, custody"]
  GATE --> RT["L4.5 RT SkillExecutor (1 kHz FCI)<br/>phase guards, reflexes, slip loop,<br/>pre-loaded safe_hold, energy bound"]
  RT --> SENS["Sensors: joint torque, wrist F/T, width+current,<br/>tactile, vision, audio, balance"]
  RT -->|PhaseOutcome + in-band predicates| L5["L5 runtime 10-100 Hz<br/>PENDING/CONFIRMED/ASSUMED/UNCONFIRMED<br/>cost rule for semantic faults -> PAUSE/REMEDIATE/REPLAN"]
  SENS -->|async vision| L5
  L5 -->|replan| L2
  RT -->|reflex| HAL["HAL state: SAFE_HOLD(mode, ack) / ESTOP_LATCHED"]
  REH["lab-rehearsal / twinstep<br/>manipulation predicates"] -.pre-exec.-> GATE
```

| Layer | Owns |
|---|---|
| L1 | Object-centric task ops and typed labware refs. No primitives, no resources. |
| L2 | `expand()`: primitive templates, implicit-primitive insertion (STRIPS-style over world_state), feasible Modes via IK and collision pre-check (`kinematics_se3`, `collision`) |
| L3 | Schedules **skill blocks**, not primitives, to keep the model small. Durations are p90 from rehearsal Monte Carlo. |
| L4 | `compile()`: numeric SkillProgram; the stepbot equivalent for arms |
| L4.5 | RT executor. Production targets libfranka, ros2_control or UR RTDE `force_mode`. A Python reference implementation lives in `SimHalTransport` and serves as the conformance spec. |
| L5 | Semantic fault handling, world_state, REPLAN |

## 4. Primitive vocabulary (L2 templates)

Key to the safe_hold column: FM = FREEZE_MEASURED, RA = RETRACT_AXIS, CF = COMPLY_FLOAT, UP = UPRIGHT, GL = GRIP_LOCK.

| Primitive | Preconditions (min status) | Effect | In-band verify (RT, sync) | Async verify | safe_hold | Executor | Stage |
|---|---|---|---|---|---|---|---|
| `guarded_approach` (reusable first phase) | target pose known | — | contact guard | — | RA | scripted | A |
| `grasp(obj, affordance)` | EE empty; obj pose CONFIRMED | custody EE←obj | width ∈ [w_obj±δ]; current | F/T mass Δ, wrist cam | GL if width valid, else RA | scripted | A |
| `place(obj, at)` / `place_in_rack` | custody obj; slot empty | obj.loc | Z-stop step at h_seat±tol; follow-force after release+lift below threshold (to measure) | top-cam occupancy | CF | scripted (+ existing spiral search) | A |
| `insert(obj, into)` | as place + clearance class | obj.seated | axial plateau + depth; Whitney check | — | CF | scripted (`tactile.py`) | A |
| `delid` / `relid(plate)` | lid present | lid.loc, custody | width + mass Δ | vision | GL | scripted | A |
| `unscrew_cap` / `screw_cap(v)` | v held by counter-torque **mode** (clamp or other arm); cap spec in catalog | cap.state, cap custody | **torque–angle window**: τ ≥ τ_close inside [θ_min, θ_max]; early τ → CROSS_THREAD; never → NO_CAP | wrist cam | FM (never release mid-thread) | scripted nutrunner logic | A |
| `park_cap` / `retrieve_cap` | cap in custody; park slot free | cap.loc | width | — | GL | scripted | A |
| `open_snap_cap` / `close_snap_cap` | tube clamped; hinge orientation known | cap.state | force drop after peak | lid-angle vision; lab-ears click (corroboration only) | RA | scripted against wedge fixture | A |
| `invert(obj, n)` | custody; **cap CLOSED@CONFIRMED (hard interlock)** | contents.mixed@**ASSUMED** | cycle count | — | UP | scripted, joint-space | A |
| `press(tool, surface, F)` (coverslip via suction tool, film seat) | tool mounted | obj.SEATED | force plateau F±δ for t_dwell | vision | RA (slow) | scripted | A |
| `pour(src, dst, vol)` | custody; src open; payload+CoG check passes | vol Δ | — | **balance under dst** | UP | scripted + slosh shaping | A for small vessels (payload-gated, §6.2) |
| `tip_eject` | tip present | tip NONE | force spike + HAL tip interlock | — | FM | scripted | A |
| `tool_change(t)` (also a schedulable primitive) | EE empty; dock free | EE.tool=t | changer lock + tool ID | — | FM | scripted | A |
| `regrasp(obj, via=nest)` | nest free | grasp changes | width + nest contact | — | GL | scripted | A |
| `load_instrument` / `unload_instrument` (incl. door/drawer) | instrument idle | obj.loc | place guards | instrument status | CF | scripted | A |
| `present_barcode(obj)` | custody | obj.identity CONFIRMED | — | scanner read | UP | scripted | A |
| `peel(film, tab)` | tab localized | film REMOVED | peel profile peak → ~0 over travel | vision | FM → GL | scripted pull + **learned residual** | B |
| `apply_film` | instrument absent | SEALED | roller force band | vision edges | RA | instrument preferred; else scripted roller | B |
| `scrape(tool, surface, region)` | surface fixtured | partial@ASSUMED | normal-force band | coverage vision | RA | hybrid scripted path + learned coverage | B |
| `flick(obj)` | closed; grip margin ≥ 2× | @ASSUMED (flagged low-value) | — | — | UP | scripted | B |
| `handover(obj, A→B)` | both arms in mode | custody A→B | both widths, F/T transfer | — | both GL | scripted | C |

**Removed or merged in v2:**
- `uncap_with_fixture` and `twist_cap` → `unscrew_cap` / `screw_cap`, with the counter-torque source chosen by L2 mode;
- `release` → a phase of `place` (kept only for waste drops);
- `vortex` → instrument op; `agitate(method)` is an L1 task op that L2 binds to `invert` or `load→vortexer→unload`.

**HAL opcodes (v2):**
- `GRIP(width|force)`
- `RELEASE`
- `TOOL_CHANGE(tool_id)`
- `RUN_SKILL(program_sha)`
- `SET_SAFE_HOLD(mode)`

`VERIFY` is not an opcode because it is not actuation. These go in a new `autolab/hal_manip.py` numbered from 16 upward; opcodes 0–7 are unchanged.

## 5. Resource binding (L2) and scheduling (L3)

Resource classes:
- `Arm`: unary.
- End-effector: the arm's **setup state** (`setup_tag`), not a separate resource.
- `Tool`: docked items, unary.
- `Fixture`: unary or capacity-k.
- `Zone`: spatial exclusion, e.g. `zone:flex_deck`.
- `Instrument`.

Binding is capability matching. Feasibility includes force arithmetic. For example, a friction twist needs grip force ≥ τ_close/(2μr)·SF, which is why caps bind to form-fit tips plus a counter-torque fixture.

**labshift change.** Additive; the legacy path is untouched.

```python
@dataclass(frozen=True)
class ResourceDemand:
    resource: str                     # "arm_L", "fixture:decap_clamp_1", "zone:flex_deck"
    start_offset: float = 0.0         # demand may cover only part of the op
    end_offset: float | None = None

@dataclass(frozen=True)
class Mode:
    duration: float                   # p90 from rehearsal MC
    demands: tuple[ResourceDemand, ...]
    setup_tag: str | None = None      # required EE/tool state of the arm

# Operation keeps every existing field and type; adds:
#   modes: tuple[Mode, ...] = ()      # empty -> legacy single mode from instrument/duration/setup_tag
#   custody_until: str | None = None  # arm reserved from this op's start through op X's end
# Instance adds: setup_times[resource][(tag_from, tag_to)] -> seconds
```

CP-SAT encoding:
- one optional interval per (op, mode), with `ExactlyOne` over presences;
- `NoOverlap` per unary resource and `Cumulative` for capacity-k;
- `AddCircuit` over arm intervals for sequence-dependent tool-change setup;
- a custody span interval on the arm;
- a bimanual mode demands both arms in one interval;
- floats are scaled to integers inside the encoder, leaving the public types unchanged.

If the circuit model grows too large, L2 batches by tool and falls back to explicit `tool_change` ops. The size threshold is to be benchmarked.

## 6. Hardware path

### 6.1 Sourced specs

Looked up Dec 5–6, 2026. Prices are public listings seen on the linked pages, not quotes, and change often.

| Item | Key specs | Price seen | Source |
|---|---|---|---|
| **Franka Research 3** | 7 DoF, **3 kg** payload, 855 mm, link-side torque sensor in all 7 axes, A1–A4 ±87 Nm, **A7 −175/175°**, < ±0.1 mm, **1 kHz FCI** | €30,199.90 to €36,700 (with Franka Hand) | [datasheet](https://franka.de/hubfs/Datasheet%20Franka%20Research%203_R02212_2.6_EN_July%202026.pdf), price listings: [antarum](https://www.antarum.ai/hands-arms/franka-research-3/), [Funduino](https://funduino.com/en/products/franka-research-3) |
| UR5e (now UR7e) | 6 DoF, 5 kg, 850 mm, flange F/T precision ±3.5 N / ±0.2 Nm, **accuracy ±4.0 N / ±0.3 Nm**, ±0.03 mm, RTDE up to 500 Hz | $39,083–$40,981 | [techsheet](https://www.universal-robots.com/manuals/EN/DataSheets/UR5e_techsheet_pdf_online/UR5e_techsheet_en.pdf), [RTDE](https://docs.universal-robots.com/tutorials/communication-protocol-tutorials/rtde-guide.html), [price listing](https://automationdistribution.com/universal-robots-ur5e-collaborative-robot) |
| UFACTORY xArm 7 | 7 DoF, 3.5 kg, 700 mm, ±0.1 mm; **servo mode accepts ≤ 250 Hz** (100 Hz before fw 1.4.0), recommended 30–250 Hz, steps < 10 mm | $11,377 | [store](https://www.shop.ufactory.cc/products/xarm-7), [motion modes](https://docs.ufactory.cc/user_manual/ufactoryStudio/10.motion_mode_and_state.html) |
| Robotiq 2F-85 | 85 mm, **20–235 N**, 5 kg, **925 g**, 0.05 mm, force repeatability ±10%, **self-locking** | ~$5,825; UR kit $10,482.66 | [sheet](https://robotiq.com/hubfs/Product-sheets/Adaptive%20Grippers/Product-sheet-Adaptive-Grippers-EN.pdf), [manual](https://assets.robotiq.com/website-assets/support_documents/document/online/2F-85_2F-140_Instruction_Manual_Gen_HTML_20190524.zip/2F-85_2F-140_Instruction_Manual_Gen_HTML/Content/6.%20Specifications.htm), price listings: [dreamingofrobots](https://dreamingofrobots.com/robot/robotiq2f85), [UR kit](https://automationdistribution.com/robotiq-agc-es-ur-kit-85-ur-kit-2f-85-for-e-series/) |
| Robotiq 3-Finger | underactuated, 155 mm, 30–70 N, 2.3 kg | — | [sheet](https://robotiq.com/hubfs/Product-sheets/3-Finger-Adaptive-Robot-Gripper/Product_sheet-3F-EN.pdf) |
| ATI **Axia80-M20** | rated ±500 N Fxy / ±900 N Fz / ±20 Nm; SI-200-8 calibration: 200 N / 360 N / 8 Nm, **resolution 1/10 N, 1/200 Nm**; **0.3 kg** | — | [ATI model](https://www.ati-ia.com/products/ft/ft_models.aspx?id=axia80-m20), [ATI table](https://ati.novanta.com/products/force-torque-sensors/) |
| ATI Nano17 (fine F/T option) | ±50 N Fxy / ±70 N Fz, 0.00907 kg | — | [ATI table](https://ati.novanta.com/products/force-torque-sensors/) |
| ATI **QC-11** tool changer | 16 kg payload limit, **0.245 kg coupled**, 0.0102 mm repeatability, pneumatic fail-safe lock | — | [ATI QC-11](https://ati.novanta.com/product/qc-11/) |
| Inspire RH56DFX | 6 DoF, 540 g, thumb 15 N / fingers 10 N, 0.5 N force resolution, power-off self-locking, maker claims 1 kHz comms, RS485/CAN | $3,500 | [maker](https://en.inspire-robots.com/product/rh56dfx/), [InDro](https://store.indrorobotics.com/products/inspire-strong-grip-dexterous-hand-rh56dfx) |
| PSYONIC Ability Hand | 6 DoF, 440–490 g, 30 FSRs, power 78 N / key 17 N / pinch 8 N, up to 1 kHz | not published | [PSYONIC](https://www.psyonic.io/news/psyonic-releases-ability-hand-for-research-users), [ICD](https://www.universal-robots.com/marketplace/products/01tTt00000BlAFJIA3/SR-3000071/files/?fileName=ABILITY-HAND-ICD.pdf) |
| LEAP Hand | 16 DoF Dynamixel XC330 (position servos), 595 g, ≤ 500 Hz query | BOM $1,771.74 (Aug 2023; re-quote) | [parts](https://v1.leaphand.com/parts), [paper](https://arxiv.org/abs/2309.06440) |
| Allegro V4 | 16 joints, 0.70 Nm, 1.08 kg, CAN 333 Hz | $9,910 | [maker](https://www.allegrohand.com/sub/product/p.php?idx=1), [Knoxlabs listing](https://www.knoxlabs.com/products/wonik-robotics-allegro-hand-v4) |
| Shadow Dexterous | 24 joints / 20 actuators, **4.3 kg** | not public | [Shadow](https://shadowrobot.com/dexterous-hand-series/) |
| DIGIT / GelSight Mini | vision tactile | $355 / $510 | [DIGIT](https://www.gelsight.com/product/digit-tactile-sensor/), [Mini](https://www.gelsight.com/product/gelsight-mini-system/) |

### 6.2 What the numbers imply

**FR3 Stage-A payload.**

| Component | Mass |
|---|---|
| 2F-85 | 0.925 kg |
| Axia80-M20 | 0.30 kg |
| QC-11 (coupled) | 0.245 kg |
| **Stack total** | **1.47 kg** |
| Left for the object, of 3 kg | ~1.53 kg |

The ~1.53 kg is before adapter plates and fingertips (to measure), and it has to be checked against the FR3 load diagram at the actual CoG offset. Two consequences:
- **Pour of large vessels is out for FR3.** The pour primitive is payload-gated per vessel. Large-vessel pours go to the UR5e (5 kg) with an external F/T and passive compliance.
- **Allegro is tight.** Allegro + Axia80 + QC-11 = 1.625 kg, leaving ~1.38 kg. Shadow (4.3 kg) cannot be mounted at all.

**Keep the Axia80 on the FR3.**
- Torque sensing on all 7 axes gives contact and collision detection at 1 kHz.
- Its estimated end-effector wrench noise for sub-2 N tasks (coverslip class) is not published (to measure).
- The Axia80's 1/10 N figure is resolution, not accuracy or noise floor (to measure).

**FR3 wrist roll.** A7 spans −175/175°, i.e. < 1 turn per grasp, so multi-turn caps need regrasp cycles through the nest or clamp. Cycle count = cap turns (to measure; catalog) ÷ usable roll.

**UR5e.** Flange F/T accuracy ±4.0 N is fine for collision and coarse guards, not for seating or coverslips. Add an external F/T, plus passive compliance (RCC or compliant tips) as a **binding requirement** for every contact primitive on a position-controlled arm, because admittance on stiff contact tends to limit-cycle.

**xArm 7 budget variant.** Position streaming is capped at 250 Hz. Admittance runs through that loop, so insertion performance must be measured before choosing it (to measure). Passive compliance is mandatory.

**Cap torque.** Friction torque ≈ μ·ΣF·r. With illustrative μ = 0.5 and r = 15 mm (not measured):

| Grip | Force | Torque |
|---|---|---|
| RH56DFX, thumb + one finger | 15 + 10 N | ≈ 0.19 N·m |
| Ability Hand pinch | 8 N | ≈ 0.06 N·m |

So caps go to form-fit tips (2F-85, up to 235 N grip, self-locking) with a counter-torque mode, whatever the actual τ_close turns out to be (to measure; catalog). If τ_close measures below these values, revisit.

**Custody under E-stop.** The 2F-85 and RH56DFX are documented as self-locking. Holding on a cat-0 stop must still be confirmed in a test (to measure). `HandSpec.holds_on_power_loss` is a gate requirement.

### 6.3 Staged path (revised)

| Stage | Hardware | Covers | Exit gate |
|---|---|---|---|
| **A** | FR3 + 2F-85 + Axia80-M20 + QC-11 + tools (form-fit cap tips, suction cup, scraper, roller) + fixtures (counter-torque clamp, regrasp nest, snap-lid wedge) + top/wrist RGB-D; UR5e optional for heavy vessels | All "A" primitives above, incl. caps, delid, coverslip press, invert, load/unload | **Compile rate:** fraction of manipulation steps (implicit primitives inserted) across the 2,949-protocol corpus that compile and pass rehearsal; plus failure analysis |
| **B** (gated) | Adaptive or underactuated hand (RH56DFX first candidate: $3,500, 0.5 N resolution, self-locking) | Grasp diversity (odd bottles, bags, gel trays), if Stage-A failures show it | Buy only if A's failures are dominated by grasp diversity |
| **C** (research) | LEAP + DIGIT/GelSight; bimanual | In-hand regrasp, one-handed snap caps, human tools | Sim and teleop until contracts are proven on A. Compliance = PD gains + current limit (position servos), not torque control. |

### 6.4 Catalog affordances (prerequisite for M1)

Extend the labware catalog (stepbot plus `lab-hands/data/opentrons_labware_v1.json`) per labware:
- grasp poses and widths, with approach vectors;
- crush force;
- seat height and tolerance;
- cap type, pitch, turns and τ_close;
- snap-lid hinge orientation;
- mass and CoG.

Values are measured (to measure) and versioned, with the ledger hash of the measuring runs.

## 7. Compliance and impedance control

### 7.1 Law per primitive
| Phase type | Law | Notes |
|---|---|---|
| Transport, invert, flick, null-space | Joint impedance (high K) + TOPP-RA (+ ZV/ZVD if liquid) | |
| Guarded approach, place, insert, press, regrasp, snap | Cartesian impedance in task frame | Absorbs the 0.5–4 mm camera error on clear plastic modelled in [`lab-hands/lab_hands/tactile.py`](https://github.com/yaniguan/lab-hands/blob/main/lab_hands/tactile.py) |
| screw/unscrew cap | **Hybrid:** velocity roll about vessel axis, force-regulated axial preload (to measure), low lateral K, RT guard on the τ–angle window | Plain impedance with a torque cap would store rotational spring energy and tie torque to tracking error. |
| scrape, peel, roller | Hybrid force (normal) / position or velocity (tangential) | |
| Position-only arms | Admittance on F/T + mandatory passive compliance | |
| Fingers (Stage B/C) | Joint impedance or PD + current limit, grip-force loop | |

### 7.2 Variable stiffness rules
1. Stiffness changes only at phase boundaries, ramped over ≥ 50 ms (design choice, to tune).
2. Decreasing K is always allowed. Increasing K is allowed only if the stored energy ½eᵀKe ≤ e_max at the switch, a cheap energy-tank surrogate. e_max is per contract (to measure).
3. Setpoint penetration is clamped so that K·|e| ≤ f_hard. A runaway reference then cannot command more than f_hard.

### 7.3 Rate partition and fault mapping
**RT executor (≥ 500 Hz–1 kHz):**
- the impedance, hybrid and admittance laws;
- hard-limit reflexes;
- guards (incl. the τ–angle cap stop);
- momentum-observer collision detection;
- the grip/slip loop;
- stiffness ramps and the energy bound;
- the pre-loaded safe_hold on heartbeat loss.

**Python (10–100 Hz):**
- mode choice and compile;
- PhaseOutcome handling and world_state;
- p_fault and the cost rule;
- REMEDIATE and REPLAN;
- ledger;
- learned-policy references at ≤ 30 Hz into the contract (design choice).

The HAL state machine gains `SAFE_HOLD(mode, requires_ack)` and a `contact_state ∈ {FREE, GUARDED, IN_CONTACT, HOLDING}` field.

| Event | Detector | Immediate | HAL | L5 |
|---|---|---|---|---|
| Unexpected contact in a FREE phase | momentum observer / F/T | stop + RA | SAFE_HOLD(RA, ack) | re-observe → REPLAN |
| f_hard / τ_hard exceeded | RT contract | phase `on_hard` reflex | SAFE_HOLD(phase.safe_hold) | typed fault (JAM, OVERTORQUE) → REMEDIATE with variant contract, n retries → REPLAN alt mode |
| Guard signature mismatch (early τ = cross-thread; no rise = no cap) | RT guard | FM | SAFE_HOLD(FM) | **cost rule** |
| Soft-band deviation | RT report | continue | EXECUTING | update p_fault; PAUSE if the rule fires |
| Incipient slip | width drift / tactile (edge, lab-feet) | grip up to max; else UP/GL | SAFE_HOLD(UP) | regrasp via nest |
| Python heartbeat lost | RT watchdog | **pre-loaded phase safe_hold** | SAFE_HOLD | rebuild state from RT log |
| Safety-rated stop / E-stop | safety controller | cat 0/1; gripper stays closed (self-lock) | ESTOP_LATCHED | custody → UNCONFIRMED; re-observe after challenge reset |

### 7.4 Calibrating bands with few runs
1. **Hard caps come from physics or catalog, never from data:** `f_hard = min(crush/SF, effector, arm)`, `τ_hard = k·τ_close`, where k is a design choice.
2. **Soft bands use split conformal** on a scalar score per run, e.g. `s = max |F − F̂| / σ̂`, indexed by **depth or angle, not time**. The threshold is the ⌈(n+1)(1−α)⌉-th order statistic. n = 19 gives α = 0.05; n = 9 gives α = 0.1. This bounds marginal false-PAUSE ≤ α.
3. **Pool across labware classes** with a physics normalizer: the residual against the `tactile.py` predicted force, using Mondrian conformal stratified by effector × fixture.
4. **Feasibility:** reject a binding if the soft quantile ≥ 0.8·f_hard (design-choice margin).
5. Conformal controls false pauses only. **Detection power** comes from fault-injection runs (§9). Both numbers go into `Calibration`.
6. **Drift:** adaptive conformal online; recalibrate when miscoverage exceeds α + margin, e.g. as pads wear.
7. **CALIBRATION transport mode:** hard caps at catalog/SF, reduced v_max, operator present, everything ledgered. This is the only way uncalibrated programs touch hardware. Allowing them only in sim would make it impossible to ever collect calibration data.

A long clean record bounds p_fault; it does not prove anything about the next move. For example, 0 failures in 59 runs gives p ≤ 5% at 95% confidence, since 0.95^59 ≈ 0.048. Use it as a prior for the cost rule and for sampling async checks, not to skip verification.

## 8. Sensing and predicates
| Sensor | Use | Don't use for |
|---|---|---|
| **Gripper width + motor current** | grasp success, identity check, cap held | — |
| Wrist F/T (Axia80; Nano17 class for fine forces) | contact events, seating, press/peel profiles, mass Δ | small-volume pour |
| UR flange F/T (±4.0 N accuracy) | collision, coarse guards | seating, coverslips |
| FR3 joint-torque wrench estimate | whole-body collision, coarse contact | sub-2 N tasks until noise is measured |
| Tactile (DIGIT/GelSight, Ability FSR) | incipient slip, in-hand pose, tab localization | > 100 Hz with heavy CV (run on edge) |
| Vision | pre-grasp pose, occupancy, film, bubbles, coverage | contact timing |
| Audio (lab-ears) | corroboration (snap click, vortexer running) | sole evidence |
| Balance | pour verification | — |

Predicate semantics:
- **grasped:** width in band.
- **in_rack:** Z-step at seat ± tol, and low follow-force after release + lift.
- **cap_closed:** τ_close reached inside the angle window. Early τ → CROSS_THREAD; never → NO_CAP/STRIPPED.
- **cap_open:** breakaway, then free spin, then the cap's mass appears in the grip.
- **coverslip_seated:** force plateau for the dwell time, and the Z height matches the slide plane.
- **film_removed:** peel force peaks, then falls to ≈ 0.
- **poured:** balance Δ.
- **inverted:** ASSUMED.

Thresholds come from conformal calibration (§7.4). Each world_state record carries `(value, status, confidence, sensor, trace_sha, program_sha)`.

## 9. Learning stack
| Use | Method | Rule |
|---|---|---|
| Deterministic primitives (incl. caps) | scripted + calibrated programs | the default |
| Deformable residuals (peel, scrape coverage, film alignment) | **Diffusion Policy** ([2303.04137](https://arxiv.org/abs/2303.04137)) or **ACT** ([2304.13705](https://arxiv.org/abs/2304.13705)) as a *residual setpoint generator inside the scripted envelope* | ≤ 30 Hz references, RT-clamped |
| Generalist proposals | π0 ([2410.24164](https://arxiv.org/abs/2410.24164)), OpenVLA ([2406.09246](https://arxiv.org/abs/2406.09246)), RDT-1B ([2410.07864](https://arxiv.org/abs/2410.07864)) | proposal only; compiled and gated like any other program |
| Teleop | GELLO ([2309.13037](https://arxiv.org/abs/2309.13037)) for arms (USB Dynamixel, Mac/Windows); LEAP visual teleop for hands | |
| Sim | MuJoCo/MJX ([docs](https://mujoco.readthedocs.io/en/stable/mjx.html)) for place_in_rack and screw_cap, validated against `tactile.py`; Isaac Lab ([docs](https://isaac-sim.github.io/IsaacLab/)) and ManiSkill3 ([2410.00425](https://arxiv.org/abs/2410.00425)) for in-hand RL (Stage C) | liquids and films stay on real data |
| Data schema (change **before** any demos) | LeRobot frames add: EE state, wrench (6), tactile ref, controller mode, phase id, program sha, **commanded vs measured** | replaces the single gripper scalar |
| Edge | lab-feet: slip/seat classifier next to the controller | |

**Fault-injection recipe:**
- Inject controlled faults: off-slot placement, unseated cap, low-friction pads, missing fixture, swapped object.
- Label each run on the *measured* consequence, not the injected intent.
- Include sham injections.
- Leakage audit: the classifier never sees injection metadata, and the split is by session and day.
- Output: the detection power per predicate, recorded in `Calibration`.

## 10. API sketch (v2)

The schema lives in auto-lab (`autolab/manip_contract.py` plus a versioned JSON schema) and is vendored into lab-hands like `autolab_wire.py`.

```python
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import Iterator, Literal, Mapping, Protocol, Sequence

class ControlMode(str, Enum):
    JOINT_IMPEDANCE = "joint_impedance"; CARTESIAN_IMPEDANCE = "cartesian_impedance"
    HYBRID_FORCE_POSITION = "hybrid_force_position"; ADMITTANCE = "admittance"; GRIP_FORCE = "grip_force"

class SafeHold(str, Enum):
    FREEZE_MEASURED = "fm"; RETRACT_AXIS = "ra"; COMPLY_FLOAT = "cf"; UPRIGHT = "up"; GRIP_LOCK = "gl"

class Status(str, Enum):
    PENDING = "pending"; CONFIRMED = "confirmed"; ASSUMED = "assumed"; UNCONFIRMED = "unconfirmed"

# --- hardware specs (numbers only from datasheets; measured fields default None) ---
@dataclass(frozen=True, slots=True)
class JointSpec:
    name: str; q_min_rad: float; q_max_rad: float; qd_max_rad_s: float; tau_max_nm: float
    has_torque_sensor: bool

@dataclass(frozen=True, slots=True)
class HandSpec:
    model: str; kind: Literal["parallel", "underactuated", "dexterous", "suction", "tool"]
    mass_kg: float; actuated_dof: int
    min_grip_force_n: float; max_grip_force_n: float
    force_resolution_n: float | None; force_accuracy_n: float | None   # never conflate
    holds_on_power_loss: bool                                          # custody requirement
    command_rate_hz: float | None; sensor_rate_hz: float | None; bus_latency_ms: float | None

@dataclass(frozen=True, slots=True)
class ArmSpec:
    model: str; joints: tuple[JointSpec, ...]; payload_kg: float; repeatability_mm: float
    rt_interface: Literal["torque", "position_stream", "vendor_force_mode"]
    rt_rate_hz: float                       # FR3 FCI 1000; UR RTDE 500; xArm servo 250
    wrench_accuracy_n: float | None         # datasheet (UR5e 4.0)
    wrench_noise_n: float | None = None     # measured
    def payload_ok(self, stack: Sequence[tuple[float, tuple[float, float, float]]]) -> bool:
        """Mass AND CoG against the vendor load diagram, not just headline payload."""
        ...

# --- typed guards (no string eval in the safety path) ---
@dataclass(frozen=True, slots=True)
class Cmp:
    signal: Literal["fx","fy","fz","tx","ty","tz","angle","depth","width","t"]
    op: Literal[">", ">=", "<", "<="]; value: float
@dataclass(frozen=True, slots=True)
class Guard:
    all_of: tuple[Cmp, ...]                 # conjunction; a phase holds a disjunction of Guards
    outcome: str                            # "SEATED" | "CROSS_THREAD" | "NO_CAP" | "TIMEOUT"

@dataclass(frozen=True, slots=True)
class Band:
    lo: tuple[float, ...]; hi: tuple[float, ...]

@dataclass(frozen=True, slots=True)
class Phase:
    name: str; mode: ControlMode; task_frame: str
    k_trans: tuple[float, float, float]; k_rot: tuple[float, float, float]; damping_ratio: float
    soft: Band; hard: tuple[float, ...]; v_max: float; e_max_j: float
    guards: tuple[Guard, ...]; on_hard: SafeHold; safe_hold: SafeHold
    def __post_init__(self) -> None:
        assert all(h >= abs(x) for h, x in zip(self.hard, self.soft.hi)), "hard must dominate soft"
        if self.mode is not ControlMode.JOINT_IMPEDANCE:
            assert any(c.signal == "t" for g in self.guards for c in g.all_of), "contact phase needs timeout"

@dataclass(frozen=True, slots=True)
class Calibration:
    n_runs: int; alpha: float; score: str; quantile: float
    detection_rate: float | None            # from fault injection; None = unvalidated
    ledger_ref: str

@dataclass(frozen=True, slots=True)
class VerifySpec:
    predicate: str; sensors: tuple[str, ...]; min_confidence: float

@dataclass(frozen=True, slots=True)
class Effect:
    delta: str; verify: tuple[VerifySpec, ...]   # empty -> ASSUMED
    sync: bool                                   # True: in-band at phase end; False: async

@dataclass(frozen=True, slots=True)
class PrimitiveTemplate:                         # L2: symbolic, catalog-parameterized
    name: str; needs: frozenset[str]
    preconditions: tuple[tuple[str, Status], ...]
    effects: tuple[Effect, ...]
    custody: Literal["EE<-obj", "EE<-none", "unchanged"]
    phase_templates: tuple[str, ...]             # limits are expressions over catalog fields
    executor: Literal["scripted", "scripted+residual", "learned_in_envelope"]

@dataclass(frozen=True, slots=True)
class SkillProgram:                              # L4: numeric; what RUN_SKILL ships
    template: str; mode_id: str; phases: tuple[Phase, ...]
    calibration: Calibration | None
    def sha(self) -> str: ...                    # canonical JSON -> SHA-256 -> DryRun ledger

@dataclass(frozen=True, slots=True)
class PhaseOutcome:
    phase: str; guard_fired: str | None; reflex: SafeHold | None
    in_band: Mapping[str, bool]; peak_wrench: tuple[float, ...]; trace_sha: str

class SkillExecutor(Protocol):                   # RT (libfranka/ros2_control); Python ref in SimHal
    def load(self, prog: SkillProgram) -> None: ...      # pre-loads per-phase safe_holds
    def run(self, prog_sha: str) -> Iterator[PhaseOutcome]: ...
    def heartbeat(self) -> None: ...

def expand(op: "L1Op", world: "WorldState", catalog: "Catalog") -> list[tuple[PrimitiveTemplate, tuple["Mode", ...]]]:
    """L2: task op -> primitives; insert implicit ones from unmet preconditions; all feasible modes."""

def compile_program(t: PrimitiveTemplate, mode: "Mode", catalog: "Catalog", specs: "SpecRegistry") -> SkillProgram:
    """L4: resolve frames, substitute catalog numbers, check spec limits + payload/CoG, attach calibration."""
```

**Gate rejects:**
- a limit above the spec;
- `payload_ok` false;
- a contact phase with no timeout guard;
- soft ≥ 0.8·hard;
- `RELEASE` over a non-receptacle, or a double grasp;
- an uncalibrated program outside the sim, dry-run or CALIBRATION transports;
- `holds_on_power_loss=False` for any custody-carrying mode on hardware.

## 11. Test strategy
**First test.** It pins down the per-phase safe_hold semantics (a generic "hold commanded pose" design would fail it):

```python
def test_heartbeat_loss_in_contact_does_not_hold_preload(sim_hal, catalog, specs):
    prog = compile_program(PLACE_IN_RACK, mode=SINGLE_ARM_2F85, catalog=catalog, specs=specs)
    prog = prog.with_setpoint_offset(phase="seat", dz=-0.003)    # impedance preload at seat
    ex = sim_hal.executor; ex.load(prog); run = ex.run(prog.sha())
    advance_until(run, lambda o: o.phase == "seat" and sim_hal.contact_force_z() > 2.0)
    sim_hal.stop_heartbeats(); sim_hal.step_ms(sim_hal.watchdog_timeout_ms + 5)
    assert sim_hal.state.safe_hold is SafeHold.FREEZE_MEASURED
    sim_hal.step_ms(500)
    assert sim_hal.contact_force_z() < 0.5      # preload released
    assert sim_hal.ee_drift_mm() < 0.5          # no drop / retract with object
    assert sim_hal.gripper_closed()             # custody kept
```
(The thresholds and offsets are simulation test fixtures, not hardware claims.)

**Second test:** compiling `grasp(tube_1p5ml)` with the 2F-85 is rejected when its 20 N minimum > crush/SF, or when soft ≥ 0.8·hard.

**Other tests:**
- property tests on `Phase` and `HandSpec` invariants;
- golden spec-registry tests with source URLs (FR3 3 kg / 87 Nm / A7 ±175°; 2F-85 20–235 N, 925 g; Axia80-M20 0.3 kg; QC-11 0.245 kg);
- `expand()` snapshot tests showing implicit decap insertion;
- labshift: mode exclusivity, custody spans, zone exclusion, circuit setup times;
- MuJoCo `place_in_rack` and `screw_cap` checked against `tactile.py` predictions;
- fault injection: injected faults → PAUSE, shams → no PAUSE, with the false-pause rate tracked;
- DryRun ledger hash-chain verification.

## 12. Roadmap (sub-repos intact)
| Milestone | Repo | Deliverable |
|---|---|---|
| **M1** | `auto-lab` (schema) + `lab-hands` (vendored copy, spec registry) + catalog | Contract types (§10), spec registry with datasheet numbers, **catalog affordances** (§6.4), new LeRobot schema |
| **M2** | `auto-lab` | `hal_manip.py`: 5 opcodes, gate, four-status world_state, **Python reference SkillExecutor in SimHalTransport** with exact RT semantics (guards, reflexes, pre-loaded safe_hold, energy bound); first two tests above. Does not depend on PR #14. |
| **M3** | `auto-lab` (L2 + importer) | `expand()` with implicit-primitive insertion; `gripper_or_stacker_labware_move` import path; **corpus compile rate over 2,949 protocols** = Stage-A exit metric and purchase input |
| M4 | `labshift` | `modes`, `custody_until`, zones, `AddCircuit` setup |
| M5 | `lab-hands` | MuJoCo `place_in_rack`, `screw_cap` scenes validated against `tactile.py` |
| M6 | `lab-rehearsal`, `twinstep` | custody/cap/seat predicates in the twin |
| M7 | `stepbot` | mixed liquid + manipulation lowering |
| M8 | `lab-ears`, `lab-feet` | audio corroboration; edge slip/seat classifier |
| M9 | `lab-hands` | learned residuals (peel, scrape) with fault-injection data; Stage C research |

**Build first:** M1, then M2, then M3. All three are software only. The arm purchase (FR3 vs UR5e/xArm variant) waits for the M3 compile rate and the M5 sim results.

## 13. Open questions
- What actual τ_close, pitch and turns do the five most-used tubes and caps have? [measure; catalog]
- What is the FR3 estimated-wrench noise at the deck poses we use? (to measure)
- Do the 2F-85 and Franka Hand hold on a cat-0 stop with our tips? (to measure)
- At what size does the `AddCircuit` tool-change model stop solving within the replan budget? (to benchmark)

## 14. Design revisions (v1 → v2)

The first draft of this design was revised before publication. The main changes, and the alternatives considered and not adopted, are recorded here so the reasoning stays traceable.

**Changes:**
1. **Primitives moved from L1 to L2.** L1 is object-centric, and L2 inserts implicit primitives (decap, delid, recap) from preconditions, because protocol text omits them.
2. **safe_hold is per phase and pre-loaded on the RT side**, with five modes. A generic "hold position with gravity compensation" keeps pressing on a seated object.
3. **Opcodes.** Fine-grained opcodes (ROTATE_TOOL, APPLY_WRENCH, VERIFY) were replaced by `RUN_SKILL(program_sha)` plus GRIP, RELEASE, TOOL_CHANGE and SET_SAFE_HOLD, so guards run inside the program at controller rate instead of Python deciding phase transitions.
4. **Template split from program.** `PrimitiveTemplate` (symbolic) and `SkillProgram` (numeric, hashed) replace a single contract type. Guards, `on_hard`, `v_max`, `e_max`, `task_frame` and mandatory timeouts were added.
5. **Four world_state statuses** (PENDING, CONFIRMED, ASSUMED, UNCONFIRMED) replace a single UNKNOWN. A failed contact phase goes to UNCONFIRMED rather than reusing PR #14's dispatch rollback, because the world physically changed.
6. **Three-tier verification** replaces a "trusted after N runs" shortcut that would have skipped verification.
7. **labshift.** Joint `Mode`s replace independent per-demand alternatives, which could pair an arm with a fixture it cannot reach. `custody_until`, zones and `AddCircuit` tool-change setup were added; public field types are unchanged.
8. **Control.** screw/unscrew became hybrid (velocity roll, axial force, τ–angle guard). The energy-bounded stiffness rule and setpoint clamp were added. Passive compliance is mandatory on admittance arms.
9. **Calibration.** Hard caps come from physics; soft bands use split conformal (depth/angle-indexed, Mondrian pooling, soft < 0.8·hard feasibility check, detection power from fault injection). A CALIBRATION transport mode was added.
10. **Hardware.**
    - Caps moved to Stage A (form-fit tips + counter-torque), and the hand purchase (Stage B) is gated on the compile-rate failure analysis.
    - Coverslip handling moved from Stage C to Stage A (suction tool + scripted press).
    - The Axia80 stays on the FR3, because joint-torque wrench noise for sub-2 N tasks is unpublished.
    - Large-vessel pour was removed from FR3 Stage A by the payload check.
11. **Vocabulary.**
    - Added delid/relid, park/retrieve_cap, load/unload_instrument, guarded_approach, present_barcode, and tool_change as a schedulable primitive.
    - Merged uncap_with_fixture and twist_cap into screw/unscrew_cap.
    - `vortex` is now an instrument op.
    - twist_cap and open_snap_cap are scripted.
    - flick and invert effects are ASSUMED.
12. **Dependency direction.** The contract schema lives in auto-lab and is vendored into lab-hands.
13. **Roadmap.** M3 is now `expand()` plus the corpus compile rate, and labshift moved to M4.

**Spec corrections:**
- **Axia80-M20 mass is 0.3 kg**; 0.28 kg is the M8 ([ATI table](https://ati.novanta.com/products/force-torque-sensors/)). Payload sums were recomputed.
- **Added** the FR3 A7 range ([datasheet](https://franka.de/hubfs/Datasheet%20Franka%20Research%203_R02212_2.6_EN_July%202026.pdf)), the QC-11 coupled mass ([ATI](https://ati.novanta.com/product/qc-11/)), the xArm 250 Hz servo cap ([UFACTORY](https://docs.ufactory.cc/user_manual/ufactoryStudio/10.motion_mode_and_state.html)), 2F-85 self-locking ([Robotiq manual](https://assets.robotiq.com/website-assets/support_documents/document/online/2F-85_2F-140_Instruction_Manual_Gen_HTML_20190524.zip/2F-85_2F-140_Instruction_Manual_Gen_HTML/Content/6.%20Specifications.htm)), and Inspire power-off self-locking and its 1 kHz claim ([Inspire](https://en.inspire-robots.com/product/rh56dfx/)).

**Alternatives considered and not adopted:**
1. **Hard-coded numeric defaults.** Stiffness values, force bands, closing torques and vessel masses are not published for our labware, so they appear as *(to measure)* fields that calibration fills.
2. **String guard expressions.** A typed `Cmp`/`Guard` AST is used instead, because strings evaluated in the safety path are hard to verify, hash canonically, or port to the C++ executor.
3. **A separate contract package.** It would add a repo; the schema sits in auto-lab (the enforcer) and is vendored by the existing `autolab_wire.py` pattern.
4. **Ruling out Stage B entirely.** The RH56DFX stays the named candidate behind the compile-rate gate, so the purchase decision is data-driven.
5. **A fixed minimum streaming rate for the xArm variant.** No sourced threshold exists, so insertion performance at the documented 250 Hz cap is a measurement requirement.
6. **Treating the cap-torque arithmetic as decisive.** It rests on an illustrative μ and r; the direction (form-fit + counter-torque over ≤ 25 N friction grips) is kept and will be re-checked against catalog measurements.

## References
- Franka Research 3 datasheet R02212 v2.6: https://franka.de/hubfs/Datasheet%20Franka%20Research%203_R02212_2.6_EN_July%202026.pdf
- UR5e techsheet: https://www.universal-robots.com/manuals/EN/DataSheets/UR5e_techsheet_pdf_online/UR5e_techsheet_en.pdf ; RTDE: https://docs.universal-robots.com/tutorials/communication-protocol-tutorials/rtde-guide.html
- xArm specs: https://docs.xarm.ufactory.cc/8.technical_specifications.html ; motion modes: https://docs.ufactory.cc/user_manual/ufactoryStudio/10.motion_mode_and_state.html ; price: https://www.shop.ufactory.cc/products/xarm-7
- Robotiq 2F-85/140: https://robotiq.com/hubfs/Product-sheets/Adaptive%20Grippers/Product-sheet-Adaptive-Grippers-EN.pdf ; manual specs: https://assets.robotiq.com/website-assets/support_documents/document/online/2F-85_2F-140_Instruction_Manual_Gen_HTML_20190524.zip/2F-85_2F-140_Instruction_Manual_Gen_HTML/Content/6.%20Specifications.htm ; 3F: https://robotiq.com/hubfs/Product-sheets/3-Finger-Adaptive-Robot-Gripper/Product_sheet-3F-EN.pdf
- ATI F/T table: https://ati.novanta.com/products/force-torque-sensors/ ; Axia80-M20: https://www.ati-ia.com/products/ft/ft_models.aspx?id=axia80-m20 ; QC-11: https://ati.novanta.com/product/qc-11/
- Inspire RH56DFX: https://en.inspire-robots.com/product/rh56dfx/
- PSYONIC Ability Hand: https://www.psyonic.io/news/psyonic-releases-ability-hand-for-research-users
- LEAP Hand: https://arxiv.org/abs/2309.06440 ; https://v1.leaphand.com/parts
- Allegro V4: https://www.allegrohand.com/sub/product/p.php?idx=1 ; Shadow: https://shadowrobot.com/dexterous-hand-series/
- DIGIT: https://arxiv.org/abs/2005.14679 ; GelSight Mini: https://www.gelsight.com/product/gelsight-mini-system/
- Diffusion Policy https://arxiv.org/abs/2303.04137 ; ACT https://arxiv.org/abs/2304.13705 ; π0 https://arxiv.org/abs/2410.24164 ; OpenVLA https://arxiv.org/abs/2406.09246 ; RDT-1B https://arxiv.org/abs/2410.07864 ; GELLO https://arxiv.org/abs/2309.13037
- MuJoCo MJX https://mujoco.readthedocs.io/en/stable/mjx.html ; Isaac Lab https://isaac-sim.github.io/IsaacLab/ ; ManiSkill3 https://arxiv.org/abs/2410.00425
- Whitney (1982), J. Dyn. Sys. Meas. Control (used in `lab-hands/tactile.py`); split/Mondrian conformal prediction (Vovk et al.), as already used in `lab-hands/calibration.py`.

# Lean-First Protocol Architecture, `LabDSL` & Verifiable Fuzzy-Modal IR (`FuzzyLabIR`)

## 1. Motivation: Eliminating Premature Defuzzification

Traditional laboratory automation compilers treat Lean 4 or formal validators as a **post-hoc crisp gatekeeper** downstream of Python parsers and LLM translators. Forcing natural-language or multi-format wet-lab protocols into crisp single-point numbers prior to formal verification introduces **Premature Defuzzification**:

1. **False Safety (Hidden Tail Hazards)**: Translating `"incubate overnight at 37 °C"` into a single point `43,200 s` (`12 h`) passes crisp dead-volume checks on an unsealed `45 µL` microplate assay (`20 µL` dead volume, `1.5 µL/h` evaporation $\implies 27\text{ µL} \ge 20\text{ µL}$), hiding the `18 h` upper-tail evaporation dry-out (`18 µL < 20 µL`).
2. **False Deadlocks (Destroyed Scheduling Slack)**: Collapsing `"Incubate 30 min (as short as 5 min or as long as overnight)"` (`WLP-106`) to `1,800 s` erases **`57,300 s` (`15.9 h`)** of chemically invariant workcell scheduling slack.
3. **Unsafe Open-Loop Substitution**: Translating `"incubate until protein bands appear (2–3 min)"` (`WLP-106`) or `"grow until OD600 reaches 0.6–0.8"` into an open-loop timer allows blind workcells without optical sensors to over-develop gels or mistime IPTG induction.

`AutoLabLean.FuzzyIR` (`lean/AutoLabLean/FuzzyIR.lean`), `AutoLabLean.ProtocolDSL` (`lean/AutoLabLean/ProtocolDSL.lean`), `AutoLabLean.Protocols` (`lean/AutoLabLean/Protocols.lean`), and `autolab.protocol.fuzzy_lean_ir` (`autolab/protocol/fuzzy_lean_ir.py`) elevate Lean 4.36.0 into Auto-Lab's **first-class protocol language and verifiable fuzzy-modal compiler**.

---

## 2. Four-Level Dialect Lowering Stack & Mathematical Semantics

```mermaid
flowchart LR
    L0["Level 0: Surface Frontends & LabDSL (.lean)<br/>Opentrons YAML · REHEARSAL/Twin JSON · Chemputer XDL · NL SOP"]
    L1["Level 1: FuzzyLabIR<br/>Fixed-Point Trapezoids ⟨a,b,c,d⟩ · Permille α-Cuts<br/>Femtomole Solute Envelopes · Contextual Meet ⊓ · observe_until"]
    L2["Level 2: Π / N 4-Valued Verifier & α* Auto-Narrower<br/>findMinSafeAlphaPermille ∈ [0..1000]‰"]
    L3["Level 3: CertifiedHalIR<br/>Deterministic HalInstr + Preserved Scheduler Slack"]

    L0 --> L1 --> L2 --> L3
```

### 2.1 Exact Fixed-Point Trapezoidal Fuzzy Numbers & Outward-Rounded Permille $\alpha$-Cuts

All physical quantities are represented in **exact integer fixed-point units** (`1 nL` volume, `1 fmol` non-volatile solute, `1 s` time, `0.1 °C` temperature, `1 s⁻¹` shear rate, and permille confidence $\alpha \in \{0, \dots, 1000\}$):

$$\tilde{q} = \langle a, b, c, d \rangle \in \mathbb{Z}^4, \quad a \le b \le c \le d$$

- **`1`-Cut Core ($\alpha = 1000\text{‰}$)**: $[b, c]$, with canonical deterministic midpoint defuzzification $q^* = \lfloor (b + c) / 2 \rfloor$.
- **`0`-Cut Support ($\alpha = 0\text{‰}$)**: $[a, d]$, the full plausible physical and linguistic envelope.
- **Conservative Outward-Rounded $\alpha$-Cut**:
  $$[\tilde{q}]_\alpha = \left[\, a + \left\lfloor \frac{(b - a)\min(\alpha, 1000)}{1000} \right\rfloor,\; d - \left\lfloor \frac{(d - c)\min(\alpha, 1000)}{1000} \right\rfloor \,\right]$$

### 2.2 Coupled Volume (`nL`) & Solute (`fmol`) Abstract Well State

Each `AbstractWellState` tracks both `volNl : Interval` and `soluteFmol : Interval`:

- **Proportional Transfer (`evalTransferPair` & `movedSoluteInterval`)**: Aspirating effective volume envelope $[\underline{v}, \overline{v}] = [\text{vol}]_\alpha \oplus [-\text{pipTol}, +\text{pipTol}]$ from source state $([\underline{V}, \overline{V}], [\underline{S}, \overline{S}])$ transfers conservatively bounded femtomoles:
  $$\underline{\Delta S} = \left\lfloor \frac{\max(0, \underline{S}) \cdot \max(0, \underline{v})}{\overline{V}} \right\rfloor, \qquad \overline{\Delta S} = \left\lceil \frac{\max(0, \overline{S}) \cdot \max(0, \overline{v})}{\underline{V}} \right\rceil$$
- **Unsealed Thermal Evaporation (`evapInterval`)**: Reduces `volNl` by $[\lfloor r \cdot \underline{t} / 3600 \rfloor, \lceil r \cdot \overline{t} / 3600 \rceil]$ (and enforces `sealed = true` whenever $[\text{temp}]_\alpha.\text{hi} \ge 800$ deci-°C) while strictly conserving non-volatile `soluteFmol`.

### 2.3 Five Wet-Lab Fuzzy Semantic Classes

1. **Tight Tolerances + Irreducible Hardware Error**: `tol(v +- t)` combined with hardware `±pipTolNl` (preserved across all $\alpha \in [0, 1000]\text{‰}$ and never erased during software narrowing).
2. **Wide Asymmetric Invariance Windows**: `trap(300, 1800, 1800, 57600; "30min[5m..overnight]")`, proving upper-tail evaporation safety while exporting `suppHi - suppLo` to the workcell scheduler.
3. **Causal `FuzzyLag` Quench Deadlines**: `xfer_quench src -> dst vol V lag ~immediately deadline D`, enforcing $[\text{lag}]_\alpha.\text{hi} \le D$.
4. **Contextual Fuzzy Meet (`q1 ⊓ q2`) & Cargo Shear Fragility**: `FuzzyVal.meet` refines lexical priors (`~brieflyDry`) with parenthetical quantitative hints (`(10-15min)`) and statically flags empty intersections (`~brieflyDry ⊓ (24h) = none`) as SOP contradictions; `CargoFragility` caps shear at `3000 s⁻¹` (`robustBuffer`), `600 s⁻¹` (`proteinComplex`), or `350 s⁻¹` (`fragileGenomicOrCell`).
5. **Open-World Phenomenological Sensor Guards (`observe_until`)**: Blocks compilation unless the required live sensor is mounted in `WorkcellCapabilities.availableSensors` or `humanWatchpoint = true`, lowering to `HalInstr.halSensorGuardedWait` with a hard degradation cutoff.

### 2.4 Dual Possibility ($\Pi$) / Necessity ($N$) 4-Valued Verdict Lattice

| Verdict | Mathematical Meaning | Compiler Action |
| :--- | :--- | :--- |
| `necessarilySafe (hal, slack)` | $N(\Phi_{\text{safe}}) = 1, \Pi(\Phi_{\text{safe}}) = 1$ | Full `0`-cut support verified; emits core-defuzzified `HalInstr` list and total scheduler slack |
| `coreSafeNeedsNarrowing (α*, hazard, narrowedHal)` | $\Pi(\Phi_{\text{safe}}) = 1, 0 < N(\Phi_{\text{safe}}) < 1$ | Binary-searches minimal safe cut $\alpha^* \in (0, 1000]\text{‰}$ (`findMinSafeAlphaPermille`), narrows envelope while keeping hardware `±pipTolNl`, re-verifies at `0`-cut, and emits certified narrowed HAL |
| `epistemicSensorRequired (reason)` | Undischarged modal sensor obligation | Blocks open-loop compilation until required sensor or `humanWatchpoint` is provided |
| `necessarilyUnsafe (reason)` | $\Pi(\Phi_{\text{safe}}) = 0, N(\Phi_{\text{safe}}) = 0$ | Rejects protocol with exact physical invariant counterexample even on the `1`-cut core |

---

## 3. Machine-Checked Lean 4.36.0 Meta-Theorems (`0 sorry`, `0` Custom Axioms, `0 native_decide`)

All theorems in `lean/AutoLabLean/FuzzyIR.lean` and `lean/AutoLabLean/ProtocolDSL.lean` depend solely on standard Lean kernel axioms (`[propext, Classical.choice, Quot.sound]`):

| Theorem | Formal Statement Summary |
| :--- | :--- |
| `alphaCut_zero` / `alphaCut_thousand` | `[q]_0 = q.supportInterval` and `[q]_{1000} = q.coreInterval` |
| `alphaCut_antitone` | $q.\text{wfB} \land \alpha_1 \le \alpha_2 \implies \forall x \in [q]_{\alpha_2}, x \in [q]_{\alpha_1}$ |
| `defuzzCore_mem_core` / `defuzzCore_mem_support` | Core midpoint $\lfloor(b+c)/2\rfloor$ lies inside both the `1`-cut core and `0`-cut support |
| `meet_none_implies_contradiction` | `FuzzyVal.meet q1 q2 = none` implies $\forall x, \neg(x \in \text{Supp}(q_1) \land x \in \text{Supp}(q_2))$ |
| `evapInterval_sound` | Concrete unsealed evaporation $\lfloor r \cdot t / 3600 \rfloor$ for any $t \in [\text{dur}]_\alpha$ lies inside `evapInterval` |
| `movedSoluteInterval_sound` | Concrete proportional solute transfer $\lfloor (s \cdot v) / V \rfloor$ lies inside `movedSoluteInterval` |
| `concrete_transfer_safe_of_evalTransferPair` | Any concrete transfer $v_{\text{nom}} + \delta_{\text{pip}}$ ($v_{\text{nom}} \in [\text{vol}]_\alpha, |\delta_{\text{pip}}| \le \text{pipTol}$) satisfies dead-volume & capacity bounds and stays enclosed in post-transfer `volNl` and `soluteFmol` intervals |
| `undischarged_phenomenon_blocks_compilation` | Any `observeUntil` step missing both `sensorId ∈ availableSensors` and `humanWatchpoint` always returns `.epistemicSensorRequired` |
| `necessarilySafe_implies_support_verified` | `.necessarilySafe` implies `runAtAlpha 0 caps prog = .ok stEnd` |
| `coreSafeNarrowing_implies_narrowed_support_verified` | `.coreSafeNeedsNarrowing` implies `runAtAlpha 0 caps (narrowProgramToCore prog) = .ok stEnd` |
| `findMinSafeAlphaPermille_sound` | `findMinSafeAlphaPermille caps prog = some α*` implies $\alpha^* \le 1000$ and `runAtAlpha 0 caps (narrowProgramToAlpha α* prog) = .ok stEnd` |

---

## 4. Canonical `LabDSL` Corpus & Multi-Format Python <-> Lean Bridge

### 4.1 Native Lean 4 Canonical Protocols (`lean/AutoLabLean/Protocols.lean`)

1. **`opentronsDilutionSeries`** (`examples/opentrons/dilution_series.yaml`): 8-well 2-fold row-A serial dilution (`±1,500 nL` compounding pipette tolerance, verified positive femtomole solute bounds through `plate_A8`).
2. **`ic50Microplate384SerialDilution`** (`examples/twins/ic50_384well_serial_dilution.json`): 384-well drug titration (`30 µL`, `112 µL` cap, `~body37C`, luminescence plate-reader modal guard).
3. **`wlp106PierceSilverStain`**: WLP-106 Pierce Silver Stain (`observe_until` `"gel_tray_camera_rgb"` + **`57,534 s`** preserved scheduler slack).
4. **`wlp103ChlorellaGenomicDnaIsolation` & `wlp103ChlorellaVigorousShearBug`**: WLP-103 Chlorella gDNA isolation demonstrating `(~brieflyDry ⊓ trap(600, 600, 900, 900; "(10-15min)"))` contextual meet and `.fragileGenomicOrCell` shear rejection on `~vigorously`.
5. **`recombinantProteinNiNtaPurification`**: `observe_until` `"OD600_0.6_to_0.8"` turbidity probe guard before IPTG induction + `~dropwise` imidazole elution + `~coldRoom` Ni-NTA equilibration.
6. **`unsealedOvernightEnzymeAssay`**: Unsealed `45 µL` `~overnight` assay at `~body37C` triggering `CORE_SAFE_NEEDS_NARROWING` with binary-search minimal safe cut **`α* = 334‰`** ($N = 0.666$).

### 4.2 High-Speed Native Batch Protocol (`autolab-lean --batch-tsv`)

`lean/Main.lean` exposes the `FUZZY_IR` command over stdio:

```text
FUZZY_IR <progName> <sensorsCsv> <humanWatch:0|1> <wellsSpec> <stepsSpec>
```

and `autolab/protocol/fuzzy_lean_ir.py` provides:
- `transpile_opentrons_protocol`, `transpile_rehearsal_json`, `transpile_xdl_xml`, `transpile_natural_language_sop`, and `transpile_protocol_to_lean` (emitting standalone `.lean` modules compilable via `verify_generated_lean_source`),
- `lean_compile_and_verify_fuzzy_ir` / `lean_compile_and_verify_batch` (native Lean 4 C-compiled binary execution) and `py_compile_and_verify_fuzzy_ir` (exact Python mirror verified for 100% differential parity).

### 4.3 Codebase Migration Boundary (`4.1% -> 79.7%` Lean-Governed Logic)

- **Tier 1 (`65.6%` of `autolab/`)**: Pure symbolic protocol algebra, unit/stoichiometric typing, rehearsal twins, DAG/DBM schedulers, and HAL bytecode compilers migrate directly to native Lean 4 compiled via `leanc` Perceus FBIP.
- **Tier 2 (`14.1%` of `autolab/`)**: Heavy numerical solvers (OR-Tools CP-SAT, FISTA spectral/XRD deconvolution, TOPP-RA trajectory parameterization, GP acquisition) emit primal/dual witnesses verified in $O(N)$ by Lean 4 certificate checkers.
- **Tier 3 (`20.3%` of `autolab/`)**: Irreducible GPU neural models and OS/HTTP hardware drivers remain thin Python/C shells governed by `EmpiricalReadoutCertificate` and `lean-mcp/v1` capability envelopes.

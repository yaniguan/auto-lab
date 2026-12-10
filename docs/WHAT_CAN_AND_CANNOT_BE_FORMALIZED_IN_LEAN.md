# What Can and Cannot Be Formalized in Lean 4 for Autonomous Wet-Lab Science

## 1. Honest Reflection Against Google DeepMind `formal-papers` Standards

Auto-Lab maintains **15 Lean 4.36.0 formalizations** spanning layers `L6 -> L0`: both a unified 12-file composition in `lean/AutoLabLean/` (`2,669` lines, `52` theorem declarations = `50` domain theorems + `2` `@[simp]` helpers in `Basic.lean`, `27` `#guard` witnesses) and **15 standalone per-repository Lean packages** (`21` files, `12,382` lines, `460` theorems, `499` `#guard` witnesses at the commit SHAs pinned in `catalog/workspace.manifest.json`).

Auditing all 15 packages against the quality standards established in Google DeepMind's [`formal-papers`](https://github.com/google-deepmind/formal-papers) project (`SKILL.md` §3: *totalization guards*, *unconditional joint-hypothesis non-vacuity witnesses*, and *honest formalizability boundaries*) reveals a sharp structural split between **genuine deductive verification** and **formalization illusions**:

1. **Where Lean 4 Provides Genuine Deductive Power (`332 / 460 = 72.2%` of standalone theorems; `32 / 52 = 61.5%` of hub theorems)**:
   Closed-world discrete conservation laws, structural induction over unbounded multi-step execution traces (`109` inductive theorems), exact ceiling order-statistic inequalities (`conformalRank`), Lipschitz continuous-clearance subdivision bounds, departure-first sweep-line scheduling equivalence, causal DAG topological acyclicity & Bernstein `RAW`/`WAR`/`WAW` hazard commutativity, `int4` two's-complement bit-packing round-trips, 13-element stoichiometric vector conservation, and distributive SPDX license lattices.
2. **Where Boolean-Flag Wrappers Create False Confidence (`90 / 460 = 19.6%` shallow boolean projections; `58 / 100` standalone `: Bool` fields)**:
   Across semantic and post-run attribution gates (`lab-attrib`, `lab-ask-why`, `AgentMemory`), Lean structures ingest raw `: Bool` flags (`posControlPassed`, `hasCausalMechanism`, `coreScientificVerified`, `bondIsAcyclic`). When a Lean theorem proves `checkGate p = none → p.posControlPassed = true`, Lean verifies **propositional wiring** ($P \land Q \to P$), not wet-lab biology. Soundness depends entirely on whether that boolean was produced by a deterministic mechanical check (e.g., HMAC-SHA256, SQLite `set_authorizer`, `lean` kernel exit status) versus an uncalibrated LLM or heuristic.
3. **Where `Nat` Totalization Silently Corrupts Dilute Chemistry (`23 / 41` standalone & `5 / 8` hub totalization points)**:
   Lean totalizes `Nat` division (`x / 0 = 0` and floor truncation `(a * v) / vol = 0` whenever `a * v < vol`) and `Nat` subtraction (`a - b = 0` when `a < b`). In `lean/AutoLabLean/L4_TwinAndGate.lean:95` (`movedSol := (w.soluteAmt * v) / w.vol`), transferring `10` aliquots of `10` units from a dilute enzyme/DNA stock (`vol = 100`, `soluteAmt = 1`) moves `0` solute on every single step — passing liquid-volume conservation while losing `100%` of delivered solute mass (proved and repaired via pre-scaled `ExactRationalWell` in `lab-verify`'s `lean_epistemic/EpistemicBoundary.lean`).

---

## 2. Measured 15-Package Lean 4 Audit (`results/autolab_15repo_lean_reflection_audit.json`)

Reproduced deterministically via `python -m autolab.lean_reflection_audit`:

| Layer | Package | Pinned SHA | Lines | Theorems | Genuine Deductive (Inductive) | `↔` Spec | Shallow `Bool` Proj | Witness / Guard Thms | `: Bool` Fields (High-Illusion / Mech-Cert / State) | Totalization Points (Risk) | `#guard`s |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L6` | `lab-ask-why` | `7f945fa` | 631 | 21 | 11 (2) | 2 | 7 | 1 | 11 (11 / 0 / 0) | 0 (0) | 13 |
| `L6` | `lab-decide` | `93db11e` | 542 | 23 | 15 (3) | 2 | 4 | 2 | 4 (2 / 0 / 2) | 3 (1) | 10 |
| `L5` | `buy-or-make` | `0d69702` | 510 | 21 | 17 (3) | 1 | 2 | 1 | 6 (1 / 3 / 2) | 4 (2) | 17 |
| `L5` | `labshift` | `fc5bba5` | 1,285 | 53 | 47 (24) | 1 | 4 | 1 | 4 (3 / 0 / 1) | 1 (1) | 14 |
| `L5` | `lab-automation-atlas` | `34cf0c6` | 924 | 48 | 38 (5) | 1 | 8 | 1 | 14 (7 / 4 / 3) | 0 (0) | 277 |
| `L4` | `lab-rehearsal` | `a889b23` | 1,604 | 42 | 28 (7) | 0 | 13 | 1 | 15 (9 / 0 / 6) | 6 (6) | 10 |
| `L4` | `lab-verify` | `a286050` | 461 | 19 | 4 (1) | 3 | 10 | 2 | 20 (3 / 15 / 2) | 0 (0) | 17 |
| `L4` | `lab-attrib` | `7404d0d` | 1,286 | 31 | 11 (2) | 2 | 17 | 1 | 12 (12 / 0 / 0) | 0 (0) | 17 |
| `L3` | `labbench-posttrain` | `2268cbc` | 647 | 26 | 18 (8) | 2 | 5 | 1 | 7 (4 / 3 / 0) | 3 (2) | 20 |
| `L3` | `twinstep` | `284eb50` | 963 | 41 | 34 (20) | 2 | 4 | 1 | 1 (1 / 0 / 0) | 1 (1) | 12 |
| `L3` | `labfill` | `00da7d4` | 1,235 | 54 | 48 (26) | 0 | 2 | 4 | 0 (0 / 0 / 0) | 2 (2) | 13 |
| `L2` | `lab-ears` | `eab305f` | 406 | 15 | 10 (1) | 0 | 4 | 1 | 4 (3 / 0 / 1) | 3 (3) | 19 |
| `L1` | `stepbot` | `ffd1347` | 783 | 22 | 19 (5) | 0 | 2 | 1 | 2 (2 / 0 / 0) | 12 (4) | 24 |
| `L1` | `lab-hands` | `e296fb5` | 535 | 18 | 16 (1) | 0 | 1 | 1 | 0 (0 / 0 / 0) | 4 (0) | 14 |
| `L0` | `lab-feet` | `e6e0600` | 570 | 26 | 16 (1) | 0 | 7 | 3 | 0 (0 / 0 / 0) | 2 (1) | 22 |
| **Total** | **15 Standalone Packages** | **Pinned** | **12,382** | **460** | **332 (109)** | **16** | **90** | **22** | **100 (58 / 25 / 17)** | **41 (23)** | **499** |
| **Hub** | **`lean/AutoLabLean/`** | **`main`** | **2,669** | **52** | **32 (10)** | **5** | **14** | **1** | **54 (23 / 18 / 13)** | **8 (5)** | **27** |

---

## 3. The Three Epistemic Strata of Wet-Lab Protocol Verification

### Stratum 1: What *Can* Be Deductively Formalized in Lean 4 (`formal_lean_obligations`)

Lean 4 excels whenever the physical or computational invariant reduces to **closed-world finite algebra, discrete state transitions, or exact rational/fixed-point inequalities**:

- **Discrete Conservation & Capacity Laws**: Liquid volume accounting in `0.1 uL` / `1 nL` units, pre-scaled picomole/attomole solute conservation (`ExactRationalWell`), multi-chunk `distribute` disposal-reserve accounting (`nDst * vol + numChunks * dispVol <= sourceVol`), multi-rack clean-tip depletion (`racks.sum + tipsConsumed = initSum`), and 13-element heavy-atom stoichiometry (`sum(reactantAtoms) = targetAtoms + leavingDelta`).
- **Causal Graph, Poset & Temporal Algebra**: `ProtocolDAG` acyclicity via topological rank witnesses $\tau(u) < \tau(v)$, Bernstein `RAW`/`WAR`/`WAW` vessel-access commutativity across parallel branches, Bellman-Ford difference-bound matrix (`[min_lag, max_lag]`) schedule feasibility, and departure-first sweep-line instrument pool capacity.
- **Exact Order-Statistic, Kinematic Subdivision & Bit-Level Arithmetic**: Finite-sample split-conformal quantile rank $\lceil (n + 1)(1 - \alpha) \rceil \le n$, Jacobian Lipschitz swept-segment obstacle clearance subdivision over $[0, 1]$, causal block-diagonal FlashAttention sequence-packing isolation, and `int4` two's-complement `UInt8` saturation arithmetic.
- **Cryptographic Capability State Machines**: `lean-mcp/v1` deck-epoch freshness, single-use replay-nonce consumption, key-rotation epoch monotonicity, and role-separated human co-signature gates.

### Stratum 2: What Holds *Only Conditionally on Surfaced Tacit Assumptions* (`explicit_tacit_assumptions`)

Many benchtop rules have a valid discrete Lean skeleton that holds physically **only if unstated laboratory idealizations hold**. Hiding these assumptions inside unconditional theorem docstrings creates brittle automation; surfacing them turns silent failures into checkable SOP preconditions:

- **Mixing Homogeneity**: Concentration proportionality ($c_{\text{aliquot}} = c_{\text{well}}$) assumes homogeneous solute dispersion after $\ge 3$ pipette mix strokes (`< 3` strokes leave vertical density gradients, especially with glycerol/ sucrose stocks).
- **Ideal-Solution Volume Additivity**: $V_{\text{total}} = V_1 + V_2$ assumes $\Delta V_{\text{mix}} \approx 0$ (valid for dilute aqueous buffers; violated by ~`3–4%` molar volume contraction when mixing concentrated ethanol/methanol with water).
- **Ambient `"RT"` Envelope**: Steps labeled `"at RT"` assume controlled laboratory HVAC within `22 +- 3 C` and relative humidity $\ge 35\%$.
- **Vapor-Tight Thermal Sealing**: Volume conservation across $\ge 80\,^\circ\text{C}$ incubations assumes zero perimeter/corner pinhole leakage through the adhesive or heat seal.
- **Macro-Well Gravity Regime ($\mathrm{Bo} \ge 5$)**: Linear pendulum-slosh acceleration caps assume gravity dominates surface tension ($\mathrm{Bo} = \rho g R^2 / \gamma \ge 5$, valid in reservoirs and 24/96-well plates without surfactant, invalid in 384/1536-well plates).
- **Statistical Exchangeability**: Finite-sample conformal coverage $1 - \alpha$ assumes test candidates are exchangeable with calibration data inside the kNN distance radius $\tau$.

### Stratum 3: What *Cannot* Be Formalized in Lean 4 (`unformalizable_empirical_oracles`)

Open-world biological systems and multiphase continuum mechanics lack closed-world finite axiomatizations. Attempting to "formalize" them by adding `: Bool` fields (`cellViable : Bool`, `isSterile : Bool`) is an epistemic category error. They **must** be routed to wet-lab controls and post-execution sensor certificates (`EmpiricalReadoutCertificate`):

| Phenomenon | Why Deductive Formalization in Lean Is Impossible | Required Empirical Wet-Lab Oracle / Control |
| :--- | :--- | :--- |
| **Mammalian Cell Viability & Lysis (`HEK293`, `CHO`, primary cells)** | Passage-dependent membrane lipid state, shear apoptosis, and stochastic signaling have no closed-form axioms. | Trypan-blue / Calcein-AM cytometry + detergent positive-lysis & vehicle blank ($\ge 2$ biological replicates). |
| **Ambient RNase / DNase Degradation** | Picogram trace nuclease on consumables or aerosols cleaves RNA invisibly to discrete tip/volume tracking. | Bioanalyzer / TapeStation RIN ($\ge 8.0$) + exogenous spike-in RNA & no-template negative control (NTC). |
| **Protein Folding & Catalytic Activity Yield** | Interfacial denaturation, cofactor oxidation, and lot-specific specific activity cannot be deduced from stoichiometry. | Fluorometric/spectrophotometric substrate turnover progression curve + heat-inactivated enzyme negative control. |
| **Viscous `80%` Glycerol Tip-Exterior Wicking** | 3D free-surface Navier-Stokes wetting films and orifice filament breakup deviate from piston displacement. | In-line pipette pressure-trace diagnostic + gravimetric microbalance or ratiometric dye dispense check. |
| **Low-Bond Capillary Meniscus Pinning ($\mathrm{Bo} < 5$)** | In 384/1536-well microplates, contact-angle hysteresis and corner creeping override flat-surface gravity slosh models. | Optical/capacitive liquid-level sensing (`cLLD`) + post-dispense centrifugation spin-down verification. |
| **Multiphase Emulsions & Liquid-Liquid Extraction** | Coalescence kinetics and interfacial rag layers cannot be deduced from single-phase volume conservation. | Optical phase-boundary imaging or conductivity sensing prior to Z-height aspiration. |
| **Synthetic Conversion Yield & Solid-State Polymorphs** | Heavy-atom balance proves equation stoichiometry, not reaction conversion or absence of precursor XRD ghost peaks. | Orthogonal characterization (`LC-MS` / `1H-NMR` / `Raman`) meeting precursor-overlap identifiability bounds. |

---

## 4. Using `EpistemicProtocolPartitioner` & CLI

```bash
# Run the 15-package Lean 4 reflection audit and partition the demo biological protocol
python -m autolab.lean_reflection_audit

# Emit full JSON or update results/autolab_15repo_lean_reflection_audit.json
python -m autolab.lean_reflection_audit --write-json results/autolab_15repo_lean_reflection_audit.json --json

# Partition a custom wet-lab SOP text or ProtocolDAG JSON file
python -m autolab.lean_reflection_audit --protocol "1. Resuspend HEK293 pellet in 200 uL lysis buffer at RT. 2. Transfer 10 uL 80% glycerol enzyme into 1536-well plate."
```

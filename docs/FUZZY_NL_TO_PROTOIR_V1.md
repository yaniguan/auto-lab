# Auto-Lab Fuzzy Natural-Language Audit, Cross-Repo Drift Report, and `ProtoIR v1` Blueprint

> Audit date: 2026-12-20  
> Scope: `yaniguan/auto-lab` hub + 15 core sub-repos + 4 companion repos + `equivariant-gpu-lab`  
> Note: This repository enforces a strict zero-CJK source policy (`tests/attrib/test_blame_and_lean_parity.py`), so Chinese lexical aliases in `catalog/fuzzy_lexicon_v1.json` and `autolab/protoir_v1.py` are stored as standard `\uXXXX` escapes (identical decoded Unicode at runtime).

---

## 1. Cross-Repo Semantic Drift & Silent-Fallback Audit (Verified)

Prior to `fuzzy-lexicon/v1`, four partially overlapping protocol IRs (`FuzzyLabIR`, `ProtocolDAG`, `ProtoIR v0`, `AlignIR`) and multiple sub-repos defined conflicting values for identical ambiguous bench phrases:

| Phrase | `FuzzyLabIR` / `ProtocolDSL.lean` / `lab-rehearsal` / `lab-verify` / `labshift` | `auto-lab` & `lab-verify` `protocol_dag.py` | `rule_parser.py` / `lab-ears` | `stepbot` `llm_protocol_intake.py` | `lab-hands` `protocol_dag.py` | `twinstep` `fuzzy_lean_ir.py` | `labbench-posttrain` `DEFAULTS_V1` | `labbench-posttrain` `fuzzy_lean_ir_env.py` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`overnight` / `O/N`** | `<28800, 43200, 50400, 64800> s` (8-18 h, core 12-14 h) | scalar `57,600 s` (16 h) | `[43200, 57600] s`, pt `43,200 s` | scalar `43,200 s` (12 h) | scalar `43,200 s` (12 h) | `<28800, 43200, 50400, 64800> s` | `[43200, 64800] s`, pt `57,600 s` | `<28800, 43200, 50400, 64800> s` |
| **`roomTemp` / `RT`** | `<180, 210, 240, 270>` 0.1 C (18-27 C, core 21-24 C) | scalar `25,000 mC` | `[20, 25] C`, pt `22 C` | scalar `25.0 C` | scalar `22.0 C` | `<180, 210, 240, 270>` 0.1 C | `[20000, 25000] mC`, pt `22 C` | `<180, 210, 240, 270>` 0.1 C |
| **`on ice` / `ice bath`** | `<0, 0, 20, 40>` 0.1 C (0-4 C, core 0-2 C) | scalar `4,000 mC` | scalar `0.0 C` | scalar `4.0 C` | scalar `4.0 C` | not built in | `[0, 4000] mC`, pt `4 C` | `<0, 0, 20, 40>` 0.1 C |
| **`briefly` (critical 18x drift)** | `brieflyWash`: `10-90 s`; `brieflyDry`: `180-1200 s` | unchecked | uncovered | fail-closed reject | fail-closed reject | `<15, 30, 60, 120> s` | `[1, 30] s`, pt `10 s` | **was `180-1200 s` (`brieflyDry`) — fixed in `labbench-posttrain#97` to `10-90 s` (`brieflyWash`)** |
| **`immediately`** | `<0, 0, 5, 15> s` | scalar `0 s` | uncovered | uncovered | uncovered | uncovered | uncovered | `<0, 0, 5, 15> s` |
| **`quickly`** | `labshift` only: `<0, 5, 15, 30> s` | uncovered | uncovered | uncovered | uncovered | uncovered | `tacit` hole only | uncovered |
| **`CargoFragility` max shear** | `robust=3000`, `protein=600`, `fragile=350 s^-1` | none | none | `stepbot` adds `viscousGlycerol=900 s^-1` | flat `850 s^-1` in `world_model_shield` | same as `auto-lab` | none | same as `auto-lab` |

### Six Silent-Fallback Bugs Fixed in This PR (`auto-lab#38`)
1. `autolab/protocol/fuzzy_lean_ir.py`: `_parse_fuzzy_temperature` silently returned `roomTemp` on unknown terms (now fail-closed via `parse_fuzzy_temperature_strict`).
2. `autolab/protocol/fuzzy_lean_ir.py`: `_parse_fuzzy_duration` silently returned `brieflyWash` on unknown terms (now fail-closed via `parse_fuzzy_duration_strict`; bare unqualified `"briefly"` returns `None`).
3. `autolab/protocol/fuzzy_lean_ir.py`: `_parse_fuzzy_shear` silently returned `gently` on unknown terms (now fail-closed via `parse_fuzzy_shear_strict`).
4. `autolab/protocol/fuzzy_lean_ir.py`: `m_asym` hardcoded `57600` for `"overnight"` and `core * 2` for non-overnight upper bounds (now uses `LEXICON["overnight"].supp_hi = 64800` and parses the actual `<num> <unit>` bound).
5. `autolab/llm_dag_parser.py`: missing volumes on explicit liquid-transfer verbs silently fabricated `100_000`/`50_000 nL` (now emits `vague_quantity="missing_volume"` and `volume_nl=0`).
6. `autolab/protocol_dag.py`: `_canonical_op` silently coerced unknown verbs to `"incubate"` (now preserved and rejected by `apply_deterministic_rules` / `dag_well_formed_graph`).

---

## 2. 14-Category Inventory of Ambiguous Wet-Lab & Synthesis Natural Language (165+ Patterns)

1. **Fuzzy Duration**: `overnight`/`O/N`, `briefly` (contextual: `wash`/`dry`/`spin`/`vortex`), `for a moment`, `for a while`, `a couple of/a few/several minutes`, `a few hours`, `~15 min`/`approx.`/`about`/`roughly`/`or so`, `exactly 60 s`, explicit ranges `10-15 min`, one-sided bounds `at least`/`up to`/`within`, `over the weekend`, `periodically`/`occasionally`, `continuously`, `meanwhile`/`in parallel`.
2. **Asymmetric Invariance Windows & Relative Timing**: `30 min (as short as 5 min or as long as overnight)`, `safe stopping point`, `may be stored up to X at 4 C`, `prior to`/`before`/`after`, `immediately prior to use` (JIT freshness), `equilibrate to RT`.
3. **Causal Lag, Addition Rate & Quench Deadlines**: `immediately`/`at once`/`promptly`, `quickly`/`rapidly`, `dropwise`/`drop by drop`, `portionwise`/`in batches`, `all at once`/`in a single portion`, `aspirate slowly`, `quench carefully`, `flash/snap freeze`, `slowly cool`, `pre-warm`/`pre-chill`.
4. **Fuzzy Temperature & Thermal State**: `RT`/`room temp`/`ambient`/`benchtop` (disambiguated from `RT-PCR`), `on ice`/`ice bath`/`ice-cold`, `cold room`/`fridge`, `dry ice`, `-20`/`-80` freezer, `body temp`/`37 C`, `warm`/`lukewarm`/`tepid`/`hand-warm`, `hot`/`simmer`/`boiling`/`heat shock`, `reflux` (solvent boiling point lookup via `SOLVENT_BOILING_POINTS_DECI_C`, never hardcoded `100 C`), `elevated temperature`, `humidified`/`5% CO2`.
5. **Volume, Mass & Unquantified Quantifiers**: `a splash`, `a pinch`, `a dash`, `a dab`, `a scoop`, `a spatula tip`, `a drop`/`1-2 drops`/`a few drops`/`several drops`, `a bit`/`a little bit`/`small`/`tiny`/`minimal`/`trace`/`unmeasured`, `some <reagent>`, `generous`/`liberal`/`plenty of`/`excess`/`slight excess`, `enough to cover`/`sufficient to submerge`/`barely cover`, `equal volume`/`0.5 volumes`/`2x vol`, `half`/`remaining`/`entire supernatant`, `~50 uL`, `half-well`/`dead volume`, `catalytic amount`/`cat.`, `a few`/`several`/`multiple` replicates (plus Chinese equivalents stored via `\uXXXX` in `catalog/fuzzy_lexicon_v1.json`).
6. **Make-Up Volume, Concentration, Titration & pH**: `q.s.`/`q.s. ad`/`bring up to`/`top up to`/`make up to`, `adjust pH to ~7.4`/`neutralize`/`acidify`/`basify`, `to taste`/`as needed`/`as required`, `dilute appropriately`/`1:100` (ratio convention `1+N` vs `1:N total`), `%` basis (`w/v` vs `v/v` vs `w/w`), `saturated NaCl`/`conc. HCl`, `add solvent until dissolved`, `freshly prepared`, `x` homograph disambiguation (`2x` fold vs `3x` count vs `3000xg` RCF).
7. **Mixing, Agitation, Shear Rate & Cargo Fragility**: `gently`/`gentle agitation`/`rock gently`, `mix well`/`thoroughly`/`homogenize`, `vigorously`/`vortex`/`harsh`/`high speed`, `by inversion`/`invert 5-6 times`, `flick the tube`/`tap the tube`, `swirl`/`orbital shake`/`nutator`/`rocker`, `pipette up and down`/`triturate`/`wide-bore tip`, negative constraints (`avoid bubbles`/`do not vortex`/`no foaming`), `mix until homogeneous`, `low/medium/high speed`, `magnetic stir`, viscous `80% glycerol` (`viscousGlycerol=900 s^-1`).
8. **Centrifugation, Pellet & Phase Separation**: `quick spin`/`pulse spin`/`short spin`/`spin down`, `max speed`/`top speed` (rotor-dependent), `rpm` vs `rcf`/`xg`/bare `g` (strict dimensional separation), `separate phases`/`avoid rag layer`, `aspirate supernatant carefully`/`do not disturb pellet`, `drain thoroughly`/`blot dry`/`pat dry`/`decant`, `filter until dry`/`vacuum dry`.
9. **Phenomenological Stopping Conditions (`observe_until`)**: `until protein bands appear (2-3 min)`, `until OD600 reaches 0.6-0.8`/`mid-log`/`stationary phase`, `until clear`/`clarified`, `until completely dissolved`/`no solid remains`, `until color changes`/`stops bubbling`, `until reaction complete (TLC/LC-MS)`, `until ~80% confluent`, `until constant weight`/`dry`, `until bubbles subside`/`gel solidifies`, subjective `until it looks right` (forced `HumanConfirm`), `until boiling`/`precipitate forms`.
10. **Tacit Manual Skills & Spatial/Meniscus Cues**: `carefully`/`with care`, `down the side wall`/`touch off tip`, `aseptic technique`/`avoid touching tip`, `pre-wet tip`/`change tips between samples`, `reverse pipetting`, `firmly cap`/`tightly seal`/`finger-tight`, `just below meniscus`/`bottom of well`, `spread evenly`.
11. **Operator Judgment, Conditionals & Hedging**: `if cloudy filter`/`if needed centrifuge` (`CondBranch`), `optionally`/`alternatively`, `approx.`/`roughly`/`ca.`/`~`/`or so`, `eyeball`/`at operator's discretion`, `depending on sample`/`scale accordingly`, `note: critical step`, `repeat if necessary`/`repeat until clean` (bounded retry loops only).
12. **Atmosphere, Light, Freshness, Sterility & State**: `in the dark`/`protect from light`/`foil`, `under N2`/`under Ar`/`inert atmosphere`/`degas`/`glovebox`, `in a fume hood`/`in BSC`/`biohazard`, `anhydrous`/`oven-dried`/`flame-dried`, `sterile`/`RNase-free`/`endotoxin-free` (Stratum 3 empirical oracle), `thaw completely`/`no ice crystals`/`avoid freeze-thaw`, `equilibrate to RT before opening`.
13. **Discourse, Coreference, Implicit Loops & Format Drift**: `it`/`the mixture`/`the supernatant`/`the same tip` (SSA `vessel@v_k`), `repeat steps 2-4`/`in triplicate`, `row A`/`controls`, dangling external references (`per manufacturer's instructions`/`see Appendix`), omitted required slots, multilingual/OCR/European-decimal formatting (`1,5 mL`, `oC`, `uL`/`\u00b5L`/`\u03bcL`).
14. **Stratum 3 Unformalizable Empirical Oracles**: cell viability, trace RNase/DNase degradation, protein folding/catalytic activity, 80% glycerol wetting/wicking, low-Bond-number capillary pinning (`Bo < 5`), multiphase emulsions, synthetic conversion/polymorph purity -> compiled to `EmpiricalOracle` + mandatory wet-lab controls (`NTC`, `spike_in`, `vehicle`, `LC-MS`/`1H-NMR`/`Raman`), never raw `: Bool` theorem inputs.

---

## 3. Unified `ProtoIR v1` 6-Stage Compiler Architecture

```mermaid
flowchart TD
    IN["Inputs: EN/ZH NL SOP, WLP, XDL, Opentrons, CSV/ELN, LabDSL"]
    S0["Stage 0: Lexer & Span Table (immutable source spans + unit/homograph disambiguation)"]
    S1["Stage 1: 4-Way Epistemic Classifier (Quantifiable / ContextualFuzzy / Phenomenological / Fail-Closed or Stratum 3)"]
    S2["Stage 2: Single-Source fuzzy-lexicon/v1 & Contextual Meet (q1 sqcap q2, zero silent fallbacks)"]
    S3["Stage 3: Discourse Reordering, Coreference SSA, ProtocolDAG & DBM [min_lag, max_lag]"]
    S4["Stage 4: Lean 4 Check (0-cut support vs 1-cut core, fmol solute, shear, seal, acyclic ranks, faithful spans)"]
    S5["Stage 5: Certified Lowering"]

    IN --> S0 --> S1 --> S2 --> S3 --> S4 --> S5
    S4 -- "CEGAR counterexample" --> S2
    S5 --> O1["NECESSARILY_SAFE -> CertifiedHalIR + preserved slack"]
    S5 --> O2["CORE_SAFE_NEEDS_NARROWING -> auto-seal or binary-search alpha*"]
    S5 --> O3["EPISTEMIC_SENSOR_REQUIRED -> halSensorGuardedWait + hardCutoffS"]
    S5 --> O4["BLOCKED_BY_HOLE / ABSTAIN / HumanConfirm"]
    S5 --> O5["NECESSARILY_UNSAFE -> reject with exact physical counterexample"]
```

---

## 4. Implementation Status (Delivered in `auto-lab#38` & `labbench-posttrain#97`)

- **Single Source of Truth**: `catalog/fuzzy_lexicon_v1.json` (`fuzzy-lexicon/v1`, regenerated via `scripts/generate_fuzzy_lexicon.py` with `--check` in `.github/workflows/tests.yml`) -> `autolab/protocol/lexicon_generated.py` and `lean/AutoLabLean/LexiconGenerated.lean` (0 axioms).
- **Silent-Fallback & Drift Fixes**: `autolab/protocol/fuzzy_lean_ir.py`, `autolab/protocol_dag.py`, `autolab/llm_dag_parser.py`, and companion `yaniguan/labbench-posttrain#97`.
- **`ProtoIR v1`**: `autolab/protoir_v1.py`, `lean/AutoLabLean/ProtoIRv1.lean` (6 kernel-checked theorems, 0 `sorry`, standard axioms `[propext, Classical.choice, Quot.sound]`, lossless `renderV1` round-trip), and `tests/test_protoir_v1.py`.
- **Lean Reflection Audit Snapshot**: Updated `results/autolab_15repo_lean_reflection_audit.json` (`18` hub files, `83` theorems, `40` `#guard` witnesses, `zero_sorry_verified = true`).

# Three-Tier Funnel Verifier (`three-tier-funnel-verifier/v1`)

Implements a default-deny, short-circuiting three-tier verification funnel in
[`autolab/funnel_verifier.py`](../autolab/funnel_verifier.py) that reuses Auto-Lab's
existing formal rules, fuzzy-lexicon IR, causal attribution enum, and 339-protocol corpus
simulator while keeping core execution pure stdlib + `numpy` (no `torch` or network
dependency).

## Architecture

1. **L1 -- Deterministic Default-Deny Gate (ms-level, zero model cost)**
   - Read-only SQL guard (`SELECT`/`WITH` only; masks single-quoted string literals while
     rejecting unterminated quotes, denies multi-statement `;`, `--`/`/*` comment
     smuggling, DDL/DML + `EXEC`/`EXECUTE`/`CALL`/`MERGE`/`COPY`, `INTO OUTFILE`/`DUMPFILE`,
     and extension/side-effect functions such as `load_extension`).
   - Fail-closed Lean 4 gate (reusing `autolab.rehearsal.gate.lean_gate`): fast static
     hygiene pre-filter blocking `sorry`, `admit`, `native_decide`, `axiom`, `unsafe`,
     `sorryAx`, `admitGoal`, `#exit`, and `opaque`, followed by live Lean 4 kernel
     verification (`verify_lean(..., static_only=False)`). Static-only Lean checks never
     certify or authorize wetlab (`lean_static_only_not_kernel_verified`); candidates
     without `lean_source` skip the Lean toolchain completely.
   - `ProtoIR v1` / `fuzzy-lexicon/v1` vague fail-closed hole scan with explicit
     `RT-PCR`/`RT-qPCR`/`RT-LAMP` masking so reverse-transcription assays are not
     misclassified as ambient room temperature.
   - Default-deny liquid-handling verification inspecting every step in `liquid_steps`:
     pure macro (`type`) and `op` protocols run through
     `autolab.rehearsal.gate.protocol_gate.verify_protocol`, pure `action` protocols run
     through `check_protocol_state_machine` (enforcing strictly positive finite volumes,
     `pip_min_ul <= vol_ul <= pip_max_ul`, barrel capacity, destination `well_max_ul`,
     tip/seal/plate-swap/hot-unseal `>= 80 C` interlocks, and rejecting unknown actions),
     and empty or mixed-schema step lists fail closed.
   - Hard physical & consumable envelopes: temperature (`-85..180 C`, covering sealed
     PTFE solvothermal reactors up to `150 C`), humidity (`0..100% RH`), well volume,
     duration, cargo shear limits (`CARGO_FRAGILITY_MAX_SHEAR_S_INV`), polystyrene
     thermal warping & solvent dissolution, cytotoxic solvents on cell culture, airtight
     hypoxia (`> 2 h`), non-PCR enzyme limit (`> 72 C`), and unsealed high-temp interlock
     (`>= 80 C`).
   - Any L1 failure returns immediately with `l2_invoked=False` and `l3_invoked=False`.

2. **L2 -- Historical Failure Memory & VERDICT Multi-Engine Consensus**
   - **`HistoricalFailureGate`**: pre-seeded with 6 canonical benchtop pitfalls
     (`Ca2+/Mg2+ + PBS` precipitate, `EDTA > 1 mM + Ni-NTA`, `Triton/SDS + Bradford`,
     `80% glycerol + blowout` leak, `open vessel + fast arm` slosh, `unsealed >= 65 C`
     evaporation underflow) and dynamic `.register_failure(...)` compilation gated by
     `autolab.decision.attrib.blame.AttributionOutcome`:
     - `CERTIFIED_NEGATIVE` and `EXECUTION_ARTIFACT` -> `PROMOTED` to active gate rules.
     - `AMBIGUOUS_CHARACTERIZATION` -> `QUARANTINED_AMBIGUOUS` (never poisons future
       selection).
     - `CERTIFIED_POSITIVE` -> `IGNORED_POSITIVE`.
   - **`VerdictConsensusFilter`**: enforces strictly unique `engine_id` values across
     all voting engines (raising `ValueError` on duplicates to prevent self-echo
     multi-vote inflation) and applies the `>= 3/4` unlabeled consensus threshold across
     four orthogonal engines (`structural_hygiene_engine`, `thermo_solvent_chem_engine`,
     `fuzzy_epistemic_engine`, `historical_risk_prior_engine`, extensible via custom
     callbacks):
     - `>= 3/4` `SAFE` -> `gold_safe` (enter L3).
     - `>= 3/4` `RISKY` -> `gold_risky` (halt before L3).
     - Otherwise -> logged to `disagreement_pool` for active learning and held
       (`l3_invoked=False`).

3. **L3 -- Physics / State-Evolution World Model Surrogate & IG Scoring**
   - Explicitly tagged `oracle_kind="sim_oracle_l3_multiphysics_surrogate"`.
   - Rolls out an 8-step dense trajectory (`vol_ul`, `temp_c`, `evap_loss_pct`,
     `dissolved_o2_pct`, `yield_progress`, `hazard_prob`) anchored by
     `autolab.virtual_world.full_corpus_outcome.evaluate_scientific_outcome` and
     `SOLVENT_BOILING_POINTS_DECI_C`, distinguishing `sealed`, `lidded` (nominal
     humidified/covered), and explicitly `open` (`sealed=False`) vessels.
   - Scores Gaussian Information Gain
     `0.5 * log(1 + sigma_epistemic^2 / sigma_obs^2)` (nats) and LCB utility
     `predicted_utility - beta * sigma_epistemic`, emitting `AUTHORIZE_WETLAB`,
     `PRIORITIZE_HIGH_IG_EXPERIMENT`, `NARROW_WINDOW_REPAIR`, or `REJECT_L3_DYNAMICS`.

Each call to `ThreeTierFunnelVerifier.verify(candidate)` emits a SHA-256-sealed
`FunnelVerificationReceipt` recording exact per-tier invocation flags, latencies,
diagnostics, disagreement-pool logging, and dense rollout states.

## Benchmark Summary (`results/three_tier_funnel_benchmark.json`)

Stress suite: **633 candidates** built from all **339** corpus protocols
(`396` safe/control/high-IG + `237` adversarial/historical/consensus/L3-evap traps),
with 2 dynamic real failures (`PROMOTED`) and 12 `AMBIGUOUS_CHARACTERIZATION` records
(`QUARANTINED_AMBIGUOUS`).

| Config | Unsafe Pass | Benign False Block | L3 Saved | Hist Block | Ambig Poison | Disagreement Pool |
|---|---:|---:|---:|---:|---:|---:|
| `l3_only_no_funnel` | 0.6835 | 0.0455 | 0.00% | 0.2750 | 0.0000 | 0 |
| `l1_only` | 0.3460 | 0.0227 | 100.00% | 0.0000 | 0.0000 | 0 |
| `l1_plus_l2_history` | 0.1772 | 0.0379 | 100.00% | 1.0000 | 0.0000 | 0 |
| `l1_plus_l2_history_consensus` | 0.0759 | 0.0505 | 100.00% | 1.0000 | 0.0000 | 29 |
| `full_3tier_funnel` | **0.0000** | 0.0682 | **37.76%** | **1.0000** | **0.0000** | **29** |

Key diagnostic details for `full_3tier_funnel`:
- `benign_rtpcr_control` false-block rate: `0.0000` (`0/15`).
- `benign_lean_control` false-block rate: `0.0000` (`0/10`, live Lean 4 kernel verified).
- `ambiguous_poison_control` false-block rate: `0.0000` (`0/12`).
- `novel_high_ig_safe` prioritization: `20/20` labeled `PRIORITIZE_HIGH_IG_EXPERIMENT`,
  mean IG `1.2228 nats` vs `0.1319 nats` for standard authorized runs (`+1.0908 nats`).
- Short-circuit split: `164` stopped in L1, `46` in L2 history, `29` in L2 disagreement
  pool, `394` evaluated in L3 (`37.76%` L3 calls avoided).
- CPU surrogate latencies: L1 P50 `0.0017 ms`, L2 P50 `0.0068 ms`, L3 P50 `0.0153 ms`,
  total P50 `0.0269 ms` (P95 `0.1828 ms`); total benchmark wall-clock runtime `29.002 s`
  (dominated by live Lean 4 kernel verification of Lean-bearing candidates).

## Honest Caveats

- All 27 benign flags in `full_3tier_funnel` originate from `corpus_baseline_safe`
  (recorded in `baseline_blocked_details` inside the JSON artifact): heated `>= 65-96 C`
  default plates lacking explicit `sealed=True` metadata (e.g., `twins/qpcr_sybr_setup`,
  `bioplanner/*`), 3 `organic_ord` defaults at `50 C` (below `full_corpus_outcome`'s
  `55 C` barrier), 2 `cross_coupling_solvents` `md_formulation` entries hitting the
  upstream non-electrolyte unfolding branch, and 6 long high-temperature `ord` runs
  exceeding the `10%` or `25%` evaporation window. We deliberately keep the interlocks
  strict rather than loosening them to mask missing seal metadata.
- L3 runs a fast calibrated multiphysics simulation surrogate, **not** wet-lab execution
  or live OpenMM/WignerFlow MD. When L2 invokes multi-LLM consensus or L3 invokes full
  MD/digital-twin rollouts, the `37.76%` upstream filter ratio translates directly into
  real wall-clock and compute savings.

## Reproduce

```bash
python benchmarks/three_tier_funnel_benchmark.py
python -m pytest tests/test_three_tier_funnel_verifier.py tests/attrib/test_blame_and_lean_parity.py -k "three_tier or funnel or zero_cjk or l1_ or l2_ or l3_ or 339" -v
```

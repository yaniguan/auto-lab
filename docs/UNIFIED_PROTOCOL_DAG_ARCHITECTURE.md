# Unified Protocol Step DAG Architecture (`autolab-protocol-dag/v1`)

## Motivation

Real wet-lab and chemical synthesis protocols are inherently **partially ordered directed acyclic graphs (DAGs)** rather than flat sequential scripts:

- Independent reagent mastermixes, substrate dilutions, and vessel pre-conditioning branches execute **concurrently** across multi-channel pipettes, dual arms, or parallel modular reactors before joining at a downstream combine, seal, or thermocycler step.
- Human bench notes frequently state causal dependencies **out of chronological order** (*"Add 20 uL enzyme to A1 after chilling A1 on ice for 5 min and adding 80 uL buffer to A1"*), use colloquial shorthand (`"RT"`, `"on ice"`, `"overnight"`, `"O/N"`, `"50 uL"`, `"0.05 mL"`), or contain **ambiguous unquantified traps** (*"add a splash of acid"*) where an autonomous compiler must deterministically abstain rather than hallucinate a numeric volume.
- Reactive intermediates impose coupled **difference-bound temporal constraints** (`[min_lag_s, max_lag_s]`, such as exothermic quench deadlines) that naive greedy scheduling violates if a fast precursor branch starts before a slow quench-preparation branch is ready.

`autolab/protocol_dag.py` and `autolab/llm_dag_parser.py` provide the zero-dependency canonical `autolab-protocol-dag/v1` reference compiler, deterministic rule engine, and formal certificate verifier across the 7-layer Auto-Lab stack, bit-for-bit wire-compatible with `LabVerifyLean.verifyProtocolDAG` (`lab-verify/lean/LabVerifyLean.lean`).

---

## Multi-Format Compilation Pipeline

```mermaid
flowchart TD
  F1["1. Opentrons JSON (v6-v8) & Step Dicts"] --> COMP["Unified ProtocolDAG Compiler (autolab/protocol_dag.py)"]
  F2["2. AutoLabLean REHEARSAL TSV & Micro-Steps"] --> COMP
  F3["3. XDL XML Synthesis Procedures"] --> COMP
  F4["4. ELN / ORD Reaction Step Records"] --> COMP
  F5["5. Non-Standard Prose / Markdown / CSV"] --> LLM["LLMProtocolDAGParser + HybridDiscourseDAGBackend"]
  LLM --> COMP
  COMP --> RULES["Deterministic 6-Rule Engine (Units, Vague-Trap Abstain, Retroactive Order, Tip, Seal/Thaw, Stroke Split)"]
  RULES --> SSA["SSA / Bernstein RAW-WAR-WAW Builder + Hasse Reduction + Bellman-Ford Schedule"]
  SSA --> GATE["7-Invariant Formal Verifier Gate (verify_protocol_dag <-> LabVerifyLean)"]
  GATE -->|"Counterexample"| LLM
  GATE -->|"Verified Certificate"| OUT["JSON / Mermaid / Graphviz DOT / Lean Batch TSV"]
```

---

## Supported Input Formats

| Format ID | Adapter | Key Semantics Lowered into `ProtocolDAG` |
|---|---|---|
| `opentrons` | `compile_opentrons_to_dag` | Lowers `loadLabware`, `aspirate`/`dispense` pairs, `mix`, `waitForDuration`, `thermocycler/*`, and `heaterShaker/*` into parallel labware/slot branches with shared stock reservoirs. |
| `rehearsal` | `compile_rehearsal_to_dag` | Converts `REHEARSAL` 7-column TSV lines (`0.1 uL` fixed-point -> exact `100 nL` integer scale), preserves `frozen`/`sealed` deck states and `failed_hashes` quarantine, and exposes parallel clean-tip transfer segments. |
| `xdl` | `compile_xdl_to_dag` | XXE-safe stdlib XML lowering of `<Hardware>`, `<Reagents>`, `<Prep>`, `<Reaction>`, `<Workup>`, `<Add>`, `<Transfer>`, `<HeatChill>`, `<Stir>`, `<WashSolid>`, and bounded `<Repeat>` blocks. |
| `eln` | `compile_eln_to_dag` | Lowers `ADD`, `QUENCH`, `STIR`, `HEAT_CHILL`, `WASH`, `CENTRIFUGE`, and `SAMPLE` records with nested `amount`/`conditions` and `quench_deadline` (`max_lag_s`) edges. |
| `prose` | `LLMProtocolDAGParser` | Pluggable stdlib-HTTPS OpenAI/Gemini/Anthropic JSON backends + offline `HybridDiscourseDAGBackend` with CEGAR verifier-guided self-repair (`max_repairs=3`). |

The HTTP LLM backends have no default model: pass `model=...` or set the `LLM_MODEL` environment variable.

---

## Formal Verification Gate (`verify_protocol_dag` <-> Lean 4.36.0)

Every compiled or imported `ProtocolDAG` must satisfy all 7 default-deny invariants before hardware or simulator dispatch:

1. **`dag_well_formed_graph`**: Non-empty node set, unique `step_id` identifiers, valid 16-op `STEP_OP_CODES`, and zero dangling edge endpoints.
2. **`dag_deterministic_rule_violation`**: All units canonicalized (`nL`, `s`, `mC`), pipette stroke bounds satisfied, and `NoVagueQuantityRule` verified (`no_unresolved_vague = True`).
3. **`dag_topological_cycle_or_rank_fault`**: Strict integer witness $\forall (u \to v) \in E,\; \text{rank}(u) < \text{rank}(v)$, certifying global acyclicity ($\neg \text{DagPath}(E, u, u)$).
4. **`dag_unscheduled_hazard_race`**: Bernstein `RAW`, `WAR`, and `WAW` completeness across all mutable wells and actuators (permitting concurrent unordered draws only on declared `is_shared_source` reagent reservoirs with $\Delta \le 0$).
5. **`dag_hygiene_interlock_fault`**: Mounted tip and open cap required before liquid handling; sealed/closed vessel required before `vortex`, `centrifuge`, or `thermocycle`; thawed state required before aspiration.
6. **`dag_volume_bounds_or_shared_source_fault`**: Exact integer-nanoliter well bounds $0 \le V \le C$ initially, finally, and at every step under worst-case concurrent parallel reservoir draws and destination fills.
7. **`dag_temporal_schedule_fault`**: Monotone max-plus Bellman-Ford witness `start_times_s` satisfying $\text{start}(u) + \text{dur}(u) + \text{min\_lag}(e) \le \text{start}(v)$ and optional quench deadlines $\text{start}(v) \le \text{start}(u) + \text{dur}(u) + \text{max\_lag}(e)$.

---

## CLI Usage

```bash
python -m autolab.protocol_dag demo --json
python -m autolab.protocol_dag compile bench_notes.md --export json -o compiled_dag.json
python -m autolab.protocol_dag verify compiled_dag.json --json
python -m autolab.protocol_dag compile compiled_dag.json --export mermaid
```

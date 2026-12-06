# Agentic Co-Scientist `Try-Again@5`, Fast Prefix-Rollback Decode & `>100x` Formal Discovery

This document specifies the architecture, mathematical invariants, and reproducible empirical benchmarks implemented across:

- `autolab/tiered_1m_serving.py` (`python -m autolab.tiered_1m_serving`)
- `autolab/try_again_harness.py` (`python -m autolab.try_again_harness`) — its HTTP LLM backends have no default model: pass `model=...` or set the `LLM_MODEL` environment variable.
- `autolab/formal_discovery_engine.py` (`python -m autolab.formal_discovery_engine`)
- `benchmarks/autonomous_discovery_study.py` -> `results/autonomous_discovery_results.json`

---

## 1. 3-Tier Single-GPU `1M`-Context Serving Router (`autolab/tiered_1m_serving.py`)

Autonomous wet-lab and materials discovery campaigns accumulate hundreds of thousands of tokens of robot execution runlogs, characterization traces, and negative-result certificates. Dense 48-layer `BF16` attention requires **`192.0 GiB`** of KV memory at `1,048,576` (`1M`) tokens — forcing multi-node GPU clusters out of reach of lab-side edge workstations.

`Tiered1MServingRouter` models and executes a **single-GPU 3-tier serving cascade** co-designed around **Qwen4-35B-A3B** and **MiniMax-M4**:

| Tier | Engine | Active Compute | Latency / Cache Budget | Trigger Condition |
| :--- | :--- | :--- | :--- | :--- |
| **`Tier 0`** | `L0_REFLEX_W4A8` deterministic & hardware safety reflex | `0` LLM GPU tokens | `< 1.0 ms` (`0.38 ms`) | E-stop, watchdog, lid/latch hardware safety interlocks |
| **`Tier 1`** | `Qwen4-35B-A3B` (`3:1` Gated-DeltaNet + `QSA` + `PLE` `mmap` + `MTP` draft) | `3.8B` active MoE | **`8.100 GiB`** cache at `1,048,576` tokens (`23.70x` smaller than dense `BF16`) | Default fast non-thinking synthesis & step decode |
| **`Tier 2`** | `Try-Again` Thinking / `MiniMax-M4` (`MSA2` + `MFlashKV` lookahead prefetch) | `7.6B`–`16B` active thinking | Reuses Tier 1 prefix KV & DeltaNet state (`0` prompt re-prefill) | **Strictly** on formal-verifier counterexample or calibrated epistemic OOD uncertainty |

### Key Hybrid Primitives
- **`GatedDeltaNetCell` ($O(1)$ Sequence Memory)**: Updates recurrent matrix state $S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$ across `36` of `48` layers (`0.035 GiB` fixed state whether context is `4K` or `1,048,576` tokens), supporting $O(1)$ `snapshot()` and `rollback()`.
- **`QSALandmarkCache` + `MFlashKV` Prefetcher**: Compresses the remaining `12` sparse landmark attention layers into `8.065 GiB` (`INT4` KV + `FP16` group scales + block-64 landmark centroids), staging predicted hot blocks (`~2.13 GiB` active working set) into VRAM ahead of attention.
- **Anti-Reward-Hacking Compute Utility (`compute_tiered_utility`)**: Enforces a hard multiplicative formal verification gate ($U = 0.0$ whenever `formal_verified == False`), preventing degenerate short-output reward hacking on Tier 0/1.

---

## 2. Co-Scientist `Try-Again@5` Harness & Fast Decode-Time Prefix Rollback (`autolab/try_again_harness.py`)

Standard multi-turn LLM retry (`FullRedecodeTryAgain@5`) suffers from three severe bottlenecks:
1. **Wasted Tail Generation**: When step $j$ violates a formal invariant (e.g., pipette stroke overflow or redox imbalance at step 2 of 10), standard decoding still generates steps $j+1 \dots N-1$.
2. **Repeated Prompt & History Re-Prefill**: Appending full failed candidates re-prefills thousands of context tokens every retry.
3. **Repeated Error Cycles**: Without state-indexed action masking, retries frequently oscillate between two invalid parameterizations.

`StreamingCheckpointRollbackDecoder` eliminates all three bottlenecks:
1. **Incremental Step-Boundary Verification**: Checks $\mathcal{V}(\text{twin}_{j-1}, s_j)$ immediately as step $j$ finishes decoding, **aborting mid-generation at step $j$**.
2. **$O(1)$ Prefix Rollback (`PrefixStateSnapshot`)**: Rewinds `(kv_prefix_len, deltanet_snapshot, twin_deck_state)` directly to step $j-1$ (`0` prompt re-prefill, `0` re-decoding of valid prefix steps $0 \dots j-1$).
3. **`TabuCounterexampleMask` + `MTP` Speculative Drafting**: Permanently bans refuted `(checkpoint_key, step_signature)` pairs across tries `1..5` and injects a minimal `delta_error_prompt` (`~20` tokens).

### Multi-Seed Benchmark (`5` Seeds $\times$ `56` Tasks = `280` Episodes Across All 7 Arenas)

| Regime | Verified Solve Rate | Relative Lift vs `Pass@1` | Decode Steps vs Full-Redecode | Repaired-Subset Decode Reduction | Single-GPU Latency Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Pass@1` (`K=1`) | `50.00%` | — | — | — | — |
| `NaiveResampling@5` (no formal diagnostics) | `66.43%` | `+32.86%` | `1.19x` | — | — |
| `FullRedecode Try-Again@5` | `91.43%` | `+82.86%` | `1.00x` | `1.00x` | `1.00x` |
| **`CoScientist Prefix-Rollback Try-Again@5`** | **`94.28%`** | **`+88.56%`** | **`5.45x` fewer** | **`7.59x` fewer** | **`6.71x` faster** |

---

## 3. Unified 7-Arena Formal Discovery Catalog & `>100x` Discovery Suite (`autolab/formal_discovery_engine.py`)

### All 7 Formalizable Scientific Discovery Arenas Across Auto-Lab

1. **`valence_charge_redox_molecular_design` (`L6`, `lab-decide`)**: Even degree-sum parity ($\sum d_i = 2|E|$), formal valence bounds, integer electroneutrality ($\sum n_k z_k = 0$), and HOMO–LUMO electrochemical window brackets.
2. **`retrosynthetic_theorem_proving` (`L5`, `buy-or-make`)**: Exact atom-vector conservation ($\mathbf{a}(r_1)+\mathbf{a}(r_2)=\mathbf{a}(p)+\mathbf{a}(\text{lg})$), chemoselective reactivity-rank bitmasks, admissible synthesis-depth lower bounds, and `Boc`/`TBS` protection repair.
3. **`wegscheider_hess_thermo_cycles` (`L4`, `lab-rehearsal`)**: Exact Wegscheider–Hess zero-curl loop closure ($\oint \Delta G = 0$), Gibbs phase rule ($F = C - P + 2 \ge 0$), and Eyring–Arrhenius barrier ceilings.
4. **`elemental_hull_crystal_phase_indexing` (`L4`, `lab-attrib`)**: 64-bit precursor elemental bitmask hulls (`phaseMask & ~precursorMask == 0`), execution-fault blame gates, and cubic Bravais forbidden sum rules ($s = h^2+k^2+l^2 \notin \{7, 15, 23, 28\}$).
5. **`si_dimensional_buckingham_pi_laws` (`L6`, `lab-ask-why`)**: Free abelian $\mathbb{Z}^7$ SI dimensional algebra (`[M, L, T, I, Theta, N, J]`), exact integer matrix nullspace $\ker(\mathbf{D})$, dimensionless transcendental gates, and asymptotic boundary conditions.
6. **`symplectic_cg_md_transport` (`L6`, `WignerFlow`)**: Center-of-mass momentum conservation, Pauli core exclusion, Jacobian invertibility, and sub-canonical thermostat fixed-point exact kinetic rescaling.
7. **`mazurkiewicz_confluent_protocol_dag` (`L4–L1`, `lab-verify` / `stepbot` / `auto-lab`)**: Topological rank acyclicity ($\tau(u) < \tau(v)$), Bernstein `RAW`/`WAR`/`WAW` confluence, integer-nanoliter conservation, and Bellman-Ford quench deadlines.

### Constructive Formal-Quotient Discovery vs Unguided Search (`3` Seeds)

| Discovery Domain | Search Space | Certified Global Optima | False Negatives | Oracle-Eval Speedup | Real Wall-Clock Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Molecular & Electrolyte Formulation** | `30,240` | `116 / 116` (`100%`) | `0` | **`168.00x`** | **`157.34x`** |
| **Retrosynthetic Theorem Proving** | `18,000` | `46 / 46` (`100%`) | `0` | **`391.30x`** | **`217.51x`** |
| **Wegscheider–Hess Thermodynamic Cycles** | `17,280` | `64 / 64` (`100%`) | `0` | **`540.00x`** | **`507.65x`** |
| **$\mathbb{Z}^7$ Buckingham-$\Pi$ Physical Laws** | `15,552` | `1 / 1` (`100%`, OOD $R^2 > 0.9999$) | `0` | **`180.84x`** | **`177.96x`** |
| **Geometric Mean Across All 4 Domains** | — | **`100.0%` recall** | **`0`** | **`282.85x`** | **`235.60x`** |

---

## 4. Reproducing All Results

```bash
python -m autolab.tiered_1m_serving --simulate-workload
python -m autolab.try_again_harness --demo-episodes 20
python -m autolab.formal_discovery_engine --catalog
python -m autolab.formal_discovery_engine --seed 101
python benchmarks/autonomous_discovery_study.py
python -m pytest tests/test_try_again_and_discovery.py
```

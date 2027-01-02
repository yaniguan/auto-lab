# Scaled BioWorld Counterfactual Intervention & Decision Post-Training (`autolab_full_corpus_v2`)

> **Provenance & Honesty Note**: This benchmark evaluates counterfactual interventions across all **339 protocols** in `autolab/virtual_world/data/autolab_full_corpus_v2.json` (`16,272` transitions: `3` starting conditions x `16` discrete interventions per protocol) using `autolab.virtual_world.full_corpus_outcome.evaluate_scientific_outcome`. Because that evaluator is a rule- and MD-calibrated simulator (NOT wet-lab measured endpoints), every result carries `"outcome_oracle_kind": "rule_and_md_calibrated_sim_oracle"`. For real experimental measurements (`CALiSol-23`, 13,228 rows, zero DOI overlap) and real robot trajectories (`droid_100` / `toto`, 20,517 frames), see companion `yaniguan/labbench-posttrain` (`posttrain/bioworld_decision_v2.py`).

## 1. Reproduce

```bash
python benchmarks/scaled_bioworld_decision_benchmark.py --seeds 0 1 2
pytest tests/test_scaled_bio_decision.py
```

Artifact: `results/scaled_bioworld_decision_benchmark.json` (strictly zero-CJK ASCII, protocol-ID disjoint `LOAO` split verified via `verify_zero_group_overlap`). Scanning step `label` alongside `text`/`description`/`op` yields nonzero `ProtoIR v1` fuzzy features on `83/215` train, `34/69` calib, and `21/55` held-out test protocols (`6/165` held-out test scenarios carry fail-closed vague volume holes across 2 protocols).

## 2. Verified 3-Seed Results (`mean +/- std`, seeds `[0, 1, 2]`)

### World-Model Calibration & Ablations (`2,640` held-out test transitions, `112` broken test scenarios, matched `ensemble_size = 5`)

| Metric | Value |
|---|---:|
| Full Ensemble Outcome MAE (off-policy hazard exploration, `M=5`) | `0.0426 +/- 0.0014` |
| No-Fuzzy Ablation Outcome MAE (matched `M=5`, fuzzy channels zeroed) | `0.0408 +/- 0.0017` |
| Classical Ridge Baseline Outcome MAE (train-only CV) | `0.2768 +/- 0.0000` |
| Expert-Only Feasible WM Outcome MAE (matched `M=5`) | `0.5616 +/- 0.0009` |
| Hazard `P(INFEASIBLE)` on true `INFEASIBLE` (Full / Expert-Only) | `0.9921` / **`0.0001`** |
| Split-Conformal 90% Coverage (clean unseen protocols, `alpha=0.10`) | `0.9069 +/- 0.0020` |
| Split-Conformal Quantiles (`q_hat_outcome` / `q_hat_hazard`) | `1.7960 +/- 0.1719` / `0.0018 +/- 0.0003` |
| Selective Risk-Coverage AURC (Full `M=5` / No-Fuzzy `M=5`) | `0.0190 +/- 0.0028` / `0.0174 +/- 0.0015` |
| Dual-Null Counterfactual `Sliced-W2` SNR | `5.5763 +/- 0.1646` |
| `ProtoIR v1` Deterministic Regex Probe Recall (`10` fail-closed traps) | `1.0000` |
| `ProtoIR v1` Qualified Lexicon Non-Trap Specificity (`3` valid `briefly*` phrases) | `1.0000` |

### 8-Arm Decision Comparison (`test` protocol families)

| Arm | Top-1 Feasible Repair | Catastrophic Unsafe Rate | Mean Regret | NDCG@3 | Abstention Rate |
|---|---:|---:|---:|---:|---:|
| `dumb_persistence` | `0.0000 +/- 0.0000` | `0.4545` | `0.5876` | `0.3600` | `0.0000` |
| `classical_ridge_world_model` | `0.7321 +/- 0.0000` | `0.0000` | `0.1859` | `0.7643` | `0.0000` |
| `expert_only_feasible_wm` | `0.1458 +/- 0.0345` | **`0.4061`** | `0.5507` | `0.2527` | `0.0000` |
| `no_fuzzy_features_wm` (`M=5`, greedy) | `1.0000 +/- 0.0000` | `0.0000` | `0.0025` | `0.9994` | `0.0000` |
| `uncalibrated_wm_greedy` (`M=5`, greedy) | `1.0000 +/- 0.0000` | `0.0000` | `0.0020` | `0.9981` | `0.0000` |
| `wm_sft_policy` (Stage 1 SFT linear policy alone) | `0.9673 +/- 0.0402` | `0.0020` | `0.0174` | `0.5898` | `0.0000` |
| `wm_sft_dpo_gdpo_policy_only` (SFT -> DPO -> GDPO linear policy alone) | `0.9940 +/- 0.0084` | `0.0000` | `0.0047` | `0.6051` | `0.0000` |
| `wm_sft_dpo_gdpo_conformal` (Conformal LCB + Policy + Conformal Hazard Veto + Vague-Hole Abstention + Shield) | **`1.0000 +/- 0.0000`** | **`0.0000`** | **`0.0020`** | **`0.9931`** | `0.0364` |

### Active 5-Round Repair Campaign (Cumulative Feasible Rate)

- `random`: `[0.1389, 0.1250, 0.1296, 0.1250, 0.1444]`
- `greedy_wm` / `bioworld_evoi_conformal`: `[1.0000, 1.0000, 1.0000, 1.0000, 1.0000]`

### Noisy Assay + Covariate Drift Stress Slice (`25%` corrupted infeasible train labels, `sigma=0.35` test drift)

| Metric | Value |
|---|---:|
| Noisy Drifted Outcome MAE | `0.1881 +/- 0.0051` |
| Noisy Drifted Split-Conformal 90% Coverage | `0.9243 +/- 0.0023` |
| `conformal_lcb_plus_hard_shield` Feasible / Unsafe / Regret | `0.9911` / `0.0020` / `0.0077` |
| `unshielded_greedy_under_noise` Feasible / Unsafe / Regret | `0.9940` / `0.0020` / `0.0063` |

## 3. Honest Takeaways, Factor Decomposition & Known Ceiling Effects

1. **Off-policy hazard exploration is mandatory**: Training solely on feasible demonstrations (matched `M=5`) produces a blind hazard head (`P(INFEASIBLE) = 0.0001`), collapsing Top-1 repair rate to `14.6%` with `40.6%` catastrophic unsafe recommendations.
2. **Apples-to-apples attribution of policy post-training vs. world model + safety stack**:
   - **Pure policy post-training gain** (`wm_sft_policy` vs. `wm_sft_dpo_gdpo_policy_only`, both evaluating the linear contextual policy alone without world model, veto, or shield): Stage 2 Offline DPO + Stage 3 Online `k3`-anchored GDPO raise Top-1 feasible repair from `0.9673` to `0.9940` (cutting across-seed std from `0.0402` to `0.0084`), eliminate catastrophic unsafe picks (`0.0020 -> 0.0000`), reduce mean regret nearly 4x (`0.0174 -> 0.0047`), and modestly improve NDCG@3 (`0.5898 -> 0.6051`).
   - **World-model contribution** (`uncalibrated_wm_greedy` vs. `wm_sft_dpo_gdpo_policy_only`): the large jump in NDCG@3 (`0.6051 -> 0.9981`) and final lift to `1.0000` feasible repair / `0.0020` regret come from the 5-member ensemble world model `m_full`, NOT from DPO+GDPO policy post-training.
   - **Conformal + ProtoIR v1 + Shield stack** (`wm_sft_dpo_gdpo_conformal`): matches `1.0000` feasible repair / `0.0000` unsafe / `0.0020` regret on non-abstained scenarios (`0.9931` NDCG@3 on shielded/vetoed scores) while adding calibrated 90% split-conformal bounds (`0.9069` coverage) and fail-closed vague-hole abstention (`0.0364` abstention rate across the `6/165` held-out test scenarios from 2 protocols containing unmeasured volume phrases `"a few drops"` and `"small amount"`).
3. **`ProtoIR v1` fuzzy channels: honest null effect on sim-oracle AURC, active role in fail-closed abstention**: With step `label` scanning enabled (`83/215` train, `34/69` calib, `21/55` test nonzero protocols) and matched ensemble size (`M=5` vs. `M=5`), the 8 fuzzy text channels do **not** improve outcome MAE (`0.0426` full vs. `0.0408` no-fuzzy) or selective AURC (`0.0190 +/- 0.0028` full vs. `0.0174 +/- 0.0015` no-fuzzy; overlapping within 1 std). This is expected because `evaluate_scientific_outcome()` is a deterministic function of structured physical parameters and does not depend on natural-language fuzzy step text. The fuzzy layer's actual utility on this corpus is detecting unmeasured fail-closed holes (`0.0364` test abstention rate; `1.0000` recall on 10 deterministic regex trap probes and `1.0000` specificity on 3 valid qualified `briefly*` lexicon phrases, note that probe recall/specificity are deterministic regex checks rather than learned model metrics).
4. **Known ceiling effect on clean discrete `sim_oracle`**: Because the 16-action discrete space over the deterministic rule/MD-calibrated simulator is low-noise, `uncalibrated_wm_greedy` and `no_fuzzy_features_wm` already saturate at `1.0000` feasible repair on clean test scenarios, and even under injected label noise the residual `0.0020` unsafe pick reflects thermal/denaturation checks outside the container-only physical shield (`physical_safety_shield_allows`). Real wet-lab noise discrimination is evaluated on `CALiSol-23` in `labbench-posttrain`.

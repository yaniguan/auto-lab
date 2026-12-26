# Scaled BioWorld Counterfactual Intervention & Decision Post-Training (`autolab_full_corpus_v2`)

> **Provenance & Honesty Note**: This benchmark evaluates counterfactual interventions across all **339 protocols** in `autolab/virtual_world/data/autolab_full_corpus_v2.json` (`16,272` transitions: `3` starting conditions x `16` discrete interventions per protocol) using `autolab.virtual_world.full_corpus_outcome.evaluate_scientific_outcome`. Because that evaluator is a rule- and MD-calibrated simulator (NOT wet-lab measured endpoints), every result carries `"outcome_oracle_kind": "rule_and_md_calibrated_sim_oracle"`. For real experimental measurements (`CALiSol-23`, 13,228 rows, zero DOI overlap) and real robot trajectories (`droid_100` / `toto`, 20,517 frames), see companion `yaniguan/labbench-posttrain` (`posttrain/bioworld_decision_v2.py`).

## 1. Reproduce

```bash
python benchmarks/scaled_bioworld_decision_benchmark.py --seeds 0 1 2
pytest tests/test_scaled_bio_decision.py
```

Artifact: `results/scaled_bioworld_decision_benchmark.json` (strictly zero-CJK ASCII, protocol-ID disjoint `LOAO` split verified via `verify_zero_group_overlap`).

## 2. Verified 3-Seed Results (`mean +/- std`, seeds `[0, 1, 2]`)

### World-Model Calibration & Ablations (`2,640` held-out test transitions, `112` broken test scenarios)

| Metric | Value |
|---|---:|
| Full Ensemble Outcome MAE (off-policy hazard exploration) | `0.0395 +/- 0.0013` |
| Classical Ridge Baseline Outcome MAE (train-only CV) | `0.2730 +/- 0.0000` |
| Expert-Only Feasible WM Outcome MAE | `0.5622 +/- 0.0004` |
| Hazard `P(INFEASIBLE)` on true `INFEASIBLE` (Full / Expert-Only) | `0.9937` / **`0.0001`** |
| Split-Conformal 90% Coverage (clean unseen protocols) | `0.9039 +/- 0.0018` |
| Selective Risk-Coverage AURC (Full / No-Fuzzy Ablation) | **`0.0167`** / `0.0199` |
| Dual-Null Counterfactual `Sliced-W2` SNR | `5.8557 +/- 0.4584` |
| `ProtoIR v1` Ambiguous-Hole Abstention Recall (`10` trap probes) | `1.0000` |

### 7-Arm Decision Comparison (`test` protocol families)

| Arm | Top-1 Feasible Repair | Catastrophic Unsafe Rate | Mean Regret | NDCG@3 |
|---|---:|---:|---:|---:|
| `dumb_persistence` | `0.0000 +/- 0.0000` | `0.4545` | `0.5876` | `0.3600` |
| `classical_ridge_world_model` | `0.7321 +/- 0.0000` | `0.0000` | `0.1859` | `0.7643` |
| `expert_only_feasible_wm` | `0.1637 +/- 0.0427` | **`0.4606`** | `0.5578` | `0.2620` |
| `no_fuzzy_features_wm` | `1.0000 +/- 0.0000` | `0.0000` | `0.0025` | `0.9993` |
| `uncalibrated_wm_greedy` | `1.0000 +/- 0.0000` | `0.0000` | `0.0021` | `0.9981` |
| `wm_sft_policy` (Stage 1 SFT) | `0.9613 +/- 0.0360` | `0.0041` | `0.0205` | `0.5865` |
| `wm_sft_dpo_gdpo_conformal` (SFT -> DPO -> GDPO + `k3` KL + Conformal + Shield) | **`1.0000 +/- 0.0000`** | **`0.0000`** | **`0.0020`** | **`0.9930`** |

### Active 5-Round Repair Campaign (Cumulative Feasible Rate)

- `random`: `[0.1389, 0.1250, 0.1296, 0.1250, 0.1444]`
- `greedy_wm` / `bioworld_evoi_conformal`: `[1.0000, 1.0000, 1.0000, 1.0000, 1.0000]`

### Noisy Assay + Covariate Drift Stress Slice (`25%` corrupted infeasible train labels, `sigma=0.35` test drift)

| Metric | Value |
|---|---:|
| Noisy Drifted Outcome MAE | `0.1918 +/- 0.0076` |
| Noisy Drifted Split-Conformal 90% Coverage | `0.9192 +/- 0.0099` |
| `conformal_lcb_plus_hard_shield` Feasible / Unsafe / Regret | `0.9941` / `0.0020` / `0.0061` |
| `unshielded_greedy_under_noise` Feasible / Unsafe / Regret | `1.0000` / `0.0000` / `0.0027` |

## 3. Honest Takeaways & Known Ceiling Effects

1. **Off-policy hazard exploration is mandatory**: Training solely on feasible demonstrations produces a blind hazard head (`P(INFEASIBLE) = 0.0001`), collapsing Top-1 repair rate to `16.4%` with `46.1%` catastrophic unsafe recommendations.
2. **Multi-stage post-training beats SFT alone**: Stage 2 Offline DPO + Stage 3 Online `k3`-anchored GDPO lift policy-only repair (`0.9613 -> 1.0000`), eliminate unsafe picks (`0.0041 -> 0.0000`), and raise NDCG@3 (`0.5865 -> 0.9930`).
3. **`ProtoIR v1` fuzzy channels sharpen uncertainty ranking**: Dropping the 8 fuzzy-uncertainty features degrades selective risk-coverage AURC from `0.0167` to `0.0199` (`+19.2%` higher risk area).
4. **Known ceiling effect on clean discrete sim_oracle**: Because the 16-action discrete space over the deterministic rule/MD-calibrated simulator is low-noise, both `uncalibrated_wm_greedy` and `no_fuzzy_features_wm` saturate at `1.0000` feasible repair on clean test scenarios, and even under injected label noise the residual `0.0020` unsafe pick reflects thermal/denaturation checks outside the container-only physical shield (`physical_safety_shield_allows`). Real wet-lab noise discrimination is evaluated on `CALiSol-23` in `labbench-posttrain`.

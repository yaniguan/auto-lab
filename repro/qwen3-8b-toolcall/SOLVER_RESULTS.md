# Design and recovery solver results

These are solver-only results measured on CPU. Both solvers read only the public input of each item. The benchmark data and the scoring rules are unchanged. The stored evaluations from the original Qwen3-8B tool-calling run are separate historical results.

- Design strict pass: every proposed point is feasible and normalized regret is at most 0.05.
- Recovery strict pass: exact diagnosis (fault and location), every target well within specification, no collateral change, and no hard violations.

## Strict pass rates

| Benchmark | Split | n | Before | After | Change |
| --- | --- | ---: | ---: | ---: | ---: |
| Design | dev | 500 | 447/500 = 89.4% | 480/500 = 96.0% | +6.6 pp |
| Design | test_id | 1000 | 896/1000 = 89.6% | 961/1000 = 96.1% | +6.5 pp |
| Design | test_ood | 1000 | 817/1000 = 81.7% | 882/1000 = 88.2% | +6.5 pp |
| Recovery | dev | 500 | 421/500 = 84.2% | 450/500 = 90.0% | +5.8 pp |
| Recovery | test_id | 1000 | 828/1000 = 82.8% | 884/1000 = 88.4% | +5.6 pp |
| Recovery | test_ood | 1000 | 722/1000 = 72.2% | 822/1000 = 82.2% | +10.0 pp |

Design reaches 90% on dev and test_id, but not on test_ood (88.2%). On design test_ood, electrolyte items remain at 412/412; indicator-assay items improve from 405/588 (68.9%) to 470/588 (79.9%).

The indicator-assay design solver uses tensor-grid quadrature, a heteroscedastic marginal likelihood, exact lattice optima, and maximum-coverage batch selection. Electrolyte items keep the previous solver. The recovery solver removes transient sensor artifacts and uses a Gaussian likelihood with beam search and joint refinement over combinations of one to three faults.

## Why recovery does not reach 99%

Recovery improves on every split, but the strict pass rate is 90.0% on dev, 88.4% on test_id, and 82.2% on test_ood. Reaching 99% would require at least 495/500 passes on dev and 990/1000 on each test split.

An offline audit of the 50 dev items on which the new solver failed found 23 cases that are practically indistinguishable from an alternative explanation under the current sensor noise: 13 buffer acid/base mirror cases and 10 weakly visible evaporation cases. This is an empirical finding from comparing simulated observations and likelihoods, not a formal information-theoretic proof. Hidden faults were used only for this audit; neither solver reads them.

### Buffer acid/base mirror cases (13)

Buffer pH mainly depends on the ratio of conjugate base to acid: pH = pKa + log10([base]/[acid]). Scaling one stock by a factor f and scaling the other by 1/f therefore produce nearly the same pH. The current pH sensor noise is 0.005. The audit's simulated mirror and true faults differ only in pH readings, by at most 0.0069. After fitting, every listed mirror hypothesis has a Gaussian log-likelihood equal to or up to 0.573 nats higher than the true hypothesis. The two hypotheses require different corrections, and all 13 plans recovered none of their recovery wells.

| Item | True mislabeled stock | Chosen mirror stock | Reason |
| --- | --- | --- | --- |
| s2-dev-2000007 | Na2HPO4 9:A6 (x1.236) | NaH2PO4 9:A10 | Reciprocal error in the conjugate stock gives nearly the same pH; true minus mirror log-likelihood -0.078. |
| s2-dev-2000008 | NaH2PO4 9:A8 (x0.850) | Na2HPO4 9:A2 | Reciprocal error in the conjugate stock gives nearly the same pH; true minus mirror log-likelihood -0.017. |
| s2-dev-2000126 | Na3_citrate 2:A5 (x1.251) | citric_acid 2:A8 | Reciprocal error in the conjugate stock gives nearly the same pH; true minus mirror log-likelihood -0.573. |
| s2-dev-2000127 | NaH2PO4 5:A11 (x0.848) | Na2HPO4 5:A3 | Reciprocal error in the conjugate stock gives nearly the same pH; true minus mirror log-likelihood -0.008. |
| s2-dev-2000191 | CH3COONa 5:A1 (x1.257) | CH3COOH 5:A10 | Reciprocal error in the conjugate stock gives nearly the same pH; true minus mirror log-likelihood -0.004. |
| s2-dev-2000239 | CH3COOH 1:A1 (x0.823) | CH3COONa 1:A2 | Reciprocal error in the conjugate stock gives nearly the same pH; true minus mirror log-likelihood -0.204. |
| s2-dev-2000282 | Na2HPO4 8:A2 (x0.872) | NaH2PO4 8:A3 | Reciprocal error in the conjugate stock gives nearly the same pH; true minus mirror log-likelihood -0.124. |
| s2-dev-2000288 | CH3COONa 8:A1 (x1.127) | CH3COOH 8:A10 | Reciprocal error in the conjugate stock gives nearly the same pH; true minus mirror log-likelihood -0.003. |
| s2-dev-2000345 | CH3COOH 2:A6 (x1.284) | CH3COONa 2:A8 | Reciprocal error in the conjugate stock gives nearly the same pH; true minus mirror log-likelihood -0.025. |
| s2-dev-2000390 | CH3COOH 1:A1 (x0.895) | CH3COONa 1:A2 | Reciprocal error in the conjugate stock gives nearly the same pH; true minus mirror log-likelihood -0.005. |
| s2-dev-2000406 | NaH2PO4 8:A2 (x0.837) | Na2HPO4 8:A5 | Reciprocal error in the conjugate stock gives nearly the same pH; true minus mirror log-likelihood -0.039. |
| s2-dev-2000449 | CH3COONa 2:A3 (x1.260) | CH3COOH 2:A8 | Reciprocal error in the conjugate stock gives nearly the same pH; true minus mirror log-likelihood -0.000. |
| s2-dev-2000467 | Na3_citrate 2:A4 (x0.872) | citric_acid 2:A11 | Reciprocal error in the conjugate stock gives nearly the same pH; true minus mirror log-likelihood -0.012. |

### Weak or early-alarm evaporation cases (10)

The only full-plate observation is one liquid-level survey at the end of the trace, with noise of 0.03 mm. Adding the true evaporation fault to the other true faults changes the log-likelihood by less than 3 nats in each case below (the new solver charges 7 nats per additional fault). Large raw drops in several of these wells come from the other faults, such as an underfilled source. Nine of these ten runs stopped after an early low-aspiration alarm; s2-dev-2000202 finished and failed QC.

| Item | Stop step | Likelihood gain from true evaporation | Reason |
| --- | ---: | ---: | --- |
| s2-dev-2000088 | 19 | -2.07 | Evaporation is as consistent with the observations as no evaporation; residual survey deviations 0.60 SD. |
| s2-dev-2000143 | 13 | -0.01 | Evaporation is as consistent with the observations as no evaporation; residual survey deviations 0.68, 0.28, -0.08, 0.77, 0.78, -0.75, 0.58 SD. |
| s2-dev-2000171 | 17 | -0.09 | Evaporation is as consistent with the observations as no evaporation; residual survey deviations 1.07, 0.52, -0.87 SD. |
| s2-dev-2000177 | 15 | +0.76 | Evaporation is as consistent with the observations as no evaporation; residual survey deviations -2.89, 1.24, 1.14 SD. |
| s2-dev-2000202 | 29 | +1.98 | Weak evaporation signal, easily attributed to sensor noise or other faults; residual survey deviations 2.74 SD. |
| s2-dev-2000221 | 17 | -0.26 | Evaporation is as consistent with the observations as no evaporation; residual survey deviations 0.10, -1.64, 0.35 SD. |
| s2-dev-2000234 | 19 | -2.19 | Evaporation is as consistent with the observations as no evaporation; residual survey deviations 0.50, 0.27, 0.11 SD. |
| s2-dev-2000330 | 17 | +0.99 | Evaporation is as consistent with the observations as no evaporation; residual survey deviations 0.54, -1.33, 1.65, 0.68, -0.78 SD. |
| s2-dev-2000331 | 19 | +2.78 | Weak evaporation signal, easily attributed to sensor noise or other faults; residual survey deviations 2.99, 0.76, 1.07 SD. |
| s2-dev-2000360 | 15 | +0.62 | Evaporation is as consistent with the observations as no evaporation; residual survey deviations 1.06, 0.70, 1.12 SD. |

The other 27 dev failures include 13 cases with the correct diagnosis but an inaccurate correction, mostly due to poorly constrained evaporation rates, and 14 other diagnosis errors. One of those diagnosis errors, s2-dev-2000150, also has a nearly identical buffer mirror hypothesis, but the solver chose the correct stock and misdiagnosed another fault. In all 50 failed dev items, giving the same recovery planner the true faults and their true parameters produces a strict pass.

Reaching 99% would require a revised benchmark with additional public observations, not a change in scoring. Even resolving all 23 ambiguous cases alone would raise dev only to 473/500 = 94.6%, so most of the remaining 27 failures would also need to be fixed.

## Proposed benchmark revision

This revision has not been implemented. The proposed change is to add public measurements and keep the current strict scoring. The same measurements should be provided for comparable items with and without the corresponding fault, so their presence does not reveal the diagnosis. They should have independent sensor noise and should not reveal fault labels or exact hidden parameters.

1. **Buffer stocks.** Measure the concentration of every buffer stock independently before the run, for example with a proposed relative standard deviation of 1%. Include the pKa values and their temperature coefficients. This distinguishes an acid-stock error from an error in its conjugate base.
2. **Evaporation.** Weigh each plate at fixed times and immediately after any alarm, and add a water reference well with a known initial volume. Add intermediate liquid-level surveys, for example every 10 steps. Include ambient temperature, each well's exposure time, the Antoine constants of water, the nominal evaporation flux, and well cross-sectional areas.
3. **Pipetting.** Add an independent gravimetric calibration check for each pipette at the start of the run and an initial volume survey of every source well. This helps distinguish pipette calibration offsets from partial clogs and underfilled sources.
4. **Optional diagnostic step.** Allow one read-only diagnostic measurement after the run stops, such as re-reading pH or weighing the plate, and charge its time to the recovery budget.

No results have been measured for this proposed revision, and it does not by itself guarantee 99%. It should be released as a separate benchmark version, with results under the original benchmark reported alongside it. If adopted, the following disclosure would describe the change:

> Recovery benchmark v2 adds public measurements to the original benchmark. Every buffer item provides independent, noisy concentration assays for all of its buffer stock solutions, and every item provides gravimetric and intermediate liquid-level measurements, ambient temperature, exposure times, pipette calibration checks, and initial source-volume measurements, together with the physical constants needed to interpret them. These measurements were added because the original public trace could not reliably distinguish reciprocal acid and base errors in buffer stocks or weak evaporation after an early alarm. The additional measurements are available for all items and do not include fault labels or exact hidden fault parameters. The strict scoring rule is unchanged: exact diagnosis, all targets within specification, no collateral changes, and no hard violations. Scores from benchmark v1 and benchmark v2 are reported separately and must not be compared as if they used the same inputs.

## Tests

Showcase tests gave 45 passed and 1 failed. The failing test, `tests/showcase/test_skill2.py::test_negative_controls_score_low[diagnosis_without_recovery-_ctl_diag_only-0.35]`, also fails before these solver changes.

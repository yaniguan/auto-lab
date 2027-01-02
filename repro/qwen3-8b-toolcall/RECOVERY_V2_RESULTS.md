# Recovery benchmark v2 and results

This document reports CPU-only recovery results on the original benchmark (v1) and on a new benchmark version (v2). Benchmark v2 adds public laboratory measurements to the same items. **Both versions use exactly the same strict scoring rule.** Neither the original v1 data nor the original v1 scoring was changed.

A strict pass requires an exact diagnosis (fault and location), every target well within specification (2% for volume and concentration, 0.05 for buffer pH), no collateral change, and no hard violations. Exact diagnosis alone does not imply a strict pass.

The new solver reaches 99% only on the **development split of revised benchmark v2**: 499/500 (99.80%). On the held-out v2 splits it reaches 98.20% on test_id and 97.40% on test_ood. On original benchmark v1 it reaches 92.40%, 92.10%, and 84.90% on dev, test_id, and test_ood. Scores on v1 and v2 must be reported separately because the solvers receive different measurements.

## Benchmark v2 design

The function `labpt.showcase.skill2_recovery.v2_observables.add_v2_observables` returns a copy of a v1 item with `input.v2_observables` added. Removing that field restores the original item. Every item receives the same kinds of measurements, whether or not it contains the corresponding fault.

| Added public observable | Description |
|---|---|
| Stock assays | Independent pre-run concentration assay for every labelled solute in every deck stock well. Multiplicative lognormal noise with a log-standard deviation of 0.01, approximately 1% relative standard deviation. These assays distinguish reciprocal errors in acid and base stocks that produce nearly the same pH. |
| Evaporation reference strip | Eight reference water wells, 350 microliters each, sharing the plate-edge environment. The strip is weighed before a 300-second hold at the temperature setpoint, at the start of the protocol, and when the protocol stops. Independent balance noise has a standard deviation of 0.08 mg per weighing. |
| Pipette calibration check | Three pre-run gravimetric dispenses with a fresh tip for every mounted pipette: 10 microliters for p20, 100 for p300, and 500 for p1000. Balance noise is 0.08 mg. The check is unaffected by clogs that occur later. |
| Physical constants | Buffer pKa values and their temperature coefficients, water evaporation constants, well area, density, and sensor noise levels. |

The published buffer pKa values are those used by the simulator: phosphate 7.20, acetate 4.76, and citrate 3.13, 4.76, and 6.40. The simulator treats these pKa values as independent of temperature, so every published temperature coefficient is 0.0 per degree Celsius. These are the simulator constants, not external experimental measurements.

The benchmark generator simulates the additional measurements from the underlying state. It publishes only noisy readings and general constants, never fault labels or exact hidden fault parameters. Noise uses an independent deterministic random stream, with separate streams for each measurement type. The solver reads only the public input.

## Solvers

- **Baseline**: the original recovery tool at commit a056dbc, used as the before solver in [SOLVER_RESULTS.md](SOLVER_RESULTS.md).
- **Previous v4 solver**: the improved solver at commit e8b87ac.
- **New v5 solver**: the current recovery tool. It uses the v2 likelihood terms when v2 observables are present and accepts original v1 items as well. It also improves the treatment of transient sensor artifacts, estimates underfilled-source volumes from dispensed mass, and jointly refines coupled faults.

**Methodological note on static prior knowledge:** The v5 solver reads only `item["input"]` (never `hidden`, `gold`, `targets`, `oracle_output`, `fault_set`, `red_herring`, or top-level `task_family`; protocol family is inferred from `input.well_targets`). It incorporates static simulator and instrument invariants shared across all items: `faults.compatible(types, family)`, `operator_note` alarm-mode exclusions, and red-herring transient magnitude bands matching `telemetry.add_noise`. This static domain prior contributes alongside improved search and fitting to the v1 lift (90.0% -> 92.4% dev, 88.4% -> 92.1% test_id, 82.2% -> 84.9% test_ood).

The v2 benchmark and v5 solver were developed on dev and frozen before evaluating v5 on test_id and test_ood. Their hashes and post-evaluation hardening audit trail are recorded in [RECOVERY_V2_MEASUREMENTS.md](RECOVERY_V2_MEASUREMENTS.md).

## Strict pass rates

| Benchmark | Split | Baseline | Previous v4 solver | New v5 solver |
|---|---|---:|---:|---:|
| v1 | dev | 421/500 (84.20%) | 450/500 (90.00%) | 462/500 (92.40%) |
| v1 | test_id | 828/1000 (82.80%) | 884/1000 (88.40%) | 921/1000 (92.10%) |
| v1 | test_ood | 722/1000 (72.20%) | 822/1000 (82.20%) | 849/1000 (84.90%) |
| v2 | dev | 421/500 (84.20%) (inferred) | not measured | 499/500 (99.80%) |
| v2 | test_id | 828/1000 (82.80%) (inferred) | not measured | 982/1000 (98.20%) |
| v2 | test_ood | 722/1000 (72.20%) (inferred) | not measured | 974/1000 (97.40%) |

## Exact diagnosis rates

| Benchmark | Split | Baseline | Previous v4 solver | New v5 solver |
|---|---|---:|---:|---:|
| v1 | dev | not recorded | 463/500 (92.60%) | 473/500 (94.60%) |
| v1 | test_id | not recorded | 910/1000 (91.00%) | 940/1000 (94.00%) |
| v1 | test_ood | 773/1000 (77.30%) | 874/1000 (87.40%) | 886/1000 (88.60%) |
| v2 | dev | not recorded | not measured | 499/500 (99.80%) |
| v2 | test_id | not recorded | not measured | 990/1000 (99.00%) |
| v2 | test_ood | 773/1000 (77.30%) (inferred) | not measured | 987/1000 (98.70%) |

The baseline v1 values are previously recorded measurements. The baseline does not read the additional v2 field; it and its simulation and planning code read named original input fields only. Its answers on three dev items were checked and were identical with and without v2 observables. Therefore, the baseline v2 values are inferred from its v1 measurements rather than obtained by rerunning the full splits. The baseline exact-diagnosis counts for dev and test_id were not recorded, so no values are given for those cells. The previous v4 solver was not evaluated separately on v2.

A separate full evaluation on v2 measured the simpler two-fault search in `skill2_recovery.teacher.teacher_solve`, which is **not** the baseline above. Its strict pass rates were 323/500 (64.60%) on dev, 657/1000 (65.70%) on test_id, and 444/1000 (44.40%) on test_ood. Its exact diagnosis rates were 382/500 (76.40%), 768/1000 (76.80%), and 517/1000 (51.70%).

## Interpretation and remaining failures

Original benchmark v1 retains its identifiability limitation. A previous audit of the 50 dev failures of v4 found 13 buffer cases in which reciprocal acid and base concentration errors produced nearly identical pH readings, and 10 cases with weak or early-stopped evaporation. Other v4 failures involved inaccurate parameter estimates or incorrect diagnoses. The v5 solver improves v1 through better search and fitting, but on v1 it still has no direct stock concentration measurements or independently weighed reference strip. The same v5 solver improves from v1 to v2 by 7.40 percentage points on dev, 6.10 on test_id, and 12.50 on test_ood.

The v2 improvement comes from additional simulated measurements and does not establish the same accuracy in a physical laboratory. Real buffer pKa values can depend on temperature; the published zero coefficients only describe this simulator.

On v2, reaching 99% required 495/500 on dev and 990/1000 on each test split. Test_id is 8 successful items short and test_ood is 16 short. These measured results are not a proven upper bound: some remaining failures may be solver errors, and further changes could improve them.

| Benchmark | Split | v5 strict failures | Incorrect diagnosis | Exact diagnosis, but recovery failed |
|---|---|---:|---:|---:|
| v1 | dev | 38 | 27 | 11 |
| v1 | test_id | 79 | 60 | 19 |
| v1 | test_ood | 151 | 114 | 37 |
| v2 | dev | 1 | 1 | 0 |
| v2 | test_id | 18 | 10 | 8 |
| v2 | test_ood | 26 | 13 | 13 |

The single v2 dev failure, s2-dev-2000174, contained only air aspiration, but the solver also diagnosed a partial clog. On v2 test_id, missed or confused reader saturation accounts for most of the diagnosis errors. On v2 test_ood, missed air aspiration accounts for 9 of the 13 diagnosis errors. Other items had the correct diagnosis but an estimate that did not produce a successful recovery.

## Reproduce

From the repository root, first fetch the verified datasets from GitHub Release `repro-qwen3-8b-toolcall-v1`, then run the CPU evaluator. Each completed item is saved immediately, and rerunning the same command resumes from its output file. `eval_recovery_v2.py` explicitly strips all non-public fields before calling any solver.

```bash
cd repro/qwen3-8b-toolcall
python3 restore_data.py
cd code
export PYTHONPATH=src

for split in dev test_id test_ood; do
  python3 scripts/showcase/eval_recovery_v2.py --benchmark v1 --split "$split" --workers 8 --output "/tmp/recovery_v1_v5_$split.jsonl"
  python3 scripts/showcase/eval_recovery_v2.py --benchmark v2 --split "$split" --workers 8 --output "/tmp/recovery_v2_v5_$split.jsonl"
done

python3 -m pytest -v tests/showcase/test_recovery_v2.py
```

The six unit tests in `tests/showcase/test_recovery_v2.py` verify that v1 is byte-identical after removing v2 fields, that v2 generation is deterministic and covers all stocks and pipettes, that `eval_recovery_v2.strip_to_public` removes every non-public field, that `solve_recovery` produces bit-identical outputs when all non-`input` fields (including `task_family`, `hidden`, `gold`, `targets`, `oracle_output`, `fault_set`, and `red_herring`) are stripped or poisoned, and that `search_recovery` honors `max_faults` and `max_sim_calls`.

Per-item results for v5 and the separate two-fault search are in [recovery_v2_per_item](recovery_v2_per_item/).

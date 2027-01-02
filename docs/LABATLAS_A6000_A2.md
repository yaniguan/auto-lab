# LabAtlas A2 on an RTX A6000: oracle replay of the remaining 44 tasks

A2 replayed the oracle (expert) solution of every LabAtlas task except `003_lever_balance`, which A1 covered, through the official Harbor verifier on one NVIDIA RTX A6000 (Lambda host, driver 580.105.08). Three trials ran at a time, without video. The job ended with exit code 0. The per-task records are in `results/labatlas_a6000_a2/`.

## Result

| | value |
|---|---|
| tasks planned / completed / scored | 44 / 44 / 44 |
| tasks missing evidence | 0 |
| tasks with reward 1.0 | 36 |
| mean reward over scored tasks | 0.9113 |
| elapsed time | 7.48 h (7.33 h from the first trial start to the last trial end) |
| mean trial wall time | 1740.5 s (median 1329 s, min 529 s, max 4718 s) |
| summed trial wall time | 21.3 h |

Every trial exited with code 0, and every score came from the published evidence (`published/scoring_evidence.json`). Together with A1 (task 003, reward 1.0), all 45 LabAtlas tasks have one oracle replay on this host.

## Tasks below 1.0

| task | reward | checks passed | failed checks | wall s |
|---|---|---|---|---|
| 013_rotational_viscometry_of_glycerol_samples | 0.0 | 0/7 | immerse_a, start_a, measure_and_raise_a, rinse_and_drain, seat_b, immerse_and_start_b, measure_and_raise_b | 599 |
| 021_unknown_resistance_with_a_wheatstone_bridge | 0.3333 | 4/12 | blacka, power_on, coarse, fine, record, power_off, return_p1, return_p2 | 1564 |
| 019_zinc_copper_galvanic_cell | 0.5 | 3/6 | closed_reading, bridge_removed, final_reading | 2681 |
| 036_metered_silicic_acid_preparation | 0.5 | 4/8 | sample_transferred, indicator_red, endpoint, gel_set | 2953 |
| 009_floating_body_stability | 0.5714 | 4/7 | low_seated, low_right, low_center | 3205 |
| 026_ammonia_fountain | 0.625 | 5/8 | immerse_water_intake, open_stopcock_valve, squeeze_bulb_and_observe_fountain | 3194 |
| 031_jar_test_and_floc_settling | 0.7692 | 10/13 | dose_alum, return_dose_cup, observe_flocs | 1036 |
| 037_sodium_chloride_solution_by_mass_fraction | 0.8 | 8/10 | weigh_salt, transfer_salt | 2383 |

These are oracle replays, so a reward below 1.0 means the expert solution did not fully reproduce on this host. In task 013, all 7 checks in `evidence/013/scoring_evidence.json` record `sim_time_s` 0.0, `rpm` 0.0 and `motor_on` false, so the recorded state never left its start values. Each task was replayed once, so these tasks need a rerun before concluding that they are unstable.

## Profiling

nvidia-smi at 1 Hz (25,268 samples): mean GPU utilization 6.03%, 19,363 samples (76.6%) at 0%, maximum 100%. Peak GPU memory 8731 MiB (17.8% of 49,140 MiB). Minimum available host memory 62,956.6 MiB; maximum 1-minute load 22.66 on 14 vCPUs. Running 3 concurrent trials cut wall clock from 21.27 h summed to 7.48 h elapsed (2.84x speedup), while keeping VRAM under 9 GiB.

Breaking down the 44 published `trial.simulator_usage` records against `per_trial_results.jsonl` (`python -m autolab.integrations.labatlas profile --results-dir results/labatlas_a6000_a2`):

| Phase | Summed time (44 tasks) | Share of wall time | Notes |
|---|---:|---:|---|
| Setup, container boot, scene load & verifier (`wall_s - elapsed_s`) | 26,787.4 s | 35.0% | Median 598.0 s (~10 min) per task (min 453.6 s, max 842.7 s) |
| In-simulator non-render stepping (`elapsed_s - render_seconds`) | 49,614.8 s | 64.8% | 1,314,041 physics steps -> 26.5 steps/s effective (vs 240 Hz nominal) |
| Explicit rendering (`render_seconds`) | 179.9 s | 0.2% | Non-zero on only 2/44 tasks (`014`: 175.1 s, `021`: 4.8 s); 1 image total |
| **Total summed wall time** | **76,582.0 s (21.27 h)** | **100.0%** | **Elapsed at concurrency=3: 7.48 h (2.84x speedup)** |

Two GPU-host follow-ups remain open for #48:
1. Run `repro/a2-labatlas-oracle-replay/run.sh --profile-nsys` (which now uses the fixed `repro/a2-labatlas-oracle-replay/code/sitecustomize.py`) on task `003` to separate Omniverse internal tick vs PhysX vs Python RPC inside `sim_non_render_s`.
2. Replay the 8 sub-1.0 tasks (`013`, `021`, `019`, `036`, `009`, `026`, `031`, `037`) sequentially at `--concurrency 1` on the RTX A6000 to distinguish concurrency/CPU-contention failures (especially task `013`, which recorded `physics_steps: 0` and `elapsed_s: 2.81 s` after 596 s of setup) from deterministic oracle mismatches.

## Nsight Systems capture failed

The separate Nsight Systems capture for A1/A2 (task 003, after the measured A2 run) failed with exit code 1, and no timeline was produced. Both attempts, interactive and fallback, failed the same way: the simulator container exited with code 1 about 16 s after start, before it became ready, so recording never started.

The simulator log of each attempt shows the cause:

```
File "/nsys-control/sitecustomize.py", line 16, in exec_module
    _annotate()
NameError: name '_annotate' is not defined
```

The capture script copies `sitecustomize_a2.py` into the simulator as `sitecustomize.py` and puts it on `PYTHONPATH`. That file installs an import hook that calls `_annotate()` when `simbench.runtime.worker` is loaded, but no function named `_annotate` is defined in the file. The `try/except` at the bottom of the file only covers installing the hook, not the hook itself, so the error stopped the simulator. The copy of the file is archived in `results/labatlas_a6000_a2/nsys/sitecustomize_a2.py.txt` (renamed from `.py` so static checkers do not lint the buggy forensic artifact), with the capture logs and both simulator logs. The capture ran after the last measured A2 trial, so the A2 results are not affected.

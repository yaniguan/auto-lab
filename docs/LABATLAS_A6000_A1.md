# LabAtlas A1 on an RTX A6000: setup findings and evidence lookup

A1 replayed the oracle solution of task `003_lever_balance` through the official Harbor verifier on one NVIDIA RTX A6000 (Lambda host, driver 580.105.08, Docker 29.2.1, Harbor 0.23.0, Isaac Sim image `labatlas-isaac:6.2.0`). The evidence files are in `results/labatlas_a6000_a1/`.

## Result

The successful attempt (`2026-12-30_03-22-45`) finished with official Harbor verifier reward **1.0**, 0 exceptions, in 35 min 12 s. All 7 scoring checks passed: `lift_50g`, `hang_50g_on_left`, `observe_single_load_tilt`, `restore_horizontal`, `lift_100g`, `hang_100g_on_right`, `observe_free_balance`. The published evidence is `published/scoring_evidence.json` and the verifier reward is in `harbor/<trial>/verifier/reward.json`.

## Setup findings

- The first two attempts (`2026-12-30_03-12-56` and `2026-12-30_03-17-16`) failed after about 50 s each. The simulator log shows `VkResult: ERROR_INCOMPATIBLE_DRIVER` and `vkCreateInstance failed. Vulkan 1.1 is not supported, or your driver requires an update.`, and the sim container exited with code 1.
- The host driver is 580.105.08. The job log notes that Isaac Sim 6.2.0 was tested on 595.58.03.
- The dry-run prerequisite check passed, including `nvidia_cdi`, before those failures. Listing CDI devices does not show whether Vulkan works inside the container.
- After installing `libnvidia-gl-580-server` and regenerating the NVIDIA CDI specification, the third attempt ran to completion.
- The host has 14 vCPUs, so the sim container CPU limit in the task compose files was lowered from 16 to 12.

## Evidence path

The job script looked for the reward with the glob `output/harbor/003_lever_balance/expert/*/published/*/scoring_evidence.json`. LabAtlas writes the file one level higher, at `.../published/scoring_evidence.json`, so the glob matched nothing. The script recorded `reward: 0.0` with an empty evidence path (preserved verbatim in `results/labatlas_a6000_a1/per_trial_timing_raw.log`) and stopped before A2, even though the Harbor output printed `Mean: 1.000` and `Official Harbor verifier reward: 1.0`.

The integration code on this branch did not have that bug: `find_published_evidence` searched `**/published/scoring_evidence.json`, and on the copied A1 output tree it returns the published file of the successful attempt. It had two gaps, which this PR closes:

- it did not accept a `published/<trial>/scoring_evidence.json` layout;
- it did not fall back to the Harbor verifier copy `harbor/<trial>/verifier/scoring_evidence.json`, and it did not report the official reward.

`find_trial_evidence` now checks `published/scoring_evidence.json`, then `published/<trial>/scoring_evidence.json`, then the verifier copy, and returns the path, the source and the official reward (from the published file, or from `verifier/reward.json`). `run_trial` records `evidence_source` and `official_reward`. `find_published_evidence` keeps its old behavior of returning only published files. Tests cover the three layouts.

## Profiling

nvidia-smi at about 1 Hz over 2117.5 s (2016 samples): mean utilization 28.5%, 1177 samples (58%) at 0%, maximum 100%. Peak memory used 2673 MiB. The GPU is mostly idle during this replay; the trial is limited by simulation and rendering on the host side rather than by GPU compute.

At the measured 2118 s for task 003, replaying all 45 tasks one after another would take about 26.5 h if every task took as long as 003. Task lengths differ, so this is only a scale estimate.

The separate Nsight Systems capture for A1/A2 failed, and no timeline was produced; see `docs/LABATLAS_A6000_A2.md`.

The A2 oracle replay of the other 44 tasks is documented in `docs/LABATLAS_A6000_A2.md`.

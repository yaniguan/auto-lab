# Corrected recovery evaluation record

The earlier entries labeled `baseline` in the working log measured `skill2_recovery.teacher.teacher_solve`.
They are labeled `teacher_search` here (and in `recovery_v2_measurements.json` under `v2_*_teacher_search`).
The baseline is the original `tools.recovery_solver.solve_recovery` from prior to the v4/v5 solver upgrades.

| Benchmark | Split | Solver | n | Strict pass | Exact diagnosis |
|---|---|---|---:|---:|---:|
| v1 | dev | baseline | 500 | 421/500 (84.20%) | not recorded |
| v1 | test_id | baseline | 1000 | 828/1000 (82.80%) | not recorded |
| v1 | test_ood | baseline | 1000 | 722/1000 (72.20%) | 773/1000 (77.30%) |
| v1 | dev | v4 | 500 | 450/500 (90.00%) | 463/500 (92.60%) |
| v1 | test_id | v4 | 1000 | 884/1000 (88.40%) | 910/1000 (91.00%) |
| v1 | test_ood | v4 | 1000 | 822/1000 (82.20%) | 874/1000 (87.40%) |
| v1 | dev | v5 | 500 | 462/500 (92.40%) | 473/500 (94.60%) |
| v1 | test_id | v5 | 1000 | 921/1000 (92.10%) | 940/1000 (94.00%) |
| v1 | test_ood | v5 | 1000 | 849/1000 (84.90%) | 886/1000 (88.60%) |
| v2 | dev | teacher_search | 500 | 323/500 (64.60%) | 382/500 (76.40%) |
| v2 | dev | v5 | 500 | 499/500 (99.80%) | 499/500 (99.80%) |
| v2 | test_id | teacher_search | 1000 | 657/1000 (65.70%) | 768/1000 (76.80%) |
| v2 | test_id | v5 | 1000 | 982/1000 (98.20%) | 990/1000 (99.00%) |
| v2 | test_ood | teacher_search | 1000 | 444/1000 (44.40%) | 517/1000 (51.70%) |
| v2 | test_ood | v5 | 1000 | 974/1000 (97.40%) | 987/1000 (98.70%) |

## Frozen hashes and post-evaluation packaging audit trail

- `code/src/labpt/showcase/skill2_recovery/v2_observables.py` (unchanged since freeze):
  `4a1d5b6d011c6e12631b25e010c92cdce1257f91eb24bd33e37b4d7834bd19e7`
- `code/src/labpt/showcase/tools/recovery_solver.py` (current committed file):
  `fbb444bb44f03bfaa663aa5b2c83d32acc4faa68066ef1aa3d3c61503d50825e`
- `code/scripts/showcase/eval_recovery_v2.py` (current committed evaluator; strips all non-public fields before calling the solver and outputs `true_faults`/`pred_faults` matching `recovery_v2_per_item/*.jsonl`):
  `db9c8d2ba0102ba548e14f7b5baa576f39b86f0642e3343b2dd0c940ca47e2f3`

Provenance of `recovery_solver.py` relative to the pre-packaging frozen run:

1. Pre-packaging frozen `recovery_v5.py` used for the full held-out `test_id` and `test_ood` measurements:
   `bfb68f0d7dcb3504014dceb3d3ef0c5fe8b60cc93835f2b63255473f6d6ea71d`
2. Initial packaged `recovery_solver.py` added the public entrypoint aliases (`search_recovery = search_recovery_v5`, `solve_recovery = solve_recovery_v5`):
   `5b46a3cd0dceb5f08d23e98122a4e31154d41ace4d6a4bd028ced17701c36c1e`
3. Current committed `recovery_solver.py` (`fbb444bb44f03bfaa663aa5b2c83d32acc4faa68066ef1aa3d3c61503d50825e`) makes two non-algorithmic hardening fixes with identical behavior under default arguments on all benchmark items:
   - derives `family` strictly from `item["input"]["well_targets"]` (`read.kind == "ph"` -> `"buffer"`, else `"standard_curve"`) instead of reading top-level `item["task_family"]` (verified `0/2500` mismatches against `item["task_family"]` across `dev`, `test_id`, and `test_ood`), and
   - restores `search_recovery(item, max_faults=MAX_FAULTS, max_sim_calls=200000)` keyword compatibility (`MAX_FAULTS = 3`, `max_sim_calls = 200000` by default).

Verification of the current committed `recovery_solver.py` + stripped-input `eval_recovery_v2.py` against `recovery_v2_per_item/*.jsonl`:

- 30/30 `v2 dev` items: `0` mismatches (`30/30` strict pass, `30/30` exact diagnosis).
- 58/58 stratified items across all 6 splits (`v1_dev` 10, `v1_test_id` 10, `v1_test_ood` 10, `v2_dev` 8 including the sole `v2 dev` failure `s2-dev-2000174`, `v2_test_id` 10, `v2_test_ood` 10, mixing passing and failing items): `0` mismatches in `strict_pass`, `diag_exact`, or `pred_faults`.

## Methodological note on simulator prior knowledge

The v5 solver never accesses hidden ground-truth fields (`hidden`, `gold`, `targets`, `oracle_output`, `fault_set`, `red_herring`, or top-level `task_family`). It does incorporate static benchmark/instrument prior knowledge shared across all items: `faults.compatible(types, family)` structural compatibility rules, `operator_note` alarm-mode exclusions, and red-herring transient magnitude bands matching `telemetry.add_noise`. This static prior knowledge contributes alongside improved likelihood search/refinement to the v1 score lift (90.0% -> 92.4% dev, 88.4% -> 92.1% test_id, 82.2% -> 84.9% test_ood).

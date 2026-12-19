# ProtoIR v0 and order-aware reference equivalence

This change does two things on top of the unified protocol DAG compiler branch (with main merged in):

1. It fixes reference equivalence in the protocol-repair benchmark (issue #27).
2. It adds ProtoIR v0: a typed IR with source spans, typed holes and an environment-owned expect
   block, lowered to Lean 4 with every field kept, plus a per-instance Lean check in CI.

## 1. Reference equivalence (#27)

reference_equivalent used to compare total liquid flow per (kind, src, dst) and the final volume of
each well. Neither depends on step order, so any reordering of transfers passed, including the
transfers of a serial dilution. It now also requires:

- the same final well state from the twin: volume, solute amount and sample presence;
- the same per-well trace: the order of liquid operations (transfer, mix, incubate, return, waste)
  seen by each well. Steps on disjoint wells still commute, a transfer split into several strokes
  along the same route still counts as one transfer, and tip handling and seal/thaw steps are left
  to the gate.

Adjacent-swap study over the 35 references (benchmarks/reference_swap_study.py, results in
benchmarks/results/reference_swap_study.json):

| Swap level | Swaps | Non-commuting | Judged equivalent, old check | Judged equivalent, new check |
|---|---|---|---|---|
| single steps | 6,188 | 1,387 | 1,154 | 0 |
| tip blocks (pick ... drop) | 1,108 | 461 | 453 | 0 |

A swap is non-commuting when both steps (or blocks) touch a common well with a liquid operation,
except two transfers along the same route. All 647 commuting block swaps stay equivalent. The
templated repair arm of the mutation benchmark is unchanged at 54/59 reference-equivalent.

The 35 references are frozen in benchmarks/results/protocol_repair_references.json by
benchmarks/export_repair_references.py, so these checks run without the Opentrons simulator.

## 2. ProtoIR v0

autolab/protoir.py and lean/AutoLabLean/ProtoIR.lean.

- Every step carries the character span of its source line.
- Holes are typed (tacit, endpoint, judgment). An endpoint hole needs a sensor obligation; a timeout
  of 0 means it needs human confirmation.
- expect (final per-well volume, solute amount, sample presence) and source (the instructions the
  environment parsed from the source text) are computed by the environment, never parsed from a
  candidate.
- The Lean lowering keeps every field, including volume, temperature and duration, which the older
  TSV wire format dropped.

The Lean checker check is a compiled Bool function: non-empty plan and expectation, resources equal
canonicalResource op, spans inside the source and in order, guarded endpoint holes, the plan equals
the environment's source instructions in order (faithful), and the simulated end state equals expect.
Proved without sorry: check_nonempty, check_resources, check_faithful, check_expect.

scripts/protoir_lean_check.py writes one Lean module per reference to lean/ProtoIRInstances/
(generated, not committed), elaborates it, reads back Lean's rendering of the elaborated term and
compares it with the Python IR. Results (benchmarks/results/protoir_lean_check.json):

| Check | Result |
|---|---|
| IR -> Lean source -> IR | 35/35 |
| IR -> Lean elaborated term -> rendering -> IR | 35/35 |
| check verdict as expected | 35/35 (34 true; protocol_library:30174a has no wells, only pick and drop, and is rejected as vacuous) |
| tampered plans rejected | 109/109 (empty 35/35, truncated 34/34, resource relabeled to bench 35/35, reordered dependent transfers 4/4, endpoint hole without obligation 1/1) |
| steps checked | 6,577 |
| wall time on one CPU, including tampered plans | 131 s |

The largest reference (1,084 steps) elaborates and checks in about 2 s. CI runs the same script after
lake build.

## Limits

- The 35 references are lowered Opentrons programs, so their source is the step syntax, not free text;
  holes only appear in the one synthetic case above. Free-text protocols go through the source-to-IR
  alignment checker in labbench-posttrain.
- check is a Bool function; Valid p is stated through the four theorems above, not as one predicate.
- Only 4 references contain an adjacent pair of dependent transfers, so the Lean reorder test covers 4
  cases; the Python adjacent-swap study above covers all of them.

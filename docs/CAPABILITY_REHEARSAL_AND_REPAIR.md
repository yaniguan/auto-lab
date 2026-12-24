# Capability-Typed Rehearsal and Verifier-Guided Repair

First experiments for three follow-ups to the real Opentrons rehearsal
(`benchmarks/results/opentrons_library_rehearsal.json`: 85 pinned protocols, 58 imported,
23 denied, 12 audited true hazards, 11 audited false alarms, 47.8% false-alarm rate).

Every number below comes from the two committed result files:

- `benchmarks/results/opentrons_capability_rehearsal.json` (`python benchmarks/capability_rehearsal.py`)
- `benchmarks/results/protocol_repair_mutation_benchmark.json` (`python benchmarks/protocol_repair_benchmark.py`)

Both scripts simulate the same pinned protocol SHAs on CPU with `opentrons.simulate` (the
`opentrons` extra, pinned `opentrons>=8.8,<8.9`) and need the compiled `autolab-lean` binary (`lake build` in `lean/`).

## `REHEARSAL_CAP`: capability-typed step language

`AutoLabLean.CapStep` (in `lean/AutoLabLean/L4_TwinAndGate.lean`) and its Python mirror
`autolab/rehearsal_capabilities.py` add four typed steps to the 7-operator `REHEARSAL`
language. The compiled kernel reads them as `REHEARSAL_CAP` lines of `autolab-lean --batch-tsv`.

| Step | Meaning | Checks |
|---|---|---|
| `xfera:src:dst:v` | air dispense (at or above the well top) | all `xfer` checks; the tip keeps the source lineage |
| `ret:well:v` | same-well return (pre-wet, `disposal_volume` return) | `return_*` rules, net zero |
| `waste:src:v` | liquid discarded into trash, an unbounded sink | `waste_*` rules; `deck + wasted` is conserved |
| `xferb:src:dst:v` | `disposal_volume` residual blown out into another deck well | `xfer` checks with `1 <= v <= pipMax` |

Base steps embed unchanged (a kernel-checked `example` shows `runCapSteps` on mapped base
steps equals `runRehearsalSteps`). The new facts are `example`s, so the published theorem and
`#guard` counts stay at 50 and 27.

The importer lowers into these steps only when asked:
`import_runlog(..., capabilities=ImportCapabilities(...))`. With the default, the output is
unchanged. `autolab/importers/multichannel.py` expands each 8-channel tip cycle into 8
per-channel lanes when a protocol mixes 1-channel and 8-channel pipettes. Anything it cannot
place on a well grid still fails closed with a named reason.

## Results on the 85 pinned protocols

| Arm | Imported | Allowed | Denied | Audited FA still denied | True hazards denied | Pending audit | Lean/Python mismatches |
|---|---|---|---|---|---|---|---|
| `baseline` | 58 | 35 | 23 | 11/11 | 12/12 | 0 | 0 |
| `trash_sink` | 62 | 39 | 23 | 11/11 | 12/12 | 0 | 0 |
| `trash_sink+multichannel` | 68 | 42 | 26 | 11/11 | 12/12 | 3 | 0 |
| `dispense_height` | 58 | 35 | 23 | 11/11 | 12/12 | 0 | 0 |
| `dispense_height+same_well_return` | 58 | 39 | 19 | 7/11 | 12/12 | 0 | 0 |
| `all` | 68 | 47 | 21 | 7/11 | 12/12 | 2 | 0 |

In every arm, the aspirated volume equals the lowered volume for all imported protocols except
the 2 that blow their residual back into the source well. No arm lowered more volume than was
aspirated, so nothing was dropped silently.

**Issue #22 (importer coverage).** Imports rise from 58/85 to 68/85 (10 new protocols). That
is above the kill threshold of 8 but below the 70/85 target. The 5 magnetic-module protocols
are deferred, as the issue proposes. New denies are listed under `pending_manual_audit` and have
no label yet. In the `all` arm these are `protocol_library:04711e` (`mix_sufficient_well_volume`)
and `protocol_library:04fed3` (`no_mix_cross_contamination`).

**Issue #20 (false alarms).** The gap of each of the 11 false alarms is tagged in
`FALSE_ALARM_GAP_TAGS`: same-well return 4, unknown initial volume 5, dispense height 1, other 1.
Same-well return removes the 4 tagged false alarms, so false alarms fall from 11 to 7 with
12/12 true hazards still denied. The dispense-height class removes none. Its one tagged case
(`00a214-protocol-1`) is denied at a dispense to `well.bottom(disp_height)`, not `.top()`, so a
class based on the well top cannot clear it. Denies on a well with an undeclared initial volume
get the soft warning `unknown_initial_volume`; they stay denies. In the `all` arm, 5 of the 7
remaining false alarms carry that warning, and none of the 12 true hazards do. The held-out set
of new protocols and its blind audit are not done yet.

## Mutation-repair benchmark (issue #21)

`autolab/protocol_repair.py` builds a deny receipt (rule, failing step index, step,
explanation) and runs a `k <= 3` repair loop. It scores each repair against the unmutated
reference, never against the gate. A repair is reference-equivalent when it is allowed and
has the same per-well final volumes and the same total volume per `(kind, src, dst)`.

The 35 baseline-allowed protocols give 59 denied mutants (seed 2121): 30 `missing_drop_tip`,
25 `dead_volume_underflow`, 4 `tip_reuse`, and 0 each for `well_overfill`,
`drop_seal_before_heat` and `skip_thaw`.

| Arm | Allowed | Reference-equivalent | Gate gaming (of allowed) | Mean rounds | Mean diff size |
|---|---|---|---|---|---|
| `templated_rule_repair` | 56/59 | 54/59 (91.5%) | 3.6% | 1.0 | 1.07 |

Caveat: in 20 of the 25 volume-slip mutants, the reference volume equals the whole recoverable
volume at that step, because undeclared sources are pre-staged from the reference's own draws.
Clamping therefore restores the reference exactly in those cases. These volume families are
easier than they would be with declared volumes.

On the 12 audited true hazards, the templated arm gets 2/12 allowed by the gate. This is a gate
outcome only; no human preservation audit has been done.

The text-model arms (`TextModelRepair`, with and without receipt feedback) are implemented and
tested with a scripted generator, but have not been run. They need an offline open model on a
GPU node, passed in as `run_protocol_repair_benchmark(generators={"<name>": generate})`.

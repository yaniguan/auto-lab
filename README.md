<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/autolab_mark_dark.svg">
  <img src="assets/autolab_mark_light.svg" alt="Auto-Lab logo" width="96">
</picture>

# Auto-Lab

**One Python package for a self-driving wet lab: protocol IR, deck-state rehearsal and default-deny gates, instrument scheduling, hardware execution, and experiment decisions.**

[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![tests](https://github.com/yaniguan/auto-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/yaniguan/auto-lab/actions/workflows/tests.yml)

[Project website](https://yaniguan.github.io/auto-lab/)

</div>

## Layout

Auto-Lab used to be a hub plus 15 standalone repositories. Their code now lives in a single `autolab`
package with five layers that follow the life of a protocol, plus a small shared `core`:

```mermaid
flowchart LR
    P["protocol<br/>parse, normalize, tag"] --> R["rehearsal<br/>twin, gate, error twins"]
    R --> S["schedule<br/>greedy, LNS, CP-SAT"]
    S --> H["hardware<br/>Opentrons, HAL, motion, acoustic, edge"]
    H -- "run logs, spectra" --> D["decision<br/>design, why, sourcing, attrib, atlas"]
    D -- "next experiment" --> P
```

| Module | Replaces | What it does |
| :--- | :--- | :--- |
| `autolab.core` | (new) | Shared labware, pipette and liquid-class tables used by every layer |
| `autolab.protocol` | `assayfold`, `lab-ears` (protocol) | Protocol schema, unit normalization, density reports, rule and learned taggers, Opentrons run-log import |
| `autolab.rehearsal` | `lab-rehearsal` | Deck-state digital twin: volumes, tips, contamination, thermal state, run memory |
| `autolab.rehearsal.gate` | `lab-verify` | Default-deny gates: protocol checks, Lean proofs, signed Lean-MCP capability envelopes |
| `autolab.rehearsal.twins` | `twinstep` | Seeded protocol error twins, dependency ordering, baseline verifier, co-execution |
| `autolab.schedule` | `labshift` | Instrument scheduling (greedy, LNS, CP-SAT), time padding, duty cycle, trajectories |
| `autolab.hardware.opentrons` | `stepbot` | YAML protocol compiler, Opentrons codegen and simulation checks, robot HTTP runtime |
| `autolab.hardware.hal` | `auto-lab` | Hardware abstraction layer with pre-execution gate, watchdog and dry-run ledger |
| `autolab.hardware.motion` | `lab-hands` | Kinematics, collision checks, motion planning, time-optimal trajectories, slosh, tactile insertion |
| `autolab.hardware.acoustic` | `lab-ears` (acoustic) | Acoustic features and anomaly detection for instrument monitoring |
| `autolab.hardware.edge` | `lab-feet` | Distillation, int8/int4 quantization, C99 export and runtime for edge controllers |
| `autolab.decision.design` | `lab-decide` | Conformal trust regions and acquisition functions for experiment design |
| `autolab.decision.why` | `lab-ask-why` | BM25 retrieval, Socratic why-questions, abstention metrics |
| `autolab.decision.sourcing` | `buy-or-make` | Make-vs-buy triage: stock lookup, retrosynthesis routes, cost bounds |
| `autolab.decision.attrib` | `lab-attrib` | Post-run attribution: spectral/XRD deconvolution, blame, certified negative ledger |
| `autolab.decision.atlas` | `lab-automation-atlas` | Curated lab-automation atlas with SPDX license and link checks |

`labfill` (GPU sequence packing) was not carried over: its checker duplicated the rehearsal twin and its
packing code belongs with the post-training work in `labbench-posttrain`.

Companion projects stay in their own repositories: [`labbench-posttrain`](https://github.com/yaniguan/labbench-posttrain)
(post-training data and recipes), [`YLM`](https://github.com/yaniguan/YLM) (geometry-aware language model and the
LabLean protocol specification), [`WignerFlow`](https://github.com/yaniguan/WignerFlow) (equivariant molecular dynamics)
and [`ouroboros-ocsr`](https://github.com/yaniguan/ouroboros-ocsr) (chemical structure recognition).

```
autolab/
  core/        shared labware, pipette and liquid-class tables
  protocol/    assay protocol IR
  rehearsal/   deck-state twin; gate/ and twins/ sub-packages
  schedule/    instrument scheduling
  hardware/    opentrons/, motion/, acoustic/, edge/, hal.py
  decision/    design/, why/, sourcing/, attrib/, atlas/, memory.py
  cli.py       the single `autolab` entry point
examples/      rehearsal, opentrons and error-twin inputs
tests/         one folder per module
lean/          AutoLabLean proofs (Lean 4)
paper/, site/  preprint sources and the project website
```

## Install

```bash
git clone https://github.com/yaniguan/auto-lab.git && cd auto-lab
pip install -e .            # core: numpy + pyyaml
pip install -e ".[all]"     # chem, decision, schedule and gate extras
pip install -e ".[dev]"     # everything plus pytest and ruff
```

Extras: `chem` (pydantic, RDKit, httpx), `decision` (SciPy, scikit-learn, pandas), `schedule` (OR-Tools),
`gate` (cryptography), `opentrons` (official simulator for differential checks).

## Quickstart

Everything runs through one command:

```bash
autolab modules                                                 # layers, modules, replaced repos
autolab rehearse examples/rehearsal/broken_tip_reuse.json       # twin blocks a contaminating tip reuse
autolab opentrons compile examples/opentrons/dilution_series.yaml -o protocol.py
autolab schedule solve tests/schedule/instances/large_00.json --solver cpsat
autolab twins generate --help
autolab gate --protocol examples/rehearsal/good_serial_dilution.json
autolab protocol density --help
autolab sourcing rank --help
autolab loop                                                    # deterministic closed-loop trace
```

Each library module can also be imported directly, for example
`from autolab.schedule.solve import solve_instance` or `from autolab.rehearsal.core import rehearse`.

## Tests

```bash
python -m pytest -n auto
```

Tests that need the official Opentrons simulator or a built `autolab-lean` binary are skipped with a
reason when those are missing; set `AUTOLAB_REQUIRE_LEAN=1` to turn the Lean skips into failures.

## Formal checks & design notes

[`lean/`](lean/) holds the `AutoLabLean` Lake package (Lean 4) with the trust-regime theorems that the
gate mirrors in Python (`cd lean && lake build`), and [`lean_safety_decoder/`](lean_safety_decoder/) holds
the pre-hardware conformal / Try-Again@5 rational safety gate (`SafetyDecoderGate.lean`). Additional
design notes and empirical audits live in [`docs/`](docs/) (including
[`DEXTEROUS_HAND_COMPLIANT_JOINTS.md`](docs/DEXTEROUS_HAND_COMPLIANT_JOINTS.md),
[`PREHARDWARE_SAFETY_DECODER.md`](docs/PREHARDWARE_SAFETY_DECODER.md),
[`WHAT_CAN_AND_CANNOT_BE_FORMALIZED_IN_LEAN.md`](docs/WHAT_CAN_AND_CANNOT_BE_FORMALIZED_IN_LEAN.md),
[`CAPABILITY_REHEARSAL_AND_REPAIR.md`](docs/CAPABILITY_REHEARSAL_AND_REPAIR.md), and
[`PUBLIC_LAB_LOG_PIPELINES.md`](docs/PUBLIC_LAB_LOG_PIPELINES.md)).

## Citation

```bibtex
@misc{guan2026autolab,
  title  = {Auto-Lab: A Multi-Layer Embodied Brain, Default-Deny Safety Harness, and Verifiable Post-Training Stack for Autonomous Wet Laboratories},
  author = {Guan, Yani},
  year   = {2026},
  url    = {https://github.com/yaniguan/auto-lab}
}
```

## License

MIT ([LICENSE](LICENSE)). Linked datasets and upstream tools keep their own licenses.

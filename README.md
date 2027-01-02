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
[![3D Sim-to-Real Studio](https://img.shields.io/badge/WebGL2_3D_Twin-55%2F55_Protocols_(1%2C760_MC)-0ea5e9.svg)](https://yaniguan.github.io/auto-lab/sim/)

[Project website](https://yaniguan.github.io/auto-lab/) · [**Launch 3D Sim-to-Real Digital Twin Studio (All 55 Protocols) ↗**](https://yaniguan.github.io/auto-lab/sim/)

<a href="https://yaniguan.github.io/auto-lab/sim/">
  <img src="assets/sim2real_3d_studio_55_protocols.png" alt="Auto-Lab WebGL2 Cook-Torrance GGX PBR 3D Sim-to-Real Digital Twin Studio across all 55 protocols" width="100%">
</a>

<sub><b>Interactive WebGL2 GGX-PBR 3D Sim-to-Real Digital Twin Studio</b> — click the preview above to explore all <b>55 / 55 protocols</b> across <b>7 families</b> (<code>1,760</code> Monte-Carlo hardware rollouts, Omniverse Replicator RGB-D/COCO sensor PIP, 96/384-well spatial tensor heatmaps, coupled ODE + 90% conformal bands, deterministic Python safety rule audit + opt-in <code>TwinJEPA</code> fault repair, and 1-click OpenUSD <code>#usda 1.0</code> export).</sub>

</div>

## 3D Sim-to-Real Digital Twin Studio (All 55 Protocols)

[`autolab.virtual_world`](autolab/virtual_world/) simulates **100% of the Auto-Lab protocol catalog (`55` protocols $\times$ `32` stochastic hardware Monte-Carlo trials = `1,760` continuous-time trajectories)** by coupling tapered-nozzle Hagen-Poiseuille air-cushion fluidics, Peclet convective-jet homogenization, A-stable Peltier/sample lumped thermodynamics, Fickian-Antoine cylindrical-headspace evaporation, Arrhenius/Hill/qPCR/Monod reaction kinetics, meniscus Beer-Lambert/Mie optical readouts, 10-substep symplectic cylindrical Bessel `(1,1)` free-surface slosh under `ZVD` input shaping, `14-DoF` Microduck wet-floor `LIPM-ZMP` locomotion (`ONNX W8A8` `0.075 ms` + `STS3215` `120 B` `SYNC_WRITE`), and deterministic Python safety rule auditing (`audit_protocol`, `audit_backend="python_rule_check"`) + opt-in `TwinJEPA` repair:

| Protocol Family | Count | MC Rollouts | Mean Assay $Z'$ (unclipped) | Mean $\%CV$ | Max Bessel $\eta / h$ | Python Rule Audit / `TwinJEPA` Outcome |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **I. Biochemical Twins** (`examples/twins/*.json`) | `24` | `768` | `0.929` | `1.34%` | `0.068` | `24 / 24` RULE GO |
| **II. Opentrons OT-2 & Flex** (`YAML` + JSON `v6/v7/v8`) | `9` | `288` | `0.906` | `1.65%` | `0.063` | `9 / 9` RULE GO |
| **III. Fault Rehearsal** (`examples/rehearsal/*.json`) | `6` | `192` | `0.830` (`1` `< 0.5`) | `1.35%` | `0.068` | `5 / 5` Faults Repaired (`1 / 1` Valid GO) |
| **IV. Multi-Instrument Workcell Campaigns** (`labshift`) | `11` | `352` | `0.930` | `1.60%` | `0.174` | `11 / 11` RULE GO |
| **V. Protein Purification Bioprocess** (`Ni-NTA IMAC`, `mAb Protein-A`) | `2` | `64` | `0.937` | `1.55%` | `0.181` | `2 / 2` RULE GO |
| **VI. Chemputer XDL & Materials SDL** (`Suzuki`, `AuNP LSPR`) | `2` | `64` | `0.928` | `1.64%` | `0.091` | `2 / 2` RULE GO |
| **VII. Embodied Full-Loop Sim-to-Real** (`OT-Flex -> Microduck -> Dual-UR5e`) | `1` | `32` | `0.947` | `1.14%` | `0.193` | `1 / 1` RULE GO (`ZMP >= 22.4 mm`) |
| **Total / Catalog Aggregate** | **`55`** | **`1,760`** | **`0.9152`** | **`1.457%`** | **`0.1932` (`< 1.0`)** | **`55 / 55` Safe (`0` Post-Shield Violations, re-audited)** |

> **Metric transparency note:** The former $Z'$-factor clipping bounds (`[0.64, 0.96]` and `[0.72, 0.95]`) and the literal `0.9912` dose-response $R^2$ fallback / `0.88` floor were removed. Unclipped $Z'$ exposes `1 / 55` protocol below `0.5` (`rehearsal/broken_out_of_range` at `Z' = 0.4123`, lowering the catalog mean from the clipped `0.9206` to `0.9152`), and dose-response $R^2$ is computed unclipped only for the `5 / 55` protocols spanning a concentration series (mean `0.9821`) and reported as `null` for the remaining `50 / 55`.

- **Live WebGL2 3D Studio**: [`https://yaniguan.github.io/auto-lab/sim/`](https://yaniguan.github.io/auto-lab/sim/) (also embedded live on the [project homepage](https://yaniguan.github.io/auto-lab/))
- **Rebuild locally**: `python scripts/build_protocol_sim_studio.py` -> writes [`docs/sim_studio/index.html`](docs/sim_studio/index.html) and [`site/sim/index.html`](site/sim/index.html)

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
| `autolab.virtual_world` | (new) | OpenUSD / Isaac Sim 14-DoF Microduck SIL, coupled 55-protocol multi-physics engine, WebGL2 PBR 3D Studio |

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
  hardware/      opentrons/, motion/, acoustic/, edge/, hal.py
  decision/      design/, why/, sourcing/, attrib/, atlas/, memory.py
  virtual_world/ OpenUSD URDF/SimReady scene builder, 55-protocol multi-physics & Sim-to-Real engine
  cli.py         the single `autolab` entry point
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
[`CAPABILITY_REHEARSAL_AND_REPAIR.md`](docs/CAPABILITY_REHEARSAL_AND_REPAIR.md),
[`PUBLIC_LAB_LOG_PIPELINES.md`](docs/PUBLIC_LAB_LOG_PIPELINES.md), and
[`LABATLAS_INTEGRATION.md`](docs/LABATLAS_INTEGRATION.md)).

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

# LabAtlas integration: planner coverage and execution-vs-evidence scoring

[LabAtlas](https://github.com/CSU-JPG/LabAtlas) ([paper](https://arxiv.org/abs/2612.35038), Apache-2.0)
benchmarks embodied agents on 45 simulated experiments across 8 disciplines and 10 robotic platforms. Trials
run in NVIDIA Isaac Sim 6.2 inside Harbor containers, and a private verifier scores 353 physical execution and
observation criteria. The paper reports an execution-evidence gap: agents often complete the physical
operations but miss a required observation.

`autolab.integrations.labatlas` connects Auto-Lab to LabAtlas in four ways:

1. loads the 45 tasks (id, name, discipline, instruction, ordered criteria) from an external checkout;
2. runs Auto-Lab's own deterministic protocol parsers on each instruction and reports how much they
   understand (planner coverage);
3. launches LabAtlas trials through the external `labatlas` CLI on a GPU host, or prints the command and
   checks prerequisites with `--dry-run`;
4. scores per-criterion outcomes separately for execution and for observational evidence, and applies the
   same split to Auto-Lab's own step-level evaluation.

What it does not do: Auto-Lab plans wet-lab liquid-handling protocols and has no Isaac Sim robot controller.
It does not execute LabAtlas physics, and no LabAtlas trial was run for this integration (see
[Execution harness](#execution-harness)).

## Pin and setup

The pin lives in one place, [`autolab/integrations/labatlas/pin.py`](../autolab/integrations/labatlas/pin.py):

| Item | Value |
| :--- | :--- |
| LabAtlas repository | `https://github.com/CSU-JPG/LabAtlas` |
| Tag / commit | `v0.1.0` / `18bf059d4edd5a1cf1ab28050ed727d0aee459bd` |
| Published trials | Hugging Face dataset `CSU-JPG/LabAtlas`, revision `6b4503aded38d77d74878a496420d48ccc308f78` |
| Runtime pinned by LabAtlas | Harbor 0.23.0, Isaac Sim 6.2.0 (`labatlas-isaac:6.2.0`) |

LabAtlas is not vendored. Clone it next to Auto-Lab and point `LABATLAS_ROOT` at it:

```bash
git clone https://github.com/CSU-JPG/LabAtlas.git
git -C LabAtlas checkout 18bf059d4edd5a1cf1ab28050ed727d0aee459bd
export LABATLAS_ROOT=$PWD/LabAtlas
```

Every command that reads the checkout verifies `HEAD` against the pinned commit and refuses another commit
unless `--allow-unpinned` is given. Loading checks 45 tasks and 353 criteria, and that each task's
`test_points` in `simbench/config/atlas_tasks.json` equals its number of criteria. The integration reads
only `simbench/config/atlas_tasks.json`, `tasks/<task>/instruction.md` and
`tasks/<task>/environment/sim/benchmark.json`.

To score the published trials, download the per-trial `result.json` files (about 650 bytes each, 405 files)
from the dataset at the pinned revision. Arrange them as `<task_dir>/<model>/result.json`, then pass that
directory with `--runs` or `LABATLAS_RUNS`. Each file carries `task_id`, `model`, `succeeded`, `passed`,
`total` and `checkpoints: [{id, outcome}]` with outcome `passed`, `failed` or `blocked`.

## Commands

```bash
python -m autolab.integrations.labatlas list                    # 45 tasks, criteria counts, pinned commit
python -m autolab.integrations.labatlas plan 027                # Auto-Lab plan + coverage for one task
python -m autolab.integrations.labatlas plan --all [--json]     # coverage over all 45 instructions
python -m autolab.integrations.labatlas classify                # classification vs paper totals and checkout ids
python -m autolab.integrations.labatlas score --runs DIR        # execution-vs-evidence scoring of published trials
python -m autolab.integrations.labatlas score --evidence scoring_evidence.json --task 003_lever_balance
python -m autolab.integrations.labatlas run 003 --dry-run       # exact command + prerequisite checks, no Docker needed
python -m autolab.integrations.labatlas run 003 --dry-run --probe-vulkan  # also run short GPU container Vulkan 1.1 check
python -m autolab.integrations.labatlas run 003                 # Oracle replay on a prepared GPU host
python -m autolab.integrations.labatlas run 003 -a codex -m openai/<model> -r high
python -m autolab.integrations.labatlas autolab-eval            # split of Auto-Lab's own committed examples
python -m autolab.integrations.labatlas profile --results-dir results/labatlas_a6000_a2 [--json]  # phase timing breakdown
python -m autolab.integrations.labatlas report --runs DIR       # regenerate results/labatlas_execution_evidence.{json,md}
```

Importing `autolab.integrations.labatlas` loads only the pin module. Parsers, scoring and the harness are
imported when a command needs them.

## Scoring definitions

A criterion is met only when its outcome is `passed`. `failed`, `blocked` (LabAtlas's marker for an unmeasured
or ordered-out step) and missing criteria all count as not met. Criteria are grouped by evidence type:

| Group | Evidence types |
| :--- | :--- |
| Execution | object handling, apparatus control, sample processing |
| Observation (evidence) | process response, quantitative readout |

Per trial the scoring reports:

- complete success: every criterion met;
- execution success, defined twice as in the paper: all handling and control criteria met (H+C), and all
  handling, control and sample-processing criteria met (H+C+SP);
- observation (evidence) success: every observation criterion met, defined only for tasks with at least one
  observation criterion;
- criterion pass fractions per evidence type and group;
- the gap: execution success (either definition) while at least one observation criterion is missed. It is
  computed over protocols that contain both execution and observation criteria.

The same scoring accepts three result shapes: the dataset `result.json`, the verifier's
`scoring_evidence.json` (`{criterion_id: {"passed": bool, "evidence": {...}}}`), and the published-run
`scoring_evidence.json` (`{"reward": r, "scoring_checks": {...}}`). Results from a local GPU run are
therefore scored exactly like the published ones.

`all()` over an empty set is true, so in a protocol with no handling or control criteria every trial has
H+C success. Under this repository's labels, five tasks (030, 034, 036, 038, 039) have only
sample-processing and observation criteria. The report includes a variant that leaves those out. Two tasks
(018, 025) have only observation criteria under these labels, so they fall outside the gap scope.

## Classification caveat

The paper counts 123 object-handling, 68 apparatus-control, 67 sample-processing, 41 process-response and 54
quantitative-readout criteria, but it does not publish which criterion has which label. Neither the
repository, the dataset nor the website contains them. This repository therefore ships its own classification
in
[`autolab/integrations/labatlas/data/criterion_classification.json`](../autolab/integrations/labatlas/data/criterion_classification.json):
one label per criterion id, with a one-line rationale written from the public criterion description. **It is
not the official LabAtlas labelling**, and every gap number below depends on it.

The labelling rules:

- object handling: grasping, lifting, carrying, placing, seating, inserting (including plugs into sockets),
  swapping, returning or releasing an object, tool or vessel, and withdrawing hands after a manipulation;
- apparatus control: buttons, knobs, dials, selectors, switches, valves, lids, doors, latches, locks, scale
  markers, focus and carriage positions;
- sample processing: dosing, pouring, pipetting, dissolving, stirring, mixing, rinsing, draining,
  centrifuging, incubating, flame-cleaning, and metering material to a prescribed amount (for example
  "measure 47 mL of water");
- process response: watching a dynamic or qualitative response over a window (motion, settling, wave
  pattern, colour, emission, inflation, reaction) where no reported number is the core requirement;
- quantitative readout: a numeric reading that is an outcome of the experiment (balance, meter, needle,
  period, extension, displaced volume), or a reported or calculated value.

Totals compared with the paper:

| Evidence type | This repository | Paper |
| :--- | ---: | ---: |
| Object handling | 101 | 123 |
| Apparatus control | 89 | 68 |
| Sample processing | 82 | 67 |
| Process response | 33 | 41 |
| Quantitative readout | 48 | 54 |
| Observation total | 81 | 95 |

The totals disagree. This repository labels 21 more criteria as apparatus control and 22 fewer as object
handling. A likely cause is that lids, doors, latches and scale markers are counted as object handling in the
paper, but that cannot be confirmed. It also labels 14 fewer criteria as observation. From the totals alone,
at most 317 of the 353 labels can agree with the official ones. The labels were not adjusted to hit the
paper's totals.

## Measured results

All numbers come from [`results/labatlas_execution_evidence.json`](../results/labatlas_execution_evidence.json),
rendered as [`results/labatlas_execution_evidence.md`](../results/labatlas_execution_evidence.md). The
per-system table and the per-discipline breakdown are there.

Published trials (9 systems x 45 tasks = 405 trials, repository classification):

| Measure | Value |
| :--- | ---: |
| Complete success | 91/405 (22.5%) |
| Execution success, H+C | 174/405 (43.0%) |
| Execution success, H+C+SP | 122/405 (30.1%) |
| Evidence success (tasks with observation criteria) | 97/351 (27.6%) |
| Execution criteria met | 907/2448 (37.0%) |
| Observation criteria met | 279/729 (38.3%) |
| Recomputed complete success agrees with published `succeeded` | 405/405 |

Gap, compared with the paper:

| | This repository | Paper |
| :--- | ---: | ---: |
| Protocols with both execution and observation criteria | 37 | 34 |
| Met all H+C criteria, missing at least one observation | 59/142 (41.5%) | 24/81 (29.6%) |
| Also met all SP criteria, missing at least one observation | 17/98 (17.3%) | 14/70 (20.0%) |
| H+C variant excluding protocols with no H/C criteria | 22/97 (22.7%) | not reported |

The qualitative finding reproduces: many trials that complete the operations still miss required evidence.
The exact numbers do not. The H+C denominators differ most (142 against 81), which suggests the paper scoped
or labelled the handling and control criteria differently. Without the official labels this cannot be
resolved.

Auto-Lab planner coverage over the 45 instructions (353 numbered steps):

| Measure | Value |
| :--- | ---: |
| Steps whose every clause compiles to a known ProtoIR v1 op | 27 |
| Steps partially recognized | 63 |
| Steps left unparsed (every clause `manualTacit`) | 263 |
| Clauses recognized | 97/643 |
| Tasks whose criteria require observation (repository labels) | 39 |
| ...whose plan contains an explicit observation or measurement step | 25 |
| ProtocolDAG parses (offline backend) that verified | 30/45 |
| DAG nodes with a recognized op / defaulted to `incubate` | 84 / 596 |

The parsers were built for wet-lab liquid handling. Most LabAtlas steps are robot manipulation of physics
apparatus (lift a mass, turn a knob, raise a gate), and Auto-Lab leaves them unparsed. Of the 39 ProtoIR v1
`observeUntil` ops, many come from "wait until ..." phrasing rather than a measurement. The compiler also
mis-segments some text. In task 027 step 2, its clause splitter breaks "5.00 mL" at the decimal point, and
the fragment "00 mL sample is drawn." compiles to a 0-second incubation (`inc`). These are parser outputs,
reported as they are.

## Planner adapter

[`planner.py`](../autolab/integrations/labatlas/planner.py) uses only deterministic offline parsers:

- `autolab.protoir_v1.compile_nl_to_protoir_v1` on each numbered step in the protocol section (the text before
  the first `##` heading). A clause compiled to `manualTacit` is unparsed. `observeUntil` and `separatePhase`
  are observation ops.
- `autolab.llm_dag_parser.LLMProtocolDAGParser` with `HybridDiscourseDAGBackend` passed explicitly. The live
  LLM backends are never selected, even if API keys are set. That backend has no incubate keyword and assigns
  `incubate` to every clause that matches no operation pattern, so `incubate` nodes count as defaulted.
  `measure` nodes are observation nodes.
- `autolab.protocol.rule_parser.parse_quantities` for quantities.

The "observation cue" count (119 of 353 steps) is a keyword heuristic over the instruction text (observe,
watch, record, read, measure, compare, report). It is used only for contrast with the plan.

## Execution harness

[`harness.py`](../autolab/integrations/labatlas/harness.py) wraps the external `labatlas` CLI:

- Oracle replay: `labatlas run -t <id> -a oracle`
- Codex: `labatlas run -t <id> -m <provider/model> -r <effort>`
- other Harbor agents: `labatlas run -p tasks/<task_dir> -e docker -a <agent> -m <model>`

The command runs inside the checkout. After the run, the newest
`output/harbor/<task_dir>/**/published/scoring_evidence.json` is collected and scored with the split above.

GPU requirements (from LabAtlas `docs/setup.md`): Linux x86-64, an **NVIDIA RTX GPU with RT cores** (Isaac Sim
6.2 requirement), Docker with Compose v2, NVIDIA Container Toolkit with CDI, the Harbor 0.23.0 venv at
`.tools/harbor-0.23.0/venv`, the images built by `docker/build.sh` (`labatlas-isaac:6.2.0` and a
`labatlas-agent:*` image), assets staged with `scripts/prepare_assets.py`, and
`LABATLAS_GPU_DEVICE` / `LABATLAS_ACCEPT_ISAAC_EULA=Y`.

### NVIDIA driver, GL/Vulkan libraries, and CDI refresh (driver 580.x and older)

Isaac Sim 6.2.0 was tested against NVIDIA driver `595.58.03`. On hosts running an older driver series (such
as `580.105.08` on Ubuntu server images where only compute packages are installed by default), `nvidia-ctk cdi list`
can still report `nvidia.com/gpu=0`, yet the Isaac Sim container exits after ~50 s with:

```text
[Error] [omni.rtx] VkResult: ERROR_INCOMPATIBLE_DRIVER
[Error] [omni.rtx] vkCreateInstance failed. Vulkan 1.1 is not supported, or your driver requires an update.
```

To fix this, install the NVIDIA GL/Vulkan userspace package matching your host driver version and regenerate
the NVIDIA CDI specification so `nvidia_icd.json` and `libGLX_nvidia.so.*` are mounted into the container:

```bash
sudo apt-get update && sudo apt-get install -y libnvidia-gl-580-server  # match your installed driver series
sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
```

`run --dry-run` checks the host NVIDIA driver version against `595.58.03` (`nvidia_driver`, warning on older
drivers with the remediation command) and statically inspects `/etc/cdi/nvidia.yaml` (`nvidia_vulkan_cdi`)
for Vulkan ICD (`nvidia_icd.json`) and GL library (`libGLX_nvidia`) mounts without starting any container.
Pass `--probe-vulkan` (enabled automatically for non-dry-run launches) to start a short container on the
configured GPU and verify `vkCreateInstance` with Vulkan 1.1 before launching a full trial.

`run --dry-run` prints the exact command and checks each static prerequisite without starting anything. It works on
any machine. A GPU whose name does not match a known RT-core family is reported as a warning, not a failure.
On the machine used for this integration (no Docker, no NVIDIA GPU, no Harbor venv, no staged assets),
`run 003 --dry-run` printed `labatlas run -t 003 -a oracle` and reported all of these prerequisites as
missing. **No LabAtlas trial, Oracle or model, was executed.** `score --evidence` scores an existing
`scoring_evidence.json` on CPU.

## Policy adapter for OpenAI-compatible endpoints

LabAtlas documents a custom-agent path in its `docs/setup.md`: implement Harbor's `BaseAgent`
and control the simulator through `simbench.client.RobotClient` inside the agent container.
Harbor agents other than Codex are started with the native form
`labatlas run -p tasks/<task_dir> -e docker -a <agent> -m <model>`, and Harbor 0.23.0 loads
`-a module:Class` as an import path. This was checked on CPU by installing Harbor 0.23.0 and
loading `autolab.integrations.labatlas.policy_agent:LabAtlasOpenAIPolicyAgent` through
`harbor.utils.import_path.import_class`; the class is a `BaseAgent` subclass.

- [`policy.py`](../autolab/integrations/labatlas/policy.py) holds the observe-then-act loop.
  Each turn the model receives the task instruction, the robot spec, robot state without images,
  and status, plus camera images when `LABATLAS_POLICY_VISION=1` and the served model accepts
  images. It replies with one JSON object naming one `RobotClient` call (`observe`, `submit`,
  `ik`, `fk`, `inspect_camera`, `status`, `spec`, `reset`, `finish`). Replies that do not parse,
  or calls with malformed arguments, are counted and returned to the model as an error message.
  The model is called through `POST {base_url}/chat/completions`, which vLLM serves.
- [`policy_agent.py`](../autolab/integrations/labatlas/policy_agent.py) is the Harbor agent. It
  runs on the Harbor host and executes one `RobotClient` call at a time inside the agent
  container with `environment.exec`, so the container needs no network route to the model
  endpoint. It writes `policy_loop.jsonl` and `policy_stats.json` (model requests, robot calls,
  parse failures, invalid calls, robot errors, token counts) to the trial's agent log directory.

This is a fixed observe-then-act loop, not a coding agent that writes and runs its own control
scripts, so its scores are not comparable with the coding agents in the LabAtlas paper.

```bash
# print the command for one task or all 45 (three-digit task ids 001..045)
python -m autolab.integrations.labatlas policy-command 003 --model Qwen/Qwen3-VL-8B-Instruct --base-url http://127.0.0.1:8000/v1
python -m autolab.integrations.labatlas policy-command all --model <served-model> --base-url http://127.0.0.1:8000/v1 [--vision]

# on the prepared LabAtlas host, from the LabAtlas checkout, with the model served by vLLM
PYTHONPATH=/path/to/auto-lab LABATLAS_POLICY_BASE_URL=http://127.0.0.1:8000/v1 \
LABATLAS_POLICY_MODEL=<served-model> \
labatlas run -p tasks/003_lever_balance -e docker \
  -a autolab.integrations.labatlas.policy_agent:LabAtlasOpenAIPolicyAgent -m <served-model>
```

`tests/integrations/test_labatlas_policy.py` runs on CPU with a fake robot and a local HTTP
server standing in for the endpoint: parsing, call validation, the loop, vision and text
message formats, the HTTP client, the container command against a stub `simbench.client`, the
Harbor agent wrapper through a fake `environment.exec`, and the `policy-command` output.
No LabAtlas trial with this adapter has been run.

## Auto-Lab's own evaluation

[`autolab_eval.py`](../autolab/integrations/labatlas/autolab_eval.py) provides
`score_step_outcomes(steps, step_ok)`. It splits per-step verdicts into operation steps (execution) and
`read`/`measure` steps (evidence); a verdict of `None` (not evaluated) never counts as met. It is applied to
two committed example sets:

- `examples/twins/*.json` (24 protocols, 25 `read` steps) with the error-twin baseline verifier
  `predict_multi_errors`, clean and under every single-step deletion (the exhaustive form of the
  `missing_step` error twin). Clean: 24/24 execution success, 24/24 evidence success, 0 flagged. Deleting a
  `read` step gives a protocol with execution success and missing evidence in 25/25 variants; the verifier
  flags 24 of them (96.0%). Deleting an operation step is flagged in 69/259 variants (26.6%). The one
  unflagged deletion is `kinetic_wash_reprobe` step 7, its second `read`; the protocol still has an earlier
  read.
- `examples/rehearsal/*.json` (6 micro-step protocols) with the deck-state rehearsal `rehearse` + `verify`:
  1/6 approved and with execution success. None of them has an observation step.

The deck-state rehearsal produces no observation evidence: `autolab.rehearsal.adapters.from_twinstep` drops
`read` steps, and the rehearsal examples contain none.

## Tests

`tests/integrations/test_labatlas.py` runs on CPU without LabAtlas. It uses a small fixture checkout written
for the tests, synthetic trial results, and the committed classification and results. It checks:

- every criterion carries exactly one valid label with a rationale;
- the committed results are internally consistent and the Markdown matches the JSON;
- result parsing for all three shapes, and the scoring and gap arithmetic;
- the planner on an invented instruction;
- dry-run and prerequisite checks with stubbed `which`/subprocess, and that the package import stays lazy.

Five tests need external data and skip cleanly without it. With `LABATLAS_ROOT` set they check the pin, the
353 criterion ids against the classification, and the planner numbers. With `LABATLAS_RUNS` set they
recompute the published-run numbers.

## Attribution

LabAtlas is Copyright 2026 LabAtlas Authors and licensed under the Apache License 2.0. This repository
commits only the LabAtlas task directory names and criterion identifiers, inside the classification file.
They sit next to a [NOTICE](../autolab/integrations/labatlas/data/NOTICE) naming the source repository,
commit and dataset revision, and a copy of the
[Apache-2.0 license](../autolab/integrations/labatlas/data/LICENSE-LabAtlas-Apache-2.0.txt). No LabAtlas
source code, scenes, assets, instructions, criterion descriptions or per-trial files are included. The
aggregate results were computed from the published trials of dataset `CSU-JPG/LabAtlas` (Apache-2.0) at
revision `6b4503aded38d77d74878a496420d48ccc308f78`.

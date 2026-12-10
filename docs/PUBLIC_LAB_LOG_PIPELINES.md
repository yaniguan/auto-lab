# Unified 8-Family Public Lab-Log Pipelines (`autolab.log_pipelines`)

`autolab/log_pipelines.py` provides the zero-dependency (`Python >= 3.10` standard library) schema registry, automatic log-family classifier, fail-closed SPDX license & benchmark contamination gate, and `autolab-log-envelope/v1` router across all 8 public laboratory operation-log families in the 7-layer Auto-Lab stack.

## 8 Public Lab-Log Families & Target Auto-Lab Pipelines

| # | Family ID | Layer | Target Repo | Target Pipeline Module | Split Group Key | Verified Public Datasets (SPDX License) |
|---|---|---|---|---|---|---|
| 1 | `robot_runlog` | `L1` | `stepbot` | `stepbot.log_pipeline` | `run_id` | `Opentrons/opentrons` (`Apache-2.0`), `PlateShuttle` `10.5281/zenodo.15357369` (`MIT`) |
| 2 | `protocol_git_history` | `L3` | `twinstep` | `twinstep.history_pipeline` (`+ posttrain.execution_log_pipeline`) | `protocol_lineage_id` | `Opentrons/opentrons` Git patches (`Apache-2.0`), `ScienceAgentBench` (`MIT`), `HAL` (`MIT`), `BioProBench ERR` (`CC-BY-NC-4.0`, gated) |
| 3 | `workcell_xdl_log` | `L5` | `labshift` | `labshift.operation_log_pipeline` | `workflow_or_campaign_id` | Cronin Chemputer XDL & hardware graphs `10.5281/zenodo.15080399` (`CC-BY-4.0`), `alabos` (`MIT`), `AD-SDL/wei` (`MIT`), `Bluesky` (`BSD-3-Clause`) |
| 4 | `eln_reaction_history` | `L4` | `lab-rehearsal` | `lab_rehearsal.eln_log_pipeline` (`+ assayfold.log_pipeline`) | `reaction_or_sample_ancestry_id` | Chemotion Files `10.5281/zenodo.10577628` & `10890293` (`CC-BY-4.0`), Chemotion Repository API (`CC-BY-SA-4.0`), ORD (`CC-BY-SA-4.0`) |
| 5 | `sdl_campaign_log` | `L6` | `lab-decide` | `lab_decide.campaign_log_pipeline` | `campaign_id` | Thin-Film SDL `10.5281/zenodo.16901298` (`CC-BY-4.0`), KIST Autonomous AuNP `10.5281/zenodo.17786205` (`CC-BY-4.0`), `ScatterLab` (`Apache-2.0`) |
| 6 | `synthesis_attribution_log` | `L4` | `lab-attrib` | `lab_attrib.synthesis_log_pipeline` | `synthesis_job_id` | Autonomous AuNP + UV-Vis `10.5281/zenodo.17786205` (`CC-BY-4.0`), `A-Lab` / `alabos` dosing + XRD (`CC-BY-4.0`) |
| 7 | `human_manipulation_log` | `L1` | `lab-hands` | `lab_hands.action_log_pipeline` | `participant_or_protocol_id` | WLP Corpus (`Apache-2.0`), `FineBio` `10.1007/s11263-025-02523-2` (`LicenseRef-FineBio-NC`, gated) |
| 8 | `bioprocess_telemetry_log` | `L0` | `lab-feet` | `lab_feet.bioprocess_log_pipeline` (`+ acoustic.instrument_log_pipeline`) | `batch_or_machine_id` | `IndPenSim` `10.17632/pdnjz7zz5x.1` (`CC-BY-4.0`), `indpensim-bench` `10.5281/zenodo.24544536` (`Apache-2.0`), `Penicillium` `10.5281/zenodo.24375106` (`MIT`), UCI Gas Drift `10.24432/C5RP6W` (`CC-BY-4.0`), DCASE 2023 (`CC-BY-4.0`) |

## Fail-Closed Governance Rules

1. **Unlicensed Exclusion (`UnlicensedLogSourceError`)**: Missing/`UNASSERTED` licenses and `Opentrons/Protocols` scrapes are rejected unconditionally.
2. **Non-Commercial Gate (`NonCommercialLogBlockedError`)**: `LicenseRef-FineBio-NC` and `CC-BY-NC-4.0` datasets are excluded and blocked when `commercial_only=True` unless the caller explicitly opts into `allow_non_commercial=True` for academic benchmarking.
3. **Evaluation Holdout & Canary Gate (`EvalOnlyLogBlockedError`)**: `purpose_tag="eval_only"`, evaluation-only benchmarks (`LAB-Bench`, `ChemBench`, `ScienceBench`, `SuperGPQA`, `BixBench`, `ether0-benchmark`), and canary GUID strings are blocked from training routing.
4. **Canonical Envelope Integrity (`EnvelopeValidationError`)**: Every routed `autolab-log-envelope/v1` packet seals `payload_sha256` over canonical JSON/UTF-8 bytes and verifies `(log_family, target_repo, target_module)` consistency.

## CLI Usage

```bash
python -m autolab.log_pipelines --list-families
python -m autolab.log_pipelines --list-datasets
python -m autolab.log_pipelines --detect path/to/sample_log.json
python -m autolab.log_pipelines --route path/to/sample_log.xdl --license CC-BY-4.0
```

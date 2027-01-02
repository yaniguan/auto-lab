# Auto-Lab Ecosystem GPU Run Inventory

Complete inventory of GPU experiments, reported results, and reproducibility status across `yaniguan/auto-lab` and all 19 `auto-lab` sub-repositories.

## 1. Packaged in `repro/` (10 Jobs)

| Job | Source Repo | Hardware | Status | Reproducible Today |
|---|---|---|---|---|
| A1: LabAtlas setup + task 003 | `auto-lab` + `CSU-JPG/LabAtlas` | 1x RTX A6000 | Complete | Yes (with Isaac Sim container) |
| A2: LabAtlas 44-task oracle replay | `auto-lab` + `CSU-JPG/LabAtlas` | 1x RTX A6000 | Complete | Yes (with Isaac Sim container; `sitecustomize.py` fixed) |
| A3: LabDojo Qwen3-1.7B LoRA SFT -> GRPO | `labbench-posttrain` + `LabDojo` | 1x RTX A6000 | Complete | Yes (retrains from pinned commits; original LoRA adapters lost) |
| B1: WignerFlow argon r109 rescoring | `WignerFlow` | 1x RTX A6000 | 17/24 rows (rc=75) | Partial (needs `wf_b1_inputs.tar` 1.61 GB from Hoffman2/Drive for full 17/24; public smoke check works out of box) |
| B11: Interleaved varlen Operator SFT -> GDPO | `labbench-posttrain` | 1x RTX A6000 | Complete + 1792 reeval | Yes (code + PR #107 patch + all 9 ckpts on Release `repro-gpu-v1`) |
| Showcase: Auto-lab scientist checkpoints (`Qwen3-4B`) | `labbench-posttrain` (`4c614ef`) | 1x H100 80GB | Running (`pilot_sft`) | Yes for setup/data/training (archive-only dataset); final reference metrics pending completion |
| Ouroboros-OCSR: Parameter-matched C8 steerable CNN (`v0.2.0-mit`) | `ouroboros-ocsr` | 1x V100 / A6000 | Complete | Yes for evaluation of the released checkpoints (MIT code vendored; MIT weights on Release `v0.2.0-mit`); the exact training-set build command was not recorded |
| YLM v0: Equivariant dipole/force prediction (MatSciBERT/MiniLM) | `YLM` | 1x V100 / A6000 | Complete | Yes (MIT code vendored; v0 checkpoints + HF revisions pinned) |
| Twinstep: Naive padding vs protocol-boundary sequence packing | `twinstep` | 1x RTX 2080 Ti | Complete | Partial (`structured_multistage` suite exact; `open_protocols` and `all_protocols_heterogeneous` depend on an open-protocol corpus whose contents were not recorded) |
| Lab-Ears: Zero-leakage SciBERT + BIOES CRF on WLP | `lab-ears` | 1x NVIDIA L40S | Complete | Yes (MIT code vendored; WLP commit + SciBERT HF SHA pinned) |

## 2. Unpackaged GPU Runs Across Sub-Repositories (`pending`)

| Sub-Repo | GPU Runs Behind Reported Results | Where Code / Data / Results Live | Reproducible Today | Packaging Status |
|---|---|---|---|---|
| `WignerFlow` | Argon full retrain & `B_S3a` seeds; NaCl; MD17; CALiSOL; PLB binding; solvation top-15; GPU speed & profiling | `slurm/*.sbatch`, `colab/*.ipynb`, `checkpoints/`, `results/{argon,nacl,pure_md_md17,calisol,binding_plb,solvation_top15,speed_gpu,profiling}`, release `v0.1.0` | Partial (Colab/Slurm scripts in repo; some checkpoints on Drive/Hoffman2) | `pending` |
| `labbench-posttrain` | Earlier alignment, multimodal packing, protocol reasoning, reward ablation, scientist/operator runs | `results/{align,multimodal_packed,posttrain,protocol_reasoning,reward_ablation,scientist_operator}`, `docs/EXECUTION_LOG_POSTTRAIN_PIPELINE.md` | Partial (code + result JSONs in repo; older checkpoints not on releases) | `pending` |
| `YLM` | Generative v0 (`Qwen-0.5B`), pretrain ablations, chem semantic QA, interface generalization | `colab/*.ipynb`, `checkpoints/generative_v0`, `results/{generative_qwen05b_v0,generative_qwen05b_optC_sup,chem_semantic_qa,interface_generalization,lab_token_factory}` | Mostly yes (v0 encoder packaged; generative runs still pending) | `pending` |
| `ouroboros-ocsr` | Stereo/PMC fine-tuning, GRPO pass@k, edge distill/quantize | `colab/*.ipynb`, `benchmarks/{finetune-v2-oct30,frozen-test-v2,grpo-passk,grpo-verifier,edge-distill,edge-quantize,hpc-20260930}`, releases `v0.2.0`, `v0.1.0-alpha` | Mostly yes (parameter-matched C8 study packaged; remaining runs pending) | `pending` |
| `lab-ask-why` | SciFact neural GPU benchmark; formal papers hallucination origin GPU study | `results/wave8_scifact_gpu_results.json`, `results/formal_papers_hallucination_gpu.json`, `scripts/` | Partial (SciFact auto-downloads CC BY-NC 2.0; needs pinned `run.sh`) | `pending` |
| `lab-ears` | DCASE 2023 ConvNeXt acoustic anomaly detection GPU run | `results/dcase2023_convnext_gpu.json`, `scripts/train_dcase_gpu.py` | Partial (WLP SciBERT packaged; DCASE Zenodo audio run pending) | `pending` |
| `labfill` | GPU FlashAttention / FlexAttention variable-length plate-packing benchmark | `benchmarks/run_gpu_flash_flex.py`, `benchmarks/results/gpu_2026-11-28.json` | Yes (self-contained benchmark script; needs `repro/` wrapper) | `pending` |
| `lab-feet` | Edge distillation & quantized runtime benchmarks; Isaac Sim MicroDuck tutorial | `benchmarks/results/`, `docs/ISAAC_SIM_MICRODUCK_TUTORIAL.md`, `scripts/` | Partial (needs pinned `run.sh` + Isaac Sim container pinning) | `pending` |
| `lab-hands` | Isaac Sim SimReady manipulation tutorial; SE(3) slosh/wrench benchmarks | `benchmarks/results/`, `docs/ISAAC_SIM_SIMREADY_MANIPULATION_TUTORIAL.md`, `scripts/` | Partial (CPU kinematics reproducible; Isaac Sim needs container pinning) | `pending` |
| `twinstep` | Qwen2.5-1.5B-Instruct LoRA SFT + GRPO RLVR verifier (open issues #61, #62) | `scripts/train_rlvr_verifier.py`, `scripts/rlvr_verifier_config.json`, `src/twinstep/posttrain.py`, `benchmarks/results/rlvr_reference_policies.json` | Partial (protocol-packing GPU study packaged; GRPO eval issues #61/#62 open) | `pending` |

## 3. CPU-Only / Symbolic / Dataset Sub-Repositories (No GPU Training Runs)

The remaining 9 `auto-lab` sub-repositories contain CPU algorithms, verifiers, compilers, or dataset pipelines with no GPU training runs behind their reported results:

- `lab-attrib` (fail-closed post-execution verification gate)
- `lab-automation-atlas` (typed ontology & link auditor)
- `lab-decide` (ESOL active learning / conformal calibration on CPU)
- `lab-rehearsal` (discrete-event deck state machine)
- `lab-verify` (synthetic SQLite lab database verifier)
- `stepbot` (rule-based symbolic Opentrons compiler)
- `labshift` (combinatorial scheduling & RLVR reward environment)
- `assayfold` (open lab dataset ETL & license-aware exporter)
- `buy-or-make` (RDKit SAscore + frozen pretrained Reaxys SCScore inference)

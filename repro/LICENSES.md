# Licenses and Redistribution Policy

`yaniguan/auto-lab` is published under the **MIT License**. To keep this repository cleanly distributable under MIT, **no non-commercial (NC), share-alike (SA), or proprietary third-party code or data is vendored in `repro/`**.

| Component | Used By | License | Distribution Method | Notes / Restrictions |
|---|---|---|---|---|
| `yaniguan/auto-lab` scripts & helpers | All jobs | MIT | Vendored in `repro/` | Author's own code |
| `yaniguan/labbench-posttrain` code | A3, B11, Showcase | MIT | Vendored in `<job>/code/` | Exact commit snapshots preserved with original `LICENSE` |
| `yaniguan/WignerFlow` code | B1 | Apache-2.0 | Vendored in `b1-wignerflow-rescoring/code/` | Exact commit `7ef3d9a` preserved with original `LICENSE` |
| `CSU-JPG/LabAtlas` | A1, A2 | Apache-2.0 | Pinned & auto-cloned by `run.sh` | Commit `18bf059`; dataset pinned on Hugging Face |
| `labatlas-isaac:6.2.0` | A1, A2 | NVIDIA Isaac Sim License | External Docker image | Cannot redistribute; user builds/pulls via LabAtlas setup |
| `ZIRAN-Intelligence/LabDojo` | A3 | PolyForm Noncommercial 1.0.0 (code); CC BY-NC 4.0 (docs/3D assets) | Pinned & auto-cloned by `run.sh` | **Never vendored**; non-commercial use only; commit `840ac36` |
| `BioProBench` JSON splits | B11 | CC BY-NC 4.0 | Pinned & auto-fetched via `data_manifest.json` | **Never vendored**; non-commercial use only |
| `labbench-posttrain/data/calisol/*.csv` (CALiSol-23) | B11 | CC BY 4.0 (de Blasio et al., Scientific Data 11, 750, 2024) | Pinned & auto-fetched via `data_manifest.json` | Read by the bioenvs audit snapshot at the start of the B11 run |
| `labbench-posttrain/data/v0/tasks/sft_*.jsonl` | B11 | Mixed open-science (includes CC-BY-SA-4.0 ORD, CC-BY-SA-3.0 ChEMBL) | Pinned & auto-fetched via `data_manifest.json` | **Never vendored**; preserves `DATA_LICENSES.md` attribution |
| `Qwen/Qwen3-1.7B`, `Qwen3-4B`, `Qwen3-8B`, `Qwen2.5-7B-Instruct` | A3, B11, Showcase | Apache-2.0 | Downloaded from Hugging Face at pinned revisions | Base model weights |
| `showcase_data_v1.tgz` | Showcase | MIT | GitHub Release `repro-gpu-v1` | Archive-only exact dataset snapshot; zero third-party records |
| `b11_checkpoints.tar.gz` | B11 | Released by the author under MIT; derived from `Qwen/Qwen3-1.7B` (Apache-2.0) | GitHub Release `repro-gpu-v1` | Trained on BioProBench (CC BY-NC 4.0) and `data/v0` rows that include CC-BY-SA records; whether those terms attach to weights is unsettled, so treat them as research artifacts for non-commercial use (same wording as `common/release_assets.json`) |
| `yaniguan/ouroboros-ocsr` code & `v0.2.0-mit` weights | Ouroboros-OCSR | MIT | Code vendored; MIT weights fetched from GitHub Release | Real-document `v0.2.0` weights are CC BY-NC 4.0 and NOT vendored |
| `yaniguan/YLM` code & `v0` checkpoints | YLM v0 | MIT | Code vendored; checkpoints fetched from `YLM@8d929ac` | Text encoders (`matscibert`, `all-MiniLM-L6-v2`) fetched from Hugging Face at pinned revisions |
| `tensorqa_v0.tar.gz` (YLM release `v0.1.0`) | YLM v0 | CC BY 4.0 (YLM `DATA_CARD.md`; QM9 structures, GFN2-xTB labels) | Downloaded at runtime by `scripts/06b_unpack_release.py`, sha256 pinned in `code/src/provenance.py` | Not vendored |
| `yaniguan/twinstep` code (including `community_extensions/`) & bundled protocols | Twinstep | MIT | Vendored in `twinstep-protocol-packing/code/` | Open protocols (Opentrons Apache-2.0, WLP MIT, BioProBench CC BY-NC 4.0) fetched on demand |
| `yaniguan/lab-ears` code | Lab-Ears WLP | MIT | Vendored in `lab-ears-wlp-scibert/code/` | Author's own code |
| `chaitanya2334/WLP-Dataset` | Lab-Ears WLP | MIT | Pinned & auto-cloned by `run.sh` | Commit `1f51ae6e620a5aa3590acf725713f430783f56d7` |
| `allenai/scibert_scivocab_uncased` | Lab-Ears WLP | Apache-2.0 | Downloaded from Hugging Face at pinned revision | Revision `24f92d32b1bfb0bcaf9ab193ff3ad01e87732fc1` |
